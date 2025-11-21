import os
import sys
import logging
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='synapse')
parser.add_argument('--exp', type=str, default='/synapse_simple/fold1')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('-sl', '--split_labeled', type=str, default='labeled_20p')
parser.add_argument('-su', '--split_unlabeled', type=str, default='unlabeled_20p')
parser.add_argument('-se', '--split_eval', type=str, default='eval')
parser.add_argument('-m', '--mixed_precision', action='store_true', default=True)
parser.add_argument('-ep', '--max_epoch', type=int, default=1000)  # Changed to 1000 epochs
parser.add_argument('--cps_loss', type=str, default='w_ce+dice')
parser.add_argument('--sup_loss', type=str, default='w_ce+dice')
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--num_workers', type=int, default=2)

parser.add_argument('--base_lr', type=float, default=0.01)

parser.add_argument('-s', '--ema_w', type=float, default=0.99)

parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('-w', '--cps_w', type=float, default=1)

parser.add_argument('-r', '--cps_rampup', action='store_true', default=True)
parser.add_argument('-cr', '--consistency_rampup', type=float, default=None)

# New argument for continuing training
parser.add_argument('--resume', type=str, default='', help='path to checkpoint to resume from')

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from models.simple_net import SimpleNet
from utils import maybe_mkdir, get_lr, fetch_data, seed_worker
from utils.loss import DC_and_CE_loss, RobustCrossEntropyLoss, SoftDiceLoss
from data.transforms import RandomCrop, CenterCrop, ToTensor, RandomFlip_X, RandomFlip_Y
from data.data_loaders import SynapseDataset
from utils.config import Config

config = Config(args.task)

def sigmoid_rampup(current, rampup_length):
    '''Exponential rampup from https://arxiv.org/abs/1610.02242'''
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

def get_current_consistency_weight(epoch):
    # Consistency rampup from https://arxiv.org/abs/1610.02242
    if args.consistency_rampup is None:
        args.consistency_rampup = args.max_epoch
    return args.cps_w * sigmoid_rampup(epoch, args.consistency_rampup)

def xavier_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.xavier_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model

def make_loss_function(name, weight=None):
    if name == 'ce':
        return RobustCrossEntropyLoss()
    elif name == 'wce':
        return RobustCrossEntropyLoss(weight=weight)
    elif name == 'ce+dice':
        return DC_and_CE_loss()
    elif name == 'wce+dice':
        return DC_and_CE_loss(w_ce=weight)
    elif name == 'w_ce+dice':
        return DC_and_CE_loss(w_dc=weight, w_ce=weight)
    elif name == 'dice':
        return SoftDiceLoss()
    else:
        raise ValueError(name)

def make_loader(split, repeat=None, is_training=True, unlabeled=False):
    if is_training:
        dst = SynapseDataset(
            task=args.task,
            split=split,
            repeat=repeat,
            unlabeled=unlabeled,
            num_cls=config.num_cls,
            transform=transforms.Compose([
                RandomCrop(config.patch_size),
                RandomFlip_X(),
                RandomFlip_Y(),
                ToTensor()
            ])
        )
        return DataLoader(
            dst,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            drop_last=True
        )
    else:
        dst = SynapseDataset(
            task=args.task,
            split=split,
            is_val=True,
            num_cls=config.num_cls,
            transform=transforms.Compose([
                CenterCrop(config.patch_size),
                ToTensor()
            ])
        )
        return DataLoader(dst, pin_memory=True)

def make_model():
    model = SimpleNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=True
    ).cuda()

    optimizer = optim.Adam(
        model.parameters(),
        lr=args.base_lr,
        weight_decay=3e-5
    )
    return model, optimizer

if __name__ == '__main__':
    import random

    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # make logger file
    snapshot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', args.exp.strip('/'))
    maybe_mkdir(snapshot_path)
    maybe_mkdir(os.path.join(snapshot_path, 'ckpts'))

    # make logger
    writer = SummaryWriter(os.path.join(snapshot_path, 'tensorboard'))
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'train.log'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S'
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # make data loader
    unlabeled_loader = make_loader(args.split_unlabeled, unlabeled=True)
    labeled_loader = make_loader(args.split_labeled, repeat=len(unlabeled_loader.dataset))
    eval_loader = make_loader(args.split_eval, is_training=False)

    logging.info(f'{len(labeled_loader)} iterations per epoch (labeled)')
    logging.info(f'{len(unlabeled_loader)} iterations per epoch (unlabeled)')

    model, optimizer = make_model()
    
    # Load checkpoint if resuming
    start_epoch = 0
    best_eval = 0.0
    best_epoch = 0
    
    if args.resume and os.path.isfile(args.resume):
        logging.info(f"Loading checkpoint '{args.resume}'")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint)
        logging.info("Checkpoint loaded successfully")
    elif os.path.isfile(os.path.join(snapshot_path, 'ckpts/best_model.pth')):
        logging.info("Loading existing best model")
        checkpoint = torch.load(os.path.join(snapshot_path, 'ckpts/best_model.pth'))
        model.load_state_dict(checkpoint)
        logging.info("Existing model loaded successfully")
    
    model = xavier_normal_init_weight(model)

    logging.info(optimizer)

    sup_loss_func = make_loss_function(args.sup_loss)
    unsup_loss_func = make_loss_function(args.cps_loss)

    cps_w = get_current_consistency_weight(start_epoch)

    for epoch_num in range(start_epoch, args.max_epoch + 1):
        loss_list = []
        loss_cps_list = []
        loss_sup_list = []

        model.train()

        for batch_l, batch_u in tqdm(zip(labeled_loader, unlabeled_loader)):
            optimizer.zero_grad()
            
            # Get labeled data
            image_l, label_l = fetch_data(batch_l)
            
            # Get unlabeled data
            image_u = fetch_data(batch_u, labeled=False)
            
            # Concatenate images
            image = torch.cat([image_l, image_u], dim=0)
            tmp_bs = image.shape[0] // 2

            # Forward pass
            output_l = model(image_l)
            output_u = model(image_u)
            
            # Supervised loss
            L_sup = sup_loss_func(output_l, label_l)
            
            # Unsupervised loss (using pseudo labels)
            pseudo_label = torch.argmax(output_u, dim=1, keepdim=True).long()
            L_u = unsup_loss_func(output_u, pseudo_label.detach())

            # Total loss
            loss = L_sup + cps_w * L_u

            loss.backward()
            optimizer.step()

            loss_list.append(loss.item())
            loss_sup_list.append(L_sup.item())
            loss_cps_list.append(L_u.item())

        lr = get_lr(optimizer)
        cps_w = get_current_consistency_weight(epoch_num)

        writer.add_scalar('lr', lr, epoch_num)
        writer.add_scalar('cps_w', cps_w, epoch_num)
        writer.add_scalar('loss/loss', np.mean(loss_list), epoch_num)
        writer.add_scalar('loss/sup', np.mean(loss_sup_list), epoch_num)
        writer.add_scalar('loss/cps', np.mean(loss_cps_list), epoch_num)

        logging.info(
            f'epoch {epoch_num} : loss : {np.mean(loss_list)}, cpsw:{cps_w} lr: {lr} ')

        # Update learning rate
        optimizer.param_groups[0]['lr'] = args.base_lr * (1 - epoch_num / args.max_epoch) ** 0.9

        if epoch_num % 10 == 0:
            # Evaluation
            dice_list = [[] for _ in range(config.num_cls - 1)]
            model.eval()

            dice_func = SoftDiceLoss(smooth=1e-8)
            for batch in tqdm(eval_loader):
                with torch.no_grad():
                    image, gt = fetch_data(batch)
                    output = model(image)
                    del image

                    shp = output.shape
                    gt = gt.long()
                    y_onehot = torch.zeros(shp).cuda()
                    y_onehot.scatter_(1, gt, 1)

                    x_onehot = torch.zeros(shp).cuda()
                    output = torch.argmax(output, dim=1, keepdim=True).long()
                    x_onehot.scatter_(1, output, 1)

                    dice = dice_func(x_onehot, y_onehot, is_training=False)
                    dice = dice.data.cpu().numpy()
                    for i, d in enumerate(dice):
                        dice_list[i].append(d)

            dice_mean = []
            for dice in dice_list:
                dice_mean.append(np.mean(dice))
            logging.info(f'evaluation epoch {epoch_num}, dice: {np.mean(dice_mean)}, {dice_mean}')
            
            if np.mean(dice_mean) > best_eval:
                best_eval = np.mean(dice_mean)
                best_epoch = epoch_num
                save_path = os.path.join(snapshot_path, f'ckpts/best_model.pth')
                torch.save(model.state_dict(), save_path)
                logging.info(f'saving best model to {save_path}')
            logging.info(f'\t best eval dice is {best_eval} in epoch {best_epoch}')
            
            # Save checkpoint every 50 epochs
            if epoch_num % 50 == 0:
                save_path = os.path.join(snapshot_path, f'ckpts/checkpoint_epoch_{epoch_num}.pth')
                torch.save(model.state_dict(), save_path)
                logging.info(f'saving checkpoint to {save_path}')

    writer.close()