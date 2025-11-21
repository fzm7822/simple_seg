import os
import sys
import logging
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='synapse')
parser.add_argument('--exp', type=str, default='complex/fold1_modified')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('-sl', '--split_labeled', type=str, default='labeled_20p')
parser.add_argument('-su', '--split_unlabeled', type=str, default='unlabeled_20p')
parser.add_argument('-se', '--split_eval', type=str, default='eval')
parser.add_argument('-m', '--mixed_precision', action='store_true', default=True)
parser.add_argument('-ep', '--max_epoch', type=int, default=1000)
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
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from models.complex_net import ComplexNet
from utils import maybe_mkdir, get_lr, fetch_data, seed_worker
from utils.loss import DC_and_CE_loss, RobustCrossEntropyLoss, SoftDiceLoss
from data.transforms import RandomCrop, CenterCrop, ToTensor, RandomFlip_X, RandomFlip_Y
from data.data_loaders import SynapseDataset
from utils.config import Config

# 修改配置类以适应新的类别数量
class ModifiedConfig:
    def __init__(self, task):
        if task == "synapse":
            # 使用相对于项目根目录的路径
            self.base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            self.save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            self.patch_size = (64, 128, 128)
            # 只保留Dice值高于0.5的类别 (0, 1, 2, 3, 6, 7, 8, 9) 共8个类别
            self.num_cls = 8
            self.num_channels = 1
            self.n_filters = 16
            self.early_stop_patience = 50
        else:
            raise ValueError(f"Unsupported task: {task}")

config = ModifiedConfig(args.task)

def sigmoid_rampup(current, rampup_length):
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))

def get_current_consistency_weight(epoch):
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

# 修改数据加载器以过滤掉不需要的类别
def make_loader(split, repeat=None, is_training=True, unlabeled=False):
    if is_training:
        dst = SynapseDataset(
            task=args.task,
            split=split,
            repeat=repeat,
            unlabeled=unlabeled,
            num_cls=14,  # 原始数据仍然有14个类别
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
            num_cls=14,  # 原始数据仍然有14个类别
            transform=transforms.Compose([
                CenterCrop(config.patch_size),
                ToTensor()
            ])
        )
        return DataLoader(dst, pin_memory=True)

def make_model():
    model = ComplexNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,  # 修改后的类别数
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

# 映射原始类别到新类别
def map_labels(original_labels):
    # 原始类别: 0,1,2,3,4,5,6,7,8,9,10,11,12,13
    # 新类别: 0,1,2,3,4,5,6,7 (对应原来的 0,1,2,3,6,7,8,9)
    mapping = {
        0: 0,  # background
        1: 1,  # spleen
        2: 2,  # right kidney
        3: 3,  # left kidney
        6: 4,  # liver
        7: 5,  # stomach
        8: 6,  # aorta
        9: 7,  # inferior vena cava
    }
    
    new_labels = torch.zeros_like(original_labels)
    for old_class, new_class in mapping.items():
        new_labels[original_labels == old_class] = new_class
    
    # 将未映射的类别（被删除的类别）设置为背景类（0）
    mask = torch.zeros_like(original_labels, dtype=torch.bool)
    for old_class in mapping.keys():
        mask |= (original_labels == old_class)
    new_labels[~mask] = 0
    
    return new_labels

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
    model = xavier_normal_init_weight(model)

    logging.info(optimizer)

    sup_loss_func = make_loss_function(args.sup_loss)
    unsup_loss_func = make_loss_function(args.cps_loss)

    cps_w = get_current_consistency_weight(0)
    best_eval = 0.0
    best_epoch = 0

    for epoch_num in range(args.max_epoch + 1):
        loss_list = []
        loss_cps_list = []
        loss_sup_list = []

        model.train()

        for batch_l, batch_u in tqdm(zip(labeled_loader, unlabeled_loader)):
            optimizer.zero_grad()
            
            # Get labeled data and map labels
            image_l, label_l = fetch_data(batch_l)
            label_l = map_labels(label_l)
            
            # Get unlabeled data
            image_u = fetch_data(batch_u, labeled=False)
            
            # Forward pass
            output_l = model(image_l)
            output_u = model(image_u)
            
            # Supervised loss
            L_sup = sup_loss_func(output_l, label_l)
            
            # Unsupervised loss (using pseudo labels)
            pseudo_label = torch.argmax(output_u, dim=1, keepdim=True).long()
            # Map pseudo labels as well
            pseudo_label = map_labels(pseudo_label)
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

        optimizer.param_groups[0]['lr'] = args.base_lr * (1 - epoch_num / args.max_epoch) ** 0.9

        if epoch_num % 10 == 0:
            # Evaluation
            dice_list = [[] for _ in range(config.num_cls - 1)]
            model.eval()

            dice_func = SoftDiceLoss(smooth=1e-8)
            for batch in tqdm(eval_loader):
                with torch.no_grad():
                    image, gt = fetch_data(batch)
                    # Map ground truth labels
                    gt = map_labels(gt)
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
            mean_dice = np.mean(dice_mean)

            logging.info(f'Evaluation: mean_dice {mean_dice}')
            writer.add_scalar('evaluation/mean_dice', mean_dice, epoch_num)

            if mean_dice > best_eval:
                best_eval = mean_dice
                best_epoch = epoch_num
                save_mode_path = os.path.join(snapshot_path, 'ckpts', f'best_model_{epoch_num}.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info(f'save model to {save_mode_path}')

            logging.info(f'epoch {epoch_num} : mean_dice : {mean_dice}, best_eval {best_eval} in epoch {best_epoch}')

    save_mode_path = os.path.join(snapshot_path, 'ckpts', f'final_model.pth')
    torch.save(model.state_dict(), save_mode_path)
    logging.info(f'save final model to {save_mode_path}')