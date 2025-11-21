import os
import argparse
import torch
import glob
from models.complex_net import ComplexNet
from utils import read_list, maybe_mkdir, test_all_case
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

def find_latest_checkpoint(snapshot_path):
    """找到最新的检查点文件"""
    ckpt_files = glob.glob(os.path.join(snapshot_path, 'ckpts', 'best_model_*.pth'))
    if not ckpt_files:
        # 如果没有找到best_model_*.pth，尝试找final_model.pth
        final_ckpt = os.path.join(snapshot_path, 'ckpts', 'final_model.pth')
        if os.path.exists(final_ckpt):
            return final_ckpt
        else:
            raise FileNotFoundError("No checkpoint files found")
    
    # 按照数字排序，找到最新的
    ckpt_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]) if x.split('_')[-1].split('.')[0].isdigit() else 0)
    return ckpt_files[-1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='synapse')
    parser.add_argument('--exp', type=str, default='complex/fold1_modified')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--speed', type=int, default=0)
    parser.add_argument('-g', '--gpu', type=str, default='0')
    args = parser.parse_args()
    
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # 使用修改后的配置类
    config = ModifiedConfig(args.task)

    stride_dict = {
        0: (32, 16),
        1: (64, 16),
        2: (128, 32),
    }
    stride = stride_dict[args.speed]
    
    # 修改路径以适配新的实验目录
    snapshot_path = f'./code/logs/{args.exp}/'
    test_save_path = f'./code/logs/{args.exp}/predictions/'
    maybe_mkdir(test_save_path)

    # 使用修改后的类别数量
    model = ComplexNet(
        n_channels=config.num_channels,
        n_classes=config.num_cls,  # 8个类别而不是14个
        n_filters=config.n_filters,
        normalization='batchnorm',
        has_dropout=False
    ).cuda()
    model.eval()

    # 找到最新的检查点文件
    try:
        ckpt_path = find_latest_checkpoint(snapshot_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    print(f"Loading checkpoint from {ckpt_path}")
    
    with torch.no_grad():
        model.load_state_dict(torch.load(ckpt_path))
        print(f'load checkpoint from {ckpt_path}')
        test_all_case(
            model,
            read_list(args.split, task=args.task),
            task=args.task,
            num_classes=config.num_cls,  # 8个类别而不是14个
            patch_size=config.patch_size,
            stride_xy=stride[0],
            stride_z=stride[1],
            test_save_path=test_save_path
        )

if __name__ == '__main__':
    main()