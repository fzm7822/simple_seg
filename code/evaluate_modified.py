import os
import argparse
import numpy as np
import torch
import SimpleITK as sitk
from medpy import metric
from utils.config import Config
from utils import read_list

# 修改配置类以适应新的类别数量
class ModifiedConfig:
    def __init__(self, task):
        if task == "synapse":
            self.num_cls = 8  # 修改后的类别数
        else:
            raise ValueError(f"Unsupported task: {task}")

def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        assd = metric.binary.assd(pred, gt)
        return dice, assd
    elif pred.sum() > 0 and gt.sum() == 0:
        return 1, 0
    else:
        return 0, 0

def map_labels_for_evaluation(pred):
    """
    将预测的8个类别映射回原始的14个类别索引，用于与真实标签进行比较
    """
    # 新类别: 0,1,2,3,4,5,6,7 (对应原来的 0,1,2,3,6,7,8,9)
    reverse_mapping = {
        0: 0,  # background
        1: 1,  # spleen
        2: 2,  # right kidney
        3: 3,  # left kidney
        4: 6,  # liver
        5: 7,  # stomach
        6: 8,  # aorta
        7: 9,  # inferior vena cava
    }
    
    original_pred = np.zeros_like(pred)
    for new_class, original_class in reverse_mapping.items():
        original_pred[pred == new_class] = original_class
    
    return original_pred

def evaluate(dataset, exp, split):
    # 使用修改后的配置类
    config = ModifiedConfig(dataset)
    
    test_save_path = f'./code/logs/{exp}/predictions/'
    label_path = f'./code/data/npy/'  # 修改为正确的标签路径
    
    total_dice = []
    total_assd = []
    
    # 获取测试样本ID列表
    ids_list = read_list(split, task=dataset)
    
    for i, data_id in enumerate(ids_list):
        # 读取预测结果（nii.gz格式）
        pred_img = sitk.ReadImage(f'{test_save_path}/{data_id}.nii.gz')
        pred = sitk.GetArrayFromImage(pred_img)
        label = np.load(f'{label_path}/{data_id}_label.npy')
        
        # 将预测结果映射回原始类别索引以进行评估
        pred_mapped = map_labels_for_evaluation(pred)
        
        case_dice = []
        case_assd = []
        
        # 注意：这里我们只评估保留的8个类别（除了背景类0）
        for new_class in range(1, config.num_cls):  # 1 to 7 (8个类别中的非背景类)
            # 获取反向映射的原始类别
            original_class = [0, 1, 2, 3, 6, 7, 8, 9][new_class]
            
            pred_c = pred_mapped == original_class
            label_c = label == original_class
            
            dice, assd = calculate_metric_percase(pred_c, label_c)
            case_dice.append(dice)
            case_assd.append(assd)
            
        total_dice.append(case_dice)
        total_assd.append(case_assd)
        
        print(f'{data_id}:')
        for idx, new_class in enumerate(range(1, config.num_cls)):
            original_class = [0, 1, 2, 3, 6, 7, 8, 9][new_class]
            print(f'  Class {original_class} (mapped from {new_class}): Dice={case_dice[idx]:.4f}, ASSD={case_assd[idx]:.4f}')
    
    total_dice = np.array(total_dice)
    total_assd = np.array(total_assd)
    
    avg_dice = np.mean(total_dice, axis=0)
    std_dice = np.std(total_dice, axis=0)
    
    avg_assd = np.mean(total_assd, axis=0)
    std_assd = np.std(total_assd, axis=0)
    
    print('\nAverage:')
    for idx, new_class in enumerate(range(1, config.num_cls)):
        original_class = [0, 1, 2, 3, 6, 7, 8, 9][new_class]
        print(f'  Class {original_class} (mapped from {new_class}): Dice={avg_dice[idx]:.4f}±{std_dice[idx]:.4f}, ASSD={avg_assd[idx]:.4f}±{std_assd[idx]:.4f}')
    
    # Save results to file
    with open(f'./code/logs/{exp}/evaluation_result_modified.txt', 'w') as f:
        f.write('Per-case results:\n')
        for i, data_id in enumerate(ids_list):
            f.write(f'{data_id}:\n')
            for idx, new_class in enumerate(range(1, config.num_cls)):
                original_class = [0, 1, 2, 3, 6, 7, 8, 9][new_class]
                f.write(f'  Class {original_class} (mapped from {new_class}): Dice={total_dice[i][idx]:.4f}, ASSD={total_assd[i][idx]:.4f}\n')
        
        f.write('\nAverage results:\n')
        for idx, new_class in enumerate(range(1, config.num_cls)):
            original_class = [0, 1, 2, 3, 6, 7, 8, 9][new_class]
            f.write(f'  Class {original_class} (mapped from {new_class}): Dice={avg_dice[idx]:.4f}±{std_dice[idx]:.4f}, ASSD={avg_assd[idx]:.4f}±{std_assd[idx]:.4f}\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='synapse')
    parser.add_argument('--exp', type=str, default='complex/fold1_modified')
    parser.add_argument('--split', type=str, default='test')
    args = parser.parse_args()
    
    evaluate(args.task, args.exp, args.split)

if __name__ == '__main__':
    main()