import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset

from utils import read_list, read_data

class SynapseDataset(Dataset):
    def __init__(self, split='train', repeat=None, transform=None, unlabeled=False, is_val=False, task="synapse", num_cls=1):
        self.ids_list = read_list(split, task=task)
        self.repeat = repeat
        self.task=task
        if self.repeat is None:
            self.repeat = len(self.ids_list)
        print('total {} datas'.format(self.repeat))
        self.transform = transform
        self.unlabeled = unlabeled
        self.num_cls = num_cls
        self._weight = None
        self.is_val = is_val
        if self.is_val:
            self.data_list = {}
            for data_id in tqdm(self.ids_list): # <-- load data to memory
                image, label = read_data(data_id, task=task)
                self.data_list[data_id] = (image, label)

    def __len__(self):
        return self.repeat

    def _get_data(self, data_id):
        # [160, 384, 384]
        if self.is_val:
            image, label = self.data_list[data_id]
        else:
            image, label = read_data(data_id, task=self.task)
        return data_id, image, label

    def __getitem__(self, index):
        index = index % len(self.ids_list)
        data_id = self.ids_list[index]

        _, image, label = self._get_data(data_id)
        if self.unlabeled: # <-- for safety
            label[:] = 0
            
        # Normalize image
        image = image.clip(min=-75, max=275)
        image = (image - image.min()) / (image.max() - image.min())

        sample = {'image': image, 'label': label}

        if self.transform:
            sample = self.transform(sample)

        return sample