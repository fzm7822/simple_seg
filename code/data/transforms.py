import numpy as np
import torch
import random

class RandomCrop:
    def __init__(self, output_size=(64, 128, 128)):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        h, w, d = image.shape
        
        new_h, new_w, new_d = self.output_size
        
        top = np.random.randint(0, h - new_h)
        left = np.random.randint(0, w - new_w)
        front = np.random.randint(0, d - new_d)

        image = image[top: top + new_h, left: left + new_w, front: front + new_d]
        label = label[top: top + new_h, left: left + new_w, front: front + new_d]

        return {'image': image, 'label': label}

class CenterCrop:
    def __init__(self, output_size=(64, 128, 128)):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        h, w, d = image.shape
        
        new_h, new_w, new_d = self.output_size
        
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        front = (d - new_d) // 2

        image = image[top: top + new_h, left: left + new_w, front: front + new_d]
        label = label[top: top + new_h, left: left + new_w, front: front + new_d]

        return {'image': image, 'label': label}

class RandomFlip_X:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        if random.random() < self.p:
            image, label = sample['image'], sample['label']
            image = np.flip(image, axis=0).copy()
            label = np.flip(label, axis=0).copy()
            sample['image'], sample['label'] = image, label
        return sample

class RandomFlip_Y:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, sample):
        if random.random() < self.p:
            image, label = sample['image'], sample['label']
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()
            sample['image'], sample['label'] = image, label
        return sample

class ToTensor:
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # Add channel dimension
        image = image[np.newaxis, ...]
        # Convert to tensor
        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).long()
        return {'image': image, 'label': label}