import os

class Config:
    def __init__(self, task):
        if task == "synapse":
            # 使用相对于项目根目录的路径
            self.base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            self.save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            self.patch_size = (64, 128, 128)
            self.num_cls = 14
            self.num_channels = 1
            self.n_filters = 16
            self.early_stop_patience = 50
        else:
            raise ValueError(f"Unsupported task: {task}")