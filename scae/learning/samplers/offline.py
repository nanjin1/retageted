from learning.samplers.base import BaseSampler
import torch


class OfflineSampler(BaseSampler):
    def __init__(self, device):
        super().__init__()
        self.device = device
        
    
    def load_data(self, load_path):
        self.data = torch.load(load_path)
        # try:
        #     self.data = torch.load(load_path)
        # except FileNotFoundError:
        #     print(f"File {load_path} not found. Skipping file load.")
        #     self.data = None  # 或者使用其他初始化值
    
    
    def update(self, x):
        pass
        
        
    def update_curriculum(self):
        pass
    
    
    def sample(self, n_samples):
        sample_ids = torch.randint(0, self.data.size(0), (n_samples,), device=self.device, dtype=torch.long, requires_grad=False)
        return self.data[sample_ids]
    # def sample(self, n_samples):
    # # 检查 self.data 是否为 None
    #     if self.data is None:
    #         #print("Data not loaded, skipping sampling.")
            
    #         # 如果 fld_latent_channel 未定义，设置默认值
    #         if not hasattr(self, 'fld_latent_channel'):
    #             print("fld_latent_channel not defined, using default value of 8.")
    #             self.fld_latent_channel = 8  # 这里设置一个默认值
    #         sample_ids = torch.randint(0, 1000, (n_samples,), device=self.device, dtype=torch.long, requires_grad=False)  # 生成随机值
            
    #         # 返回一个初始化的默认值，形状根据需要调整
    #         return torch.zeros(n_samples, 3, self.fld_latent_channel, device=self.device)
        
    #     # 如果 self.data 已加载，正常采样
    #     sample_ids = torch.randint(0, self.data.size(0), (n_samples,), device=self.device, dtype=torch.long, requires_grad=False)
    #     return self.data[sample_ids]


        