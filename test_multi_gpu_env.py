# test_multi_gpu_env.py
import torch
import lightning as L
import torch.distributed as dist
import torch.multiprocessing as mp
import os

def test_setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # 初始化进程组
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    
    print(f"Rank {rank}: PyTorch {torch.__version__}")
    print(f"Rank {rank}: Lightning {L.__version__}")
    print(f"Rank {rank}: CUDA device = {torch.cuda.current_device()}")
    
    # 测试基本通信
    tensor = torch.ones(1).cuda()
    dist.all_reduce(tensor)
    print(f"Rank {rank}: all_reduce result = {tensor.item()}")
    
    dist.destroy_process_group()

if __name__ == "__main__":
    if torch.cuda.device_count() >= 2:
        mp.spawn(test_setup, args=(2,), nprocs=2, join=True)
    else:
        print("需要至少2个GPU")