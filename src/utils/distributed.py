import os
import torch
import torch.distributed as dist

def setup_a100_optimizations():
    """
    Applies global optimizations suitable for A100 GPUs and high-performance training.
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')

    # NCCL Optimizations
    os.environ["NCCL_P2P_DISABLE"] = "0"
    os.environ["NCCL_IB_DISABLE"] = "0"
    os.environ["NCCL_TREE_THRESHOLD"] = "0"
    os.environ["NCCL_NSOCKS_PERTHREAD"] = "8"
    os.environ["NCCL_SOCKET_NTHREADS"] = "4"
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"

def setup_ddp(rank, world_size, port='29505'):
    """
    Initializes the distributed process group.
    """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup_ddp():
    """
    Destroys the distributed process group.
    """
    dist.destroy_process_group()
