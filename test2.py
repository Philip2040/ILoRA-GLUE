import torch
import os

def main():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    
    tensor = torch.tensor([rank], dtype=torch.float32, device=f"cuda:{local_rank}")
    torch.distributed.all_reduce(tensor)
    print(f"Rank {rank}: Result after all_reduce: {tensor.item()}", flush=True)

if __name__ == "__main__":
    main()
