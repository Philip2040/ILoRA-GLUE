from accelerate import Accelerator
import torch
accelerator = Accelerator()

# 手动初始化调试
if not torch.distributed.is_initialized():
    torch.distributed.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ.get('MASTER_ADDR', '127.0.0.1')}:{os.environ.get('MASTER_PORT', '8679')}",
        world_size=int(os.environ.get("WORLD_SIZE", 1)),
        rank=int(os.environ.get("RANK", 0))
    )

from accelerate import Accelerator
accelerator = Accelerator()

accelerator.wait_for_everyone()
print("Force initialized:", torch.distributed.is_initialized())
