import torch


def check_nan(tensor, name="Tensor"):
    if torch.isnan(tensor).any():
        print(f"!!!!!! NaN DETECTED IN: {name} !!!!!!")
        # 如果你想让程序在第一次检测到NaN时就崩溃，以便查看完整的堆栈，可以取消下面这行的注释
        # raise ValueError(f"NaN detected in {name}")
    else:
        print(f"--- {name} is clean (no NaNs) ---")
