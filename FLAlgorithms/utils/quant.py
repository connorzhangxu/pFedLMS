"""Multi-threshold sign quantization for Hadamard sketches."""
import torch

def multi_threshold_sign_alignment(tensor, thresholds):
    """T阈值符号对齐
        返回: 一个包含 T 个 sign 向量的元组
    """
    signs = []
    for t in thresholds:
        signs.append(torch.sign(tensor - t))
    return tuple(signs)
