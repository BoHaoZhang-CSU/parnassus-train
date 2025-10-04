"""
工具函数模块

提供训练所需的各种工具函数，包括：
- compute_gae: 广义优势估计（GAE）计算
- RolloutBuffer: 经验回放缓冲区
"""

from .gae import compute_gae
from .buffer import RolloutBuffer

__all__ = ["compute_gae", "RolloutBuffer"]
