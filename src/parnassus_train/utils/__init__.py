"""
工具函数模块

提供训练所需的各种工具函数。
"""

from .buffer import RolloutBuffer
from .gae import compute_gae, normalize_advantages

__all__ = ["RolloutBuffer", "compute_gae", "normalize_advantages"]
