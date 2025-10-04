"""
训练器模块

提供各种强化学习算法的训练器，包括：
- PPOTrainer: PPO算法训练器（基于Lightning Fabric）
"""

from .ppo_trainer import PPOTrainer

__all__ = ["PPOTrainer"]
