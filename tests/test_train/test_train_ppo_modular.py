#!/usr/bin/env python3
"""
PPO 训练脚本（模块化版本）

使用重构后的模块化框架进行训练：
- envs: 环境模块（Gymnasium封装）
- models: 网络模型
- criterions: 损失函数
- tasks: 任务配置
- trainers: 训练器（Lightning Fabric）
- utils: 工具函数

使用方法:
    python test_train_ppo_modular.py
    
前提条件:
    需要先启动 gRPC 环境服务器（监听在 localhost:50051）
"""

from __future__ import annotations

import logging

from parnassus_train.tasks import ArmBalanceTask
from parnassus_train.trainers import PPOTrainer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """训练入口函数"""
    
    # 创建任务配置
    task = ArmBalanceTask(
        # 环境配置
        server_address="localhost:50051",
        # server_address="192.168.1.24:53001",
        obs_dim=4,
        action_dim=1,
        max_episode_steps=500,
        reward_shaping=True,
        
        # 训练配置
        num_episodes=10000,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        
        # PPO 配置
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        n_epochs=10,
        batch_size=64,
        
        # 模型配置
        hidden_dim=64,
        
        # 日志和保存
        log_interval=10,
        save_interval=100,
        save_dir="outputs/modular_test",
        use_wandb=True,
        wandb_project="parnassus-ppo",
        wandb_name=None,  # 自动生成运行名称
    )
    
    # 创建训练器
    trainer = PPOTrainer(task=task)
    
    # 开始训练
    trainer.train()


if __name__ == "__main__":
    """
    训练入口
    
    可调整的超参数（在 ArmBalanceTask 中配置）：
    - server_address: gRPC 服务器地址
    - num_episodes: 训练轮数
    - learning_rate: 学习率
    - gamma: 折扣因子
    - gae_lambda: GAE lambda参数
    - clip_epsilon: PPO裁剪参数
    - value_coef: 价值损失系数
    - entropy_coef: 熵系数
    - n_epochs: 每次更新的epoch数
    - batch_size: Mini-batch大小
    - use_wandb: 是否使用 Weights & Biases
    - wandb_project: W&B 项目名称
    
    模块化优势：
    1. 清晰的职责分离：envs, models, criterions, tasks, trainers, utils
    2. 易于扩展：添加新任务、新模型、新算法都很简单
    3. Lightning Fabric 支持：自动混合精度、分布式训练、梯度裁剪
    4. 更好的代码复用：各个模块可以独立测试和使用
    """
    main()
