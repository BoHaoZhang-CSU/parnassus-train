#!/usr/bin/env python3
"""
PPO 推理脚本（基于 gRPC 远程环境，实时渲染）

加载训练好的 PPO 模型，在圆周倒立摆环境中进行推理测试。
支持实时渲染圆周倒立摆的3D视图和平面图。

使用方法：
    python test_inference.py --checkpoint <path_to_checkpoint>

功能：
- 加载训练好的 PPO Actor-Critic 网络
- 通过 gRPC 与环境服务交互
- 实时渲染圆周倒立摆的运动状态
- 统计并显示推理性能（平均回报、episode长度等）
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from parnassus_train.clients.arm_stream.render_client import RenderClient

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic网络：同时输出策略和价值估计
    
    此网络结构需要与训练时保持完全一致
    """

    def __init__(
        self,
        obs_dim: int = 4,
        action_dim: int = 1,
        hidden_dim: int = 64,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # 共享特征提取网络
        self.shared_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor：动作均值输出头
        self.mean_head = nn.Linear(hidden_dim, action_dim)

        # Actor：动作标准差输出头
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Critic：状态价值输出头
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor):
        """前向传播"""
        features = self.shared_net(obs)

        # Actor输出
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        # Critic输出
        value = self.value_head(features)

        return mean, std, value

    def get_action(
        self, obs: torch.Tensor, deterministic: bool = False
    ):
        """
        从策略中采样动作
        
        Args:
            obs: 观测张量 [batch_size, obs_dim]
            deterministic: 是否使用确定性策略（使用均值而不是采样）
        
        Returns:
            action: 选择的动作 [batch_size, action_dim]
            log_prob: 动作的对数概率 [batch_size]
            value: 状态价值估计 [batch_size, 1]
        """
        mean, std, value = self.forward(obs)
        
        if deterministic:
            # 使用均值作为动作（确定性策略）
            action = mean
        else:
            # 从高斯分布中采样
            dist = Normal(mean, std)
            action = dist.sample()
        
        # 计算对数概率
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)

        # 限制动作范围到 [-1, 1]
        action = torch.tanh(action)

        return action, log_prob, value


class PPOInferenceAgent:
    """
    PPO 推理智能体
    
    加载训练好的模型并进行推理
    """

    def __init__(
        self,
        checkpoint_path: str,
        obs_dim: int = 4,
        action_dim: int = 1,
        hidden_dim: int = 64,
        device: str = "cpu",
    ):
        """
        初始化推理智能体
        
        Args:
            checkpoint_path: 模型检查点文件路径
            obs_dim: 观测空间维度
            action_dim: 动作空间维度
            hidden_dim: 隐藏层维度
            device: 运行设备 ('cpu' 或 'cuda')
        """
        self.device = torch.device(device)
        
        # 初始化网络
        self.ac_net = ActorCriticNetwork(obs_dim, action_dim, hidden_dim)
        self.ac_net.to(self.device)
        
        # 加载检查点
        self._load_checkpoint(checkpoint_path)
        
        # 设置为评估模式
        self.ac_net.eval()
        
        logger.info(f"PPO Inference Agent initialized from {checkpoint_path}")
        logger.info(f"Running on device: {self.device}")

    def _load_checkpoint(self, checkpoint_path: str):
        """加载模型检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载网络权重
        self.ac_net.load_state_dict(checkpoint["ac_net_state_dict"])
        
        # 打印检查点信息
        episode = checkpoint.get("episode", "unknown")
        episode_return = checkpoint.get("episode_return", "unknown")
        avg_return = checkpoint.get("avg_return", "unknown")
        
        logger.info(f"Loaded checkpoint from episode {episode}")
        logger.info(f"  Episode return: {episode_return}")
        logger.info(f"  Average return: {avg_return}")

    @torch.no_grad()
    def select_action(
        self, obs: np.ndarray, deterministic: bool = True
    ) -> np.ndarray:
        """
        选择动作
        
        Args:
            obs: 观测数组 [obs_dim]
            deterministic: 是否使用确定性策略
        
        Returns:
            action: 选择的动作 [action_dim]
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        action, _, _ = self.ac_net.get_action(obs_tensor, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()


def run_inference(
    checkpoint_path: str,
    server_address: str = "localhost:50051",
    num_episodes: int = 10,
    max_steps: int = 2500,
    deterministic: bool = True,
    render: bool = True,
    device: str = "cpu",
    radius: float = 1.0,
    pendulum_len: float = 1.0,
    cyl_half_height: float = 1.0,
):
    """
    执行 PPO 推理
    
    Args:
        checkpoint_path: 模型检查点路径
        server_address: gRPC 服务器地址
        num_episodes: 测试的 episode 数量
        max_steps: 每个 episode 的最大步数
        deterministic: 是否使用确定性策略
        render: 是否实时渲染
        device: 运行设备
        radius: 圆柱半径（用于渲染）
        pendulum_len: 摆杆长度（用于渲染）
        cyl_half_height: 圆柱半高（用于渲染）
    """
    logger.info("=" * 60)
    logger.info("Starting PPO Inference with Rendering")
    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Server address: {server_address}")
    logger.info(f"Deterministic policy: {deterministic}")
    logger.info(f"Rendering: {render}")
    logger.info("=" * 60)

    # 创建推理智能体
    agent = PPOInferenceAgent(
        checkpoint_path=checkpoint_path,
        obs_dim=4,
        action_dim=1,
        hidden_dim=64,
        device=device,
    )

    # 统计信息
    all_returns = []
    all_lengths = []

    # 连接环境服务（使用渲染客户端）
    logger.info(f"Connecting to environment server at {server_address}...")
    
    if render:
        client = RenderClient(
            server_address=server_address,
            radius=radius,
            pendulum_len=pendulum_len,
            cyl_half_height=cyl_half_height,
            auto_render=True,  # 自动渲染
        )
    else:
        # 如果不需要渲染，使用普通客户端
        from parnassus_train.clients.arm_stream.client import StreamClient
        client = StreamClient(server_address)

    # 建立 gRPC 连接
    client.connect()
    
    logger.info("Successfully connected to environment server")

    # 运行多个 episode
    for episode in range(1, num_episodes + 1):
        # 重置环境
        obs = client.reset(seed=episode)

        episode_return = 0.0
        episode_length = 0

        logger.info(f"\nEpisode {episode}/{num_episodes}")
        logger.info("-" * 40)

        # 运行一个完整的 episode
        for step in range(max_steps):
            # 选择动作
            action = agent.select_action(obs, deterministic=deterministic)

            # 环境交互
            step_reply = client.step(action)

            # 解析返回结果
            next_obs = step_reply["observation"]
            reward = step_reply["reward"]
            terminated = step_reply["terminated"]
            truncated = step_reply["truncated"]

            # 处理可能的 None 值
            if reward is None:
                reward = 0.0
            if terminated is None:
                terminated = False
            if truncated is None:
                truncated = False

            done = terminated or truncated

            episode_return += reward
            episode_length += 1

            # 打印步骤信息（每100步打印一次）
            if step % 100 == 0:
                logger.info(
                    f"  Step {step:4d}: "
                    f"obs=[{obs[0]:6.3f}, {obs[1]:6.3f}, {obs[2]:6.3f}, {obs[3]:6.3f}], "
                    f"action={action[0]:6.3f}, "
                    f"reward={reward:7.3f}"
                )

            obs = next_obs

            # 检查是否结束
            if done:
                break

        # 记录统计信息
        all_returns.append(episode_return)
        all_lengths.append(episode_length)

        logger.info("-" * 40)
        logger.info(f"Episode {episode} finished:")
        logger.info(f"  Total return: {episode_return:.2f}")
        logger.info(f"  Episode length: {episode_length}")
        logger.info(f"  Average return so far: {np.mean(all_returns):.2f}")
        logger.info(f"  Average length so far: {np.mean(all_lengths):.2f}")


    # 输出最终统计
    logger.info("\n" + "=" * 60)
    logger.info("Inference completed")
    logger.info(f"Total episodes: {len(all_returns)}")
    logger.info(f"Average return: {np.mean(all_returns):.2f} ± {np.std(all_returns):.2f}")
    logger.info(f"Average length: {np.mean(all_lengths):.2f} ± {np.std(all_lengths):.2f}")
    logger.info(f"Best return: {np.max(all_returns):.2f}")
    logger.info(f"Worst return: {np.min(all_returns):.2f}")
    logger.info("=" * 60)
    
    # 清理资源
    try:
        client.close()
        client.shutdown()
    except Exception as e:
        logger.warning(f"Error during client cleanup: {e}")



def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="PPO Inference with Real-time Rendering"
    )
    
    # 必需参数
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model-bin/ppo_episode_3276_return_-825.81.pt",
        help="Path to the PPO checkpoint file (.pt)",
    )
    
    # 可选参数
    parser.add_argument(
        "--server",
        type=str,
        default="localhost:50051",
        help="gRPC server address (default: localhost:50051)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of episodes to run (default: 10)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2500,
        help="Maximum steps per episode (default: 2500)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy instead of deterministic (default: deterministic)",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable rendering (default: enabled)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on (default: cpu)",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=1.0,
        help="Cylinder radius for rendering (default: 1.0)",
    )
    parser.add_argument(
        "--pendulum-len",
        type=float,
        default=1.0,
        help="Pendulum length for rendering (default: 1.0)",
    )
    parser.add_argument(
        "--cyl-height",
        type=float,
        default=1.0,
        help="Cylinder half height for rendering (default: 1.0)",
    )

    args = parser.parse_args()

    # 检查检查点文件是否存在
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint file not found: {checkpoint_path}")
        return

    # 运行推理
    run_inference(
        checkpoint_path=str(checkpoint_path),
        server_address=args.server,
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        deterministic=not args.stochastic,
        render=not args.no_render,
        device=args.device,
        radius=args.radius,
        pendulum_len=args.pendulum_len,
        cyl_half_height=args.cyl_height,
    )


if __name__ == "__main__":
    """
    使用示例：
    
    1. 基本用法（使用本地服务器和默认参数）：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt
    
    2. 指定远程服务器：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --server 192.168.1.24:53001
    
    3. 运行更多 episodes：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --episodes 50
    
    4. 使用随机策略（而不是确定性策略）：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --stochastic
    
    5. 不渲染（只统计性能）：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --no-render
    
    6. 使用 GPU 推理：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --device cuda
    
    7. 自定义渲染参数：
        python test_inference.py --checkpoint outputs/ppo_episode_3276_return_-825.81.pt --radius 1.5 --pendulum-len 1.2
    """
    main()
