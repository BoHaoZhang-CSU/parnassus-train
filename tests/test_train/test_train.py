#!/usr/bin/env python3
"""
REINFORCE 算法训练脚本（基于 gRPC 远程环境）

基于 PyTorch 实现的经典 REINFORCE (Monte Carlo Policy Gradient) 算法，
用于训练机械臂控制任务。通过 gRPC 客户端与远程环境服务交互。

环境说明：
- 观测空间：4维 [q0, q1, dq0, dq1]（关节角度和角速度）
- 动作空间：1维连续动作 [-1, 1]（关节0的力矩控制）
- 环境交互：通过 StreamClient 进行 gRPC 通信

算法特点：
- 使用高斯策略网络输出动作均值和标准差
- 完整的episode轨迹采样后进行策略梯度更新
- 带基线（baseline）的优势估计减少方差
- 支持学习率衰减和梯度裁剪
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from tqdm import tqdm
import wandb

from parnassus_train.clients.arm_stream.client import StreamClient

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class PolicyNetwork(nn.Module):
    """
    策略网络：输出连续动作的高斯分布参数

    网络结构：
    - 输入：观测向量 (4维)
    - 隐藏层：两层全连接 (64 -> 64)
    - 输出：动作均值 (1维) 和 log标准差 (1维)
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

        # 动作均值输出头
        self.mean_head = nn.Linear(hidden_dim, action_dim)

        # 动作标准差输出头（输出log_std以保证数值稳定性）
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            obs: 观测张量 [batch_size, obs_dim]

        Returns:
            mean: 动作均值 [batch_size, action_dim]
            std: 动作标准差 [batch_size, action_dim]
        """
        features = self.shared_net(obs)
        mean = self.mean_head(features)

        # 限制 log_std 范围，避免数值不稳定
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)

        return mean, std

    def sample_action(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        从策略中采样动作

        Args:
            obs: 观测张量 [batch_size, obs_dim]

        Returns:
            action: 采样的动作 [batch_size, action_dim]
            log_prob: 动作的对数概率 [batch_size]
        """
        mean, std = self.forward(obs)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)  # 多维动作时求和

        # 限制动作范围到 [-1, 1]
        action = torch.tanh(action)

        return action, log_prob


class REINFORCEAgent:
    """
    REINFORCE 智能体

    实现蒙特卡洛策略梯度算法，包括：
    - 轨迹采样
    - 回报计算（带折扣）
    - 优势估计（带基线）
    - 策略梯度更新
    """

    def __init__(
        self,
        obs_dim: int = 4,
        action_dim: int = 1,
        hidden_dim: int = 64,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        use_baseline: bool = True,
    ):
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.use_baseline = use_baseline

        # 初始化策略网络
        self.policy_net = PolicyNetwork(obs_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 用于存储一个episode的轨迹
        self.reset_trajectory()

        logger.info(
            f"REINFORCE Agent initialized: "
            f"obs_dim={obs_dim}, action_dim={action_dim}, "
            f"lr={learning_rate}, gamma={gamma}"
        )

    def reset_trajectory(self):
        """重置轨迹缓存"""
        self.log_probs: List[torch.Tensor] = []
        self.rewards: List[float] = []
        self.entropies: List[torch.Tensor] = []

    def select_action(self, obs: np.ndarray) -> np.ndarray:
        """
        根据当前策略选择动作

        Args:
            obs: 观测数组 [obs_dim]

        Returns:
            action: 选择的动作 [action_dim]
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)  # [1, obs_dim]

        with torch.no_grad():
            action, log_prob = self.policy_net.sample_action(obs_tensor)

        # 计算熵（用于鼓励探索）
        mean, std = self.policy_net(obs_tensor)
        dist = Normal(mean, std)
        entropy = dist.entropy().sum(dim=-1)

        # 存储轨迹信息（训练时需要）
        self.log_probs.append(log_prob)
        self.entropies.append(entropy)

        return action.squeeze(0).numpy()

    def store_reward(self, reward: float):
        """存储步骤奖励"""
        self.rewards.append(reward)

    def compute_returns(self, normalize: bool = True) -> torch.Tensor:
        """
        计算折扣回报（从后向前累积）

        Args:
            normalize: 是否对回报进行标准化

        Returns:
            returns: 折扣回报张量 [episode_length]
        """
        returns = []
        R = 0.0

        # 从后向前计算折扣回报
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.FloatTensor(returns)

        # 标准化回报（减少方差）
        if normalize and len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        return returns

    def update(self) -> dict:
        """
        执行一次策略梯度更新

        Returns:
            metrics: 包含损失和其他指标的字典
        """
        if len(self.rewards) == 0:
            return {"loss": 0.0, "episode_return": 0.0}

        # 计算折扣回报
        returns = self.compute_returns(normalize=self.use_baseline)

        # 如果使用基线，计算优势
        if self.use_baseline:
            advantages = returns
        else:
            advantages = returns

        # 策略梯度损失
        policy_loss = []
        for log_prob, advantage in zip(self.log_probs, advantages):
            policy_loss.append(-log_prob * advantage)

        policy_loss = torch.stack(policy_loss).mean()

        # 熵正则化（鼓励探索）
        entropy_loss = -torch.stack(self.entropies).mean()

        # 总损失
        loss = policy_loss + self.entropy_coef * entropy_loss

        # 反向传播和优化
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

        self.optimizer.step()

        # 统计信息
        episode_return = sum(self.rewards)
        episode_length = len(self.rewards)

        metrics = {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "episode_return": episode_return,
            "episode_length": episode_length,
        }

        # 清空轨迹
        self.reset_trajectory()

        return metrics


def train_reinforce(
    server_address: str = "localhost:50051",
    num_episodes: int = 1000,
    max_steps: int = 2500,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    entropy_coef: float = 0.01,
    log_interval: int = 10,
    save_interval: int = 100,
    save_path: str = "checkpoints/reinforce_agent.pt",
    use_wandb: bool = True,
    wandb_project: str = "parnassus-reinforce",
    wandb_name: str | None = None,
):
    """
    REINFORCE 训练主循环（使用 gRPC 远程环境）

    Args:
        server_address: gRPC 服务器地址
        num_episodes: 训练的总episode数
        max_steps: 每个episode的最大步数
        learning_rate: 学习率
        gamma: 折扣因子
        entropy_coef: 熵正则化系数
        log_interval: 日志打印间隔
        save_interval: 模型保存间隔
        save_path: 模型保存路径
        use_wandb: 是否使用 Weights & Biases 进行实验跟踪
        wandb_project: W&B 项目名称
        wandb_name: W&B 运行名称（可选）
    """
    logger.info("=" * 60)
    logger.info("Starting REINFORCE Training with gRPC Environment")
    logger.info(f"Server address: {server_address}")
    logger.info("=" * 60)
    logger.info("=" * 60)
    logger.info("Starting REINFORCE Training with gRPC Environment")
    logger.info(f"Server address: {server_address}")
    logger.info("=" * 60)
    
    # 初始化 Weights & Biases
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_name,
            config={
                "algorithm": "REINFORCE",
                "server_address": server_address,
                "num_episodes": num_episodes,
                "max_steps": max_steps,
                "learning_rate": learning_rate,
                "gamma": gamma,
                "entropy_coef": entropy_coef,
                "obs_dim": 4,
                "action_dim": 1,
                "hidden_dim": 64,
            },
        )
        logger.info(f"Weights & Biases initialized: {wandb.run.name}")

    # 创建智能体
    agent = REINFORCEAgent(
        obs_dim=4,
        action_dim=1,
        hidden_dim=64,
        learning_rate=learning_rate,
        gamma=gamma,
        entropy_coef=entropy_coef,
        use_baseline=True,
    )
    
    # 如果使用 wandb，记录模型架构
    if use_wandb:
        wandb.watch(agent.policy_net, log="all", log_freq=100)

    # 训练统计
    all_returns = []
    all_lengths = []

    # 连接 gRPC 环境服务
    logger.info(f"Connecting to environment server at {server_address}...")

    try:
        with StreamClient(server_address) as client:
            logger.info("Successfully connected to environment server")

            # 使用 tqdm 显示训练进度
            pbar = tqdm(range(1, num_episodes + 1), desc="Training", unit="episode")
            
            for episode in pbar:
                # 重置环境
                obs = client.reset(seed=episode)
                agent.reset_trajectory()

                episode_return = 0.0

                # 采样一个完整的episode
                for step in range(max_steps):
                    # 选择动作
                    action = agent.select_action(obs)

                    # 环境交互（通过 gRPC）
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

                    # 存储奖励
                    agent.store_reward(reward)
                    episode_return += reward

                    obs = next_obs

                    # 检查是否结束
                    if terminated or truncated:
                        break

                # Episode 结束，执行策略更新
                metrics = agent.update()

                # 记录统计信息
                all_returns.append(metrics["episode_return"])
                all_lengths.append(metrics["episode_length"])
                
                # 更新 tqdm 显示信息
                avg_return = np.mean(all_returns[-min(log_interval, len(all_returns)):])
                avg_length = np.mean(all_lengths[-min(log_interval, len(all_lengths)):])
                pbar.set_postfix({
                    'Return': f'{metrics["episode_return"]:.2f}',
                    'AvgReturn': f'{avg_return:.2f}',
                    'Length': metrics["episode_length"],
                    'Loss': f'{metrics["loss"]:.4f}'
                })
                
                # 记录到 Weights & Biases
                if use_wandb:
                    wandb.log({
                        "episode": episode,
                        "episode_return": metrics["episode_return"],
                        "episode_length": metrics["episode_length"],
                        "loss": metrics["loss"],
                        "policy_loss": metrics["policy_loss"],
                        "entropy_loss": metrics["entropy_loss"],
                        "avg_return": avg_return,
                        "avg_length": avg_length,
                    })

                # 定期打印日志
                if episode % log_interval == 0:
                    logger.info(
                        f"Episode {episode:4d} | "
                        f"Return: {metrics['episode_return']:8.2f} | "
                        f"Avg Return: {avg_return:8.2f} | "
                        f"Length: {metrics['episode_length']:4d} | "
                        f"Loss: {metrics['loss']:8.4f}"
                    )

                # 每一轮都保存模型检查点
                save_dir = Path(save_path).parent
                save_dir.mkdir(parents=True, exist_ok=True)
                
                # 生成带有 episode 编号的检查点文件名
                checkpoint_filename = f"reinforce_episode_{episode:04d}.pt"
                checkpoint_path = save_dir / checkpoint_filename

                checkpoint = {
                    "episode": episode,
                    "policy_net_state_dict": agent.policy_net.state_dict(),
                    "optimizer_state_dict": agent.optimizer.state_dict(),
                    "episode_return": metrics["episode_return"],
                    "avg_return": avg_return,
                    "avg_length": avg_length,
                    "all_returns": all_returns,
                    "all_lengths": all_lengths,
                }
                torch.save(checkpoint, checkpoint_path)
                
                # 每隔 save_interval 轮打印保存日志
                if episode % save_interval == 0:
                    logger.info(f"Checkpoint saved: {checkpoint_path}")
                
                # 保存到 wandb
                if use_wandb:
                    wandb.save(str(checkpoint_path))
            
            # 关闭进度条
            pbar.close()

            # 训练完成，关闭环境
            client.close()
            # 训练完成，关闭环境
            client.close()

    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)

    finally:
        # 结束 wandb 运行
        if use_wandb:
            wandb.finish()
            
        logger.info("=" * 60)
        logger.info("Training completed")
        logger.info(f"Total episodes: {len(all_returns)}")
        if len(all_returns) > 0:
            logger.info(f"Final average return: {np.mean(all_returns[-100:]):.2f}")
        logger.info("=" * 60)


if __name__ == "__main__":
    """
    训练入口

    使用方法：
        python test_train.py

    前提条件：
        需要先启动 gRPC 环境服务器（监听在 localhost:50051）

    可调整的超参数：
        - server_address: gRPC 服务器地址（默认 localhost:50051）
        - num_episodes: 训练轮数（默认1000）
        - learning_rate: 学习率（默认1e-3）
        - gamma: 折扣因子（默认0.99）
        - entropy_coef: 熵系数（默认0.01）
        - use_wandb: 是否使用 Weights & Biases（默认True）
        - wandb_project: W&B 项目名称（默认 parnassus-reinforce）
    """
    train_reinforce(
        server_address="192.168.1.24:53001",
        num_episodes=1000,
        max_steps=500,
        learning_rate=1e-3,
        gamma=0.99,
        entropy_coef=0.01,
        log_interval=10,
        save_interval=100,
        save_path="outputs/reinforce_agent.pt",
        use_wandb=True,
        wandb_project="parnassus-reinforce",
        wandb_name=None,  # 自动生成运行名称
    )
