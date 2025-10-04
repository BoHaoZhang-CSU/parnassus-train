#!/usr/bin/env python3
"""
PPO 算法训练脚本（基于 gRPC 远程环境）

基于 PyTorch 实现的 Proximal Policy Optimization (PPO) 算法，
用于训练机械臂控制任务。通过 gRPC 客户端与远程环境服务交互。

环境说明：
- 观测空间：4维 [q0, q1, dq0, dq1]（关节角度和角速度）
- 动作空间：1维连续动作 [-1, 1]（关节0的力矩控制）
- 环境交互：通过 StreamClient 进行 gRPC 通信

算法特点：
- 使用高斯策略网络输出动作均值和标准差
- 使用价值网络进行优势估计（Actor-Critic架构）
- 裁剪策略梯度防止更新过大
- 支持多轮mini-batch更新
- GAE（广义优势估计）减少方差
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


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic网络：同时输出策略和价值估计

    网络结构：
    - 输入：观测向量 (4维)
    - 共享层：两层全连接 (64 -> 64)
    - Actor输出：动作均值 (1维) 和 log标准差 (1维)
    - Critic输出：状态价值估计 (1维)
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

        # Actor：动作标准差输出头（输出log_std以保证数值稳定性）
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Critic：状态价值输出头
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            obs: 观测张量 [batch_size, obs_dim]

        Returns:
            mean: 动作均值 [batch_size, action_dim]
            std: 动作标准差 [batch_size, action_dim]
            value: 状态价值 [batch_size, 1]
        """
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
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        从策略中采样动作

        Args:
            obs: 观测张量 [batch_size, obs_dim]

        Returns:
            action: 采样的动作 [batch_size, action_dim]
            log_prob: 动作的对数概率 [batch_size]
            value: 状态价值估计 [batch_size, 1]
        """
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        # 限制动作范围到 [-1, 1]
        action = torch.tanh(action)

        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估给定观测和动作的对数概率、熵和价值

        Args:
            obs: 观测张量 [batch_size, obs_dim]
            actions: 动作张量 [batch_size, action_dim]

        Returns:
            log_probs: 动作的对数概率 [batch_size]
            entropy: 策略熵 [batch_size]
            values: 状态价值估计 [batch_size, 1]
        """
        mean, std, value = self.forward(obs)
        dist = Normal(mean, std)

        # 反tanh变换
        actions_untanh = torch.atanh(torch.clamp(actions, -0.999, 0.999))

        log_probs = dist.log_prob(actions_untanh).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_probs, entropy, value


class RolloutBuffer:
    """
    经验回放缓冲区，用于存储轨迹数据
    """

    def __init__(self):
        self.observations = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """添加一步经验"""
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def clear(self):
        """清空缓冲区"""
        self.observations.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()

    def get(self):
        """获取所有经验并转换为张量"""
        observations = torch.FloatTensor(np.array(self.observations))
        actions = torch.FloatTensor(np.array(self.actions))
        rewards = torch.FloatTensor(self.rewards)
        values = torch.FloatTensor(self.values)
        log_probs = torch.FloatTensor(self.log_probs)
        dones = torch.FloatTensor(self.dones)

        return observations, actions, rewards, values, log_probs, dones

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """
    PPO 智能体

    实现近端策略优化算法，包括：
    - 轨迹采样
    - GAE优势估计
    - 裁剪策略梯度
    - 价值函数学习
    - Mini-batch更新
    """

    def __init__(
        self,
        obs_dim: int = 4,
        action_dim: int = 1,
        hidden_dim: int = 64,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size

        # 初始化Actor-Critic网络
        self.ac_net = ActorCriticNetwork(obs_dim, action_dim, hidden_dim)
        self.optimizer = optim.Adam(self.ac_net.parameters(), lr=learning_rate)

        # 经验回放缓冲区
        self.buffer = RolloutBuffer()

        logger.info(
            f"PPO Agent initialized: "
            f"obs_dim={obs_dim}, action_dim={action_dim}, "
            f"lr={learning_rate}, gamma={gamma}, "
            f"clip_epsilon={clip_epsilon}, n_epochs={n_epochs}"
        )

    def select_action(self, obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        根据当前策略选择动作

        Args:
            obs: 观测数组 [obs_dim]

        Returns:
            action: 选择的动作 [action_dim]
            value: 状态价值估计
            log_prob: 动作对数概率
        """
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

        with torch.no_grad():
            action, log_prob, value = self.ac_net.get_action(obs_tensor)

        return (
            action.squeeze(0).numpy(),
            value.squeeze(0).item(),
            log_prob.item(),
        )

    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算广义优势估计（GAE）

        Args:
            rewards: 奖励序列 [T]
            values: 价值估计序列 [T]
            dones: 终止标志序列 [T]
            next_value: 最后一个状态的价值估计

        Returns:
            advantages: 优势估计 [T]
            returns: 目标回报 [T]
        """
        advantages = []
        gae = 0.0

        # 从后向前计算GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value_t = next_value
            else:
                next_value_t = values[t + 1]

            delta = rewards[t] + self.gamma * next_value_t * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        advantages = torch.FloatTensor(advantages)
        returns = advantages + values

        return advantages, returns

    def update(self) -> dict:
        """
        执行PPO更新

        Returns:
            metrics: 包含损失和其他指标的字典
        """
        if len(self.buffer) == 0:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy_loss": 0.0,
            }

        # 获取缓冲区数据
        observations, actions, rewards, values, old_log_probs, dones = self.buffer.get()

        # 计算GAE和目标回报
        with torch.no_grad():
            # 获取最后一个状态的价值（如果episode未结束）
            if dones[-1] == 0:
                _, _, last_value = self.ac_net.get_action(observations[-1:])
                next_value = last_value.item()
            else:
                next_value = 0.0

            advantages, returns = self.compute_gae(rewards, values, dones, next_value)

            # 标准化优势
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 多轮更新
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        total_loss = 0.0
        n_updates = 0

        for epoch in tqdm(range(self.n_epochs), desc="PPO epochs", leave=False):
            # 生成随机索引用于mini-batch更新
            indices = np.arange(len(self.buffer))
            np.random.shuffle(indices)

            # Mini-batch更新
            for start_idx in tqdm(
                range(0, len(self.buffer), self.batch_size),
                desc=f"Epoch {epoch+1}/{self.n_epochs}",
                leave=False,
            ):
                end_idx = start_idx + self.batch_size
                batch_indices = indices[start_idx:end_idx]

                # 提取mini-batch数据
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # 评估当前策略
                log_probs, entropy, pred_values = self.ac_net.evaluate_actions(
                    batch_obs, batch_actions
                )

                # 策略损失（PPO裁剪目标）
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                    * batch_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()

                # 价值损失
                value_loss = nn.MSELoss()(pred_values.squeeze(-1), batch_returns)

                # 熵损失（鼓励探索）
                entropy_loss = -entropy.mean()

                # 总损失
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.ac_net.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                # 累积统计
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                total_loss += loss.item()
                n_updates += 1

        # 清空缓冲区
        self.buffer.clear()

        # 返回平均损失
        metrics = {
            "loss": total_loss / n_updates if n_updates > 0 else 0.0,
            "policy_loss": total_policy_loss / n_updates if n_updates > 0 else 0.0,
            "value_loss": total_value_loss / n_updates if n_updates > 0 else 0.0,
            "entropy_loss": total_entropy_loss / n_updates if n_updates > 0 else 0.0,
        }

        return metrics


def train_ppo(
    server_address: str = "localhost:50051",
    num_episodes: int = 1000,
    max_steps: int = 2500,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    n_epochs: int = 10,
    batch_size: int = 64,
    log_interval: int = 10,
    save_interval: int = 100,
    save_dir: str = "checkpoints",
    use_wandb: bool = True,
    wandb_project: str = "parnassus-ppo",
    wandb_name: str | None = None,
):
    """
    PPO 训练主循环（使用 gRPC 远程环境）

    Args:
        server_address: gRPC 服务器地址
        num_episodes: 训练的总episode数
        max_steps: 每个episode的最大步数
        learning_rate: 学习率
        gamma: 折扣因子
        gae_lambda: GAE的lambda参数
        clip_epsilon: PPO裁剪参数
        value_coef: 价值损失系数
        entropy_coef: 熵正则化系数
        n_epochs: 每次更新的epoch数
        batch_size: Mini-batch大小
        log_interval: 日志打印间隔
        save_interval: 模型保存日志打印间隔（每轮都保存，但只每隔N轮打印日志）
        save_dir: 模型检查点保存目录
        use_wandb: 是否使用 Weights & Biases 进行实验跟踪
        wandb_project: W&B 项目名称
        wandb_name: W&B 运行名称（可选）
    """
    logger.info("=" * 60)
    logger.info("Starting PPO Training with gRPC Environment")
    logger.info(f"Server address: {server_address}")
    logger.info("=" * 60)

    # 初始化 Weights & Biases
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_name,
            config={
                "algorithm": "PPO",
                "server_address": server_address,
                "num_episodes": num_episodes,
                "max_steps": max_steps,
                "learning_rate": learning_rate,
                "gamma": gamma,
                "gae_lambda": gae_lambda,
                "clip_epsilon": clip_epsilon,
                "value_coef": value_coef,
                "entropy_coef": entropy_coef,
                "n_epochs": n_epochs,
                "batch_size": batch_size,
                "obs_dim": 4,
                "action_dim": 1,
                "hidden_dim": 64,
            },
        )
        logger.info(f"Weights & Biases initialized: {wandb.run.name}")

    # 创建智能体
    agent = PPOAgent(
        obs_dim=4,
        action_dim=1,
        hidden_dim=64,
        learning_rate=learning_rate,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_epsilon=clip_epsilon,
        value_coef=value_coef,
        entropy_coef=entropy_coef,
        n_epochs=n_epochs,
        batch_size=batch_size,
    )

    # 如果使用 wandb，记录模型架构
    if use_wandb:
        wandb.watch(agent.ac_net, log="all", log_freq=100)

    # 训练统计
    all_returns = []
    all_lengths = []
    
    # 用于跟踪top-5检查点
    top_checkpoints = []  # 存储 (return, episode, checkpoint_path) 元组
    max_checkpoints_to_keep = 5

    # 连接 gRPC 环境服务
    logger.info(f"Connecting to environment server at {server_address}...")

    with StreamClient(server_address) as client:
        logger.info("Successfully connected to environment server")

        # 使用 tqdm 显示训练进度
        pbar = tqdm(range(1, num_episodes + 1), desc="Training episodes", leave=False)

        for episode in pbar:
            # 重置环境
            obs = client.reset(seed=episode)
            agent.buffer.clear()

            episode_return = 0.0
            episode_length = 0
            
            # 用于追踪关节1（摆杆）的角度和角速度
            q1_values = []
            dq1_values = []
            angle_errors = []  # 距离竖直向上的角度误差

            # 采样一个完整的episode
            for step in tqdm(
                range(max_steps), desc=f"Episode {episode}", leave=False
            ):
                # 选择动作
                action, value, log_prob = agent.select_action(obs)

                # 环境交互（通过 gRPC）
                step_reply = client.step(action)

                # 解析返回结果
                next_obs = step_reply["observation"]
                env_reward = step_reply["reward"]  # 原始环境奖励
                terminated = step_reply["terminated"]
                truncated = step_reply["truncated"]

                # 处理可能的 None 值
                if env_reward is None:
                    env_reward = 0.0
                if terminated is None:
                    terminated = False
                if truncated is None:
                    truncated = False

                done = terminated or truncated

                # ===== 基于观测的奖励塑形 =====
                # obs: [q0, q1, dq0, dq1]
                # q0: 关节0角度, q1: 关节1角度（摆杆相对角度）
                # dq0: 关节0角速度, dq1: 关节1角速度
                # 目标：让摆杆竖直向上 (q1接近0或π的倍数，且速度小)
                
                q0, q1, dq0, dq1 = next_obs
                
                # 1. 竖直向上的角度奖励（核心目标）
                # 将角度归一化到[-π, π]范围
                q1_normalized = np.arctan2(np.sin(q1), np.cos(q1))
                angle_to_upright = abs(q1_normalized)  # 距离竖直向上的角度差
                angle_reward = -angle_to_upright  # 角度越接近0，奖励越高
                
                # 2. 低速度奖励（稳定性）
                velocity_penalty = -0.1 * (dq0**2 + dq1**2)  # 速度越小越好
                
                # 3. 存活奖励（鼓励持续平衡）
                survival_reward = 1.0 if not done else 0.0
                
                # 4. 额外的竖直位置奖励（当角度很小时给予大奖励）
                if angle_to_upright < 0.2:  # 约11.5度以内
                    upright_bonus = 5.0 * (0.2 - angle_to_upright)
                else:
                    upright_bonus = 0.0
                
                # 组合奖励（基本不依赖环境原始奖励）
                reward = (
                    angle_reward * 10.0 +      # 角度是最重要的
                    velocity_penalty +          # 抑制过大的速度
                    survival_reward +           # 基础存活奖励
                    upright_bonus               # 竖直位置额外奖励
                )
                
                # 可选：也可以加入少量环境原始奖励
                # reward = reward * 0.9 + env_reward * 0.1
                
                # 记录关节1的状态（用于wandb监控）
                q1_values.append(q1)
                dq1_values.append(dq1)
                angle_errors.append(angle_to_upright)

                # 存储经验
                agent.buffer.add(obs, action, reward, value, log_prob, done)

                episode_return += reward
                episode_length += 1

                obs = next_obs

                # 检查是否结束
                if done:
                    break

            # Episode 结束，执行PPO更新
            metrics = agent.update()

            # 记录统计信息
            all_returns.append(episode_return)
            all_lengths.append(episode_length)

            # 更新 tqdm 显示信息
            avg_return = np.mean(
                all_returns[-min(log_interval, len(all_returns)) :]
            )
            avg_length = np.mean(
                all_lengths[-min(log_interval, len(all_lengths)) :]
            )
            pbar.set_postfix(
                {
                    "Return": f"{episode_return:.2f}",
                    "AvgReturn": f"{avg_return:.2f}",
                    "Length": episode_length,
                    "Loss": f'{metrics["loss"]:.4f}',
                }
            )

            # 记录到 Weights & Biases
            if use_wandb:
                # 计算episode内的关节1统计指标
                q1_mean = np.mean(q1_values) if q1_values else 0.0
                q1_std = np.std(q1_values) if q1_values else 0.0
                q1_abs_mean = np.mean(np.abs(q1_values)) if q1_values else 0.0
                dq1_mean = np.mean(dq1_values) if dq1_values else 0.0
                dq1_std = np.std(dq1_values) if dq1_values else 0.0
                dq1_abs_mean = np.mean(np.abs(dq1_values)) if dq1_values else 0.0
                angle_error_mean = np.mean(angle_errors) if angle_errors else 0.0
                angle_error_max = np.max(angle_errors) if angle_errors else 0.0
                angle_error_final = angle_errors[-1] if angle_errors else 0.0
                
                wandb.log(
                    {
                        "episode": episode,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "loss": metrics["loss"],
                        "policy_loss": metrics["policy_loss"],
                        "value_loss": metrics["value_loss"],
                        "entropy_loss": metrics["entropy_loss"],
                        "avg_return": avg_return,
                        "avg_length": avg_length,
                        # 关节1（摆杆）角度指标
                        "q1_mean": q1_mean,
                        "q1_std": q1_std,
                        "q1_abs_mean": q1_abs_mean,
                        "q1_final": q1_values[-1] if q1_values else 0.0,
                        # 关节1角速度指标
                        "dq1_mean": dq1_mean,
                        "dq1_std": dq1_std,
                        "dq1_abs_mean": dq1_abs_mean,
                        "dq1_final": dq1_values[-1] if dq1_values else 0.0,
                        # 角度误差指标（距离竖直向上）
                        "angle_error_mean": angle_error_mean,
                        "angle_error_max": angle_error_max,
                        "angle_error_final": angle_error_final,
                    }
                )

            # 定期打印日志
            if episode % log_interval == 0:
                logger.info(
                    f"Episode {episode:4d} | "
                    f"Return: {episode_return:8.2f} | "
                    f"Avg Return: {avg_return:8.2f} | "
                    f"Length: {episode_length:4d} | "
                    f"Loss: {metrics['loss']:8.4f}"
                )

            # 保存top-5检查点（基于episode_return）
            checkpoint_dir = Path(save_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            # 生成带有 episode 编号和return的检查点文件名
            checkpoint_filename = f"ppo_episode_{episode:04d}_return_{episode_return:.2f}.pt"
            checkpoint_path = checkpoint_dir / checkpoint_filename

            checkpoint = {
                "episode": episode,
                "ac_net_state_dict": agent.ac_net.state_dict(),
                "optimizer_state_dict": agent.optimizer.state_dict(),
                "episode_return": episode_return,
                "avg_return": avg_return,
                "avg_length": avg_length,
                "all_returns": all_returns,
                "all_lengths": all_lengths,
            }

            # 检查是否应该保存这个检查点（是否进入top-5）
            should_save = False
            if len(top_checkpoints) < max_checkpoints_to_keep:
                should_save = True
            elif episode_return > top_checkpoints[0][0]:  # 比最差的top-5好
                should_save = True

            if should_save:
                # 保存检查点
                torch.save(checkpoint, checkpoint_path)

                # 更新top-5列表
                top_checkpoints.append((episode_return, episode, checkpoint_path))
                top_checkpoints.sort(key=lambda x: x[0])  # 按return升序排序

                # 如果超过5个，删除最差的
                if len(top_checkpoints) > max_checkpoints_to_keep:
                    worst_return, worst_episode, worst_path = top_checkpoints.pop(0)
                    if worst_path.exists():
                        worst_path.unlink()
                        logger.info(
                            f"Removed checkpoint: {worst_path.name} "
                            f"(return: {worst_return:.2f})"
                        )

                # 每隔 save_interval 轮或者是新的top-5时打印保存日志
                if episode % save_interval == 0 or should_save:
                    logger.info(
                        f"Checkpoint saved: {checkpoint_path.name} "
                        f"(return: {episode_return:.2f}, rank: {len(top_checkpoints)}/5)"
                    )

        # 关闭进度条
        pbar.close()

        # 训练完成，关闭环境
        client.close()

        logger.info("=" * 60)
        logger.info("Training completed")
        logger.info(f"Total episodes: {len(all_returns)}")
        if len(all_returns) > 0:
            logger.info(f"Final average return: {np.mean(all_returns[-100:]):.2f}")
        
        # 输出top-5检查点信息
        if top_checkpoints:
            logger.info("\nTop 5 checkpoints by episode return:")
            for idx, (ret, ep, path) in enumerate(reversed(top_checkpoints), 1):
                logger.info(f"  {idx}. Episode {ep:4d}: {ret:8.2f} - {path.name}")
        
        logger.info("=" * 60)


if __name__ == "__main__":
    """
    训练入口

    使用方法：
        python test_train_ppo.py

    前提条件：
        需要先启动 gRPC 环境服务器（监听在 localhost:50051）

    可调整的超参数：
        - server_address: gRPC 服务器地址（默认 localhost:50051）
        - num_episodes: 训练轮数（默认1000）
        - learning_rate: 学习率（默认3e-4）
        - gamma: 折扣因子（默认0.99）
        - gae_lambda: GAE lambda参数（默认0.95）
        - clip_epsilon: PPO裁剪参数（默认0.2）
        - value_coef: 价值损失系数（默认0.5）
        - entropy_coef: 熵系数（默认0.01）
        - n_epochs: 每次更新的epoch数（默认10）
        - batch_size: Mini-batch大小（默认64）
        - use_wandb: 是否使用 Weights & Biases（默认True）
        - wandb_project: W&B 项目名称（默认 parnassus-ppo）
    """
    train_ppo(
        # server_address="192.168.1.24:53001",
        server_address="localhost:50051",
        num_episodes=10000,
        max_steps=500,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        n_epochs=10,
        batch_size=64,
        log_interval=10,
        save_interval=100,
        save_dir="outputs/test02",
        use_wandb=True,
        wandb_project="parnassus-ppo",
        wandb_name=None,  # 自动生成运行名称
    )
