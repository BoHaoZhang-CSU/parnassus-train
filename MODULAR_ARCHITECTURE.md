# Parnassus Train - 模块化架构

本项目已重构为模块化架构，使用 Lightning Fabric 和 TorchRL 风格设计。

## 📁 项目结构

```
src/parnassus_train/
├── envs/              # 环境模块
│   ├── __init__.py
│   └── grpc_arm_env.py       # Gymnasium封装的gRPC环境
│
├── models/            # 模型模块
│   ├── __init__.py
│   └── actor_critic.py       # Actor-Critic网络
│
├── criterions/        # 损失函数模块
│   ├── __init__.py
│   └── ppo_loss.py           # PPO损失函数
│
├── tasks/             # 任务配置模块
│   ├── __init__.py
│   └── arm_balance_task.py   # 机械臂平衡任务配置
│
├── trainers/          # 训练器模块
│   ├── __init__.py
│   └── ppo_trainer.py        # PPO训练器（Fabric加速）
│
└── utils/             # 工具函数模块
    ├── __init__.py
    ├── buffer.py             # 经验回放缓冲区
    ├── gae.py                # GAE优势估计
    └── tensor.py             # 张量工具（已存在）
```

## 🚀 快速开始

### 1. 启动 gRPC 环境服务器

```bash
# 在一个终端中启动环境服务器
python your_env_server.py  # 监听在 localhost:50051
```

### 2. 运行训练

```bash
# 使用模块化版本训练
python tests/test_train/test_train_ppo_modular.py
```

## 📦 模块说明

### 1. **envs** - 环境模块

将 gRPC 客户端封装为标准的 Gymnasium 环境。

**主要类：**
- `GrpcArmEnv`: Gymnasium环境封装
  - 支持标准的 `reset()`, `step()`, `close()` 接口
  - 内置奖励塑形（可选）
  - 自动管理 gRPC 连接

**示例：**
```python
from parnassus_train.envs import GrpcArmEnv

env = GrpcArmEnv(
    server_address="localhost:50051",
    obs_dim=4,
    action_dim=1,
    max_episode_steps=500,
    reward_shaping=True,
)

obs, info = env.reset(seed=42)
action = env.action_space.sample()
next_obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

### 2. **models** - 模型模块

神经网络模型定义。

**主要类：**
- `ActorCriticNetwork`: Actor-Critic网络
  - 共享特征提取层
  - 独立的 Actor 和 Critic 输出头
  - 支持高斯策略（连续动作空间）
  - 正交初始化

**示例：**
```python
from parnassus_train.models import ActorCriticNetwork

model = ActorCriticNetwork(
    obs_dim=4,
    action_dim=1,
    hidden_dim=64,
)

# 采样动作
action, log_prob, value = model.get_action(obs_tensor)

# 评估动作
log_probs, entropy, values = model.evaluate_actions(obs_tensor, actions_tensor)
```

### 3. **criterions** - 损失函数模块

强化学习算法的损失函数。

**主要类：**
- `PPOLoss`: PPO算法损失
  - 裁剪策略梯度
  - 价值函数损失
  - 熵正则化

**示例：**
```python
from parnassus_train.criterions import PPOLoss

criterion = PPOLoss(
    clip_epsilon=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
)

loss, loss_dict = criterion(
    log_probs=log_probs,
    old_log_probs=old_log_probs,
    advantages=advantages,
    values=values,
    returns=returns,
    entropy=entropy,
)
```

### 4. **tasks** - 任务配置模块

任务相关的配置和环境创建。

**主要类：**
- `ArmBalanceTask`: 机械臂平衡任务配置
  - 环境参数
  - 训练超参数
  - 日志和保存设置

**示例：**
```python
from parnassus_train.tasks import ArmBalanceTask

task = ArmBalanceTask(
    server_address="localhost:50051",
    num_episodes=10000,
    learning_rate=3e-4,
    gamma=0.99,
    # ... 其他配置
)

# 创建环境
env = task.create_env()

# 转换为字典（用于 W&B）
config_dict = task.to_dict()
```

### 5. **trainers** - 训练器模块

基于 Lightning Fabric 的训练器。

**主要类：**
- `PPOTrainer`: PPO训练器
  - 自动设备管理（CPU/GPU）
  - 混合精度训练（可选）
  - 梯度裁剪
  - Top-5 检查点管理
  - Weights & Biases 集成

**示例：**
```python
from parnassus_train.tasks import ArmBalanceTask
from parnassus_train.trainers import PPOTrainer

task = ArmBalanceTask(...)
trainer = PPOTrainer(task=task)
trainer.train()
```

### 6. **utils** - 工具函数模块

训练所需的工具函数。

**主要功能：**
- `compute_gae()`: 计算广义优势估计（GAE）
- `normalize_advantages()`: 标准化优势
- `RolloutBuffer`: 经验回放缓冲区

**示例：**
```python
from parnassus_train.utils import compute_gae, RolloutBuffer

# 使用缓冲区
buffer = RolloutBuffer()
buffer.add(obs, action, reward, value, log_prob, done)
observations, actions, rewards, values, log_probs, dones = buffer.get()

# 计算 GAE
advantages, returns = compute_gae(
    rewards, values, dones,
    gamma=0.99,
    gae_lambda=0.95,
    next_value=0.0,
)
```

## ⚙️ 配置

### 训练超参数

在 `ArmBalanceTask` 中配置：

```python
task = ArmBalanceTask(
    # 环境配置
    server_address="localhost:50051",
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
)
```

### Lightning Fabric 配置

在创建 `PPOTrainer` 时可以传入自定义的 Fabric：

```python
from lightning.fabric import Fabric

# 自定义 Fabric（例如：混合精度训练）
fabric = Fabric(
    accelerator="gpu",      # 'cpu', 'gpu', 'tpu'
    devices=1,              # 设备数量
    precision="16-mixed",   # '32-true', '16-mixed', 'bf16-mixed'
)

trainer = PPOTrainer(task=task, fabric=fabric)
```

## 🎯 模块化优势

### 1. **清晰的职责分离**
每个模块都有明确的职责，易于理解和维护。

### 2. **易于扩展**
- 添加新环境：在 `envs/` 中创建新类
- 添加新模型：在 `models/` 中创建新网络
- 添加新算法：在 `criterions/` 和 `trainers/` 中实现
- 添加新任务：在 `tasks/` 中创建新配置

### 3. **Lightning Fabric 支持**
- 自动设备管理
- 混合精度训练
- 分布式训练（多GPU/多节点）
- 梯度裁剪和累积

### 4. **更好的测试**
每个模块都可以独立测试，提高代码质量。

### 5. **代码复用**
各个模块可以在不同项目中复用。

## 📊 训练监控

使用 Weights & Biases 进行实验跟踪：

```python
task = ArmBalanceTask(
    use_wandb=True,
    wandb_project="parnassus-ppo",
    wandb_name="my-experiment",  # 可选
)
```

监控指标：
- `episode_return`: Episode总回报
- `episode_length`: Episode长度
- `loss`, `policy_loss`, `value_loss`, `entropy_loss`: 各种损失
- `q1_mean`, `dq1_mean`: 关节1的角度和角速度统计
- `angle_error_mean`: 距离竖直向上的角度误差

## 🔧 调试

### 检查环境连接

```python
from parnassus_train.envs import GrpcArmEnv

env = GrpcArmEnv(server_address="localhost:50051")
try:
    obs, info = env.reset()
    print(f"Environment connected! Observation: {obs}")
except Exception as e:
    print(f"Connection failed: {e}")
finally:
    env.close()
```

### 测试模型前向传播

```python
import torch
from parnassus_train.models import ActorCriticNetwork

model = ActorCriticNetwork(obs_dim=4, action_dim=1, hidden_dim=64)
obs = torch.randn(1, 4)
action, log_prob, value = model.get_action(obs)
print(f"Action: {action}, Log Prob: {log_prob}, Value: {value}")
```

## 📝 与旧版本对比

| 特性 | 旧版本 (test_train_ppo.py) | 新版本 (模块化) |
|------|---------------------------|----------------|
| 代码组织 | 单文件脚本 | 模块化结构 |
| 环境接口 | 直接使用 gRPC 客户端 | Gymnasium 标准接口 |
| 训练框架 | 手动实现 | Lightning Fabric |
| 损失计算 | 内联在训练循环中 | 独立的损失模块 |
| 配置管理 | 函数参数 | 配置类（dataclass） |
| 可扩展性 | 较难扩展 | 易于扩展 |
| 代码复用 | 低 | 高 |
| 分布式支持 | 无 | 支持（Fabric） |

## 🚧 后续改进

1. **添加更多环境**：支持其他机械臂任务
2. **实现其他算法**：SAC, TD3, DQN 等
3. **添加 TorchRL 集成**：使用 TorchRL 的数据结构
4. **改进奖励塑形**：可配置的奖励函数
5. **添加评估脚本**：独立的模型评估工具
6. **支持离线 RL**：从数据集训练

## 📖 参考资料

- [Lightning Fabric 文档](https://lightning.ai/docs/fabric)
- [TorchRL 文档](https://pytorch.org/rl/)
- [Gymnasium 文档](https://gymnasium.farama.org/)
- [PPO 论文](https://arxiv.org/abs/1707.06347)
- [GAE 论文](https://arxiv.org/abs/1506.02438)
