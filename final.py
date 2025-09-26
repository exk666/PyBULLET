import pybullet as p
import pybullet_data
import numpy as np
import matplotlib.pyplot as plt
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import math


class DQNNetwork(nn.Module):
    """深度Q网络"""

    def __init__(self, state_size, action_size, hidden_size=256):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


class DQNAgent:
    """DQN智能体"""

    def __init__(self, state_size, action_size, learning_rate=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0  # 探索率
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = learning_rate
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 主网络和目标网络
        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        # 更新目标网络
        self.update_target_network()

    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def remember(self, state, action, reward, next_state, done):
        """存储经验"""
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        """选择动作"""
        if np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())

    def replay(self, batch_size=32):
        """经验回放训练"""
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)

        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (0.99 * next_q_values * ~dones)

        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class UR5Environment:
    """UR5机械臂环境"""

    def __init__(self, gui=True):
        # 初始化PyBullet
        if gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # 加载地面
        self.plane_id = p.loadURDF("plane.urdf")

        # 加载UR5机械臂
        self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0])
        self.num_joints = p.getNumJoints(self.robot_id)

        # 获取关节信息
        self.joint_indices = []
        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            if joint_info[2] == p.JOINT_REVOLUTE:
                self.joint_indices.append(i)

        # 环境参数
        self.action_space_size = len(self.joint_indices) * 2  # 每个关节两个动作方向
        self.observation_space_size = len(self.joint_indices) * 2 + 3 + 3  # 关节角度+速度+目标位置+末端位置

        # 工作空间限制
        self.joint_limits = []
        for joint_idx in self.joint_indices:
            joint_info = p.getJointInfo(self.robot_id, joint_idx)
            self.joint_limits.append([joint_info[8], joint_info[9]])  # [lower, upper]

        # 目标和障碍
        self.target_pos = [0.5, 0.5, 0.5]
        self.obstacles = []
        self.start_pos = None

        # 创建目标标记
        self.target_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0, 1, 0, 1])
        self.target_id = p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.target_visual,
                                           basePosition=self.target_pos)

    def generate_obstacles(self, num_obstacles=3):
        """生成随机障碍物"""
        # 清除旧障碍物
        for obstacle in self.obstacles:
            p.removeBody(obstacle)
        self.obstacles.clear()

        for _ in range(num_obstacles):
            # 随机位置（避免与目标位置重叠）
            while True:
                pos = [random.uniform(-0.8, 0.8),
                       random.uniform(-0.8, 0.8),
                       random.uniform(0.1, 0.8)]
                if np.linalg.norm(np.array(pos) - np.array(self.target_pos)) > 0.2:
                    break

            # 创建障碍物
            obstacle_visual = p.createVisualShape(p.GEOM_BOX,
                                                  halfExtents=[0.05, 0.05, 0.05],
                                                  rgbaColor=[1, 0, 0, 1])
            obstacle_collision = p.createCollisionShape(p.GEOM_BOX,
                                                        halfExtents=[0.05, 0.05, 0.05])
            obstacle_id = p.createMultiBody(baseMass=0,
                                            baseVisualShapeIndex=obstacle_visual,
                                            baseCollisionShapeIndex=obstacle_collision,
                                            basePosition=pos)
            self.obstacles.append(obstacle_id)

    def forward_kinematics(self, joint_angles):
        """前向运动学"""
        for i, joint_idx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, joint_idx, joint_angles[i])

        end_effector_link = self.num_joints - 1
        link_state = p.getLinkState(self.robot_id, end_effector_link)
        return np.array(link_state[0])  # 返回末端位置

    def inverse_kinematics(self, target_position):
        """逆向运动学"""
        end_effector_link = self.num_joints - 1
        joint_positions = p.calculateInverseKinematics(
            self.robot_id, end_effector_link, target_position)
        return joint_positions[:len(self.joint_indices)]

    def reset(self):
        """重置环境"""
        # 重置机械臂到随机初始位置
        initial_angles = []
        for i, (lower, upper) in enumerate(self.joint_limits):
            angle = random.uniform(lower, upper)
            initial_angles.append(angle)
            p.resetJointState(self.robot_id, self.joint_indices[i], angle)

        # 获取初始末端位置
        self.start_pos = self.forward_kinematics(initial_angles)

        # 生成新的目标位置和障碍物
        self.target_pos = [random.uniform(-0.6, 0.6),
                           random.uniform(-0.6, 0.6),
                           random.uniform(0.3, 0.7)]
        p.resetBasePositionAndOrientation(self.target_id, self.target_pos, [0, 0, 0, 1])

        self.generate_obstacles()

        return self.get_observation()

    def get_observation(self):
        """获取观测状态"""
        # 获取关节状态
        joint_states = []
        for joint_idx in self.joint_indices:
            joint_state = p.getJointState(self.robot_id, joint_idx)
            joint_states.extend([joint_state[0], joint_state[1]])  # 角度和速度

        # 获取末端位置
        current_pos = self.forward_kinematics([state[0] for state in
                                               [p.getJointState(self.robot_id, idx)
                                                for idx in self.joint_indices]])

        # 构建观测向量
        observation = joint_states + list(self.target_pos) + list(current_pos)
        return np.array(observation, dtype=np.float32)

    def step(self, action):
        """执行动作"""
        # 解析动作
        joint_idx = action // 2
        direction = action % 2

        if joint_idx >= len(self.joint_indices):
            joint_idx = len(self.joint_indices) - 1

        # 获取当前关节角度
        current_joint_states = []
        for idx in self.joint_indices:
            joint_state = p.getJointState(self.robot_id, idx)
            current_joint_states.append(joint_state[0])

        # 修改对应关节角度
        new_joint_angles = current_joint_states.copy()
        delta = 1 if direction == 1 else -0.1
        new_joint_angles[joint_idx] += delta

        # 应用关节限制
        lower, upper = self.joint_limits[joint_idx]
        new_joint_angles[joint_idx] = np.clip(new_joint_angles[joint_idx], lower, upper)

        # 设置关节角度
        for i, joint_idx_real in enumerate(self.joint_indices):
            p.setJointMotorControl2(self.robot_id, joint_idx_real,
                                    p.POSITION_CONTROL,
                                    targetPosition=new_joint_angles[i])

        # 步进仿真
        p.stepSimulation()

        # 计算奖励
        reward, done = self.calculate_reward()

        return self.get_observation(), reward, done, {}

    def calculate_reward(self):
        """计算奖励"""
        # 获取末端位置
        current_pos = self.forward_kinematics([p.getJointState(self.robot_id, idx)[0]
                                               for idx in self.joint_indices])

        # 距离目标的距离
        distance_to_target = np.linalg.norm(current_pos - np.array(self.target_pos))

        # 基础奖励（距离越近奖励越高）
        reward = -distance_to_target

        # 到达目标奖励
        done = False
        if distance_to_target < 0.1:
            reward += 100
            done = True

        # 碰撞惩罚
        for obstacle in self.obstacles:
            contact_points = p.getContactPoints(self.robot_id, obstacle)
            if contact_points:
                reward -= 50
                done = True
                break

        # 超出工作空间惩罚
        if (current_pos[0] < -1.0 or current_pos[0] > 1.0 or
                current_pos[1] < -1.0 or current_pos[1] > 1.0 or
                current_pos[2] < 0.0 or current_pos[2] > 1.0):
            reward -= 10

        return reward, done

    def render(self):
        """渲染环境"""
        time.sleep(0.01)

    def close(self):
        """关闭环境"""
        p.disconnect()


def train_ur5_dqn(episodes=1000):
    """训练UR5机械臂DQN"""
    env = UR5Environment(gui=True)
    agent = DQNAgent(env.observation_space_size, env.action_space_size)

    scores = []
    scores_window = deque(maxlen=100)

    print("开始训练UR5机械臂路径规划...")
    print(f"状态空间大小: {env.observation_space_size}")
    print(f"动作空间大小: {env.action_space_size}")

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 500

        while steps < max_steps:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            steps += 1

            if done:
                break

            env.render()

        scores.append(total_reward)
        scores_window.append(total_reward)

        # 训练智能体
        if len(agent.memory) > 32:
            agent.replay()

        # 更新目标网络
        if episode % 100 == 0:
            agent.update_target_network()

        # 打印进度
        if episode % 100 == 0:
            print(f"Episode {episode}, Average Score: {np.mean(scores_window):.2f}, Epsilon: {agent.epsilon:.3f}")

        # 保存模型
        if episode % 500 == 0 and episode > 0:
            torch.save(agent.q_network.state_dict(), f'ur5_dqn_model_{episode}.pth')

    env.close()
    return scores


def test_trained_model(model_path, episodes=10):
    """测试训练好的模型"""
    env = UR5Environment(gui=True)
    agent = DQNAgent(env.observation_space_size, env.action_space_size)

    # 加载训练好的模型
    agent.q_network.load_state_dict(torch.load(model_path))
    agent.epsilon = 0  # 禁用探索

    print("测试训练好的模型...")

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 200

        print(f"\n测试Episode {episode + 1}")

        while steps < max_steps:
            action = agent.act(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1

            env.render()
            time.sleep(0.1)  # 慢速播放以便观察

            if done:
                if reward > 50:  # 成功到达目标
                    print(f"成功! 步数: {steps}, 总奖励: {total_reward:.2f}")
                else:
                    print(f"失败 (碰撞或其他). 步数: {steps}, 总奖励: {total_reward:.2f}")
                break

        if steps == max_steps:
            print(f"超时. 总奖励: {total_reward:.2f}")

    env.close()


def visualize_training_results(scores):
    """可视化训练结果"""
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(scores)
    plt.title('Training Scores')
    plt.xlabel('Episode')
    plt.ylabel('Score')

    plt.subplot(1, 2, 2)
    rolling_mean = []
    window_size = 100
    for i in range(len(scores)):
        if i >= window_size:
            rolling_mean.append(np.mean(scores[i - window_size:i]))
        else:
            rolling_mean.append(np.mean(scores[:i + 1]))

    plt.plot(rolling_mean)
    plt.title('Rolling Average (100 episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Average Score')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 训练模型
    print("选择模式:")
    print("1. 训练新模型")
    print("2. 测试现有模型")

    choice = input("请输入选择 (1 or 2): ")

    if choice == "1":
        scores = train_ur5_dqn(episodes=1000)
        visualize_training_results(scores)
    elif choice == "2":
        model_path = input("请输入模型文件路径 (例如: ur5_dqn_model_500.pth): ")
        try:
            test_trained_model(model_path, episodes=5)
        except FileNotFoundError:
            print("模型文件未找到，请先训练模型或检查文件路径")
    else:
        print("无效选择")