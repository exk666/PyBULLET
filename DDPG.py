import pybullet as p
import pybullet_data
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import time
from collections import deque
import matplotlib.pyplot as plt


# DDPG网络定义
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer_1 = nn.Linear(state_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = F.relu(self.layer_1(state))
        x = F.relu(self.layer_2(x))
        x = self.max_action * torch.tanh(self.layer_3(x))
        return x


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1 architecture
        self.layer_1 = nn.Linear(state_dim + action_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = F.relu(self.layer_1(sa))
        q1 = F.relu(self.layer_2(q1))
        q1 = self.layer_3(q1)
        return q1


class ReplayBuffer:
    def __init__(self, max_size=int(1e6)):
        self.storage = []
        self.max_size = max_size
        self.ptr = 0

    def add(self, state, action, next_state, reward, done):
        if len(self.storage) == self.max_size:
            self.storage[int(self.ptr)] = (state, action, next_state, reward, done)
            self.ptr = (self.ptr + 1) % self.max_size
        else:
            self.storage.append((state, action, next_state, reward, done))

    def sample(self, batch_size):
        ind = np.random.randint(0, len(self.storage), size=batch_size)
        batch_states, batch_actions, batch_next_states, batch_rewards, batch_dones = [], [], [], [], []

        for i in ind:
            state, action, next_state, reward, done = self.storage[i]
            batch_states.append(np.asarray(state))
            batch_actions.append(np.asarray(action))
            batch_next_states.append(np.asarray(next_state))
            batch_rewards.append(np.asarray(reward))
            batch_dones.append(np.asarray(done))

        return np.array(batch_states), np.array(batch_actions), np.array(batch_next_states), np.array(
            batch_rewards).reshape(-1, 1), np.array(batch_dones).reshape(-1, 1)


class DDPG:
    def __init__(self, state_dim, action_dim, max_action, discount=0.99, tau=0.001, lr=3e-4):
        self.actor = Actor(state_dim, action_dim, max_action)
        self.actor_target = Actor(state_dim, action_dim, max_action)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = Critic(state_dim, action_dim)
        self.critic_target = Critic(state_dim, action_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        self.discount = discount
        self.tau = tau
        self.max_action = max_action

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1))
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=256):
        if len(replay_buffer.storage) < batch_size:
            return

        # Sample replay buffer
        state, action, next_state, reward, done = replay_buffer.sample(batch_size)

        state = torch.FloatTensor(state)
        action = torch.FloatTensor(action)
        next_state = torch.FloatTensor(next_state)
        reward = torch.FloatTensor(reward)
        done = torch.FloatTensor(done)

        # Select action according to policy and add clipped noise
        next_action = self.actor_target(next_state)

        # Compute the target Q value
        target_Q = self.critic_target(next_state, next_action)
        target_Q = reward + (done * self.discount * target_Q).detach()

        # Get current Q estimate
        current_Q = self.critic(state, action)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q, target_Q)

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Compute actor loss
        actor_loss = -self.critic(state, self.actor(state)).mean()

        # Optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Update the frozen target models
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)


class KukaRobotEnv:
    def __init__(self, render=True, max_episode_steps=500):
        # 初始化PyBullet
        if render:
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1. / 240.)

        # 机械臂参数
        self.num_joints = 7
        self.joint_limits = [(-2.97, 2.97), (-2.09, 2.09), (-2.97, 2.97),
                             (-2.09, 2.09), (-2.97, 2.97), (-2.09, 2.09), (-3.05, 3.05)]
        self.end_effector_index = 6
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        # 状态和动作空间 - FIXED: Only end-effector pos in state, not target
        self.state_dim = self.num_joints * 2 + 3 + 3  # joint pos + vel + end-effector pos + target pos
        self.action_dim = self.num_joints
        self.max_action = 0.1  # Smaller action for more precise control

        # Movement control parameters
        self.max_velocity = 0.3
        self.max_force = 50

        # 初始化环境
        self.reset()

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        p.setTimeStep(1. / 240.)

        # 加载地面
        self.plane_id = p.loadURDF("plane.urdf")

        # 加载KUKA机械臂
        self.robot_id = p.loadURDF("kuka_iiwa/model.urdf",
                                   basePosition=[0, 0, 0],
                                   useFixedBase=True)

        # Set joint damping
        for i in range(self.num_joints):
            p.changeDynamics(self.robot_id, i, jointDamping=0.1)

        # 生成随机障碍物
        self.generate_obstacles()

        # 设置随机起点和终点 - IMPROVED: Better positioning
        self.target_pos = self.generate_random_position()

        # 确保目标不在障碍物内
        while self.check_collision_with_position(self.target_pos):
            self.target_pos = self.generate_random_position()

        # FIXED: Better initial positioning
        self.set_initial_position()

        # 可视化目标位置
        self.target_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0, 1, 0, 0.8])
        self.target_body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.target_visual,
                                             basePosition=self.target_pos)

        self.current_step = 0
        return self.get_state()

    def set_initial_position(self):
        """Set a reasonable initial position for the robot"""
        # Use a neutral pose that's likely to be collision-free
        neutral_pose = [0, 0, 0, -1.57, 0, 1.57, 0]  # Common neutral position

        for i in range(self.num_joints):
            p.resetJointState(self.robot_id, i, neutral_pose[i])

        # Let physics settle
        for _ in range(100):
            p.stepSimulation()

    def generate_obstacles(self):
        self.obstacles = []
        num_obstacles = 3

        for _ in range(num_obstacles):
            pos = [random.uniform(-0.6, 0.6), random.uniform(-0.6, 0.6), random.uniform(0.1, 0.6)]
            size = [random.uniform(0.03, 0.05), random.uniform(0.03, 0.05), random.uniform(0.03, 0.05)]

            visual_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=size, rgbaColor=[1, 0, 0, 0.7])
            collision_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=size)
            obstacle_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision_shape,
                                            baseVisualShapeIndex=visual_shape, basePosition=pos)
            self.obstacles.append({'id': obstacle_id, 'pos': pos, 'size': size})

    def generate_random_position(self):
        """生成机械臂工作空间内的随机位置"""
        return [random.uniform(-0.4, 0.4), random.uniform(-0.4, 0.4), random.uniform(0.3, 0.7)]

    def get_end_effector_position(self):
        """FIXED: Get end-effector position without modifying joint states"""
        link_state = p.getLinkState(self.robot_id, self.end_effector_index, computeForwardKinematics=1)
        return np.array(link_state[0])  # World position

    def check_collision(self):
        """检查机械臂是否与障碍物碰撞"""
        contacts = p.getContactPoints(bodyA=self.robot_id)
        for contact in contacts:
            if contact[2] != self.plane_id and contact[2] != self.target_body:
                return True
        return False

    def check_collision_with_position(self, position):
        """检查给定位置是否在障碍物内"""
        for obstacle in self.obstacles:
            obs_pos = obstacle['pos']
            obs_size = obstacle['size']
            if (abs(position[0] - obs_pos[0]) < obs_size[0] * 1.5 and
                    abs(position[1] - obs_pos[1]) < obs_size[1] * 1.5 and
                    abs(position[2] - obs_pos[2]) < obs_size[2] * 1.5):
                return True
        return False

    def get_state(self):
        """FIXED: Correct state vector construction"""
        # 获取关节状态
        joint_states = p.getJointStates(self.robot_id, range(self.num_joints))
        joint_positions = [state[0] for state in joint_states]
        joint_velocities = [state[1] for state in joint_states]

        # 获取末端执行器位置
        end_effector_pos = self.get_end_effector_position()

        # 构建状态向量: joint_pos + joint_vel + end_effector_pos + target_pos
        state = joint_positions + joint_velocities + list(end_effector_pos) + list(self.target_pos)
        return np.array(state, dtype=np.float32)

    def step(self, action):
        """FIXED: Consistent control and proper distance calculation"""
        self.current_step += 1

        # 获取当前关节位置
        joint_states = p.getJointStates(self.robot_id, range(self.num_joints))
        current_joint_positions = [state[0] for state in joint_states]

        # 应用动作（关节角度增量）
        target_joint_positions = []
        for i in range(self.num_joints):
            new_pos = current_joint_positions[i] + action[i]
            new_pos = np.clip(new_pos, self.joint_limits[i][0], self.joint_limits[i][1])
            target_joint_positions.append(new_pos)

        # FIXED: Use position control consistently
        for i in range(self.num_joints):
            p.setJointMotorControl2(self.robot_id, i,
                                    controlMode=p.POSITION_CONTROL,
                                    targetPosition=target_joint_positions[i],
                                    maxVelocity=self.max_velocity,
                                    force=self.max_force)

        # 步进仿真
        for _ in range(3):
            p.stepSimulation()

        # 获取新状态和当前末端执行器位置
        new_state = self.get_state()

        # FIXED: Extract end-effector position correctly from state
        # State structure: [joint_pos(7) + joint_vel(7) + end_effector_pos(3) + target_pos(3)]
        end_effector_pos = new_state[14:17]  # Positions 14, 15, 16
        target_pos = new_state[17:20]  # Positions 17, 18, 19

        # 计算奖励
        reward = self.calculate_reward(end_effector_pos, target_pos)

        # FIXED: Proper distance calculation for termination
        distance_to_target = np.linalg.norm(end_effector_pos - target_pos)

        # 检查终止条件
        done = False
        if self.check_collision():
            reward -= 100
            done = True
            print("Collision detected!")
        elif distance_to_target < 0.08:  # Slightly larger threshold for reachability
            reward += 100
            done = True
            print(f"Goal reached! Distance: {distance_to_target:.4f}")
        elif self.current_step >= self.max_episode_steps:
            done = True
            print("Max steps reached")

        return new_state, reward, done, {'distance': distance_to_target}

    def calculate_reward(self, end_effector_pos, target_pos):
        """FIXED: Proper reward calculation"""
        # Distance reward
        distance_to_target = np.linalg.norm(end_effector_pos - target_pos)
        distance_reward = -distance_to_target * 20  # Stronger distance reward

        # Smoothness reward
        joint_states = p.getJointStates(self.robot_id, range(self.num_joints))
        joint_velocities = [abs(state[1]) for state in joint_states]
        smoothness_penalty = -sum(joint_velocities) * 0.05

        # Progress reward (reward getting closer)
        if hasattr(self, 'previous_distance'):
            progress = self.previous_distance - distance_to_target
            progress_reward = progress * 50  # Reward for getting closer
        else:
            progress_reward = 0

        self.previous_distance = distance_to_target

        return distance_reward + smoothness_penalty + progress_reward

    def render(self):
        """渲染环境"""
        time.sleep(0.01)


def train_ddpg():
    """训练DDPG算法"""
    env = KukaRobotEnv(render=True)

    # 初始化DDPG
    ddpg = DDPG(env.state_dim, env.action_dim, env.max_action)
    replay_buffer = ReplayBuffer()

    # 训练参数
    max_episodes = 100
    noise_std = 0.2

    episode_rewards = []

    for episode in range(max_episodes):
        state = env.reset()
        time.sleep(2)  # Reduced wait time
        episode_reward = 0

        print(f"\nEpisode {episode + 1}")
        end_effector_pos = state[14:17]
        target_pos = state[17:20]
        initial_distance = np.linalg.norm(end_effector_pos - target_pos)
        print(f"Initial distance to target: {initial_distance:.4f}")

        for step in range(env.max_episode_steps):
            # 选择动作
            action = ddpg.select_action(state)
            noise = np.random.normal(0, noise_std, size=env.action_dim)
            action = np.clip(action + noise, -env.max_action, env.max_action)

            # 执行动作
            next_state, reward, done, info = env.step(action)

            # 存储经验
            replay_buffer.add(state, action, next_state, reward, done)

            # 训练
            if len(replay_buffer.storage) > 1000:
                ddpg.train(replay_buffer)

            state = next_state
            episode_reward += reward

            env.render()

            if done:
                print(f"Episode finished at step {step + 1}")
                print(f"Final distance: {info.get('distance', 'N/A'):.4f}")
                break

        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}, Reward: {episode_reward:.2f}")

        # 调整探索噪声
        if episode > 50:
            noise_std = max(0.01, noise_std * 0.99)

    # 绘制训练曲线
    plt.figure(figsize=(10, 6))
    plt.plot(episode_rewards)
    plt.title('DDPG Training Progress - KUKA Robot Path Planning (Fixed)')
    plt.xlabel('Episode')
    plt.ylabel('Episode Reward')
    plt.grid(True)
    plt.show()

    torch.save(ddpg.actor.state_dict(), "ddpg_actor_fixed.pth")
    torch.save(ddpg.critic.state_dict(), "ddpg_critic_fixed.pth")

    return ddpg, env


def test_trained_model(ddpg, env, num_episodes=5):
    """测试训练好的模型"""
    for episode in range(num_episodes):
        state = env.reset()
        time.sleep(2)
        episode_reward = 0

        print(f"\nTesting Episode {episode + 1}")
        end_effector_pos = state[14:17]
        target_pos = state[17:20]
        initial_distance = np.linalg.norm(end_effector_pos - target_pos)
        print(f"Initial distance: {initial_distance:.4f}")

        for step in range(env.max_episode_steps):
            action = ddpg.select_action(state)  # No noise during testing
            next_state, reward, done, info = env.step(action)

            state = next_state
            episode_reward += reward

            env.render()

            if done:
                final_distance = info.get('distance', 'N/A')
                print(f"Episode finished at step {step + 1}")
                print(f"Final distance to target: {final_distance:.4f}")
                print(f"Episode reward: {episode_reward:.2f}")

                if isinstance(final_distance, float) and final_distance < 0.08:
                    print("SUCCESS: Reached target!")
                elif env.check_collision():
                    print("FAILED: Collision detected!")
                else:
                    print("TIMEOUT: Max steps reached!")

                time.sleep(3)
                break

        time.sleep(1)


if __name__ == "__main__":
    print("开始KUKA机械臂DDPG路径规划训练（修复版）...")

    # 训练模型
    trained_ddpg, env = train_ddpg()

    print("\n训练完成，开始测试...")
    # 测试训练好的模型
    test_trained_model(trained_ddpg, env, num_episodes=3)

    # 断开连接
    p.disconnect()