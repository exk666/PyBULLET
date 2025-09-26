import pybullet as p
import pybullet_data
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import random
import math
import time


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCritic, self).__init__()

        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and std for each action
        )

        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        self.action_dim = action_dim

    def forward(self, state):
        actor_output = self.actor(state)
        value = self.critic(state)

        # Split actor output into mean and std
        mean = actor_output[:self.action_dim]
        std = torch.clamp(actor_output[self.action_dim:], min=0.01, max=1.0)

        return mean, std, value


class PPOAgent:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip

        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.policy_old = ActorCritic(state_dim, action_dim)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.memory = []

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            mean, std, _ = self.policy_old(state)

            dist = Normal(mean, std)
            action = dist.sample()
            action_logprob = dist.log_prob(action).sum()

            return action.squeeze(0).numpy(), action_logprob.item()

    def update(self):
        if len(self.memory) < 64:  # Minimum batch size
            return

        # Convert memory to tensors
        states = torch.FloatTensor([m[0] for m in self.memory])
        actions = torch.FloatTensor([m[1] for m in self.memory])
        rewards = torch.FloatTensor([m[2] for m in self.memory])
        old_logprobs = torch.FloatTensor([m[3] for m in self.memory])

        # Calculate discounted rewards
        discounted_rewards = []
        discounted_reward = 0
        for reward in reversed(rewards):
            discounted_reward = reward + (self.gamma * discounted_reward)
            discounted_rewards.insert(0, discounted_reward)
        discounted_rewards = torch.FloatTensor(discounted_rewards)

        # Normalize rewards
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-8)

        # PPO update
        for _ in range(10):  # Update epochs
            mean, std, values = self.policy(states)
            dist = Normal(mean, std)
            new_logprobs = dist.log_prob(actions).sum(dim=1)

            # Calculate ratio
            ratio = torch.exp(new_logprobs - old_logprobs)

            # Calculate advantages
            advantages = discounted_rewards - values.squeeze()

            # PPO loss
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = nn.MSELoss()(values.squeeze(), discounted_rewards)

            total_loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()


class RobotPathFinder:
    def __init__(self):
        # Initialize PyBullet
        p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Load plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Load robot (using Kuka arm as example)
        self.robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0])
        self.num_joints = p.getNumJoints(self.robot_id)

        # Get joint information
        self.joint_indices = []
        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            if joint_info[2] != p.JOINT_FIXED:
                self.joint_indices.append(i)

        # Define start and goal positions
        self.start_pos = [0.5, 0.5, 0.5]
        self.goal_pos = [0.5, -0.5, 0.5]

        # Create visual markers for start and goal
        self.start_marker = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0, 1, 0, 0.7])
        self.goal_marker = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[1, 0, 0, 0.7])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.start_marker, basePosition=self.start_pos)
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.goal_marker, basePosition=self.goal_pos)

        # Create obstacles
        self.obstacles = []
        self.create_obstacles()

        # Initialize PPO agent
        state_dim = len(self.joint_indices) * 2 + 3  # joint positions, velocities, end-effector pos, goal pos
        action_dim = len(self.joint_indices)
        self.agent = PPOAgent(state_dim, action_dim)

        # Initialize robot to starting configuration
        self.reset_robot()

    def create_obstacles(self):
        """Create three fixed obstacles"""
        obstacle_positions = [
            [0.3, 0.0, 0.3],
            [0.7, 0.2, 0.4],
            [0.4, -0.3, 0.6]
        ]

        for i, pos in enumerate(obstacle_positions):
            # Create obstacle visual and collision shape
            visual_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1], rgbaColor=[0.8, 0.4, 0.4, 0.8])
            collision_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1])

            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=pos
            )
            self.obstacles.append(obstacle_id)

    def reset_robot(self):
        """Reset robot to a random starting configuration"""
        for i, joint_idx in enumerate(self.joint_indices):
            angle = np.random.uniform(-np.pi / 4, np.pi / 4)
            p.resetJointState(self.robot_id, joint_idx, angle)

    def get_end_effector_pos(self):
        """Get current end-effector position using forward kinematics"""
        # Get the last link's position (end effector)
        link_state = p.getLinkState(self.robot_id, self.num_joints - 1)
        return list(link_state[0])  # Position

    def inverse_kinematics(self, target_pos):
        """Calculate inverse kinematics for target position"""
        joint_poses = p.calculateInverseKinematics(
            self.robot_id,
            self.num_joints - 1,  # End effector link
            target_pos,
            maxNumIterations=100,
            residualThreshold=1e-5
        )
        return joint_poses[:len(self.joint_indices)]

    def check_collision(self):
        """Check if robot collides with obstacles"""
        for obstacle_id in self.obstacles:
            contacts = p.getContactPoints(bodyA=self.robot_id, bodyB=obstacle_id)
            if len(contacts) > 0:
                return True
        return False

    def get_state(self):
        """Get current state for RL agent"""
        # Joint positions and velocities
        joint_states = []
        for joint_idx in self.joint_indices:
            joint_state = p.getJointState(self.robot_id, joint_idx)
            joint_states.extend([joint_state[0], joint_state[1]])  # position, velocity

        # End effector position
        ee_pos = self.get_end_effector_pos()

        # Goal position
        goal_pos = self.goal_pos

        state = joint_states + ee_pos + goal_pos
        return np.array(state)

    def calculate_reward(self):
        """Calculate reward for current state"""
        ee_pos = self.get_end_effector_pos()

        # Distance to goal
        distance_to_goal = np.linalg.norm(np.array(ee_pos) - np.array(self.goal_pos))
        distance_reward = -distance_to_goal * 10  # Negative reward for distance

        # Goal reached bonus
        goal_bonus = 100 if distance_to_goal < 0.1 else 0

        # Collision penalty
        collision_penalty = -50 if self.check_collision() else 0

        # Smooth movement reward (penalize large joint changes)
        joint_states = [p.getJointState(self.robot_id, idx)[0] for idx in self.joint_indices]
        smoothness_penalty = -np.sum(np.abs(joint_states)) * 0.1

        total_reward = distance_reward + goal_bonus + collision_penalty + smoothness_penalty
        return total_reward, distance_to_goal < 0.1, self.check_collision()

    def step(self, action):
        """Apply action and step simulation"""
        # Apply joint torques
        for i, joint_idx in enumerate(self.joint_indices):
            p.setJointMotorControl2(
                self.robot_id,
                joint_idx,
                p.TORQUE_CONTROL,
                force=action[i] * 10  # Scale action
            )

        # Step simulation
        p.stepSimulation()

        # Get new state and reward
        new_state = self.get_state()
        reward, goal_reached, collision = self.calculate_reward()

        done = goal_reached or collision

        return new_state, reward, done

    def train(self, episodes=1000):
        """Train the PPO agent"""
        print("Starting training...")

        for episode in range(episodes):
            self.reset_robot()
            state = self.get_state()
            episode_reward = 0
            steps = 0
            max_steps = 500

            while steps < max_steps:
                # Select action
                action, action_logprob = self.agent.select_action(state)

                # Take step
                next_state, reward, done = self.step(action)

                # Store experience
                self.agent.memory.append((state, action, reward, action_logprob))

                state = next_state
                episode_reward += reward
                steps += 1

                if done:
                    break

                time.sleep(0.01)  # For visualization

            # Update agent
            if episode % 10 == 0:
                self.agent.update()
                print(f"Episode {episode}, Reward: {episode_reward:.2f}, Steps: {steps}")

            # Reset for next episode
            time.sleep(0.5)

    def demonstrate(self):
        """Demonstrate trained policy"""
        print("Demonstrating trained policy...")

        for demo in range(5):
            self.reset_robot()
            state = self.get_state()
            steps = 0
            max_steps = 500

            print(f"Demo {demo + 1}")

            while steps < max_steps:
                action, _ = self.agent.select_action(state)
                state, reward, done = self.step(action)
                steps += 1

                if done:
                    ee_pos = self.get_end_effector_pos()
                    distance = np.linalg.norm(np.array(ee_pos) - np.array(self.goal_pos))
                    if distance < 0.1:
                        print(f"Goal reached in {steps} steps!")
                    else:
                        print(f"Collision occurred at step {steps}")
                    break

                time.sleep(0.02)  # Slower for demonstration

            time.sleep(2)  # Pause between demos


def main():
    # Create robot path finder
    robot_pf = RobotPathFinder()

    try:
        # Train the agent
        robot_pf.train(episodes=500)

        # Demonstrate results
        robot_pf.demonstrate()

    except KeyboardInterrupt:
        print("Training interrupted by user")
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()