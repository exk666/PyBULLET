# kuka_ppo_train.py
# Training script (headless by default). Saves actor+critic weights at the end.

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import pybullet as p
import pybullet_data
import matplotlib.pyplot as plt

# -----------------------
# Config (change if needed)
# -----------------------
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
ACTOR_PATH = os.path.join(MODEL_DIR, "ppo_kuka_actor.pth")
CRITIC_PATH = os.path.join(MODEL_DIR, "ppo_kuka_critic.pth")

# Training hyperparams
MAX_EPISODES = 2000            # increased training length (you can reduce)
MAX_EPISODE_STEPS = 200
UPDATE_TIMESTEP = 4000         # how many environment steps between policy updates
GAMMA = 0.99
LAM = 0.95
LR = 3e-4
EPS_CLIP = 0.2
PPO_EPOCHS = 10                # more epochs per update
MINIBATCH_SIZE = 64
ENTROPY_COEF = 0.0
ENTROPY_COEF_FINAL = 0.0

# Action scaling
EE_MAX_DELTA = 0.04            # meters per step (keeps motions small)

# Reward shaping
PROGRESS_SCALE = 2.0           # reward scale for immediate progress (prev_dist - new_dist)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------
# Utilities: running norm
# -----------------------
class RunningMeanStd:
    def __init__(self, shape=(), eps=1e-4):
        self.mean = np.zeros(shape, "float64")
        self.var = np.ones(shape, "float64")
        self.count = eps

    def update(self, x):
        x = np.array(x)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0] if x.ndim > 0 else 1
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * (self.count)
        m_b = batch_var * (batch_count)
        M2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        new_var = M2 / (tot_count)

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x):
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


# -----------------------
# Networks
# -----------------------
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.mean = nn.Linear(256, action_dim)
        # learnable log_std per action
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.max_action = max_action

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = torch.tanh(self.mean(x)) * self.max_action  # in range [-max_action, max_action]
        std = torch.exp(self.log_std)
        return mean, std

    def act(self, state):
        mean, std = self.forward(state)
        dist = Normal(mean, std)
        action = dist.rsample()   # use rsample for reparameterization (stable gradients)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate(self, states, actions):
        mean, std = self.forward(states)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.v = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.v(x)


# -----------------------
# PPO Buffer
# -----------------------
class PPOBuffer:
    def __init__(self):
        self.clear()

    def add(self, s, a, r, lp, v, d):
        self.states.append(np.array(s, dtype=np.float32))
        self.actions.append(np.array(a, dtype=np.float32).flatten())
        self.rewards.append(float(r))
        self.log_probs.append(float(lp))
        self.values.append(float(v))
        self.dones.append(bool(d))

    def get_all(self):
        return (np.array(self.states, dtype=np.float32),
                np.array(self.actions, dtype=np.float32),
                np.array(self.rewards, dtype=np.float32),
                np.array(self.log_probs, dtype=np.float32),
                np.array(self.values, dtype=np.float32),
                np.array(self.dones, dtype=np.float32))

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []


# -----------------------
# Environment (EE-delta + IK)
# -----------------------
class KukaEEEnv:
    def __init__(self, render=False, max_episode_steps=MAX_EPISODE_STEPS):
        self.render_flag = render
        self.max_episode_steps = max_episode_steps
        if render:
            self.client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        self.num_joints = 7
        self.ee_index = 6
        self.joint_limits = [(-2.97, 2.97), (-2.09, 2.09), (-2.97, 2.97),
                             (-2.09, 2.09), (-2.97, 2.97), (-2.09, 2.09), (-3.05, 3.05)]

        self.state_dim = self.num_joints * 2 + 3 + 3
        self.action_dim = 3
        self.max_action = EE_MAX_DELTA

        self.workspace_min = np.array([-0.7, -0.7, 0.15], dtype=np.float32)
        self.workspace_max = np.array([0.7, 0.7, 0.7], dtype=np.float32)

        self.reset()

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        self.plane = p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)

        # obstacles fixed
        self.obstacles = []
        fixed_positions = [[0.2, 0, 0.25], [-0.2, 0.2, 0.25], [0.0, -0.25, 0.25]]
        size = [0.03, 0.03, 0.03]
        for pos in fixed_positions:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=size, rgbaColor=[1, 0, 0, 0.7])
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=size)
            oid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
                                    basePosition=pos)
            self.obstacles.append({'id': oid, 'pos': pos, 'size': size})

        # start & target (EE positions)
        self.start_pos = self._random_workspace_pos()
        self.target_pos = self._random_workspace_pos()
        while self._pos_in_obstacle(self.start_pos):
            self.start_pos = self._random_workspace_pos()
        while self._pos_in_obstacle(self.target_pos):
            self.target_pos = self._random_workspace_pos()

        # set robot to start via IK
        start_joints = p.calculateInverseKinematics(self.robot, self.ee_index, self.start_pos)[:self.num_joints]
        for i in range(self.num_joints):
            p.resetJointState(self.robot, i, float(start_joints[i]))

        # target visualization (visible only in GUI)
        try:
            self.target_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0, 1, 0, 0.8])
            self.target_body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.target_vis,
                                                 basePosition=self.target_pos)
        except Exception:
            pass

        self.current_step = 0
        return self.get_state()

    def _random_workspace_pos(self):
        return [random.uniform(self.workspace_min[0], self.workspace_max[0]),
                random.uniform(self.workspace_min[1], self.workspace_max[1]),
                random.uniform(self.workspace_min[2], self.workspace_max[2])]

    def _pos_in_obstacle(self, pos):
        posn = np.array(pos)
        for obs in self.obstacles:
            if (abs(posn[0] - obs['pos'][0]) < obs['size'][0] and
                abs(posn[1] - obs['pos'][1]) < obs['size'][1] and
                abs(posn[2] - obs['pos'][2]) < obs['size'][2]):
                return True
        return False

    def get_state(self):
        js = p.getJointStates(self.robot, list(range(self.num_joints)))
        jp = [float(s[0]) for s in js]
        jv = [float(s[1]) for s in js]
        ee = list(self._forward_kin(jp))
        state = jp + jv + ee + list(self.target_pos)
        return np.array(state, dtype=np.float32)

    def _forward_kin(self, joint_positions):
        for i in range(self.num_joints):
            p.resetJointState(self.robot, i, float(joint_positions[i]))
        link = p.getLinkState(self.robot, self.ee_index)
        return list(link[0])

    def step(self, action):
        self.current_step += 1

        # sanitize action
        a = np.array(action, dtype=np.float32).flatten()
        if a.shape[0] != 3:
            a = a[:3]
            if a.shape[0] < 3:
                a = np.pad(a, (0, 3 - a.shape[0]), 'constant')
        # clamp and scale
        a = np.clip(a, -1.0, 1.0) * self.max_action

        # current EE
        js = p.getJointStates(self.robot, list(range(self.num_joints)))
        jp = [float(s[0]) for s in js]
        current_ee = np.array(self._forward_kin(jp), dtype=np.float32)
        desired_ee = current_ee + a
        desired_ee = np.minimum(np.maximum(desired_ee, self.workspace_min), self.workspace_max)

        # IK -> joint targets
        ik = p.calculateInverseKinematics(self.robot, self.ee_index, desired_ee.tolist())
        joint_targets = [float(x) for x in ik[:self.num_joints]]

        # apply ctrl
        for i in range(self.num_joints):
            p.setJointMotorControl2(self.robot, i, p.POSITION_CONTROL, targetPosition=joint_targets[i])

        p.stepSimulation()

        new_state = self.get_state()
        ee_pos = np.array(new_state[-6:-3], dtype=np.float32)
        target_np = np.array(self.target_pos, dtype=np.float32)
        distance = np.linalg.norm(ee_pos - target_np)

        # reward: dense + progress signal
        reward = -distance
        # small immediate progress reward (difference between previous & current distance)
        # we approximate previous distance by current minus the step movement along the action direction:
        # compute prev distance via projecting (simple robust approach: compute prev from simulation)
        # For stability, compute previous by simulating prev state quickly (cheap): we saved current_ee earlier
        prev_ee = current_ee
        prev_distance = np.linalg.norm(prev_ee - target_np)
        progress = (prev_distance - distance) * PROGRESS_SCALE
        reward += float(progress)

        done = False
        if self._check_collision():
            reward -= 100.0
            done = True
        elif distance < 0.05:
            reward += 50.0
            done = True
        elif self.current_step >= self.max_episode_steps:
            done = True

        return new_state, float(reward), done, {}

    def _check_collision(self):
        contacts = p.getContactPoints(bodyA=self.robot)
        for c in contacts:
            if c[2] != self.plane:
                return True
        return False

    def render(self):
        if self.render_flag:
            time.sleep(0.01)

    def close(self):
        try:
            p.disconnect()
        except Exception:
            pass


# -----------------------
# PPO Trainer
# -----------------------
class PPOAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(DEVICE)
        self.critic = Critic(state_dim).to(DEVICE)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=LR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR)
        self.buffer = PPOBuffer()
        # obs normalization
        self.obs_rms = RunningMeanStd(shape=(state_dim,))

    def select_action(self, state):
        # normalize observation
        s_norm = self.obs_rms.normalize(state)
        s_t = torch.FloatTensor(s_norm.reshape(1, -1)).to(DEVICE)
        with torch.no_grad():
            action_t, logp_t = self.actor.act(s_t)
            value_t = self.critic(s_t)
        action = action_t.cpu().numpy().flatten()
        logp = float(logp_t.cpu().numpy().reshape(-1)[0])
        value = float(value_t.cpu().numpy().reshape(-1)[0])
        return action, logp, value

    def store(self, s, a, r, lp, v, d):
        self.buffer.add(s, a, r, lp, v, d)

    def update(self, next_state):
        # prepare data
        states, actions, rewards, old_log_probs, values, dones = self.buffer.get_all()
        if len(states) == 0:
            return

        # update obs normalization with collected states
        self.obs_rms.update(states)

        # compute next value (normalized)
        next_state_norm = self.obs_rms.normalize(next_state)
        with torch.no_grad():
            next_value = float(self.critic(torch.FloatTensor(next_state_norm.reshape(1, -1)).to(DEVICE)).cpu().numpy().reshape(-1)[0])

        # GAE
        advantages, returns = self._compute_gae(rewards, values, dones, next_value)

        # normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # convert to torch tensors (normalized states)
        states_norm = self.obs_rms.normalize(states)
        st = torch.FloatTensor(states_norm).to(DEVICE)
        ac = torch.FloatTensor(actions).to(DEVICE)
        old_lp = torch.FloatTensor(old_log_probs).to(DEVICE)
        adv = torch.FloatTensor(advantages).to(DEVICE)
        rets = torch.FloatTensor(returns).to(DEVICE)

        # PPO update with minibatches
        dataset_size = st.shape[0]
        for epoch in range(PPO_EPOCHS):
            # shuffle indices
            idx = np.arange(dataset_size)
            np.random.shuffle(idx)
            for start in range(0, dataset_size, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                mb_idx = idx[start:end]
                mb_states = st[mb_idx]
                mb_actions = ac[mb_idx]
                mb_oldlp = old_lp[mb_idx]
                mb_adv = adv[mb_idx]
                mb_rets = rets[mb_idx]

                # evaluate
                new_lp, entropy = self.actor.evaluate(mb_states, mb_actions)
                ratios = torch.exp(new_lp - mb_oldlp)

                surr1 = ratios * mb_adv
                surr2 = torch.clamp(ratios, 1.0 - EPS_CLIP, 1.0 + EPS_CLIP) * mb_adv
                actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy.mean()

                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_opt.step()

                # critic
                val_pred = self.critic(mb_states).squeeze()
                critic_loss = F.mse_loss(val_pred, mb_rets)
                self.critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_opt.step()

        # clear buffer
        self.buffer.clear()

    def _compute_gae(self, rewards, values, dones, next_value):
        values_ext = np.append(values, next_value)
        adv = np.zeros_like(rewards, dtype=np.float32)
        lastgae = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[t])
            delta = rewards[t] + GAMMA * values_ext[t + 1] * mask - values_ext[t]
            lastgae = delta + GAMMA * LAM * mask * lastgae
            adv[t] = lastgae
        returns = adv + values_ext[:-1]
        return adv, returns

    def save(self, actor_path=ACTOR_PATH, critic_path=CRITIC_PATH):
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)


# -----------------------
# Training loop
# -----------------------
def train():
    env = KukaEEEnv(render=False, max_episode_steps=MAX_EPISODE_STEPS)
    agent = PPOAgent(env.state_dim, env.action_dim, env.max_action)

    timestep = 0
    ep_rewards = []
    ep_success = []
    ep_times = []

    for ep in range(MAX_EPISODES):
        start = time.time()
        state = env.reset()
        ep_reward = 0.0
        success = False

        prev_distance = None

        for step in range(env.max_episode_steps):
            timestep += 1

            # select action from normalized observation (agent handles normalization internally)
            action, logp, value = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)

            # optional additional shaping: compute prev_distance for progress calculation logging (not used for training)
            if prev_distance is None:
                prev_distance = np.linalg.norm(np.array(state[-6:-3]) - np.array(env.target_pos))
            else:
                prev_distance = np.linalg.norm(np.array(state[-6:-3]) - np.array(env.target_pos))

            agent.store(state, action, reward, logp, value, done)

            state = next_state
            ep_reward += reward

            if timestep % UPDATE_TIMESTEP == 0:
                agent.update(next_state)

            if done:
                # check if success
                ee = np.array(state[-6:-3], dtype=np.float32)
                dist = np.linalg.norm(ee - np.array(env.target_pos, dtype=np.float32))
                if dist < 0.05:
                    success = True
                break

        # final update at episode end
        agent.update(state)

        ep_rewards.append(ep_reward)
        ep_success.append(success)
        ep_times.append(time.time() - start)

        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"Ep {ep+1}/{MAX_EPISODES}  Reward {ep_reward:.3f}  Time {ep_times[-1]:.2f}s  Success {success}")

    # save final model
    agent.save()

    env.close()
    return agent, ep_rewards, ep_times, ep_success


if __name__ == "__main__":
    print("Starting improved PPO training (EE-delta + IK). This may take a while.")
    agent, rewards, times, successes = train()

    # Plot results
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.plot(times); plt.title("Episode Times")
    plt.subplot(1, 3, 2)
    window = 50
    success_pct = []
    for i in range(len(successes)):
        win = successes[:i+1] if i < window-1 else successes[i-window+1:i+1]
        success_pct.append(100.0 * sum(win) / len(win))
    plt.plot(success_pct); plt.title("Success % (rolling)")
    plt.subplot(1, 3, 3); plt.plot(rewards); plt.title("Episode Rewards")
    plt.tight_layout()
    plt.show()

    print(f"Saved actor -> {ACTOR_PATH}, critic -> {CRITIC_PATH}")
