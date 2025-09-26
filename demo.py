# kuka_ppo_test.py
# Lightweight test runner: loads saved actor and runs a few GUI episodes (no training).
import time
import numpy as np
import torch
import pybullet as p
import pybullet_data

# Must match Actor class definition in training code
import torch.nn as nn
import torch.nn.functional as F

ACTOR_PATH = "models/ppo_kuka_actor.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Minimal Actor definition matching training architecture
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.max_action = max_action

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = torch.tanh(self.mean(x)) * self.max_action
        std = torch.exp(self.log_std)
        return mean, std

    def act_deterministic(self, state):
        with torch.no_grad():
            mean, std = self.forward(state)
        # use mean for deterministic testing (less stochastic)
        return mean.cpu().numpy().flatten()

# Environment code is simplified version of training environment (only necessary parts)
class KukaEEEnvGUI:
    def __init__(self, max_episode_steps=200):
        self.client = p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)
        self.num_joints = 7
        self.ee_index = 6
        self.max_episode_steps = max_episode_steps
        self.workspace_min = np.array([-0.7, -0.7, 0.15], dtype=np.float32)
        self.workspace_max = np.array([0.7, 0.7, 0.7], dtype=np.float32)
        self.reset()

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.8)
        self.plane = p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0,0,0], useFixedBase=True)
        # fixed obstacles
        fixed_positions = [[0.2, 0, 0.25], [-0.2, 0.2, 0.25], [0.0, -0.25, 0.25]]
        size = [0.03, 0.03, 0.03]
        for pos in fixed_positions:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=size, rgbaColor=[1,0,0,0.7])
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=size)
            p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis, basePosition=pos)
        # create start & target
        self.start_pos = [0.2, -0.2, 0.3]
        self.target_pos = [0.0, 0.2, 0.4]
        start_joints = p.calculateInverseKinematics(self.robot, self.ee_index, self.start_pos)[:self.num_joints]
        for i in range(self.num_joints):
            p.resetJointState(self.robot, i, float(start_joints[i]))
        self.target_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0,1,0,0.8])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=self.target_vis, basePosition=self.target_pos)
        self.current_step = 0
        return self.get_state()

    def get_state(self):
        js = p.getJointStates(self.robot, list(range(self.num_joints)))
        jp = [float(s[0]) for s in js]
        jv = [float(s[1]) for s in js]
        # forward kin
        for i in range(self.num_joints):
            p.resetJointState(self.robot, i, float(jp[i]))
        ee = list(p.getLinkState(self.robot, self.ee_index)[0])
        state = jp + jv + ee + list(self.target_pos)
        return np.array(state, dtype=np.float32)

    def step_ik(self, ee_delta, max_delta=0.04):
        self.current_step += 1
        a = np.clip(np.array(ee_delta).flatten(), -1.0, 1.0) * max_delta
        js = p.getJointStates(self.robot, list(range(self.num_joints)))
        jp = [float(s[0]) for s in js]
        current_ee = np.array(p.getLinkState(self.robot, self.ee_index)[0], dtype=np.float32)
        desired_ee = np.minimum(np.maximum(current_ee + a, self.workspace_min), self.workspace_max)
        ik = p.calculateInverseKinematics(self.robot, self.ee_index, desired_ee.tolist())
        joint_targets = [float(x) for x in ik[:self.num_joints]]
        for i in range(self.num_joints):
            p.setJointMotorControl2(self.robot, i, p.POSITION_CONTROL, targetPosition=joint_targets[i])
        p.stepSimulation()
        time.sleep(0.03)  # slow for visualization
        return self.get_state()

    def close(self):
        try:
            p.disconnect()
        except Exception:
            pass

if __name__ == "__main__":
    # load actor
    if not os.path.exists(ACTOR_PATH):
        raise RuntimeError(f"Actor file not found at {ACTOR_PATH}. Run training first.")

    # state_dim and action_dim must match training
    STATE_DIM = 7*2 + 3 + 3
    ACTION_DIM = 3
    MAX_ACTION = 0.04

    actor = Actor(STATE_DIM, ACTION_DIM, MAX_ACTION).to(DEVICE)
    actor.load_state_dict(torch.load(ACTOR_PATH, map_location=DEVICE))
    actor.eval()

    env = KukaEEEnvGUI()
    for ep in range(5):
        state = env.reset()
        print(f"Test episode {ep+1} start: target={env.target_pos}")
        for step in range(env.max_episode_steps):
            # normalize not required in test (we used running norm in training), using deterministic mean action
            s_t = torch.FloatTensor(state.reshape(1, -1)).to(DEVICE)
            with torch.no_grad():
                mean, _ = actor.forward(s_t)
            action = mean.cpu().numpy().flatten()
            state = env.step_ik(action, max_delta=MAX_ACTION)
            ee = state[-6:-3]
            dist = np.linalg.norm(np.array(ee) - np.array(env.target_pos))
            if dist < 0.05:
                print(f"Reached at step {step+1}, dist={dist:.4f}")
                break
        time.sleep(1.0)
    env.close()
