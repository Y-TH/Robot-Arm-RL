"""
ReachHoldArmEnv - a simulated 7-DoF KUKA iiwa arm in PyBullet, as a Gymnasium env.

Task: move the end-effector to a random reachable target and HOLD it there
for `hold_steps` consecutive control steps.

Observation (23 floats):
    joint positions (7) | joint velocities (7) | end-effector pos (3)
    | target pos (3) | vector end-effector -> target (3)

Action (7 floats in [-1, 1]):
    incremental change of each joint's *target* angle, scaled by `max_delta` rad.

Rendering:
    render_mode="human" opens the PyBullet GUI window.
    render_frame() returns an RGB image of the scene, used to record videos
    while running headless.

Reward:
    -distance(end-effector, target)            dense shaping
    - 0.01 * |action|^2 - 0.001 * |joint vel|^2  smoothness / stillness penalties
    +0.1 per step inside the success radius
    +10 bonus on success (held for `hold_steps` steps), which also ends the episode
"""
import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data


class ReachHoldArmEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        render_mode=None,
        max_steps=200,
        hold_steps=20,
        success_radius=0.03,
        max_delta=0.05,
        sim_substeps=4,
        realtime=True,
    ):
        super().__init__()
        assert render_mode in (None, "human")
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.hold_steps = hold_steps
        self.success_radius = success_radius
        self.max_delta = max_delta
        self.sim_substeps = sim_substeps  # 4 substeps at 240 Hz -> 60 Hz control
        # realtime only matters with the GUI: True plays at life speed (nice to watch),
        # False runs the window as fast as it can (used when watching during training).
        self.realtime = realtime

        # Own physics client, so several envs can run in parallel processes.
        self.cid = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.loadURDF("plane.urdf", physicsClientId=self.cid)
        self.robot = p.loadURDF(
            "kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True, physicsClientId=self.cid
        )

        # A small red sphere that shows where the target is (visual only, no physics).
        vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.04, rgbaColor=[1, 0, 0, 0.85],
            physicsClientId=self.cid,
        )
        self.target_marker = p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=vis, basePosition=[0, 0, -10],
            physicsClientId=self.cid,
        )

        # Collect the revolute joints and their limits.
        self.joints, lower, upper = [], [], []
        for j in range(p.getNumJoints(self.robot, physicsClientId=self.cid)):
            info = p.getJointInfo(self.robot, j, physicsClientId=self.cid)
            if info[2] == p.JOINT_REVOLUTE:
                self.joints.append(j)
                lo, hi = info[8], info[9]
                if lo >= hi:  # guard against URDFs without usable limits
                    lo, hi = -np.pi, np.pi
                lower.append(lo)
                upper.append(hi)
        self.lower = np.array(lower, dtype=np.float64)
        self.upper = np.array(upper, dtype=np.float64)
        self.n_joints = len(self.joints)
        self.ee_link = self.joints[-1]  # last link = end-effector
        self.home = np.zeros(self.n_joints, dtype=np.float64)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_joints,), dtype=np.float32)
        obs_dim = 2 * self.n_joints + 3 + 3 + 3
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self.target = np.zeros(3)
        self.q_target = self.home.copy()
        self.steps = 0
        self.hold = 0

    # ------------------------------------------------------------------ helpers
    def _set_joints(self, q):
        """Teleport the arm to configuration q (used for setup and sampling)."""
        for j, angle in zip(self.joints, q):
            p.resetJointState(self.robot, j, float(angle), 0.0, physicsClientId=self.cid)

    def _ee_pos(self):
        return np.array(
            p.getLinkState(self.robot, self.ee_link, physicsClientId=self.cid)[4]
        )

    def _joint_state(self):
        states = p.getJointStates(self.robot, self.joints, physicsClientId=self.cid)
        q = np.array([s[0] for s in states])
        qd = np.array([s[1] for s in states])
        return q, qd

    def _sample_target(self):
        """Pick a random joint configuration and use its end-effector position as the
        target, so every target is reachable by construction."""
        for _ in range(100):
            q = self.np_random.uniform(self.lower, self.upper)
            self._set_joints(q)
            target = self._ee_pos()
            if target[2] > 0.15:  # keep targets above the floor
                return target
        self._set_joints(self.home)
        return self._ee_pos()

    def _obs(self):
        q, qd = self._joint_state()
        ee = self._ee_pos()
        return np.concatenate([q, qd, ee, self.target, self.target - ee]).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._set_joints(self.home)
        self.target = self._sample_target()
        p.resetBasePositionAndOrientation(
            self.target_marker, self.target.tolist(), [0, 0, 0, 1],
            physicsClientId=self.cid,
        )
        self._set_joints(self.home)
        self.q_target = self.home.copy()
        for j in self.joints:
            p.resetJointState(self.robot, j, 0.0, 0.0, physicsClientId=self.cid)
        p.setJointMotorControlArray(
            self.robot, self.joints, p.POSITION_CONTROL,
            targetPositions=self.q_target.tolist(), forces=[500.0] * self.n_joints,
            physicsClientId=self.cid,
        )
        self.steps = 0
        self.hold = 0
        return self._obs(), {"target": self.target.copy()}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # Move the joint *targets*, keep them inside joint limits.
        self.q_target = np.clip(self.q_target + action * self.max_delta, self.lower, self.upper)
        p.setJointMotorControlArray(
            self.robot, self.joints, p.POSITION_CONTROL,
            targetPositions=self.q_target.tolist(), forces=[500.0] * self.n_joints,
            physicsClientId=self.cid,
        )
        for _ in range(self.sim_substeps):
            p.stepSimulation(physicsClientId=self.cid)
        if self.render_mode == "human" and self.realtime:
            time.sleep(1.0 / 60.0)  # run roughly in real time so you can watch

        self.steps += 1
        ee = self._ee_pos()
        dist = float(np.linalg.norm(self.target - ee))
        _, qd = self._joint_state()

        in_zone = dist < self.success_radius
        self.hold = self.hold + 1 if in_zone else 0
        success = self.hold >= self.hold_steps

        reward = -dist
        reward -= 0.01 * float(np.sum(action ** 2))
        reward -= 0.001 * float(np.sum(qd ** 2))
        if in_zone:
            reward += 0.1
        if success:
            reward += 10.0

        terminated = bool(success)
        truncated = self.steps >= self.max_steps
        info = {"distance": dist, "success": bool(success)}
        return self._obs(), float(reward), terminated, truncated, info

    def render_frame(self, width=480, height=360):
        """Return an RGB uint8 image of the scene. Works in headless mode too,
        so training videos can be recorded on a server."""
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0, 0, 0.6], distance=1.45,
            yaw=50, pitch=-22, roll=0, upAxisIndex=2,
            physicsClientId=self.cid,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=60, aspect=width / height, nearVal=0.1, farVal=100.0,
            physicsClientId=self.cid,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width, height, view, proj,
            renderer=p.ER_TINY_RENDERER, physicsClientId=self.cid,
        )
        return np.reshape(np.array(rgba, dtype=np.uint8), (height, width, 4))[:, :, :3]

    def close(self):
        if p.isConnected(physicsClientId=self.cid):
            p.disconnect(physicsClientId=self.cid)


if __name__ == "__main__":
    # Quick smoke test: run one random episode and print what happened.
    env = ReachHoldArmEnv()
    obs, _ = env.reset(seed=0)
    total, info = 0.0, {}
    for _ in range(env.max_steps):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        if term or trunc:
            break
    print("observation shape:", obs.shape)
    print("random-policy return:", round(total, 2), "last info:", info)
    env.close()
