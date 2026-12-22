# Robot Arm Control with Reinforcement Learning — core code

Training a simulated 7-DoF KUKA iiwa arm to reach a random target and **hold** it,
using PPO. Stack: Python, Gymnasium, Stable-Baselines3, PyBullet.

The full project is about 400 lines across four files. Below are the parts that
carry the design decisions: the spaces, the reward, and the agent setup.

---

## 1. Observation and action spaces

The observation gives the policy everything it needs to close the loop on its own
error; the action moves joint *targets* rather than applying raw torques, which
keeps the motion stable and the learning problem much easier.

```python
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_joints,), dtype=np.float32)
        obs_dim = 2 * self.n_joints + 3 + 3 + 3
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
```

```python
    def _obs(self):
        q, qd = self._joint_state()
        ee = self._ee_pos()
        return np.concatenate([q, qd, ee, self.target, self.target - ee]).astype(np.float32)
```

| Part | Size | Why |
|---|---|---|
| joint angles | 7 | the arm's configuration |
| joint velocities | 7 | lets the policy damp its own motion and settle |
| end-effector position | 3 | where the hand actually is |
| target position | 3 | where it must go |
| target − end-effector | 3 | the error vector, given directly so it is not re-derived |

Actions are in `[-1, 1]` and scaled to at most 0.05 rad of change per joint per
step, then clipped to the real joint limits of the URDF.

---

## 2. Reward function and episode logic

Dense shaping on distance drives the reach; the two small penalties discourage
jerky commands and keep the arm from vibrating in place; the in-zone bonus and the
terminal bonus pay for the *hold*, which is the part a pure reaching reward misses.

```python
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
```

Success is defined as staying within 3 cm of the target for 20 consecutive control
steps (at 60 Hz), which ends the episode. Targets are sampled by picking a random
joint configuration and taking its end-effector position, so every target is
reachable by construction and the agent is never asked for the impossible.

---

## 3. PPO setup

```python
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=1024,        # steps per env per update
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        device="cpu",        # MLP policy + CPU physics: a GPU gives no speed-up here
        tensorboard_log=os.path.join(args.out, "tb"),
        verbose=1,
    )
```

Two deliberate choices here:

- **`device="cpu"`.** The physics runs on the CPU and the policy is a small MLP, so
  a GPU adds transfer overhead without a speed-up. Throughput comes from running
  8 simulations in parallel instead.
- **`VecNormalize`** wraps the environments to normalize observations and rewards.
  The running statistics are saved next to the model, because the policy is only
  valid when fed observations scaled the same way it saw during training.

---

## 4. What the project produces

- `train.py` trains the agent and can record a sped-up mp4 of the arm improving
  across training (`--video`), or open the PyBullet window to watch live (`--watch`).
- `evaluate.py` reports success rate and mean final distance over N episodes, and
  can replay the trained policy in the GUI.

Happy to send the full repository if useful.
