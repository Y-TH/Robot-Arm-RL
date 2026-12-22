# Robot Arm Control with Reinforcement Learning

A simulated 7-DoF KUKA iiwa arm learns to move its end-effector to a random
reachable target and **hold** it there, using PPO from Stable-Baselines3.

- **Simulator:** PyBullet (physics + URDF robot model)
- **Environment:** Gymnasium (`ReachHoldArmEnv` in `src/arm_env.py`)
- **Algorithm:** PPO (`stable_baselines3`), MLP policy 256x256, observation/reward normalization

## Demo

The arm learning to reach and hold, over 2 million training steps.
Each clip is one episode run with the policy as it stood at that moment,
with the training step count and current distance to the target on the frame.

https://github.com/user-attachments/assets/de3cb4ec-6135-4a4f-a87e-73d0bf258f87

## Results

The included policy, after the default 2,000,000-step run, measured over 50 episodes:

| Metric | Value |
|---|---|
| Success rate | 58% |
| Mean final distance | 8.1 cm |
| Mean episode return | -22.9 |

Success means holding the end-effector within 3 cm of the target for 20 consecutive
steps. Mean final distance is averaged over every episode, successes and failures
together, so it sits well above 3 cm. The failures are mostly awkward targets near
the edge of the workspace, where the arm gets close but never settles inside the
zone. Training longer (`--timesteps 3000000`) or widening `success_radius` both
raise the number.

Reproduce it with:

```bash
cd src
python evaluate.py --model ../pretrained/final_model.zip \
                   --stats ../pretrained/vecnormalize.pkl --episodes 50
```

## Project layout

```
robot-arm-rl/
├── README.md
├── requirements.txt
├── CORE_CODE.md         # short extract of the key code
├── assets/
│   └── learning.mp4     # the training time-lapse
├── pretrained/          # a trained policy, ready to run
│   ├── final_model.zip
│   └── vecnormalize.pkl
└── src/
    ├── arm_env.py        # environment: observation/action spaces, reward function
    ├── train.py          # PPO training (parallel sims, live window, video)
    ├── video_callback.py # records the sped-up learning video
    ├── diagnose.py       # isolates crashes: runs each layer in its own process
    └── evaluate.py       # success rate / distance metrics, optional GUI rendering
```

Training writes to `runs/ppo_arm/` (created automatically):
`final_model.zip` (the policy), `vecnormalize.pkl` (normalization stats, needed together with the model),
`evaluations.npz` (periodic eval results), `tb/` (TensorBoard logs), and
`learning.mp4` (the sped-up learning video, when `--video` is used).

## Setup

Python 3.10 or 3.11 is recommended (PyBullet ships prebuilt wheels for these; very new Python versions sometimes have to compile PyBullet from source).

```bash
git clone git@github.com:Y-TH/Robot-Arm-RL.git
cd Robot-Arm-RL
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Try it without training

A trained policy is included, so you can watch the arm straight away:

```bash
cd src
python evaluate.py --model ../pretrained/final_model.zip \
                   --stats ../pretrained/vecnormalize.pkl --render
```

Drop `--render` for headless metrics instead of the GUI window.

## Run

All commands run from the `src/` folder:

```bash
cd src

# 1. Sanity check: one random episode in the simulator
python arm_env.py

# 2. Train (default 2,000,000 steps, 8 parallel simulations, CPU)
python train.py

# 2b. Train AND record a sped-up video of the arm learning
python train.py --video

# 2c. Train with the PyBullet window open, so you watch it live
python train.py --watch --video

# 3. Evaluate the trained agent (20 headless episodes)
python evaluate.py

# 4. Watch the trained arm in the PyBullet GUI window
python evaluate.py --render
```

Useful options:

| Command | Purpose |
|---|---|
| `python train.py --timesteps 500000` | shorter run |
| `python train.py --n-envs 4` | match the number of CPU cores you have |
| `python evaluate.py --episodes 50` | more reliable success-rate estimate |
| `python train.py --video --video-freq 25000` | more clips, smoother progression |
| `python train.py --tensorboard` | write TensorBoard logs (off by default) |
| `tensorboard --logdir runs/ppo_arm/tb` | watch curves (needs `--tensorboard` above) |
| `python train.py --n-envs 1` | single simulation, useful when debugging |
| `python train.py --start-method spawn` | alternative way to launch parallel sims |
| `python diagnose.py` | find what is crashing |

## Watching the robot learn

There are two separate ways, and they do different things.

**`--video` (recommended).** Training stays headless and fast. Every 50,000 steps it
pauses for a couple of seconds, runs one episode with the policy as it is at that
moment, and captures frames. At the end it writes `runs/ppo_arm/learning.mp4`: a
single short video where you watch the arm go from flailing to reaching, with the
training step count and the current distance to the target burned into each frame.
This works on a headless machine or server, since it renders offscreen.

**`--watch`.** Opens the PyBullet window and shows the arm as it trains. Note the
trade-off: the window belongs to one simulation, so this drops you from 8 parallel
simulations to 1 and training collects data roughly 8x slower. Use it to see the
setup working, then switch to `--video` for a real run.

## Should you use your GPU?

**No, use the CPU.** This is the setting the code already uses (`device="cpu"`).

- The **physics simulation runs on the CPU** in PyBullet, and it is the main cost. A GPU cannot speed that up.
- The **policy is a small MLP** (two 256-unit layers). Stable-Baselines3 documents that PPO with MLP policies is typically no faster on a GPU, and moving the small batches to the GPU adds transfer overhead.
- **Parallelism helps more.** Use `--n-envs` close to your number of CPU cores to speed up data collection.

A GPU would only matter if you switched to camera (image) observations with a CNN policy, which this project does not use.

## How the task works

| Part | Design |
|---|---|
| Observation (23 values) | joint angles (7), joint velocities (7), end-effector position (3), target position (3), vector from end-effector to target (3) |
| Action (7 values, in [-1, 1]) | small change to each joint's target angle (up to 0.05 rad per step) |
| Target | random joint configuration's end-effector position, so every target is reachable |
| Success | end-effector within 3 cm of the target for 20 consecutive steps (episode ends) |
| Episode length | at most 200 steps (60 Hz control) |

**Reward:**

```
reward = - distance(end-effector, target)            # dense shaping toward the target
         - 0.01 * |action|^2                         # discourage jerky commands
         - 0.001 * |joint velocity|^2                # encourage settling
         + 0.1  if inside the 3 cm success zone
         + 10   on success (held for 20 steps)
```

Tuning these numbers (`success_radius`, `hold_steps`, penalty weights, `max_delta`) in `arm_env.py` is the main way to change behavior.

Training time depends on your CPU. As a rough guide, the environment runs about
1,000 steps per second per core, so the 2M default takes on the order of tens of
minutes on a multi-core laptop.

## Design notes

`CORE_CODE.md` is a short, self-contained extract of the interesting parts: the
observation and action spaces, the reward function, and the PPO setup, each with a
paragraph explaining the design choice.

## Troubleshooting

- **`pip install pybullet` fails to build:** install a Python 3.10 or 3.11 interpreter, or on Windows install "Microsoft C++ Build Tools".
- **Window does not open with `--render`:** you need a desktop session; on a headless server, use the default headless mode.
- **`vecnormalize.pkl` not found:** run `train.py` first, or pass `--stats` and `--model` with the correct paths.
- **Segmentation fault (core dumped):** a native library crashed, so there is no
  Python traceback to read. Run `python diagnose.py`: it runs each layer
  (PyBullet, the camera, OpenCV, parallel sims, the video callback, TensorBoard)
  in a separate process and prints which one fails. Common fixes, in order:
  `--n-envs 1` (rules out parallelism), `--start-method spawn`, and leaving
  `--tensorboard` off. TensorBoard logging is off by default for this reason: on
  setups that also have TensorFlow installed, the import chain can clash with
  PyBullet inside one process.
- **Mixing conda and pip:** installing PyBullet with pip into a conda env that
  already has TensorFlow or MKL-built NumPy is a common source of native crashes.
  A clean `python -m venv` environment avoids it.
