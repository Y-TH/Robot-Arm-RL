"""
Train a PPO agent to reach-and-hold with the simulated arm.

    python train.py                        # 2M steps, 8 parallel sims, headless
    python train.py --video                # also save a sped-up video of the learning
    python train.py --watch                # open the PyBullet window during training
    python train.py --timesteps 300000     # shorter run

--watch and --video can be combined. --watch forces a single simulation, so
training collects data more slowly; --video costs only a few seconds per clip.
"""
import argparse
import os

import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from arm_env import ReachHoldArmEnv
from video_callback import LearningVideoCallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=8, help="parallel sims (≈ CPU cores)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/ppo_arm")
    ap.add_argument("--watch", action="store_true",
                    help="open the PyBullet window and watch the arm while it trains")
    ap.add_argument("--video", action="store_true",
                    help="record a sped-up mp4 of the arm improving over training")
    ap.add_argument("--video-freq", type=int, default=50_000,
                    help="record one clip every N training steps")
    ap.add_argument("--tensorboard", action="store_true",
                    help="write TensorBoard logs (off by default: the tensorboard "
                         "import pulls in TensorFlow on some setups, which can clash "
                         "with PyBullet and crash the process)")
    ap.add_argument("--start-method", default=None,
                    choices=["fork", "spawn", "forkserver"],
                    help="how parallel sims are launched; try spawn if you get a "
                         "segmentation fault")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # --watch needs a single simulation in this process, so the window belongs to it.
    if args.watch:
        n_envs = 1
        vec_cls = DummyVecEnv
        env_kwargs = dict(render_mode="human", realtime=False)
        print("Watching enabled: one simulation, window runs as fast as it can.")
    else:
        n_envs = args.n_envs
        vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
        env_kwargs = {}

    # One torch thread per process: with several parallel sims, letting each one
    # spawn a full thread pool oversubscribes the CPU and can destabilise things.
    torch.set_num_threads(1)

    vec_kwargs = {}
    if vec_cls is SubprocVecEnv and args.start_method is not None:
        vec_kwargs["start_method"] = args.start_method

    # Training envs: observations and rewards normalized.
    train_env = VecNormalize(
        make_vec_env(ReachHoldArmEnv, n_envs=n_envs, seed=args.seed,
                     vec_env_cls=vec_cls, env_kwargs=env_kwargs,
                     vec_env_kwargs=vec_kwargs),
        norm_obs=True, norm_reward=True, clip_obs=10.0,
    )
    # Eval env: one simulation, statistics synced from training by EvalCallback.
    eval_env = VecNormalize(
        make_vec_env(ReachHoldArmEnv, n_envs=1, seed=args.seed + 1000,
                     vec_env_cls=DummyVecEnv),
        norm_obs=True, norm_reward=False, clip_obs=10.0, training=False,
    )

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
        tensorboard_log=os.path.join(args.out, "tb") if args.tensorboard else None,
        verbose=1,
    )

    callbacks = [EvalCallback(
        eval_env,
        log_path=args.out,
        eval_freq=max(10_000 // n_envs, 1),
        n_eval_episodes=20,
        deterministic=True,
    )]
    if args.video:
        callbacks.append(LearningVideoCallback(
            out_path=os.path.join(args.out, "learning.mp4"),
            vec_normalize=train_env,
            record_freq=args.video_freq,
        ))

    model.learn(total_timesteps=args.timesteps, callback=CallbackList(callbacks))

    # The model and its normalization statistics must be kept together.
    model.save(os.path.join(args.out, "final_model"))
    train_env.save(os.path.join(args.out, "vecnormalize.pkl"))
    print(f"\nSaved to {args.out}/final_model.zip and {args.out}/vecnormalize.pkl")


if __name__ == "__main__":
    main()
