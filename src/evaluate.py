"""
Evaluate a trained agent: success rate, final distance to target, episode return.

    python evaluate.py                              # 20 headless episodes
    python evaluate.py --episodes 50
    python evaluate.py --render                     # opens the PyBullet GUI window
"""
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from arm_env import ReachHoldArmEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/ppo_arm/final_model.zip")
    ap.add_argument("--stats", default="runs/ppo_arm/vecnormalize.pkl")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    render_mode = "human" if args.render else None
    env = DummyVecEnv([lambda: ReachHoldArmEnv(render_mode=render_mode)])
    env = VecNormalize.load(args.stats, env)
    env.training = False      # do not update the running statistics
    env.norm_reward = False   # report raw rewards

    model = PPO.load(args.model, device="cpu")

    successes, final_dists, returns = [], [], []
    obs = env.reset()
    ep_return = 0.0
    while len(successes) < args.episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        ep_return += float(rewards[0])
        if dones[0]:
            info = infos[0]
            successes.append(info["success"])
            final_dists.append(info["distance"])
            returns.append(ep_return)
            ep_return = 0.0

    successes = np.array(successes)
    print(f"Episodes:           {len(successes)}")
    print(f"Success rate:       {successes.mean() * 100:.1f}%")
    print(f"Mean final dist:    {np.mean(final_dists) * 100:.2f} cm")
    print(f"Mean episode return:{np.mean(returns):8.2f}")
    env.close()


if __name__ == "__main__":
    main()
