"""
Find what causes a crash (segmentation fault, hang, import error).

    python diagnose.py

Each check runs in its OWN process, so a segmentation fault in one does not stop
the rest. At the end you get a table saying which layer is the problem.
"""
import subprocess
import sys
import textwrap

CHECKS = [
    ("versions", """
        import sys, numpy, gymnasium, stable_baselines3, torch
        print("python", sys.version.split()[0])
        print("numpy", numpy.__version__)
        print("gymnasium", gymnasium.__version__)
        print("stable_baselines3", stable_baselines3.__version__)
        print("torch", torch.__version__)
        import pybullet
        print("pybullet imported ok")
    """),
    ("pybullet physics", """
        import pybullet as p, pybullet_data, numpy as np
        cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.loadURDF("plane.urdf", physicsClientId=cid)
        r = p.loadURDF("kuka_iiwa/model.urdf", [0,0,0], useFixedBase=True, physicsClientId=cid)
        for _ in range(100):
            p.stepSimulation(physicsClientId=cid)
        print("stepped 100 times, link state:", p.getLinkState(r, 6, physicsClientId=cid)[4])
        p.disconnect(physicsClientId=cid)
    """),
    ("environment episode", """
        from arm_env import ReachHoldArmEnv
        e = ReachHoldArmEnv(); obs, _ = e.reset(seed=0)
        for _ in range(50): obs, r, t, tr, info = e.step(e.action_space.sample())
        print("obs", obs.shape, "dist", round(info["distance"], 3))
        e.close()
    """),
    ("offscreen camera", """
        from arm_env import ReachHoldArmEnv
        e = ReachHoldArmEnv(); e.reset(seed=0)
        f = e.render_frame()
        print("frame", f.shape, f.dtype, "mean", round(float(f.mean()), 1))
        e.close()
    """),
    ("opencv + pybullet together", """
        from arm_env import ReachHoldArmEnv
        import cv2
        import numpy as np
        e = ReachHoldArmEnv(); e.reset(seed=0)
        f = np.ascontiguousarray(e.render_frame())
        cv2.putText(f, "test", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        print("cv2", cv2.__version__, "drew on frame ok")
        e.close()
    """),
    ("video encoding", """
        import numpy as np, imageio, tempfile, os
        frames = [np.full((120,160,3), i*8, np.uint8) for i in range(30)]
        path = os.path.join(tempfile.gettempdir(), "diag.mp4")
        imageio.mimsave(path, frames, fps=30, quality=7)
        print("wrote", path, os.path.getsize(path), "bytes")
        os.remove(path)
    """),
    ("PPO, 1 sim, no video", """
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from arm_env import ReachHoldArmEnv
        env = VecNormalize(make_vec_env(ReachHoldArmEnv, n_envs=1, vec_env_cls=DummyVecEnv))
        m = PPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu", verbose=0)
        m.learn(total_timesteps=128)
        print("trained 128 steps on one sim")
    """),
    ("PPO, 2 parallel sims", """
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
        from arm_env import ReachHoldArmEnv
        env = VecNormalize(make_vec_env(ReachHoldArmEnv, n_envs=2, vec_env_cls=SubprocVecEnv))
        m = PPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu", verbose=0)
        m.learn(total_timesteps=256)
        print("trained 256 steps on two parallel sims")
        env.close()
    """),
    ("PPO + video callback", """
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from arm_env import ReachHoldArmEnv
        from video_callback import LearningVideoCallback
        import tempfile, os
        env = VecNormalize(make_vec_env(ReachHoldArmEnv, n_envs=1, vec_env_cls=DummyVecEnv))
        out = os.path.join(tempfile.gettempdir(), "diag_learn.mp4")
        cb = LearningVideoCallback(out, env, record_freq=100, verbose=0)
        m = PPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu", verbose=0)
        m.learn(total_timesteps=128, callback=cb)
        print("video written:", os.path.exists(out))
        os.path.exists(out) and os.remove(out)
    """),
    ("tensorboard logging", """
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import DummyVecEnv
        from arm_env import ReachHoldArmEnv
        import tempfile, os
        env = make_vec_env(ReachHoldArmEnv, n_envs=1, vec_env_cls=DummyVecEnv)
        tb = os.path.join(tempfile.gettempdir(), "diag_tb")
        m = PPO("MlpPolicy", env, n_steps=64, batch_size=32, device="cpu",
                tensorboard_log=tb, verbose=0)
        m.learn(total_timesteps=128)
        print("tensorboard logging worked")
    """),
]


def run(name, code):
    try:
        r = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired:
        return "HANG", "took longer than 300s"

    out = (r.stdout or "").strip().splitlines()
    detail = out[-1] if out else ""
    if r.returncode == 0:
        return "OK", detail
    if r.returncode < 0:
        return "CRASH", f"killed by signal {-r.returncode} (native crash)"
    err = (r.stderr or "").strip().splitlines()
    last = next((l for l in reversed(err) if l.strip() and not l.startswith(" ")), "")
    return "FAIL", last[:150]


def main():
    print("Running checks, each in its own process.\n")
    results = []
    for name, code in CHECKS:
        print(f"  {name:<28} ... ", end="", flush=True)
        status, detail = run(name, code)
        print(status)
        if detail:
            print(f"      {detail}")
        results.append((name, status))

    print("\n" + "=" * 58)
    for name, status in results:
        print(f"{status:<6} {name}")
    print("=" * 58)

    bad = [n for n, s in results if s != "OK"]
    if not bad:
        print("\nEverything passed. Run: python train.py --video --n-envs 4")
    else:
        print(f"\nFirst problem: {bad[0]}")
        print("Send this table along and the cause can be narrowed down.")


if __name__ == "__main__":
    main()
