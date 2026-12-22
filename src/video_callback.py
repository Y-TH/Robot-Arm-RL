"""
LearningVideoCallback - records a sped-up video of the arm improving during training.

Every `record_freq` timesteps it pauses, runs one episode with the policy as it is
at that moment, and captures frames. All the clips are written to a single mp4 at
the end, so you watch the arm go from flailing to reaching in a short video.

The recording env is separate from the training envs and renders offscreen, so this
works on a headless machine.
"""
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from arm_env import ReachHoldArmEnv


class LearningVideoCallback(BaseCallback):
    def __init__(
        self,
        out_path,
        vec_normalize,          # the training VecNormalize, for matching obs stats
        record_freq=50_000,     # how often to capture a clip (in total timesteps)
        episodes_per_clip=1,
        frame_skip=3,           # keep 1 of every N control steps -> speed-up
        size=(480, 360),
        fps=30,
        verbose=1,
    ):
        super().__init__(verbose)
        self.out_path = out_path
        self.vec_normalize = vec_normalize
        self.record_freq = record_freq
        self.episodes_per_clip = episodes_per_clip
        self.frame_skip = frame_skip
        self.width, self.height = size
        self.fps = fps
        self.frames = []
        self._next_record = 0
        self.env = None

    # ------------------------------------------------------------------ frames
    def _label(self, frame, timesteps, dist, success):
        """Burn the training progress onto the frame so the video is self-explaining."""
        import cv2  # imported here, not at module level, to keep it out of workers
        frame = np.ascontiguousarray(frame)
        bar = frame[:34].astype(np.float32) * 0.35
        frame[:34] = bar.astype(np.uint8)
        cv2.putText(frame, f"training steps: {timesteps:,}", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        color = (80, 255, 80) if success else (255, 255, 255)
        cv2.putText(frame, f"dist {dist * 100:5.1f} cm", (self.width - 150, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return frame

    def _record_clip(self):
        if self.env is None:
            self.env = ReachHoldArmEnv()

        for _ in range(self.episodes_per_clip):
            obs, _ = self.env.reset()
            dist, success, step = 0.0, False, 0
            while True:
                # Normalize the observation the same way the training envs do.
                norm_obs = self.vec_normalize.normalize_obs(obs[None, :])
                action, _ = self.model.predict(norm_obs, deterministic=True)
                obs, _, terminated, truncated, info = self.env.step(action[0])
                dist, success = info["distance"], info["success"]
                if step % self.frame_skip == 0 or terminated:
                    frame = self.env.render_frame(self.width, self.height)
                    self.frames.append(
                        self._label(frame, self.num_timesteps, dist, success)
                    )
                step += 1
                if terminated or truncated:
                    break
            # Hold the last frame briefly so each clip is readable.
            self.frames.extend([self.frames[-1]] * 8)

        if self.verbose:
            print(f"[video] clip recorded at {self.num_timesteps:,} steps "
                  f"({len(self.frames)} frames so far)")

    # ---------------------------------------------------------------- SB3 hooks
    def _on_step(self):
        if self.num_timesteps >= self._next_record:
            self._next_record = self.num_timesteps + self.record_freq
            self._record_clip()
        return True

    def _on_training_end(self):
        self._record_clip()  # final clip, showing the trained policy
        if self.env is not None:
            self.env.close()
            self.env = None
        if not self.frames:
            return
        import imageio

        os.makedirs(os.path.dirname(self.out_path) or ".", exist_ok=True)
        imageio.mimsave(self.out_path, self.frames, fps=self.fps, quality=7)
        seconds = len(self.frames) / self.fps
        print(f"\n[video] saved {self.out_path} "
              f"({len(self.frames)} frames, {seconds:.1f}s)")
