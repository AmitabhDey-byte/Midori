import hashlib
from pathlib import Path

from gymnasium.spaces import Box
import numpy as np

from .perception import (
    CAMERA_INTERVAL, SCENE_LABELS, Vision, VisionError, terrain_prediction, terrain_probabilities,
)
from .simulation import RobotCamera
from terrain_env import MidoriTerrainEnv


OBSERVATION_FIELDS = (*SCENE_LABELS, "camera_age_fraction")


def load_terrain_vision(folder):
    path = Path(folder)
    if not path.is_dir():
        raise ValueError(f"Expected an exported Kaggle vision directory: {path}")
    model = Vision(str(path.resolve()), offline=True)
    if not model.terrain_model:
        raise ValueError(f"Vision config must define the labels {SCENE_LABELS}")
    return model


def vision_files(folder):
    hashes = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".bin"}:
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


class CameraCourseEnv(MidoriTerrainEnv):
    def __init__(self, vision, **kwargs):
        super().__init__(course=True, **kwargs)
        self.vision = vision
        self.camera = None
        self.sample_time = None
        self.observation_space = Box(
            np.concatenate((self.observation_space.low, np.zeros(4, dtype=np.float32))),
            np.concatenate((self.observation_space.high, np.ones(4, dtype=np.float32))),
            dtype=np.float32,
        )

    def capture(self):
        if self.camera is None:
            self.camera = RobotCamera(self.model)
        return self.camera.capture(self.data)

    def _observe_camera(self, obs):
        now = float(self.data.time)
        if self.sample_time is None or now + 1e-8 >= self.sample_time + CAMERA_INTERVAL:
            self.sample_time = None
            try:
                scores = self.vision.scores(self.capture())
            except Exception as exc:
                raise VisionError(f"Camera inference failed: {exc}") from exc
            self.camera_scores = terrain_probabilities(scores)
            self.sample_time = now
        age = np.float32(np.clip((now - self.sample_time) / CAMERA_INTERVAL, 0, 1))
        return np.concatenate((obs, self.camera_scores, [age]))

    def classify_latest(self):
        """Let the gate and policy use the same sample without a second inference."""
        if self.sample_time is None or not 0 <= self.data.time - self.sample_time < CAMERA_INTERVAL:
            raise VisionError("No current terrain prediction")
        return terrain_prediction(self.camera_scores)

    def reset(self, **kwargs):
        self.sample_time = None
        obs, info = super().reset(**kwargs)
        return self._observe_camera(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return self._observe_camera(obs), reward, terminated, truncated, info

    def close(self):
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        super().close()
