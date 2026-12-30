import math
import wave

import numpy as np


WHISPER_BASE = "openai/whisper-base"
VISION_BASE = "google/mobilenet_v2_1.0_224"
SCENE_LABELS = ("clear", "low_barrier", "blocked")
CAMERA_INTERVAL = 1.0
SAMPLE_RATE = 16000


class VisionError(RuntimeError):
    """A frame could not be acquired or did not yield a usable prediction."""


def _probability(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and 0 <= value <= 1)


def terrain_probabilities(scores):
    """Check the complete distribution before exposing it to the gate or PPO."""
    if not isinstance(scores, dict) or set(scores) != set(SCENE_LABELS):
        raise VisionError(f"Expected terrain scores for {SCENE_LABELS}")
    values = [scores[label] for label in SCENE_LABELS]
    if not all(map(_probability, values)) or not math.isclose(sum(values), 1.0, abs_tol=1e-4):
        raise VisionError("Invalid terrain probabilities")
    return np.array(values, dtype=np.float32)


def terrain_prediction(probabilities):
    index = int(np.argmax(probabilities))
    return SCENE_LABELS[index], float(probabilities[index])


def load_wav(path):
    try:
        with wave.open(str(path), "rb") as stream:
            if stream.getsampwidth() != 2 or stream.getframerate() != SAMPLE_RATE:
                raise ValueError("Use a 16 kHz, signed 16-bit PCM WAV")
            count = stream.getnframes()
            if not 0 < count <= SAMPLE_RATE * 15:
                raise ValueError("Use a WAV between 0 and 15 seconds long")
            frames = stream.readframes(count)
            channels = stream.getnchannels()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Invalid PCM WAV: {path}") from exc
    if len(frames) != count * channels * 2:
        raise ValueError(f"Truncated PCM WAV: {path}")
    samples = np.frombuffer(frames, dtype="<i2")
    return samples.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768


def record_audio(seconds=3, device=None):
    import sounddevice as sd

    try:
        return sd.rec(round(SAMPLE_RATE * seconds), samplerate=SAMPLE_RATE, channels=1,
                      dtype="float32", device=device, blocking=True).reshape(-1)
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Microphone recording failed: {exc}") from exc


class Speech:
    def __init__(self, checkpoint=WHISPER_BASE, offline=False):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.processor = WhisperProcessor.from_pretrained(checkpoint, local_files_only=offline)
        self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint, local_files_only=offline).eval()

    def transcribe(self, samples):
        import torch

        if not np.isfinite(samples).all():
            raise ValueError("Invalid microphone samples")
        if samples.size == 0 or np.sqrt(np.mean(np.square(samples))) < 0.003:
            return ""
        inputs = self.processor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                return_attention_mask=True)
        with torch.inference_mode():
            tokens = self.model.generate(input_features=inputs.input_features, attention_mask=inputs.attention_mask,
                                         language="en", task="transcribe", max_new_tokens=32)
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


class Vision:
    def __init__(self, checkpoint=VISION_BASE, offline=False):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.processor = AutoImageProcessor.from_pretrained(checkpoint, use_fast=False, local_files_only=offline)
        self.model = AutoModelForImageClassification.from_pretrained(checkpoint, local_files_only=offline).eval()
        self.labels = self.model.config.id2label
        if set(self.labels) != set(range(self.model.config.num_labels)):
            raise ValueError("Vision configuration has invalid class indices")
        self.terrain_model = self.model.config.num_labels == 3 and set(self.labels.values()) == set(SCENE_LABELS)

    def scores(self, frame):
        import torch

        inputs = self.processor(images=frame, return_tensors="pt")
        with torch.inference_mode():
            scores = self.model(**inputs).logits.softmax(-1)[0]
        return {label: float(scores[index]) for index, label in self.labels.items()}

    def classify(self, frame):
        scores = self.scores(frame)
        if self.terrain_model:
            return terrain_prediction(terrain_probabilities(scores))
        label = max(scores, key=scores.get)
        if not _probability(scores[label]):
            raise VisionError("Invalid image classification")
        return label, scores[label]


class VisionGate:
    def __init__(self, threshold=0.85):
        if not _probability(threshold) or threshold == 0:
            raise ValueError("Vision threshold must be greater than zero and at most one")
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.last_poll = 0.0
        self.next_sample = 0.0
        self.streak = 0
        self.stop_reason = None

    def poll(self, sim_time, classify):
        if self.stop_reason is not None:
            return None
        try:
            if not math.isfinite(sim_time) or sim_time < self.last_poll:
                raise ValueError("Invalid simulation clock. Reset the vision gate with the scene.")
            self.last_poll = sim_time
            if sim_time + 1e-8 < self.next_sample:
                return None
            self.next_sample = sim_time + CAMERA_INTERVAL
            label, score = classify()
            if not isinstance(label, str) or label not in SCENE_LABELS or not _probability(score):
                raise ValueError("Invalid terrain prediction")
            score = float(score)
        except Exception as exc:
            # Backend errors vary by camera and inference engine. Never resume
            # motion after a failed sample until the operator resets the gate.
            self.stop_reason = "vision_error"
            return {"error": str(exc)}
        self.streak = self.streak + 1 if label == "blocked" and score >= self.threshold else 0
        if self.streak >= 2:
            self.stop_reason = "vision_stopped"
        return {"label": label, "score": round(score, 4)}
