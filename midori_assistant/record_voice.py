import argparse
import json
from pathlib import Path
from uuid import uuid4
import wave

import numpy as np

from .intents import parse_command
from .perception import SAMPLE_RATE, record_audio


def main():
    parser = argparse.ArgumentParser(description="Record a labeled command or background utterance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    if not 0.5 <= args.seconds <= 15 or not args.group.strip() or not args.text.strip():
        parser.error("Provide a group, transcript and a duration between 0.5 and 15 seconds")
    intent = parse_command(args.text)
    input(f"Press Enter, then speak {args.text!r} ({intent}). ")
    samples = record_audio(args.seconds, args.device)
    if np.sqrt(np.mean(np.square(samples))) < 0.003:
        parser.error("The recording was too quiet. Check the microphone and try again.")
    relative = Path("audio") / f"{uuid4().hex}.wav"
    path = args.output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    row = {"path": relative.as_posix(), "text": args.text, "intent": intent, "group": args.group}
    with (args.output / "voice.jsonl").open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(row) + "\n")
    print("Saved", path, intent)


if __name__ == "__main__":
    main()
