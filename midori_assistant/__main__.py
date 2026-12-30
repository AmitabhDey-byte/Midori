import argparse
from contextlib import closing
from pathlib import Path
import json
from queue import Empty, Queue
from threading import Thread
from time import monotonic, sleep

import torch

from .arena import Arena
from .intents import parse_command
from .perception import Speech, Vision, VisionGate, WHISPER_BASE, VISION_BASE, load_wav, record_audio
from .simulation import POLICIES, ROOT, Simulation


def read_console(commands):
    while True:
        try:
            commands.put(input("midori> "))
        except EOFError:
            commands.put(None)
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description="Voice, vision and PPO skills in the Midori simulator")
    parser.add_argument("--scene", choices=("arena", "course"), default="arena")
    parser.add_argument("--map", type=Path, help="Arena JSON with checkpoints and rectangular walls")
    parser.add_argument("--plot", type=Path, help="Save the actual arena path to a new PNG after a command batch")
    parser.add_argument("--front-recovery", action="store_true", help="Try a high step after stalling at a low barrier")
    parser.add_argument("--obstacles", type=int, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--command", action="append", help="Run commands sequentially, then exit")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--speech-model", default=WHISPER_BASE)
    parser.add_argument("--vision-model", default=VISION_BASE)
    parser.add_argument("--vision-gate", action="store_true")
    parser.add_argument("--vision-threshold", type=float, default=0.85)
    parser.add_argument("--course-vision-policy", action="store_true",
                        help="Feed the fine-tuned camera model's scores to a camera-conditioned PPO checkpoint")
    parser.add_argument("--height", type=float, default=0.025, help="Course obstacle height cap in metres")
    parser.add_argument("--mic-device", type=int)
    parser.add_argument("--listen-seconds", type=float, default=3)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "mujoco/logs/assistant")
    for skill, path in POLICIES.items():
        parser.add_argument(f"--{skill}-policy", type=Path, default=path)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.map and args.scene != "arena":
        parser.error("--map requires --scene arena")
    if args.plot and (args.scene != "arena" or not args.command
                      or args.plot.suffix.lower() != ".png" or args.plot.exists()):
        parser.error("--plot needs an arena command batch and a new .png path")
    if not (0.5 <= args.listen_seconds <= 10):
        parser.error("--listen-seconds must be between 0.5 and 10")
    if args.scene != "course" and (args.obstacles is not None or args.vision_gate or args.course_vision_policy
                                   or args.front_recovery):
        parser.error("Course options require --scene course")
    if not 0.015 <= args.height <= 0.08:
        parser.error("--height must be between 0.015 and 0.08 metres")
    if not 0 < args.vision_threshold <= 1:
        parser.error("--vision-threshold must be greater than zero and at most one")
    torch.set_num_threads(2)
    vision = None
    if args.vision_gate or args.course_vision_policy:
        from .camera_course import load_terrain_vision

        try:
            if args.vision_model == VISION_BASE:
                parser.error("Provide --vision-model with a fine-tuned Midori terrain model")
            if args.course_vision_policy:
                vision = load_terrain_vision(args.vision_model)
            else:
                vision = Vision(args.vision_model, args.offline)
                if not vision.terrain_model:
                    raise ValueError("--vision-gate requires a vision checkpoint with Midori's three scene labels")
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    checkpoints = {skill: getattr(args, f"{skill}_policy") for skill in POLICIES}
    try:
        arena = Arena.load(args.map) if args.map else None
        args.log_dir.mkdir(parents=True, exist_ok=True)
        sim = Simulation(args.scene, args.headless, args.seed, checkpoints, args.obstacles,
                         course_vision=vision if args.course_vision_policy else None, height=args.height,
                         arena=arena, front_recovery=args.front_recovery)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    with closing(sim):
        return run(args, sim, vision)


def run(args, sim, vision):
    speech = None
    trace = None
    if args.plot:
        from .trace import Trace

        trace = Trace(sim.arena)
    gate = VisionGate(args.vision_threshold) if args.vision_gate else None
    commands = Queue()
    batch = iter(args.command) if args.command else None
    if batch is None:
        print("Commands: go to A/B/C/D, wave, look, cross, forward, backward, turn left/right, stop, mic, wav <path>, reset, quit")
        if args.scene == "arena":
            print("Arena checkpoints:", sim.arena.goals)
        Thread(target=read_console, args=(commands,), daemon=True).start()
    failures = 0
    input_closed = False
    with (args.log_dir / "events.jsonl").open("a", encoding="utf-8") as log:
        def event(kind, **values):
            print(kind, values, flush=True)
            log.write(json.dumps(dict(event=kind, scene=args.scene, seed=args.seed,
                                      sim_seconds=round(sim.env.data.time, 3), **values)) + "\n")
            log.flush()

        try:
            event("session", map=str(args.map) if args.map else None, recovery=args.front_recovery,
                  vision_gate=args.vision_gate, course_vision=args.course_vision_policy)
            while sim.is_open():
                started = monotonic()
                command = None
                if batch is not None and sim.active is None:
                    command = next(batch, None)
                    input_closed = command is None
                elif batch is None and not input_closed:
                    try:
                        command = commands.get_nowait()
                        input_closed = command is None
                    except Empty:
                        pass
                if input_closed and sim.active is None:
                    break
                if command is not None:
                    text = command.strip()
                    admin = text.lower()
                    try:
                        if admin == "quit":
                            break
                        if admin == "reset":
                            sim.reset()
                            if gate is not None:
                                gate.reset()
                            event("reset")
                            continue
                        source = "text"
                        if admin == "mic" or admin.startswith("wav "):
                            sim.stop()
                            source = "microphone" if admin == "mic" else "wav"
                            if speech is None:
                                speech = Speech(args.speech_model, args.offline)
                            if source == "microphone":
                                print(f"Listening for {args.listen_seconds:g} seconds...", flush=True)
                                samples = record_audio(args.listen_seconds, args.mic_device)
                            else:
                                samples = load_wav(text[4:].strip().strip('"'))
                            text = speech.transcribe(samples)
                        intent = parse_command(text)
                        event("input", source=source, text=text, intent=intent)
                        if intent == "unknown":
                            raise ValueError("Command not recognized")
                        if intent == "stop":
                            sim.stop()
                            event("stopped")
                        elif intent == "look":
                            if vision is None:
                                vision = Vision(args.vision_model, args.offline)
                            label, score = vision.classify(sim.capture())
                            event("vision", label=label, score=round(score, 4),
                                  labels="midori_terrain" if vision.terrain_model else "imagenet")
                        else:
                            if intent == "cross" and gate is not None and gate.stop_reason is not None:
                                raise ValueError("Vision stopped this run. Inspect the scene and type reset to restart.")
                            sim.start(intent)
                            if trace is not None:
                                trace.start(intent, sim.position)
                            event("started", intent=intent, route=sim.route, position=sim.position)
                    except (ImportError, OSError, ValueError, RuntimeError) as exc:
                        sim.stop()
                        event("command_error", error=str(exc))
                        failures += 1
                        if batch is not None:
                            break
                if sim.active is None:
                    sim.env.render()
                    if batch is None:
                        sleep(0.03)
                    continue
                active = sim.active
                if gate is not None and active == "cross":
                    classify = sim.env.classify_latest if args.course_vision_policy else lambda: vision.classify(sim.capture())
                    reading = gate.poll(sim.env.data.time, classify)
                    if gate.stop_reason is not None:
                        sim.stop()
                        event(gate.stop_reason, **reading)
                        failures += 1
                        if batch is not None:
                            break
                        continue
                    if reading is not None:
                        event("vision_sample", **reading)
                try:
                    dt, _, done, info = sim.step()
                except (OSError, ValueError, RuntimeError) as exc:
                    sim.stop()
                    event("skill_error", intent=active, error=str(exc))
                    failures += 1
                    if batch is not None:
                        break
                    continue
                if trace is not None:
                    trace.sample(sim.position, info, done)
                if "waypoint" in info:
                    event("waypoint", target=info["waypoint"], position=sim.position)
                if done:
                    success = bool(info["is_success"] and not info["is_fallen"])
                    failures += not success
                    metrics = {key: info[key] for key in ("completed_obstacles", "obstacles", "wave_amplitude_deg",
                                                          "goal_distance_m", "elapsed_seconds", "episode_seconds",
                                                          "reason", "front_recoveries", "total_recoveries") if key in info}
                    event("finished", intent=active, success=success, fallen=bool(info["is_fallen"]),
                          position=sim.position, **metrics)
                    if not success and batch is not None:
                        break
                if not args.fast:
                    sleep(max(0.0, dt - (monotonic() - started)))
            else:
                if batch is not None:
                    event("interrupted", reason="viewer_closed")
                    return 1
        except KeyboardInterrupt:
            sim.stop()
            event("interrupted", reason="keyboard")
            return 130
        finally:
            if trace is not None and trace.legs:
                trace.save(args.plot)
    return int(bool(batch is not None and failures))


if __name__ == "__main__":
    raise SystemExit(main())
