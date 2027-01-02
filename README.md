# Midori

Midori is a simulated 12-servo quadruped. It can navigate around mapped walls,
wave with its front-left leg and cross low barriers. A learned controller picks
movement commands and a four-beat crawl converts them into joint targets.
All three motion policies run locally on CPU.

![Simulated chassis path around two walls, with timings for four checkpoints, a wave and the return to A](examples/patrol.png)

## Run a patrol

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/).
This run uses the bundled checkpoints. It needs no microphone, camera model,
GPU or training data.

```powershell
uv sync --locked
uv run --locked python -m midori_assistant --map examples/patrol.json --headless --fast --offline --command "go to A" --command wave --command "go to B" --command "go to C" --command "go to D" --command "go to A" --plot mujoco/logs/patrol.png
```

The plot records the simulated chassis position at each policy decision,
including the lateral motion of the crawl. A grounded foot must touch the
target and the robot must remain supported nearby. Its centre can stop a
short distance from the marker. Use a fresh plot filename on each run.

For interactive control, open the viewer and type `go to Alpha`, `wave`,
`go to Bravo`, `stop`, `reset` or `quit` in the terminal.

```powershell
uv run --locked python -m midori_assistant --map examples/patrol.json
```

Edit [the map](examples/patrol.json) to change the checkpoints and walls.
The planner uses known geometry and simulated position. It cannot discover
unmapped obstacles. See the [assistant guide](midori_assistant/README.md)
for coordinates, commands, logs and optional speech and camera setup.

## Cross a course

```powershell
uv run --locked python -m midori_assistant --scene course --seed 32000 --obstacles 3 --command cross
```

Add `--headless --fast` for a faster run without the viewer. The optional
`--front-recovery` maneuver helps when the front feet stall at low barriers.
On 20 fresh simulated courses with 1.5–2.5 cm barriers it raised completions
from 12 to 18 with no falls. Two courses still timed out, including one the
original policy completed. [Review the paired results](training/README.md#low-barrier-recovery-benchmark).

## Develop and test

| Task | Command |
| --- | --- |
| Manual controls and episode recording | `uv run --locked python mujoco/control_test.py` |
| Single simulated camera frame | `uv run --locked python mujoco/camera.py` |
| Compare the separate 10M locomotion model with its teacher | `uv run --locked python training/evaluate_policy.py --command backward` |
| Run headless regression tests | `uv run --locked python -m unittest discover -s training -v` |
| Enable voice and image classification | `uv run --locked --extra perception python -m midori_assistant` |

The [simulator guide](mujoco/README.md) explains the gait, camera and dataset
schema. The [training guide](training/README.md) covers PPO, the separate
10M imitation model and evaluation. Local recordings, model exports and
intermediate checkpoints stay outside Git.

The [technical interview guide](docs/INTERVIEW_GUIDE.md) collects the model
sizes, data, equations, reward-hacking experiments and common interview
questions. The current reward audit and its reproducible commands are in the
[training guide](training/README.md#reward-and-evaluation-audit).

**Hardware status** — The MuJoCo model uses estimated masses, joint pivots
and actuator parameters. The project does not drive physical servos. The
[measurement checklist](mujoco/robot_spec.md) describes the calibration
needed before building the phone-to-ESP32 interface.
