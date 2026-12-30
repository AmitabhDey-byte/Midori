# Midori voice, vision and control

## Run the simulator

Run from the repository root in PowerShell. Omit `--extra perception` for a
motion-only installation. The optional packages support `mic`, `wav` and `look`.

```powershell
uv sync --locked --extra perception
.venv/Scripts/python.exe -m midori_assistant
```

The viewer shows the robot. Enter commands in the terminal. In the arena, try
`go to A`, `wave`, then `go to B`. The four named destinations are fixed world
positions. The viewer's puck marks the selected destination. A wave begins from
the current pose after a short settling period. The navigation and wave policies
share the same physics state. Try `forward`, `backward`, `turn left`, or
`turn right` for three-second scripted motion commands. `stop` cancels the active
task and pauses simulation time. `reset` explicitly restarts the scene.

## Navigate a mapped arena

Pass `--map examples/patrol.json` to use the [two-wall example](../examples/patrol.json).
The arena is 3 m square, with the robot starting at (0, 0), facing +X.
Positive Y is to its left. All dimensions are in metres.

- `goals` maps one or more names A–D to `[x, y]`. Each coordinate must be
  within ±1.2 m and each goal at least 0.25 m from the origin.
- `walls` contains up to 32 axis-aligned boxes defined by
  `[centre_x, centre_y, full_width_x, full_depth_y]`. The simulator gives
  them a height of 0.20 m. Each wall must fit inside the arena.
- The planner expands walls by 0.27 m for the legs, links visible corners
  with extra turning room and chooses the shortest route on that graph.
  It rejects routes with no clear path. A narrow gap may be unusable.
- The navigation policy follows segments of up to 1.15 m with a 60-second
  budget per segment. The yellow marker shows the current steering target.
  The robot must have a clear line to the next target before advancing.
  Only the last target uses the grounded arrival test. Entering the 0.20 m
  wall margin at a decision check stops the run until reset.

Repeat `--command` to queue a mission. A failed command or skill ends the
batch with a nonzero exit code. In a batch, `--command stop` waits for the
preceding task. Use interactive mode to interrupt an active task.
For arena batches, `--plot PATH.png` writes the sampled chassis path to a
new file. Event logs include planned segments, waypoint transitions,
positions and timings. `elapsed_seconds` spans the entire command and
`episode_seconds` describes the last underlying policy episode.

## Voice and camera

Enter `mic`, wait for “Listening”, then say “Midori, go to Alpha”, “Wave hello”,
“Look ahead”, or “Stop”. Use Alpha, Bravo, Charlie and Delta for more distinct
checkpoint names. The mic records three seconds by default. If your default
mic fails, list devices with `.venv/Scripts/python.exe -m sounddevice` and pass
`--mic-device INDEX`. `wav PATH` accepts a signed 16-bit PCM WAV at 16 kHz, up to
15 seconds, including stereo WAVs. Listening or loading a recording cancels
active motion. Typed `stop` is handled at the next control decision.
Unrecognized speech cannot start a task.

Enter `look` to classify a live frame from the robot's front camera. The base
vision model reports an ImageNet label and score. The fine-tuned model reports
Midori's three scene labels. The first use downloads the public weights for
[Whisper Base](https://huggingface.co/openai/whisper-base) or
[MobileNetV2](https://huggingface.co/google/mobilenet_v2_1.0_224). Use `--offline`
after downloading, or pass local model folders. If Windows reports an invalid
`REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` path, set a valid CA bundle in that
PowerShell session:

```powershell
$env:REQUESTS_CA_BUNDLE = & .venv/Scripts/python.exe -c "import certifi; print(certifi.where())"
```

## Obstacle course

Run the verified three-barrier scenario in its course scene.

```powershell
.venv/Scripts/python.exe -m midori_assistant --scene course --seed 32000 --obstacles 3 --command cross
```

Omit `--command cross` to start it interactively with speech or text. `cross`
operates in the course scene. Its PPO policy takes the existing MuJoCo state
and chooses forward, left or right and a foot clearance. Idle time is paused
between commands. Logs record source, transcript, intent, model scores,
completion and task metrics in `mujoco/logs/assistant/events.jsonl`.
Add `--front-recovery` for bounded high steps at stalled low barriers.
See [paired simulations](../training/README.md#low-barrier-recovery-benchmark)
for the observed benefits and timeouts.

## Fine-tune on Kaggle

1. Generate the images with `.venv/Scripts/python.exe -m midori_assistant.collect_vision --output multimodal_data/vision_new --scenes 180`.
   Upload the folder as a private dataset so Kaggle exposes `vision.jsonl` and its referenced `images/` files.
2. Import `training/kaggle_multimodal.ipynb`, attach the dataset, enable Internet
   and select a GPU. The notebook uses one GPU. Run all cells. Set the manifest
   path in the settings cell only if Kaggle exposes multiple matching manifests.
3. For the first run keep `TRAIN_VOICE = False`. Add recorded commands and
   independent speakers before enabling voice fine-tuning. Keep `TRAIN_VISION`
   enabled for a joint run, or turn it off for a voice-only run.
4. Download the resulting `midori-perception` output, including metrics and
   group splits. Copy its `vision` and optional `whisper` model folders into
   `midori_models/` at the project root.

The generated camera set contains 540 RGB images from 180 groups. Each group
contains a clear view, a 1.5–2.5 cm barrier and a taller blocked case. Camera
approach, lighting, floor shade and barrier colors vary. The labels apply to
this task and camera view. Collect real labeled frames at the physical
camera's height, including angles, clutter, lighting changes and difficult
blocked examples, before testing on hardware. A row in `vision.jsonl` is:

```json
{"path":"images/run01_frame0001.png","label":"low_barrier","group":"run01"}
```

Keep all frames from one recording or setup in the same group. The notebook
holds out whole groups before fitting. It reports accuracy, recall for every
label, its confusion matrix and false/missed blocked predictions at the
runtime threshold of 0.85. Export the whole model directory including the
image processor configuration.

For speech, record short actual utterances, accents, background speech, and
commands in noisy settings. Store the actual words, including non-commands.
Use one group per speaker when measuring generalization to new speakers. Use
at least six independent groups for the notebook split, with preferably many
more speakers and examples of each intent. Include benign unknown phrases to
measure false command acceptance. The recorder writes the WAV and manifest
row automatically:

```powershell
.venv/Scripts/python.exe -m midori_assistant.record_voice --output multimodal_data/voice --group speaker01 --text "Midori, go to Alpha"
```

```json
{"path":"audio/001.wav","text":"Midori, go to Alpha","intent":"go_a","group":"speaker01"}
```

Voice uses `go_a` through `go_d`, `wave`, `look`, `cross`, `stop`, `forward`,
`backward`, `left`, `right`, and `unknown`. See `intents.py` for the exact
phrasing. For unfamiliar paraphrases, add matching aliases to the router and
its notebook copy before labeling them as commands. Use recordings from
people who have consented to the intended dataset use. Whisper's encoder
stays frozen during fine-tuning. Compare held-out word error rate, command
accuracy and false accepts against the starting Whisper checkpoint.

## Use the fine-tuned models

```powershell
.venv/Scripts/python.exe -m midori_assistant --vision-model midori_models/vision --speech-model midori_models/whisper --offline
```

Omit `--speech-model` to keep Whisper Base. After inspecting the vision metrics,
try `--scene course --vision-model midori_models/vision --vision-gate`. During
`cross`, the gate polls once per simulated second. Two consecutive
`blocked` results at 0.85 or higher cancel movement. An inference failure or
invalid prediction also stops the run. A vision stop stays active until
`reset`. Use `--vision-threshold` to match the threshold tested in the benchmark.

## Evaluate after Kaggle

Run this with the exported vision model:

```powershell
.venv/Scripts/python.exe -m midori_assistant.evaluate_vision --vision-model midori_models/vision --output mujoco/logs/assistant/vision_benchmark.json
```

Each seed is run with the original course and a version with a tall first barrier.
Both variants run with the existing PPO checkpoint, with and without the vision
gate. Check passable-course completions, false stops, stops before physical
contact, blocked-barrier contacts and sensor errors. A stall, timeout, fall or
sensor error does not count as detecting a blocked route. For a quick check
use `--episodes 1`, then run the default 20 seeds for a broader comparison.
The report records model hashes and per-episode results.

## Continue PPO with camera input

After evaluating the export, run the training command below. Add `--eval-only`
to check loading and evaluation without updating any policy weights.

```powershell
.venv/Scripts/python.exe training/refine_ppo.py --skill course --checkpoint training/terrain_curriculum_20261128/course_low/best_model.zip --vision-model midori_models/vision --output training/course_camera_ppo --height 0.025 --timesteps 60000 --val-seed 85000 --test-seed 86000
```

The frozen camera model adds three class probabilities and the age of the
most recent prediction to the existing 63 observations. It samples once per
simulated second. The warm start sets the new input weights to zero, which
preserves the starting action probabilities and value estimates. PPO then
updates the policy on the existing climb rewards and grounded completion
rules. The vision gate is evaluated separately, so stopping early cannot
earn a successful crossing. Runtime inference uses the same observation
layout. Keep the vision export with the PPO checkpoint.

```powershell
.venv/Scripts/python.exe -m midori_assistant --scene course --course-vision-policy --course-policy training/course_camera_ppo/best_model.zip --vision-model midori_models/vision --offline
```

Use `--candidate training/course_camera_ppo/best_model.zip` with the benchmark
to compare the trained camera policy plus gate against the original policy and
the original policy plus gate. Give each benchmark and PPO run a new output
path.

The runtime and evaluation commands target MuJoCo. Physical deployment
requires the ESP32 firmware interface, the calibrated servo map and validation
with the assembled robot and its camera.
