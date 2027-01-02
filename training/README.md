# Midori locomotion training

## Reward and evaluation audit

The current refined wave uses `bounded_gesture_v2`. Positive tracking credit
is capped at 10 over its eight-second horizon and requires an airborne waving
foot, two support contacts and closeness to the reference. Contact, loss of
support, tilt and action changes cost reward. A completed gesture earns 25 and
a failed gesture earns -25. A finite-horizon gesture terminates the episode
with its final score instead of asking PPO to bootstrap a continuation value.
The maximum dense credit is smaller than the failure cost even with the
existing discount of 0.99. The old policy weights can still be played because
the observation and action layouts are unchanged.

On the same 20 scenes (seeds 94000–94019), the saved policy completed every
gesture with both reward versions. Fixed-action baselines failed every run.

| Controller | Successful waves | Previous mean return | Current mean return |
| --- | ---: | ---: | ---: |
| Trained wave PPO | 20/20 | 177.73 | 31.20 |
| Zero action | 0/20 | 108.52 | -23.52 |
| Fixed raised-leg target | 0/20 | 91.86 | -34.21 |

These returns describe different reward scales. The result demonstrates that
the new reward separates valid gestures from unsuccessful stationary behavior.
The [previous scoring](wave_reward_legacy_comparison.json) and
[current scoring](wave_reward_audit.json) used the same checkpoint and scene
seeds. No policy weights were updated in these comparisons.

Climbing and course scoring now include the hip collision mounts in full-body
clearance, latch transient chassis/barrier contact across the 100 physics
substeps of a course decision and reject attempts to step a finished course
again. Their versions are `stable_completion_v2` and
`obstacle_course_steering_v3`. A repeated [20-course regression](course_v3_regression.json)
preserved the 12/20 original and 18/20 recovery completion counts at seeds
93000–93019, with no falls. The optional high-step crawl can still complete a
crossing after meeting the physical stability criteria.

The evaluator sums reward components, checks that they equal the returned
reward and flags failures that outrank completed tasks. New checkpoint selection
prioritizes completion, then fewer falls, then fewer boundary exits and finally
mean return. Equal seeds and the same reward version are essential for comparison.

The [navigation](navigation_reward_audit.json) and
[course](course_reward_audit.json) reports include deliberately simple
baselines on seeds 94000–94007. The learned policies completed 7/8 navigation
tasks and 8/8 courses with recovery. Fixed forward commands reached 1/8
navigation goals, while the course always-high-clearance baseline completed
6/8. Partial course progress can still earn positive reward. The audit treats
this as a diagnostic and checks whether it outranks successful episodes.

At the saved discount of 0.99, the course audit found ten discounted
failure/success ranking inversions across the 32 rollouts, despite zero raw
return inversions. Rescoring those exact trajectories at 0.9995 removed all
ten. Use `--compare-gamma 0.9995` with the audit and `--gamma 0.9995` with
a new refinement run. The comparison changes scoring of the same trajectories,
so it does not demonstrate that a newly trained policy is better. Test a new
candidate on held-out courses before promoting it.

~~~powershell
uv run --locked python training/audit_rewards.py --skill wave --seed 94000 --episodes 20 --output mujoco/logs/wave_audit.json
uv run --locked python training/audit_rewards.py --skill course --seed 94000 --episodes 8 --compare-gamma 0.9995 --output mujoco/logs/course_audit.json
~~~

See the [technical interview guide](../docs/INTERVIEW_GUIDE.md) for the model
parameter counts, equations, reward design and experimental limitations.

## Low-barrier recovery benchmark

A quadruped can get both front feet stuck at a barrier before the existing
rear-leg recovery has a chance to work. Set `front_recovery=True` on
`MidoriTerrainEnv(course=True, max_obstacle_height_m=0.025)` to try a
2.4-second high-step crawl after six seconds without 2 cm of new forward
progress. It starts only near a barrier up to 2.5 cm high, with the chassis
upright, facing forward and away from the corridor edges. It makes at most
three attempts per barrier. The default stays off for historical comparisons.

I ran the same deterministic course checkpoint with and without this controller
on each seed. The timed runs include failures. The checkpoint, physics,
completion rules and timeout budget are the same within each pair.

| Seeds and per-episode data | Original | Recovery | Mean seconds before / after |
| --- | ---: | ---: | ---: |
| [52000–52019](recovery_evaluation.json) | 18/20 | 20/20 | 70.53 / 66.98 |
| [92000–92019](recovery_generalization.json) | 14/20 | 19/20 | 89.40 / 73.94 |
| [93000–93019](recovery_holdout.json) | 12/20 | 18/20 | 96.07 / 77.08 |

The first two sets were used to compare stall thresholds. The third set was
run after selecting six seconds. Across all 60 simulated courses, recovery
resolved 15 failures and introduced two timeouts on seeds 92000 and 93000.
Neither controller fell. The three remaining failures with recovery were
timeouts. These measurements use the 1.5–2.5 cm curriculum and simulator
state. They do not measure camera or physical robot performance.

Reproduce a row with a new output filename and its first seed.

```powershell
uv run --locked python training/benchmark_recovery.py --seed 93000 --episodes 20 --output mujoco/logs/recovery_93000.json
```

## Randomized terrain curriculum

`mujoco/terrain_env.py` builds an extended course from the original MJCF in a
temporary file; the original arena and robot XML remain unchanged. The generated
model uses the original gravity, actuators, meshes and collision physics.

The `terrain` task has one obstacle with variable approach distance, height and
width. The `course` task samples one, two or three barriers with probabilities
25%, 40% and 35%, respectively. This retains simpler cases during harder training.
The first obstacle is 0.40–0.62 m along world X; subsequent spacing is 0.75–1.05 m.
Single-obstacle widths are 3–6 cm; course widths are 3–7 cm. Heights range from
1.5 cm to `--height`. Floor and obstacle sliding-friction coefficients are scaled
together by 0.75–1.20 per episode. Start X/Y vary by up to 4/2.5 cm and initial
heading by up to one degree. The lateral boundary remains +/-50 cm, inside the
barriers' width, preventing success by walking around their ends.

Each barrier requires the stable, grounded crossing checks described below.
An intermediate crossing earns 12 and advances the active obstacle without
resetting robot position, velocity, simulation time or gait. All obstacles remain
in the physical scene. Only clearing the entire course counts as episode success
and earns the final completion bonus of 40. Landing/progress rewards reset only
when advancing to a new obstacle. Each obstacle has a 120-second timeout; the
whole course allows 120 seconds times its obstacle count. The active target
marker indicates the landing area after the current obstacle.

The single-obstacle task retains four foot-clearance actions. The course task
has twelve actions: four clearances each for forward, turn left and turn right.
The learned policy can correct its heading between obstacles; a command switch
costs 0.005. Both tasks use the existing gait and rear-leg recovery. They are
not vision or arbitrary 12-joint policies.
The 63 observations retain checkpoint compatibility and include current obstacle
height and relative position, but not width, future barriers, friction or recovery
timers. These are partially observed variations; stairs, ramps and mazes are
not covered by this experiment.

On transfer from four to twelve actions, actor/critic hidden weights and the
value head are preserved. The four clearance output rows are copied into each
command group; the two new turn groups start with a logit bias of -3. This
preserves the old deterministic forward choice while allowing turn exploration.
The expanded model starts with fresh optimizer state. A checkpoint already
using twelve actions resumes normally. The runner rejects other action/observation
shape mismatches. This does not alter the supervised 10M Transformer.

`initialize_course_policy.py` provides a second initialization using both saved
skills. It places the climbing and navigation actors side by side in a standard
two-layer, 256-wide Tanh actor and preserves the climbing critic (128/128).
For each command/clearance combination, the initial logit is the sum of the
climbing clearance logit and navigation command logit. Navigation's forward,
left and right outputs map to the three command groups; stop/backward outputs
are excluded. This is equivalent to multiplying the two action distributions
and renormalizing over the twelve allowed combinations. Equality of action
probabilities and critic values is checked on twenty simulated observations.
The resulting policy has 110,093 trainable parameters and uses ordinary SB3
PPO layers, so playback does not require a custom network class. PPO can update
all its weights jointly. The two source hashes and initialization metadata are
saved alongside `steering_initial.zip`; its PPO continuation is in
`steering_transfer/`. This initialization reuses learned steering, instead of
relying entirely on exploration to discover the newly added turn actions.

`course_low/` uses the same multi-obstacle task with a 2.5 cm height ceiling.
This is a separate curriculum level, not evidence of solving the 4 cm course.
Its validation/test seeds start at 32000/52000; the 4 cm experiments use
31000/51000. Each level must be evaluated at its own height. The original
single-obstacle regression uses a separate seed range starting at 61000.

The first 60,160-decision terrain stage improved held-out single-obstacle
completion from 10/20 to 11/20 under the wider randomization. Both its selected
policy and the preceding climbing policy scored 16/20 on the separate original
3 cm regression. The first 120,064-decision course experiment (`stage2`) failed
to improve the starting policy's 2/20 held-out complete-course success rate;
its selected checkpoint therefore remains the starting candidate. This run is
retained as an unsuccessful experiment, not promoted as an improvement.

The lower-height course run completed 60,160 additional decisions and selected
its 30,000-decision checkpoint (185,000 in its inherited timestep counter).
On twenty held-out courses with heights of 1.5–2.5 cm, the original climbing
policy completed 8/20, the combined steering/climbing initialization completed
10/20, and the selected PPO policy completed **18/20**, with no falls or corridor
exits. Both remaining failures were timeouts before the first barrier. Mean
episode duration, including failures, fell from 116.42 to 70.53 simulated
seconds versus the combined initialization. The selected checkpoint scored
9/10 on validation; the final checkpoint scored 8/10 and was not selected.

The recommended checkpoint for this level is
`terrain_curriculum_20261128/course_low/best_model.zip`. A rendered continuous
three-barrier validation rollout (seed 32000) completed in 128.8 simulated
seconds; its frames and metadata are `course_low/course_preview.png` and
`course_low/preview.json`. This demonstration is a successful validation case;
the held-out result includes all twenty test cases, including failures.

The 4 cm steering-transfer run completed 120,064 additional decisions. Its
selected policy completed 6/20 held-out courses versus 3/20 for its combined
initialization, with no falls. This is an improvement but is not reliable
completion of the taller course. Across all four training experiments,
360,448 additional decisions were executed. Counts are summed across separate
runs, not presented as a single policy's training history. Machine-readable
aggregate results are in `terrain_curriculum_20261128/results.json`. Git contains
selected checkpoints, per-episode comparisons, run manifests and validation
records. Intermediate weights, local source snapshots and monitors stay in
the original training directories.

| Experiment | Additional decisions | Before / after held-out successes |
| --- | ---: | ---: |
| Randomized single obstacle, 1.5–3.5 cm | 60,160 | 10/20 → 11/20 |
| Course with newly introduced steering, 1.5–4 cm | 120,064 | 2/20 → 2/20 |
| Course initialized from both learned skills, 1.5–4 cm | 120,064 | 3/20 → 6/20 |
| Lower course initialized from both skills, 1.5–2.5 cm | 60,160 | 10/20 → 18/20 |

Before/after comparisons use identical held-out seeds within each row; the
lower and taller rows represent different tasks and seed sets. These small
simulation evaluations do not establish a universal success rate. Advance the
recommended lower-course policy to an intermediate 3 cm curriculum before
expecting reliable 4 cm crossings. The earlier single-obstacle, waving and
navigation checkpoints remain preserved.

Training artifacts are under `terrain_curriculum_20261128/`. The `stage1` run
continues the previous climbing checkpoint with a 3.5 cm height ceiling. The
second stage uses `--skill course` with a 4 cm ceiling. Both retain the starting
checkpoint as a candidate and select by validation success rate, then return.
Validation/test seed ranges are explicitly separate; a saved `best_model.zip`
can be an earlier training checkpoint when later updates regress.

```powershell
uv run python training/play_refined_ppo.py --skill course --model training/terrain_curriculum_20261128/course_low/best_model.zip --height 0.025 --seed 52000 --episodes 5
uv run python training/play_refined_ppo.py --skill course --model training/terrain_curriculum_20261128/steering_transfer/best_model.zip --height 0.04 --seed 51000 --episodes 5
uv run python training/test_terrain_env.py
```

To replay the three-barrier demonstration, use `--seed 32000 --obstacles 3
--episodes 1` with the lower-course playback command. Omitting `--obstacles`
retains the randomized one-to-three-barrier episode distribution used in testing.

The first playback command is the lower curriculum level; the second is the
harder 4 cm challenge. The 63-observation policy is partially observed because
the gait phase, recovery state and barrier width are hidden. Raising the reward
bonus or adding parameters alone does not address those limitations, and the
policy still cannot directly choose new rear-foot placement or joint residuals.

The tests verify that intermediate crossings cannot claim course success,
transitions preserve physical state, seeds reproduce layouts and friction,
extended X bounds still prohibit sideways escape, and individual barriers
time out. Training/test metrics assess actual policy performance separately.

## PPO refinement with stricter completion rules (28 November 2026)

This section records the original experiments and their historical reward
versions. The current scoring changes are described in the audit above.

`refine_ppo.py` continues existing PPO checkpoints in `mujoco/refinement_envs.py`.
The original environments remain available for historical playback. Use
`play_refined_ppo.py` for these new runs; the ordinary players use older rewards
and success criteria. Selected artifacts are under `refinement_20261128/`.

The goal is to prevent reward exploitation: a high return must correspond to
actual task completion. It is not sufficient to raise reward coefficients or
count a foot moving briefly past an edge as a completed climb.

* Climbing: forward progress earns `10 * new_maximum_x_progress`, bounded at
  30 cm beyond the obstacle. Backtracking and revisiting an old X position earn
  no additional progress reward. Each foot earns 0.5 once when it lands on the
  floor beyond the obstacle. Costs are 0.02 per decision, 0.15 for chassis-obstacle
  contact, 0.10 per new recovery attempt, 0.005 per clearance switch, a lateral
  cost `0.03 * min(abs(y)/0.3, 2)`, and a tilt cost `0.08 * max(0, 0.9-upright)`.
  Completion earns 40; fall, bounds or corridor exit costs 25; timeout costs 5.
  Success requires all feet to have landed beyond the edge while remaining
  beyond it, the chassis and upper/lower leg collision proxies to clear the
  obstacle, at least two floor contacts, uprightness >= 0.85, angular speed
  below 2.5 rad/s, and five consecutive stable decisions outside recovery.
  The allowed lateral corridor is +/- 0.5 m. Friction varies +/- 10% and obstacle
  width varies from 3 to 5 cm. The clearance policy still uses programmed gait
  and rear-foot recovery; recovery timers are not included in its observation.
* Waving: retains the tracking, support and smoothness reward, clips the knee
  reference to the reachable action range, and replaces the old completion
  bonus with +20 for a verified gesture or -10 at unsuccessful timeout. A
  successful gesture must have <=8 degree MAE on each controlled joint,
  >=25 degree yaw excursion, >=80% airborne wave samples and >=90% of wave
  samples with at least two support feet. Friction varies +/- 10%.
* Navigation: retains signed distance progress, time and command-switch costs.
  Success requires a grounded foot within 6 cm of the goal followed by three
  stable decisions near it with at least two supports. Failure keeps the old
  fall/bounds penalties; timeout costs 3.

The original runner retained the starting model as a candidate, used fixed validation
seeds 10000 onward for checkpoint selection (success rate, then return), and
compares the selected and starting policies on disjoint held-out seeds 20000
onward after training. `comparison.json` records individual outcomes; reported
results from older environments are not directly comparable. Runs include
checkpoint and source hashes, source snapshots, training monitors and periodic
checkpoints. Snapshots depend on the repository's STL assets. Do not reuse a run
output directory. PPO updates run on CPU with one PyTorch thread and learning
rate 1e-4. Observation/action dimensions remain compatible with the old models.

```powershell
uv run python training/refine_ppo.py --skill climb --checkpoint training/skills_ppo/climb_3cm_foot_recovery/best/best_model.zip --output training/refinement_new_climb --timesteps 60000 --height 0.03
uv run python training/play_refined_ppo.py --skill climb --model training/refinement_20261128/climb/best_model.zip --height 0.03 --episodes 5
uv run python training/play_refined_ppo.py --skill wave --model training/refinement_20261128/wave/best_model.zip --episodes 5
uv run python training/play_refined_ppo.py --skill navigation --model training/refinement_20261128/navigation/best_model.zip --episodes 5
uv run python training/test_refinement_rewards.py
```

These finite simulation experiments do not complete RL for arbitrary terrain.
The test suite checks reward/success loopholes; rollouts separately measure
learned behavior. Evaluation uses simulated proprioception and obstacle state,
not camera images or physical sensor measurements.

### Completed refinement results

Each skill received 60,160 additional decisions (PPO finishes whole rollout
batches), for 180,480 additional decisions overall. These are continued PPO
runs using the existing gait controllers, not retraining the 10M Transformer.
The following results use 20 held-out seeds per skill under the same new
completion rules for both the starting and selected policies.

| Skill | Starting successes | Selected successes | Selected falls | Mean episode seconds, starting / selected |
| --- | --- | --- | --- | --- |
| Climb, height randomized 1.5–3 cm | 16/20 | 18/20 | 0 | 33.70 / 32.22 |
| Wave | 20/20 | 20/20 | 0 | 8.00 / 8.00 |
| Goal navigation | 20/20 | 20/20 | 0 | 22.61 / 22.44 |

Mean duration includes unsuccessful episodes. The two selected climbing
failures were a 200-second timeout at about 2.66 cm obstacle height and a
lateral corridor exit at about 2.98 cm. The small test set is evidence for
these scenarios, not a guarantee of arbitrary-terrain or hardware performance.
Waving and navigation did not improve their measured success rate, which was
already 20/20. Their mean returns increased slightly under identical scoring.

Use each skill's `refinement_20261128/<skill>/best_model.zip` for playback.
New runs evaluate the final update even when training ends between periodic
evaluations. Successful fixed-duration waves count as completed gestures.
Climbing selected the checkpoint at 110,000 total decisions, waving at
135,000, and navigation at 420,000. The original checkpoints are preserved.
Per-episode results and training counts are in each skill's `comparison.json`;
validation selection history is in `validation.json`. Six reward regression
tests passed, covering airborne crossing, stable completion duration,
uncleared limbs, bounds failure, repeated progress and an incomplete wave.

The `training/` folder contains the first learned locomotion policy and its Kaggle training path. It stays separate from `mujoco/`; the MuJoCo project remains the source of demonstrations and the physics model.

## Current dataset audit

The current local dataset contains **360 successful episodes** recorded with `stance_transition_sequential_crawl_v3` at 50 Hz: 90 each for forward, backward, left, and right. The latest training audit accepted all 360 episodes and all 247,034 teacher-labeled rows, with no missing CSVs, failed episodes, or gait-version mismatches. Metadata labels (`walk_forward`, `walk_backward`, `turn_left`, `turn_right`) are mapped to row command labels (`forward`, `backward`, `left`, `right`) before stratifying. The split is by whole episode and stratified by task: 248 train, 56 validation, and 56 test episodes.

The data is still simulation-only, with no environment randomization. These episodes are demonstrations from the scripted crawl controller, not independent expert strategies. Closed-loop simulation is required: low offline target error alone does not establish stable walking. Add policy-generated recovery/correction episodes (DAgger-style) after the first rollout to teach behavior on states the current controller did not visit.

## Teacher-label schema

New recordings use schema version 3. Each CSV row separates the controller that actually moved the robot (`applied_controller`) from the controller that supplied the supervised target (`target_label_source`). For DAgger-style correction, `applied_controller` can be `learned_policy` while `target_label_source` is `scripted_teacher`; the `target_*_deg` columns then contain the teacher's corrective joint targets. Do not treat the executed policy action as the teacher label.

The trainer accepts explicit teacher sources (`scripted_teacher`, `teacher`, or `expert`) and excludes rows explicitly tagged with another target source. Legacy CSVs without `target_label_source` remain supported: metadata teacher-source tags are honored, old CSVs with no controller column are treated as scripted demonstrations, and rows with an explicitly learned controller but no teacher-target declaration are excluded. The held-out analysis uses the same teacher-target mask as training.

## Model in this run

`physics_policy_10m.py` trains a command-conditioned temporal Transformer with a measured **10,333,986 trainable parameters** (about 10.33M): four encoder blocks, width 512, eight attention heads, 1,344-wide feed-forward blocks, and 64 samples of history (1.28 s at 50 Hz). Its policy head predicts all 12 bounded joint targets. An auxiliary head predicts the next 18 generalized velocities and four nonnegative foot support forces.

This is **physics-informed / PINN-style training, not a full classical PINN**. The action objective imitates successful targets; a second objective predicts the next recorded velocities; and a gravity/contact residual applies vertical Newton's second law:

```text
m * (v_z[t+1] - v_z[t]) / dt = sum_i(Fz_i * contact_i) - m * g
```

Here `dt=0.02 s` is the CSV sample period, `g=9.81 m/s^2`, and the XML's total body mass is `0.828 kg`. Contact forces are constrained to be nonnegative and masked by logged foot contact. This does not enforce complete articulated-body dynamics, torque balance, or a friction cone; measured force/torque labels and a full robot dynamics model would be needed for those. The notebook should therefore not claim that the policy has learned all physics laws.

The feature input is the existing 54-value observation: five movement-command flags; 12 normalized joint angles and 12 joint rates; body height, orientation and linear/angular velocity; 12 body-frame foot coordinates; and four contact flags. The action output is 12 normalized servo position targets. The model sees robot feedback at each step, so actions respond to changing pose and velocity. Small continuous observation noise is added during training. This improves robustness to small measurement variation but does not replace closed-loop corrective demonstrations.

## Data and training calculations

- 50 Hz logs give `dt = 1 / 50 = 0.02 s` between CSV rows. MuJoCo itself advances at 0.002 s, so there are 10 physics substeps per recorded sample.
- 64 history rows span `64 / 50 = 1.28 s` of state/action context.
- A single 10.33M-parameter FP32 checkpoint is about `10,333,986 * 4 = 41,335,944 bytes`, approximately 39.4 MiB (optimizer state during training uses additional GPU memory).
- A standard dense-transformer training estimate for the policy alone is `6 * P * T` FLOPs per token, where `P=10.33M` and `T` is the number of training tokens/positions. This is only a rough compute estimate; attention, padding, optimizer work, and GPU utilization change actual run time.
- The 10M model can still overfit despite the larger episode set. Episode-level validation and closed-loop MuJoCo evaluation remain necessary; varied starting states and corrective rollouts are the next data improvements.

## Run it on Kaggle

1. Upload the prepared flat `D:\episodes\` folder as a private Kaggle Dataset. The files should be named `<episode_id>_episode.json` and `<episode_id>_state_action.csv` so each pair remains unique in one directory. The loader accepts both this flat naming and the original nested episode folders.
2. Upload `training/physics_policy_10m.py` as a second Kaggle Dataset, or put this file into a Kaggle Dataset named `midori-training-code`.
3. Import `kaggle_physics_policy_10m.ipynb` as a Kaggle Notebook and attach both datasets under **Add Input**. Update `EPISODES_ROOT` and `SCRIPT_PATH` in its settings cell to the paths Kaggle displays.
4. Select **GPU T4 x2** and run all cells. The notebook checks that two CUDA devices are visible; the training script uses `torch.nn.DataParallel` to split each global batch across both GPUs. The summary records GPU names/count and the parallel backend. PyTorch, NumPy, and Python's standard library are used. The output is saved to `/kaggle/working/midori-output/`.
5. Download `best_policy_10m.pt` and `training_summary_10m.json`. The summary records accepted episode counts, task balance, parameter count, physics configuration, held-out error, and training time.

By default the script uses 80 epochs, 256-sample batches, early stopping after 10 stale validation epochs, and a 0.828 kg robot mass read from the current `mujoco/hello.xml`. If the robot XML/masses change, update `--mass-kg` in the notebook. The Kaggle split keeps each episode wholly in train, validation, or test. A weighted sampler balances the five per-frame command labels (stop, forward, backward, left, right), including command segments recorded inside an episode.

## Test in simulation

`evaluate_policy.py` accepts both the older GRU checkpoint and this Transformer checkpoint. It runs with gravity on and virtual stabilization off. Run a gravity-on forward rollout:

```powershell
uv run python training/evaluate_policy.py --checkpoint training/best_policy_10m.pt --duration 8 --settle 3
```

Use `--viewer` to see the learned rollout. Headless evaluation compares the
learned policy, teacher-forced predictions and scripted gait for all four
commands. Use `--command backward`, `--command left`, or `--command right` to
change direction. The default report goes to `mujoco/logs/policy_simulation_results.json`.
It counts requested joint-limit violations separately from actuator saturation.
Evaluate displacement, falls, contacts and heading alongside imitation error.

New 10M checkpoints store train, validation and test episode IDs.
`analyze_policy_commands.py` uses those IDs even if the dataset is reordered
or extended. For older checkpoints, including the bundled one, it reconstructs
the split with seed 41. Use the original episode collection for those reports.

New behavior-cloning runs record `aligned_objective_v2`. The trainer validates
contiguous timestamps (within one 2 ms physics tick of 20 ms), uses the actual
interval between consecutive observations in its Newton residual, and calculates
the same four loss terms with identical weights and Smooth L1 beta for training
and validation. Legacy logs without timestamps use the nominal interval.
Train and validation means are weighted by their sample counts. The shipped
10M checkpoint and reported 80-epoch training results predate this change.

### Latest checkpoint results

The current 10.33M checkpoint was trained for 80 epochs on the balanced 360-episode set. Kaggle reported two Tesla T4 GPUs using `torch.nn.DataParallel`; the run took about 80 minutes. The test mean joint-target MAE was **0.673 degrees**. The best validation loss was `0.0001691` at epoch 79. These are held-out imitation metrics on recorded states, not proof of closed-loop goal reaching or stable walking.

The separate goal-navigation PPO policy has been evaluated in MuJoCo. The long-range run completed 420,000 decisions; its latest evaluation reached the goal in 10 of 10 episodes. Its best checkpoint is `goal_nav_ppo_longrange/best/best_model.zip`. This is a high-level navigator over the scripted gait, separate from the 10.33M joint-target model.

Per-command held-out imitation metrics are in `per_command_test_metrics.json`; the local analysis command is:

```powershell
uv run python training/analyze_policy_commands.py --episodes D:\episodes --checkpoint training\best_policy_10m.pt
```

### First goal-navigation RL pilot

`mujoco/goal_navigation_env.py` randomizes goal direction, goal distance, and the robot's start heading in the bounded arena. The current long-range curriculum samples goals 0.45–1.15 m from the robot and allows 60 simulated seconds per episode. Its 59-value input includes goal distance and bearing relative to the robot, gravity, velocity, joint state, foot position/contact, and current command. The old fixed A/B/C/D cardinal buttons and markers are removed.

The PPO policy chooses among five commands (`stop`, `forward`, `backward`, `left`, `right`) every 0.2 simulated seconds. The existing crawl gait generator converts each command into the 12 servo targets. This is a hierarchical pilot: PPO learns which direction command moves Midori toward a randomized goal; it does **not** fine-tune the 10.33M joint-target model or learn the low-level crawl from scratch. The locomotion checkpoint is not loaded by this trainer.

Run a short pilot from the repository root:

```powershell
uv sync
uv run python training/train_goal_ppo.py --timesteps 20000 --envs 1 --eval-freq 5000 --eval-episodes 5
```

The MLP PPO policy runs on CPU; MuJoCo also runs locally. One environment avoids Windows multiprocessing startup overhead for this first run. The run may take a few minutes or longer depending on the machine because every transition advances MuJoCo physics. Logs and checkpoints go to `training/goal_nav_ppo/`; the best evaluation model is `training/goal_nav_ppo/best/best_model.zip`, and the final model is `training/goal_nav_ppo/goal_nav_ppo_final.zip`. Review evaluation success, mean reward, distance-to-goal, falls, and boundary exits before scaling up. This pilot tests whether the reward, observations, and scripted gait let PPO learn goal-relative command selection; it is not yet autonomous low-level locomotion learning.

Continue from the current best checkpoint for 300,000 additional decisions with evaluations every 30,000 decisions. The resumed trainer keeps the checkpoint and writes a separate output folder:

```powershell
uv run python training/train_goal_ppo.py --resume training/goal_nav_ppo_curriculum/best/best_model.zip --timesteps 300000 --envs 1 --eval-freq 30000 --eval-episodes 10 --checkpoint-freq 30000 --output training/goal_nav_ppo_longrange
```

With resume enabled, `--timesteps` is the number of additional environment decisions. The output folder receives periodic checkpoints, evaluation logs, the best checkpoint, and the final checkpoint. The long-range run completed 420,000 cumulative decisions. Keep earlier runs for comparison.

Watch the best checkpoint in the MuJoCo viewer:

```powershell
uv run python training/play_goal_ppo.py --episodes 3
```

Close the MuJoCo viewer to stop playback. Use `--seed 41` to reproduce the first goal sequence, `--model training/goal_nav_ppo/goal_nav_ppo_final.zip` to view the final checkpoint, or `--fast` to skip real-time pacing.

### Capture corrective episodes

The MuJoCo control panel now has **Run the trained 10M policy during movement** and **Apply scripted teacher targets now (correction)**. Start the policy, start a dataset episode, then hold backward or a turn. If the robot starts to drift or tip, enable teacher correction while keeping the same direction active. The simulation applies the scripted gait, while the CSV stores its joint targets as labels for the policy-visited states. Release and end the episode after the teacher has recovered the motion. Mark `success` only if the episode finishes upright and moving as intended; mark falls as failures. Save at least 8–10 corrected episodes for each weak direction, with varied initial poses and times at which correction is applied. Keep the policy checkbox on for these episodes so the observations include states it actually visits.

After capture, add the new episode folders to the dataset and retrain. The existing trainer will treat their teacher targets as imitation labels when the outcome is `success`.

## Wave and climb PPO skills

The wave and climb policies are separate from locomotion behavior cloning and goal navigation. They are CPU PPO MLPs; MuJoCo simulation work is the main cost, so a T4 GPU is unlikely to speed these runs much. Start with one environment and use evaluation success and failure counts before scaling.

The wave environment keeps the front-left femur at its standing angle and exposes only its coxa-yaw and knee/tibia targets to the policy. The rear-right diagonal leg eases into the anchor pose observed in the manual `wave_greeting` recording. Rewards favor matching a smooth phase-conditioned two-joint wave, keeping the other support feet in contact, and staying upright. The manual episode supplied the intended motor roles and support geometry; this first PPO environment does not replay its CSV trace directly.

Run the initial wave pilot, then view its best evaluated checkpoint:

```powershell
uv run python training/train_skill_ppo.py --skill wave --timesteps 30000 --envs 1 --eval-freq 3000 --eval-episodes 5
uv run python training/play_skill_ppo.py --skill wave --model training/skills_ppo/wave/best/best_model.zip --episodes 3
```

The climb environment places a small randomized box across the robot's path. PPO observes body-relative obstacle position and height and chooses among four swing-foot clearances while the crawl continues forward. If the body stalls near the obstacle after the front feet cross, the controller pauses the gait and uses inverse kinematics to lift and place one rear foot beyond the obstacle, then resumes walking. It tries the rear legs one at a time, with at most three placement attempts per rear leg. Recovery is programmed; PPO selects ordinary swing clearance. Rewards favor forward crossing and penalize falls, leaving the arena, and chassis collisions. The current policy was trained through an obstacle-height cap of 3 cm and passed three seeded simulator rollouts without falling:

```powershell
uv run python training/play_skill_ppo.py --skill climb --model training/skills_ppo/climb_3cm_foot_recovery/best/best_model.zip --episodes 3 --max-obstacle-height-m 0.03
```

For the next stages, resume the best checkpoint into a new output folder and raise the cap gradually:

```powershell
uv run python training/train_skill_ppo.py --skill climb --resume training/skills_ppo/climb_3cm_foot_recovery/best/best_model.zip --max-obstacle-height-m 0.04 --timesteps 100000 --envs 1 --eval-freq 10000 --eval-episodes 10 --output training/skills_ppo/climb_4cm
uv run python training/train_skill_ppo.py --skill climb --resume training/skills_ppo/climb_4cm/best/best_model.zip --max-obstacle-height-m 0.055 --timesteps 150000 --envs 1 --eval-freq 10000 --eval-episodes 10 --output training/skills_ppo/climb_5cm
```

The 10M behavior-cloning checkpoint and goal-navigation PPO checkpoint remain unchanged. Neither new skill consumes camera images yet, and simulator success does not establish safe transfer to the physical servos.

## Later multimodal stages

Keep the locomotion policy as the fast control layer. A later voice/image model should turn audio and camera inputs into a bounded goal or skill request and the locomotion policy should execute it. Do not treat voice transcripts, image captions, or arbitrary robot datasets as 12-servo actions; they need task-appropriate labels and time alignment. The goal-conditioned RL policy is a separate navigation stage, while the 10M locomotion network is not itself the planned multimodal LLM.
