# Midori — technical interview guide

Read the opening pitch, key facts, reward-hacking case study and questions first. The rest contains technical details and equations for deeper follow-up questions. The results are measured in MuJoCo and distinguish the current implementation from planned perception and hardware work.

## 1. How to introduce Midori

**30-second pitch**

> Midori is a simulation-first autonomous twelve-servo quadruped. It combines MuJoCo physics, a four-beat inverse-kinematics crawl, a 10.33-million-parameter physics-informed imitation policy, and separate PPO navigation, waving and obstacle-crossing policies. The controller selects tasks, plans around known walls and executes continuous missions. I tested reward-design loopholes against simple baselines, measured task completion on held-out scenarios, and implemented bounded recovery for stalled climbs. The next stage is lightweight camera perception on a phone, followed by ESP32 integration and physical calibration.

**Two-minute explanation**

1. Build the robot physics model, manual controller and deterministic crawl to establish a reliable baseline.
2. Record 360 successful demonstrations and train a temporal Transformer to predict joint targets. Add auxiliary velocity/force prediction and a vertical Newton residual.
3. Train specialized PPO policies to choose movement directions, clearances and wave joint targets.
4. Combine the skills with a fixed-vocabulary command router and known-map route planner. Navigate multiple destinations without resetting the shared world.
5. Define physical completion criteria and audit the reward. Compare learned policies against stationary, fixed-direction and fixed-clearance baselines. Add bounded recovery for front and rear leg stalls.
6. Next, train MobileNetV2, YOLO Nano and a lightweight metric depth estimator from robot-view data. Fuse them with localization and ultimately connect the phone to calibrated hardware.

## 2. Facts to memorize

| Item | Value |
| --- | --- |
| Robot | Four legs, three actuators per leg, 12 servo actuators |
| Generalized coordinates | 19 qpos, 18 qvel; 6 free-body DOF + 12 hinge DOF |
| Physics | 2 ms timestep, 500 Hz, implicitfast integrator |
| Gravity and robot subtree mass | 9.81 m/s² downward, 0.828 kg |
| Crawl | 0.85 Hz, 40 mm stride, 30 mm swing lift |
| Simulated position controller | kp 10, kv 0.5, torque cap ±0.45 Nm |
| Demonstrations | 50 Hz, 360 episodes, 247,034 accepted rows |
| Demonstration split | 248 train / 56 validation / 56 test episodes |
| Transformer | 10,333,986 trainable params, 4 layers, 8 heads, width 512, FFN 1,344 |
| Transformer input/output | 64 × 54 history; 12 joint targets; auxiliary 18 velocities + 4 forces |
| Historical training | Two Tesla T4 GPUs, global batch 256, 80 epochs, about 80 min |
| Historical test MAE | 0.6732 degrees of joint-target error |
| PPO frequency | Navigation/climbing 5 Hz, wave 10 Hz |
| Mapped navigation | 3 × 3 m arena, buffered visibility graph and Dijkstra |
| Low-course terrain | One to three obstacles randomized 1.5–2.5 cm high |
| Front recovery | Stall six seconds without 2 cm new progress, then 2.4-second high-step crawl |

### Five motion models

| Checkpoint | Observation | Action | Trainable parameters |
| --- | ---: | --- | ---: |
| TemporalPhysicsPolicy | 64×54 | 12 normalized joint targets plus auxiliary predictions | 10,333,986 |
| Navigation PPO | 59 | Discrete(5) | 49,158 |
| Wave PPO | 52 | Box(2) in [-1, 1] | 46,981 |
| Climb PPO | 63 | Discrete(4) | 50,053 |
| Course PPO | 63 | Discrete(12) | 110,093 |

These counts come from the installed checkpoint tensors. There is also a 67-input camera-conditioned course extension that needs a compatible trained candidate and scene classifier.

## 3. Current architecture and implementation boundary

```text
Text/Whisper transcript -> Intent router -> Task dispatcher
  -> known-map path planner -> Navigation PPO -> IK crawl
  -> obstacle course PPO -> clearance/direction + recovery -> IK crawl
  -> wave PPO -> two targets and scripted support pose
  -> bounded joint position targets -> MuJoCo physics
  -> sensor state and relative goal observations -> PPO

Simulation recorder -> supervised demonstrations -> 10M Transformer
  -> independent learned joint-target mode

Front camera -> optional MobileNetV2 classifier -> optional course vision gate
```

The 10M Transformer is an independent low-level locomotion experiment. The current hierarchical PPO assistant uses the deterministic IK crawl for navigation and crossing.

| Capability | Current status |
| --- | --- |
| Articulated physics, manual controls, posture and dataset recording | Implemented |
| 10M behavior-cloning model and evaluator | Implemented |
| Goal navigation, waving, climbing and continuous courses | Implemented and tested |
| Known-wall route planning and continuous patrol | Verified |
| Front- and rear-foot recovery | Implemented |
| Typed command router | Implemented fixed vocabulary |
| Whisper and MobileNetV2 integrations | Optional pretrained models |
| Terrain gate and 67-input vision policy path | Interfaces implemented, suitable fine-tuned checkpoints needed |
| YOLO detection, dense depth and three-model fusion | Planned |
| Unknown-world exploration, SLAM, person following | Planned |
| Phone-to-ESP32 operation and hardware calibration | Planned |

## 4. Physics and mechanical details

Source files include [hello.xml](../mujoco/hello.xml), [gait.py](../mujoco/gait.py) and [robot specification](../mujoco/robot_spec.md).

- Four legs, each with coxa yaw, femur pitch and tibia pitch. The leg ordering is front-left, front-right, rear-left, rear-right.
- Historical joint names are hip_abduction, hip_pitch and knee_pitch.
- World coordinates use X forward, Y left, Z up. Rotate world vectors into body coordinates using R-transpose.
- The free chassis has three translational and three rotational degrees of freedom. Orientation uses a unit quaternion (four values for three rotational DOF). This explains 19 position coordinates and 18 velocity coordinates.
- Collision-enabled boxes, capsules and toe spheres drive physics. Detailed STL geometry provides visual meshes, scaled from mm to metres by 0.001.

| Quantity | Simulation setting |
| --- | --- |
| Mass of robot subtree | 0.828 kg |
| Coxa link | 0.036 m |
| Femur vector / length | (0.030, 0.040) m / 0.050 m |
| Tibia vector / length | (0.05975, 0.0988) m / ~0.1155 m |
| Toe radius | 0.0015 m |
| Rest femur / tibia | -0.55 rad / +1.10 rad |
| Walking femur / tibia | -45° / +65° |
| Coxa joint limits | ±0.70 rad ≈ ±40.11° |
| Femur joint limits | -1.501 to +1.05 rad ≈ -86° to +60.16° |
| Tibia joint limits | ±1.60 rad ≈ ±91.67° |
| Default actuator target limits | ±1.50 rad ≈ ±85.94° |
| Joint damping / armature | 0.12 / 0.006 |
| Sliding, torsional, rolling friction | 0.9, 0.02, 0.002 |
| Position actuator | kp=10, kv=0.5, torque limit ±0.45 Nm |

Full articulated dynamics:

    M(q) q_ddot + C(q, q_dot) + g(q) = S^T tau + J_c(q)^T f_c

M is mass/inertia, C represents velocity-dependent effects, g is gravity, S selects actuated coordinates, tau represents torque, and J_c maps contact forces into generalized forces. MuJoCo solves articulated dynamics and contacts.

Approximate position servo relation:

    tau = clip(kp*(q_target - q) - kv*q_dot, -0.45, +0.45)

For 0.05 rad error and zero velocity the proportional term is 0.5 Nm, above the simulated torque cap. Actuator targets need not equal actual angles. Hardware calibration must measure real servo zero offsets, directions, limits, torque, power and link geometry.

The robot weighs 0.828 × 9.81 = 8.123 N. Idealized equal foot loads are ~2.03 N with four supports or ~2.71 N with three. The actual forces depend on centre of mass and posture. Use body_subtreemass at the chassis rather than total scene mass, which includes obstacles.

Balance depends on keeping the centre-of-mass projection within the stance-foot support polygon and controlling momentum. A lifted corner leg reduces the support region to a triangle.

## 5. Gait and inverse kinematics

Forward kinematics computes a foot position from joint angles. Inverse kinematics computes angles from a target foot position.

1. Coxa yaw is atan2(y,x) in the leg frame.
2. Radial distance is sqrt(x² + y²). Subtract the coxa length, reducing IK to a femur/tibia plane.
3. Clamp the requested distance into the reachable annulus.
4. Use the law of cosines: cos(delta)=(d²-L_f²-L_t²)/(2 L_f L_t); choose the knee bend. The code uses negative acos for its bend convention.
5. Convert into the hinge frame, blend poses and bound targets to control limits.

A crawl cycle lasts 1/0.85 ≈ 1.176 s. Each leg swings for 25% of a cycle, about 0.294 s. Phase offsets are front-left 0, front-right 0.50, rear-left 0.25, rear-right 0.75. One intended swing foot moves at a time. Smooth trajectories use quintic easing and sinusoidal lift. Support-triangle compensation fraction is 0.70. The stance has 2 mm preload and can search down to an additional 8 mm when contact is missing. The controller transitions to walking stance over 1.2 s and blends the gait over 0.35 s.

A 2 ms physics step gives 500 Hz simulation. Gait targets and demonstrations are sampled at 50 Hz. Navigation and course policies choose a new action every 0.2 s (100 physics steps). Wave decisions occur every 0.1 s (50 physics steps).

## 6. Demonstrations, dataset and leakage

Source: [episode recorder](../mujoco/episode_recorder.py), [trainer](../training/physics_policy_10m.py), [historical summary](../training/training_summary_10m.json).

- Each recorded episode has state_action.csv and episode.json with task, outcome, controller version, sample timing, joint order and events.
- CSV rows contain command, root pose and velocity, 12 joint targets, 12 actual angles and velocities, four feet XYZ, four contact flags, and teacher-controller metadata for newer recordings.
- 360 successful episodes, 90 per forward/backward/left/right task, include stop frames. The 247,034 rows cover about 82.3 simulated minutes of sampling.
- The trainer filters for correct gait version, successful outcome and teacher-labeled targets. It can retain corrective expert targets while a learned policy visits novel states. This is a DAgger-style approach.
- Split whole episodes before creating overlapping histories. Otherwise near-identical windows leak between splits. The historical split is 248/56/56.
- Normalize with training-set mean and standard deviation. Floor std at 0.0001. Command sampling weights are inverse to frequency, so long stop segments cannot dominate because they have more rows.
- Early sequences left-pad by repeating their first frame. There are 64 observations per window, nominally 1.28 s.
- Current code rejects duplicate episode IDs, missing indices, invalid orientation/values and contact flags. It checks time intervals within one 2 ms physics tick of 20 ms and passes actual measured intervals into the physics loss. Legacy timestamp-free recordings use nominal 20 ms.
- The original local episodes were checked and satisfied the expected 18–22 ms timing tolerance.
- Newly saved checkpoints include exact train/validation/test IDs. The older checkpoint uses reconstructed seed-41 splitting and should be assessed with its original dataset.

## 7. Model architecture and parameter accounting

Each input token is one numeric state observation.

| Behavior-cloning observation field | Count |
| --- | ---: |
| One-hot stop/forward/backward/left/right | 5 |
| Normalized joint angles | 12 |
| Joint angular rates / 360 deg/s | 12 |
| Root height, roll, pitch, 3 linear + 3 angular velocities | 9 |
| Four body-relative foot coordinates × XYZ | 12 |
| Four ground contact flags | 4 |
| Total | 54 |

Input tensor B×64×54. Joint normalization is q_n=2(q-q_min)/(q_max-q_min)-1. Inversion is q=q_min+(q_n+1)(q_max-q_min)/2.

Model layers:

1. Linear 54→512 input projection and 64×512 learned positional array.
2. Four prenorm Transformer encoder blocks, 8 heads, hidden width 512, feedforward width 1344, GELU, dropout 0.10.
3. Final LayerNorm.
4. Action head 512→512→12 with GELU and tanh.
5. Dynamics head takes last hidden vector plus 12 predicted actions, 524→512→22. First 18 predict next generalized velocities, last 4 undergo softplus to yield positive force magnitudes.

Attention computes softmax(Q Kᵀ / sqrt(d_k)) V. Each head has d_k=512/8=64. Residual connections and layer normalization aid optimization. Trainable positions encode time order.

The encoder uses a context of observed history without an explicit causal mask. The current final action has no future observations beyond its time window. Penultimate action prediction in a single window is recomputed with access to the last token, making the smoothness term an approximation to consecutive online predictions.

| Parameter group | Count |
| --- | ---: |
| Input (54×512+512) | 28,160 |
| Positions (64×512) | 32,768 |
| Each attention block (4×(512×512+512)) | 1,050,624 |
| Each FFN (512×1344+1344+1344×512+512) | 1,378,112 |
| Two LayerNorms per block (2×2×512) | 2,048 |
| Four complete blocks (4×2,430,784) | 9,723,136 |
| Final LayerNorm | 1,024 |
| Action head | 268,812 |
| Dynamics head | 280,086 |
| **Total (count encoder blocks once)** | **10,333,986** |

Weight storage alone is about 41.34 MB FP32 (39.42 MiB), 20.67 MB FP16 or 10.33 MB INT8. Runtime, activation and quantization storage add to that. The 10M size was a design target; compare simpler temporal CNN/GRU and smaller attention models when optimizing phone performance.

## 8. Physics-informed behavior cloning

Loss equation:

    L = L_BC + 0.20*L_dyn + 0.10*L_phys + 0.005*L_smooth

- L_BC: Smooth L1 on normalized predicted and expert joint targets.
- L_dyn: Smooth L1 on next generalized velocities, beta=0.5.
- L_smooth: Smooth L1 on predicted and expert target changes.
- L_phys: vertical acceleration consistency with gravity and masked contact forces.

    a_z_pred = (v_z_pred_next - v_z_now) / delta_t
    F_z_pred = sum_i(contact_i * nonnegative_force_i)
    L_phys = mean(((a_z_pred - (F_z_pred / mass - 9.81)) / 9.81)^2)

At rest, predicted support sum should be near mg. Airborne motion should accelerate downward with zero contact force. The force predictions are auxiliary latent outputs with no measured force labels. Several force distributions can satisfy the same vertical constraint. The full articulated dynamics, torque, friction and moment balance are omitted. Describe this correctly as physics-informed behavior cloning with a simplified vertical Newton residual.

| Training setting | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 1.5e-4 |
| Weight decay | 1e-3 |
| Global batch | 256 (~128 examples per T4 under DataParallel) |
| Epochs and early stop | 80 maximum, patience 10 |
| Gradient clip | 1.0 |
| Mixed precision | CUDA autocast and GradScaler |
| Noise | Gaussian σ=0.01 on standardized continuous indices 5:50 |
| Parallel backend | PyTorch DataParallel |

Historical training took 4795.5 s (~80 min) on two Tesla T4 GPUs and produced best validation loss 0.0001691 at epoch 79 and held-out MAE 0.6732°. The updated trainer uses a shared loss function for train and validation, including the same Smooth L1 beta and smoothness term, weights batch means by sample counts and uses actual recorded delta_t. Old saved results predate these changes. The tiny 12-episode one-epoch trial verifies the updated pipeline, without claiming new learned performance.

## 9. PPO essentials and policy networks

PPO means Proximal Policy Optimization, implemented with Stable-Baselines3. It collects on-policy trajectories, estimates discounted return and optimizes actor/critic networks. An MDP includes states, actions, transition dynamics, reward and discount; the observation may omit state variables (Midori omits exact gait phase and some recovery state).

    ratio = pi_new(a|o) / pi_old(a|o)
    L_clip = E[min(ratio*A, clip(ratio,1-epsilon,1+epsilon)*A)]
    delta_t = r_t + gamma*V(o_next) - V(o_t)
    A_t = delta_t + gamma*lambda*A_(t+1)

Actor gives a distribution over commands (or mean and log std for continuous wave). Critic estimates expected discounted return. PPO clipping limits probability-ratio changes. Entropy encourages exploration and value loss improves the critic. Natural terminal states have zero continuation value, while externally truncated episodes can be bootstrapped.

| Saved PPO hyperparameter | Value |
| --- | --- |
| gamma | 0.99 |
| GAE lambda | 0.95 |
| Rollout | 256 actions per single env |
| Optimization epochs | 10 |
| Minibatch | Navigation 256; wave/climb/course 64 |
| Clip range | 0.2 |
| Refinement LR | 1e-4 |
| Entropy coefficient in refinement | 0.01 |
| Standard MLP | Actor and critic hidden layers [128,128] with Tanh |
| Course MLP | Actor [256,256], critic [128,128] |

Navigation actor 59→128→128→5 has 24,837 params; critic 59→128→128→1 has 24,321, total 49,158. Wave 52→128→128→2 plus two log-std values and corresponding critic totals 46,981. Climb totals 50,053. Course actor 63→256→256→12 totals 85,260 and critic 63→128→128→1 totals 24,833, combined 110,093. Small MLPs run on CPU and MuJoCo physics consumes much of the rollout time.

## 10. Navigation and route planning

The 59-input observation contains:

| Field | Count |
| --- | ---: |
| Robot-relative goal X/Y, normalized distance, sin and cos bearing | 5 |
| Gravity in body frame | 3 |
| Body-relative linear and angular velocity | 6 |
| Joint angles and velocities | 24 |
| Body-relative foot positions | 12 |
| Foot contacts | 4 |
| One-hot current command | 5 |
| Total | 59 |

Action 0 is stop, 1 forward, 2 backward, 3 left, 4 right. Navigation reward is 4*(dist_previous-dist_now)-0.01-0.005*command_changed. Success +25, fall -25, boundary exit -10, timeout -3. The refined goal check requires a grounded foot within 0.06 m, chassis within 0.23 m, ≥2 floor contacts, uprightness ≥0.85, and three consecutive stable decision steps. Loss of proximity invalidates previous touch history. The arena limit is ±1.42 m and each navigation episode lasts up to 60 s.

The visibility-graph planner inflates mapped walls by 0.27 m, uses corner points buffered by 0.38 m and checks segment/box intersections. Dijkstra with Euclidean edge costs gives the shortest path within that graph. Split legs beyond 1.15 m to match the navigation curriculum. Intermediate targets advance within 0.23 m with a clear line to the following target; the last uses grounded arrival. Chassis within 0.20 m of a known wall triggers a runtime stop. A goal/path is calculated geometrically; movement remains closed-loop through the policy and IK gait.

A full run A→wave→B→C→D→A around two mapped walls completed all six tasks in 321.0 simulated seconds without falling. It passed again after today's changes.

![Measured MuJoCo patrol path](../examples/patrol.png)

## 11. Wave

The 52 inputs are 49 state features (navigation state minus 5 goal and 5 command fields), plus sin phase, cos phase and wave-active flag.

- Policy controls front-left coxa yaw and tibia at 10 Hz. Yaw target is 30° times action[0]; knee target is rest knee plus 30° times action[1], bounded.
- Front-left femur holds the programmed pose. Diagonal rear-right support transitions toward -48° femur and +4° knee.
- Two seconds establish support, then a 0.65 Hz reference oscillates the wave. Yaw reference has 6° centre and 20° amplitude; knee reference is clipped to reachable range.
- Eight-second natural task horizon, with an extra one-second settling step in assistant mode.
- Success requires both angle MAEs ≤8°, yaw excursion ≥25°, raised foot ≥80% of active samples, ≥2 supports ≥90% of samples, final uprightness ≥0.85, at least two final supports and no fall/boundary failure.

## 12. Climb, course and transfer

Climb observations add robot-relative obstacle X/Y, height and current normalized clearance to the 59 navigation values, totaling 63.

Actions select one of 0.03, 0.04, 0.05 or 0.07 m swing clearances. The 12-action course uses three direction groups (forward, left, right) × four clearances. Normal course stride is 0.10 m and recovery crawl uses 0.18 m with at least 0.11 m lift.

The lower course samples one/two/three barriers with probabilities 25%/40%/35%. First barrier X is 0.40–0.62 m; subsequent spacing 0.75–1.05 m; course width 3–7 cm and heights 1.5–2.5 cm. Friction multiplier 0.75–1.20 with randomized start position and heading. The corridor prevents walking around the obstacle ends (±0.50 m). Each barrier gets 120 seconds.

**Rear recovery** detects repeated stalls near an edge and selects a rear foot still behind the obstacle. It computes a smooth lift-and-place trajectory beyond the far edge with IK. Up to three attempts per rear foot; higher-clearance crawl resumes afterward.

**Front recovery** is optional. When no new high-water forward progress of 2 cm occurs for six seconds near a barrier ≤2.5 cm, the controller checks pose, direction and available lateral space, then performs a 2.4-second high-step crawl. At most three attempts per barrier.

**Transfer learning**: the earlier 4→12 action initializer duplicated clearance outputs into turn groups, starting the turn logits with a negative bias. A second method combines learned navigation and climb actor pathways. Each joint action logit equals navigation-direction logit + climb-clearance logit, equivalent to multiplying their probabilities and renormalizing over allowed combinations. The combined actor uses two 128-wide subnetworks in a 256-wide Tanh model with the old 128-wide critic. The initializer verifies probabilities and values on simulated states before continued PPO.

## 13. Reward hacking — main interview case study

**Definition:** reward hacking is unintended exploitation of the numerical reward. The policy receives credit while failing the real task. We deliberately search for these loopholes using simple/adversarial baseline policies, tighten success criteria, and evaluate the revised reward before training new weights.

### A. Standing still while earning a waving reward

The historical wave reward gave positive rewards for survival, balance and posture every step. A fixed joint policy can fail the wave and still accumulate a large positive total.

We replayed the exact same 20 scenes (94000–94019), learned checkpoint and fixed policies using both reward versions:

| Policy | Successes in each version | Historical mean raw return | New mean raw return |
| --- | ---: | ---: | ---: |
| Trained wave policy | 20/20 | +177.73 | +31.20 |
| Zero action | 0/20 | +108.52 | -23.52 |
| Fixed raised-leg target | 0/20 | +91.86 | -34.21 |

The new reward version bounded_gesture_v2 only awards positive tracking credit during the active gesture, with the wave foot airborne and at least two feet grounded. Tracking quality is proportional to closeness to the yaw/knee reference. Total positive shaping credit is capped at 10 over the task. Penalties apply for contact, lack of supports, tilt and action changes. Successful final evaluation earns +25 and failure -25. Repeating a terminal step is rejected. The finite horizon terminates the task, avoiding value bootstrapping beyond the evaluated gesture.

A failed episode's undiscounted return is at most 10-25 = -15 before additional penalties. Even at gamma=0.99 over 80 decisions, the last-step failure cost retains 25×0.99^79≈11.3 in present value, greater than the maximum 10 positive credit. This directly aligns the reward with task completion. The new reward has a different numeric scale; absolute return magnitudes between versions cannot be compared as an improvement in policy performance.

Measured outcomes: [legacy wave audit](../training/wave_reward_legacy_comparison.json), [current wave audit](../training/wave_reward_audit.json).

### B. Reward farming and incomplete obstacle crossing

Climbing reward:

    progress = max(0, min(x, far_edge + 0.30) - previous_max_x)
    R = 10*progress + 0.5*new_landed_feet
        -0.02 time -0.08*max(0, 0.9-upright)
        -0.03*min(abs(y)/0.3, 2)
        -0.15*chassis_barrier_collision -0.10*new_rear_recovery_attempts
        -0.005*clearance_switch -0.005*course_direction_switch
        + terminal outcome

The max-forward-progress and once-only foot-landing sets are reset only when a new barrier becomes active. A policy cannot earn the same forward shaping or landing reward repeatedly by backing up and returning.

A stable crossing requires all four feet to have landed at least 15 mm beyond the far edge and remain beyond it; the robot's collision geometry to clear the edge by 5 mm; at least two supports on the floor; upright component ≥0.85; angular speed <2.5 rad/s; no chassis contact or active rear-foot repositioning. Five consecutive valid decisions (1 second) complete a barrier. Intermediate barriers give +12 and advance the active obstacle, preserving robot pose, velocity and physics time. Last barrier completion earns +40. Falls/corridor exits cost -25 and timeouts cost -5.

Today's changes include hip mounts in geometry clearance and latch chassis-barrier contact across all 100 physics substeps. Consequently momentary collisions cannot vanish from the end-of-decision reward. Completed courses require reset to step again.

The front high-step crawl remains eligible after meeting the ordinary stable physical completion criteria.

### C. Reward hacking through short discount horizons

Here is the deeper RL interview point. The course runs at 5 decisions per second. Gamma=0.99 discounts a reward 600 decisions (120 seconds) later to only 0.0024 of its initial weight. At the possible 1,800-decision course horizon it is almost zero. A policy can prioritize an early milestone and ignore a late failure or final completion.

We evaluated the same 32 course rollouts across eight seeds (learned course PPO, low clearance, high clearance and turn-only policies). No failed raw return outranked a completed episode. Yet 10 failed-success pairs were reversed by the checkpoint's gamma=0.99. Recomputing the same trajectories with gamma=0.9995 reduced those discounted inversions from 10 to 0.

| Discount | Weight at 120 seconds | Weight at 360 seconds | Ranking inversions in same audit |
| --- | ---: | ---: | ---: |
| 0.99 | ~0.0024 | ~0.000000014 | 10 |
| 0.9995 | ~0.741 | ~0.406 | 0 |

The trainer now accepts --gamma 0.9995 for a new refinement run. A longer discount horizon makes final completion/failure meaningful for a long task. This is a counterfactual score comparison of fixed trajectories. New PPO training under that discount and evaluation on fresh scenarios is required to measure whether it learns better policies. Higher gamma can increase variance.

Source [course reward audit](../training/course_reward_audit.json).

### How I will use reward-hacking analysis to improve Midori

1. Define a success predicate separately from numerical reward using physical geometry, contacts, body stability and actual completion.
2. Create fixed, idle, turn-only, maximal-clearance and deliberately oscillating baselines. Search for high-return failure and reward-ranking inversions.
3. Log per-step reward components, raw and discounted episode returns, fall, collision, boundary-exit, timeout and task success.
4. Inspect compromised trajectories and identify the exploited proxy term.
5. Replace exploitable event counters with bounded shaping, once-only milestones, stable completion requirements and a task-appropriate horizon.
6. Test on matched seeds with the same checkpoint to isolate the reward change.
7. Refine a copied policy with the corrected environment and discount. Choose candidates by completion rate, fewer falls, fewer boundary exits, then mean return.
8. Compare old and new policies under the same final evaluation criteria on disjoint held-out environments. Keep failures and report confidence based on the sample count.
9. Add difficult terrain, different friction, sensor noise, moving obstacles, and camera viewpoint variation as curriculum stages.
10. Extend independent task metrics with energy, time, smoothness, contact force and physical clearance where measured data are available.

Potential-based shaping is a formal option. If Phi(s) represents a suitable potential, for example negative remaining distance, use F(s,a,s')=gamma*Phi(s')-Phi(s) with consistent terminal handling. This can preserve optimal policy preferences under its standard assumptions. Our high-water progress system instead uses practical task-specific shaping and therefore requires independent evaluation.

Do not present reward hacking as a technique for obtaining artificially impressive reward. Present the audit and mitigation workflow as a method for making the MDP's objective better aligned with real success.

## 14. Results worth quoting

| Experiment | Verified result |
| --- | --- |
| Historical 10M imitation | 0.6732° held-out joint target MAE |
| Historical refined navigation | 20/20 held-out goals |
| Historical refined wave | 20/20 valid waves |
| Refined single-climb, 1.5–3 cm | 18/20 |
| Historical low course, 1.5–2.5 cm | 18/20 before optional recovery on 52000–52019 |
| Taller 1.5–4 cm course after transfer | 6/20 |
| Historical front recovery paired on 60 courses | 44/60 → 57/60, no falls; two earlier successes regressed |
| New course scoring regression on 93000–93019 | 12/20 → 18/20 with recovery, no falls |
| New wave audit on 94000–94019 | 20/20 trained; 0/20 each stationary baseline |
| New navigation audit on 94000–94007 | 7/8 learned; 1/8 always-forward; 0/8 idle, turn-only |
| New course audit on 94000–94007 | 8/8 learned with recovery; 5/8 low clearance; 6/8 high clearance; 0/8 turn-only |
| Full mapped patrol | 6/6 tasks, including wave and return to A; 321 simulated seconds |

Task completion, joint-prediction MAE and reward are different measurements. Avoid calling the 0.673° MAE a robot-wide accuracy percentage. The 60-course result is historical evidence; the 20-course regression uses new scoring. The eight-scene results are small evaluations with fresh seeds. Report all denominators and limitations.

Mean episode duration includes unsuccessful attempts unless specified otherwise. No falls in these experiments do not guarantee safety on physical hardware. Taller obstacles remain challenging.

Sources: [training guide](../training/README.md), [historical refinement](../training/refinement_20261128), [terrain experiments](../training/terrain_curriculum_20261128/results.json), [course regression](../training/course_v3_regression.json), [new navigation audit](../training/navigation_reward_audit.json).

### Teacher-forced versus closed-loop evaluation

An offline test compares a predicted joint angle with expert targets on recorded observations. In teacher-forced simulation, the teacher controls motion as we compare predictions to the contemporaneous teacher target. Closed-loop evaluation lets the student produce actions and measures its actual trajectory. Small errors may accumulate and produce unseen states. DAgger-style teacher correction on learner-visited states and diverse disturbances are remedies.

## 15. Current perception and upcoming three-model training

### Implemented interfaces

The command router strips common name/politeness prefixes and matches a bounded vocabulary of go-to-checkpoint, wave, look, cross, stop and basic movement. Unknown phrases cannot start a skill.

Whisper Base integration accepts microphone and PCM WAV input sampled at 16 kHz. Speech processing cancels active simulated movement. MobileNetV2 can classify the camera image through optional packages and downloaded/local weights. The chassis camera is 320×240 by default, field of view 75°. The existing perception notebook uses grouped data for an intended three-class model (clear, low_barrier, blocked). A terrain gate samples every simulated second and latches stop after two consecutive blocked predictions at confidence ≥0.85. Inference failures or invalid prediction distributions also stop movement.

The camera-conditioned course extension adds three scene probabilities and sample age to the 63-state observation, giving 67 inputs. A warm start pads network input weights for the four features with zero, preserving initial action/value outputs before training a candidate. The suitable trained model is required.

### Planned models and datasets

| Model | Responsibility | Data |
| --- | --- | --- |
| MobileNetV2 | Scene classification | ImageNet-pretrained model + custom terrain labels |
| YOLO Nano detector | Object/person/obstacle localization | COCO-pretrained model + custom bounding boxes |
| YOLO26n-Depth | Calibrated metric depth | Pretrained model, indoor RGB-D (NYU Depth V2/Hypersim) and simulated depth |

Model references: [MobileNetV2](https://huggingface.co/google/mobilenet_v2_1.0_224), [YOLO depth](https://docs.ultralytics.com/tasks/depth), [COCO](https://cocodataset.org/), [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [Hypersim](https://github.com/apple-aiml-research/ml-hypersim).

YOLO26n-Depth has 6.3M parameters in the published [model documentation](https://docs.ultralytics.com/models/yolo26/). Depth Anything V2 Metric Indoor Small (24.8M) is a useful higher-capacity comparison. Actual phone speed and accuracy depend on resolution, backend, quantization, and sustained compute. Benchmark both if needed.

The existing camera dataset generator makes 540 RGB examples from 180 grouped scenes, each with a clear, low-barrier and blocked view. It varies lighting, floor, object appearance and approach. The planned unified dataset should start with around 10,000 diverse simulated views; this is a target, not an existing dataset size.

Capture for every viewpoint:

- RGB image and scene category.
- Object labels and bounding boxes or masks.
- Dense metric ground-truth depth and valid-pixel mask.
- Camera calibration and 3D obstacle geometry.
- Robot pose, timestamp and independent scene ID.
- Varied near-floor objects, shadows, small barriers, widths and heights, backgrounds and angles.

Use shared scene-grouped train/validation/test partitions so frames from one simulated or recorded room do not leak between sets. Include real low-height camera recordings for transfer. Train pretrained classifier/detector on separate GPUs concurrently when suitable, and use dual-GPU depth fine-tuning if supported. Two 16 GB T4 cards have independent memory; mixed precision and appropriate per-GPU batch sizes matter. The current perception notebook itself is single-GPU; a new combined workflow is planned.

### Sensor fusion and physical operation

1. Feed a timestamped RGB frame to the three models.
2. MobileNet supplies context, YOLO supplies boxes/classes, depth supplies estimated distance per pixel.
3. Back-project depth with camera intrinsics into 3D points and transform camera/body coordinates into a localized map.
4. Use temporal tracking and confidence/age checks. Update traversability and obstacle estimates for the route planner.
5. Execute bounded low-level commands and maintain a reactive stop mechanism for invalid/stale state.

A bounding box cannot by itself provide metric depth or traversability. The robot's very low camera height makes centimeter-scale obstacles particularly challenging; calibrate near-range depth with physical measurements. Localization and SLAM are necessary to navigate an unfamiliar environment.

### Phone and ESP32 deployment

The intended phone runs ASR, vision, localization, path planning and task decisions. ESP32 handles bounded, timestamped servo commands, real feedback and an execution watchdog. The simulator state includes perfect geometric and contact information, so the physical robot needs substitute estimates from appropriate measured sensors (IMU, joint feedback when available, contact sensing or inference, localization). Calibrate mechanics, servo neutral offsets, rotation signs, hard stops, current/torque and motion limits first. Measure real end-to-end inference latency, memory, sustained thermal performance and success with the actual robot.

## 16. Most expected interview questions and answers

### Project fundamentals

**1. What is Midori?** A simulation-first 12-servo quadruped integrating analytic locomotion, physics-informed behavior cloning, task-level PPO and known-map autonomous missions.

**2. Why a quadruped?** Four legs offer a useful support polygon and the ability to step over small obstacles. Three hinges per leg give foot-position control.

**3. Why MuJoCo?** It models rigid-body articulation, constraints, contact physics, position actuators, camera rendering and fast repeated rollouts.

**4. What is the architecture?** Hierarchical: bounded intent → route planner/skill dispatcher → learned task policy → analytic gait/IK → physical actuators. The 10M imitation model is a separate target-policy path.

**5. What is already autonomous?** Goal navigation and mapped patrols, waving and simulated obstacle courses. Unknown-environment mapping and hardware operation are upcoming.

**6. What is your main contribution?** The simulator, controller, data pipeline, physics-informed learning architecture, PPO environments, skill orchestration, recovery and rigorous evaluation. Attribute pretrained models and libraries appropriately.

**7. What is the most difficult problem?** Observer-dependent control, balance during foot lifts, recovering stalled legs, and ensuring a reward cannot declare incomplete physical tasks successful. Discuss the actual reward experiment and benchmarks.

### Mechanical and dynamic questions

**8. How many DOF?** Six free-body DOF plus 12 leg hinges. Quaternions explain the 19 qpos and 18 qvel values; there are 12 actuators.

**9. What do the joints do?** Coxa yaw rotates in the horizontal plane; femur and tibia pitch choose radial and vertical foot reach.

**10. Forward/inverse kinematics?** FK predicts position from angles. IK finds angles for a desired foot position using link geometry and the law of cosines.

**11. How does the gait work?** Divide the cycle into phase-shifted swings, keep stance supports, use smooth foot trajectories and solve IK at each target update.

**12. How do you maintain stability?** Shift toward the three-foot support triangle, control stance contacts and use posture feedback and reward. Gravity and actual physics still determine support.

**13. Why position control and torque limits?** A position actuator tracks angle using proportional-derivative behavior, bounded by simulated actuator capacity. Targets can lag or saturate.

**14. Why simplified collision geometry?** Capsules, boxes and toe spheres give predictable collision behavior while STLs preserve visual geometry.

**15. Why use body-frame observations?** Body-relative goal and foot positions make it easier to generalize across different starts and headings.

**16. How is a fall detected?** The base environment checks root height below 0.055 m or upright component below 0.35, and task-level failures also include arena/corridor exit.

**17. How does it climb?** PPO chooses clearance; the underlying crawl lifts and places feet. If a foot gets stuck, bounded rear-leg IK or optional front-recovery logic intervenes.

### Data and supervised learning

**18. How was the training data created?** Record successful teacher-controlled simulated trajectories at nominal 50 Hz, with clearly distinguished target and actual joint values.

**19. How much training data?** 360 episodes, 247,034 accepted rows, 90 episodes per movement task, 248/56/56 episode split.

**20. Why split by episode?** Overlapping time windows share observations; random row splitting causes data leakage.

**21. What is behavior cloning?** Supervised regression of expert actions from observed state and command.

**22. What is covariate shift?** When the policy controls the robot, its own errors can cause states absent in the training demonstrations. Collect corrective demonstrations from learner-visited states.

**23. What is DAgger?** Dataset aggregation, gathering expert labels on states encountered by the learned policy and training on the enlarged dataset.

**24. Why a Transformer?** Temporal relationships with previous swings, velocity, and contact history improve the context available to an action prediction.

**25. Explain self-attention.** Q, K and V projections allow weighting other historical tokens by learned relevance. Eight heads split the 512 hidden dimensions into 64 dimensions per head.

**26. How many parameters?** 10,333,986 for the imitation Transformer; separate PPO models range 46,981–110,093. See section 7 for derivation.

**27. Input and output?** B×64×54 history; 12 normalized joint targets, 18 predicted next velocities, 4 nonnegative support forces.

**28. Why tanh and softplus?** Tanh bounds normalized joint targets; softplus ensures force magnitudes are nonnegative in the auxiliary residual.

**29. Loss function?** Smooth L1 imitation plus 0.20 dynamics, 0.10 normalized vertical Newton residual and 0.005 action-change smoothness.

**30. Is it a PINN?** It borrows physics-residual learning. The implemented term enforces vertical force/acceleration consistency with gravity and contact masking. Full multibody dynamics and torques remain in MuJoCo.

**31. Why Smooth L1?** Quadratic response near zero and linear response for large errors, limiting outlier influence.

**32. How did you use dual T4s?** PyTorch DataParallel replicated the model, split a global batch of 256 and aggregated gradients. CUDA mixed precision and gradient clipping helped efficiency and stability.

**33. What is the 0.673° MAE?** It measures held-out imitation of joint targets, distinct from navigation success and stability in physical rollouts.

**34. What did you improve today in training?** Actual timing intervals enter the acceleration calculation, missing samples and invalid flags are rejected, identical loss weights/beta are used in train and validation and sample-weighted means support fairer checkpoint selection.

### RL fundamentals

**35. What is PPO?** On-policy actor-critic learning with a clipped ratio objective to limit probability changes relative to the rollout policy.

**36. Actor vs critic?** Actor proposes actions; critic estimates their expected future discounted task return through the state value.

**37. What is gamma?** The factor discounting future rewards. Use gamma=0.99 for the existing checkpoints; long-course audits show why testing higher gamma is worthwhile.

**38. What is GAE lambda?** Controls weighting of consecutive temporal-difference residuals. The model uses λ=0.95.

**39. Why reward shaping?** It provides learning feedback before final success. A well-shaped reward guides movement while preserving meaningful task objectives.

**40. What are the action spaces?** Nav 5 movement commands, wave two normalized continuous angles, climb four clearances and course twelve combinations.

**41. Why use separate PPO policies?** Different skills require different observations/actions and success criteria. This makes the control architecture modular and easier to evaluate.

**42. Is Midori fully Markov?** Observations include much of the state but omit exact gait/recovery history and some randomized variables, so current feedforward policies see partial information.

**43. What is curriculum learning?** Start with a simpler task such as short single barriers, then increase the number/height and randomization only after objective evaluation.

**44. Why domain randomization?** Varying friction, approach, geometry and starting pose can improve robustness to unfamiliar simulation and eventual physical conditions.

**45. What is the difference between termination and truncation?** Termination is intrinsic task completion/failure; truncation is an external cutoff. A finished gesture receives its final terminal score with zero continuation value.

### Reward hacking and evaluation

**46. What is reward hacking?** A policy finds behavior that maximizes the numerical proxy without doing the intended task.

**47. Give a concrete example in Midori.** Old stationary wave reward +108.52 with 0/20 successful waves; revised reward -23.52, while the trained checkpoint remains 20/20.

**48. How did you fix it?** Bound dense reward to 10; only credit supported airborne tracking; penalize failures by -25; require full valid motion at the natural horizon.

**49. How do you prevent repeated progress farming?** Use new high-water progress, once-only grounded foot bonuses, full geometry clearing and verified stable consecutive steps.

**50. Why latch transient chassis collisions?** An event can occur and disappear between 5 Hz policy decisions. Checking the physics steps preserves the contact's cost even if the snapshot is clear.

**51. Why does gamma matter for reward hacking?** With 600 decisions in 120 s, 0.99 discounts a terminal objective to ~0.0024. In the same 32 course rollouts, ten discounted failure/success inversions disappeared when rescoring with 0.9995. New training and held-out comparison is the next step.

**52. What makes a good reward audit?** Pair learned/fixed policies on identical seeds, inspect per-term reward sums and ranking inversions, measure success separately, and repeat on disjoint scenarios.

**53. How do you choose the best checkpoint?** Compare completion first, then fewer falls, fewer boundary exits and finally return on fixed validation seeds. Reserve other seeds for testing.

**54. How did recovery improve performance?** The bounded high-step crawl resolved front-foot stalls. Across prior 60 paired low courses, results improved from 44/60 to 57/60 with no falls. Some timeouts and regressions remain. The latest 20-course scoring regression preserved 12/20→18/20.

**55. Do high rewards mean autonomy?** The intended task and environmental performance decide autonomy. High return is useful if the objective is aligned and success is independently verified.

### Vision, planning and real hardware

**56. Why MobileNetV2?** Efficient lightweight classification for scenes using depthwise convolutions and inverted residual blocks.

**57. Why YOLO Nano?** Efficient detection provides object locations, classes and candidate obstacles.

**58. Why metric depth?** Distance and spatial geometry support free-space mapping, obstacle-height estimation and navigation. The depth scale must be validated using the robot's camera.

**59. What datasets will you use?** Pretrained ImageNet MobileNet, COCO detector, indoor NYU/Hypersim depth and our synchronized simulator dataset with RGB, boxes, depth, scene labels and calibrated geometry.

**60. How will you train three models on Kaggle?** Use task-specific pretrained models and labels, scene-grouped splits, separate GPU workloads for classifier/detector and a suitable multi-GPU depth training strategy. Profile memory and validation.

**61. How will you fuse outputs?** Combine timestamped scene confidences, detection boxes and calibrated depth points to estimate obstacles and traversability with a localized map.

**62. Does Midori use SLAM?** The current simulator gives pose and predefined walls. Unknown room localization, mapping, loop closure and perception-driven planning remain future work.

**63. What path planning algorithm?** Dijkstra on a visibility graph of expanded axis-aligned wall corners with Euclidean edge costs. Split lengthy legs into the PPO training range and verify clear line of sight when advancing waypoints.

**64. Why phone and ESP32?** The phone handles compute-heavy inference and task planning; the ESP32 can handle hardware I/O and bounded servo commands with an appropriate watchdog and feedback interface.

**65. What is sim-to-real?** Transfer learned behaviors to a measured robot. Account for motor and contact dynamics, sensor availability, calibrated geometry, latency and constrained commands with staged testing.

**66. What are your current limitations?** Taller obstacle failure/timeout, known-map dependence, unverified monocular close-range perception, real robot observability and uncalibrated servos.

**67. If you had more time, what would you improve?** Fine-tune perception and validate close-range metric depth, add localization and local planning, test safe hardware control, and experiment with better long-horizon reward/discount and more varied training data.

**68. Why not use one large model?** Modular policies allow bounded compute, targeted labels/rewards, compatibility checks and easier failure diagnosis. Multi-task shared-backbone learning is a useful future experiment.

**69. Describe a failure and how you fixed it.** Explain front-foot stalls or the wave reward loophole, identify the cause, patch the controller/reward, compare the same starting checkpoint on fixed seeds and acknowledge remaining failures.

**70. How do you establish reproducibility?** Code and checkpoint versions, saved reward terms, dataset split IDs, seed ranges, paired evaluation, reported failure modes and automated test runs.

## 17. Demo commands

Run from the project root. Once dependencies are installed these tests and motion demonstrations use bundled CPU policies.

~~~powershell
uv sync --locked
uv run --locked python -m unittest discover -s training -v
uv run --locked python -m midori_assistant --scene course --seed 32000 --obstacles 3 --headless --fast --offline --command cross
uv run --locked python -m midori_assistant --map examples/patrol.json --headless --fast --offline --command "go to A" --command wave --command "go to B" --command "go to C" --command "go to D" --command "go to A"
uv run --locked python training/evaluate_policy.py --command backward --duration 3 --settle 1 --output mujoco/logs/interview_evaluation.json
uv run --locked python training/audit_rewards.py --skill wave --seed 94000 --episodes 2 --output mujoco/logs/interview_audit.json
~~~

Remove headless and fast for a visible paced run. Use fresh output filenames. The saved patrol figure and detailed benchmark reports can demonstrate results quickly without waiting several minutes of simulator time.

## 18. File-by-file map of important source modules

| File or folder | Responsibility |
| --- | --- |
| mujoco/hello.xml and assets/ | Robot kinematics, estimated dynamics, joints, contacts and visuals |
| mujoco/gait.py | Joint ordering, gait geometry, inverse kinematics, target bounds |
| mujoco/control_test.py | Manual simulator, joystick-style controls, teacher correction capture |
| mujoco/episode_recorder.py | Episode CSV and JSON |
| mujoco/camera.py | Front-facing camera RGB frames |
| mujoco/goal_navigation_env.py | Goal-relative Gymnasium task |
| mujoco/skill_envs.py | Base wave and climbing environments |
| mujoco/refinement_envs.py | Physical completion and refined rewards |
| mujoco/terrain_env.py | Randomized course, barrier sequence and front recovery |
| training/physics_policy_10m.py | Transformer, data preprocessing and composite objective |
| training/evaluate_policy.py | Scripted/learned/teacher-forced simulation comparisons |
| training/analyze_policy_commands.py | Held-out per-command imitation MAE |
| training/train_goal_ppo.py, train_skill_ppo.py | Base PPO trainers |
| training/refine_ppo.py | Continuation, reward audits, checkpoint selection |
| training/initialize_course_policy.py | Actor combination and transfer |
| training/audit_rewards.py, benchmark_recovery.py | Negative baselines, reward checks and paired terrain benchmarks |
| training/refinement_20261128 and terrain_curriculum_20261128 | Historical checkpoint evidence |
| midori_assistant/intents.py | Language command routing |
| midori_assistant/arena.py | Known-map planner and geometry |
| midori_assistant/simulation.py | Task dispatcher and continuous shared simulator |
| midori_assistant/perception.py, camera_course.py | Voice/vision integration and camera-conditioned observations |
| training/kaggle_multimodal.ipynb | Current optional single-GPU perception learning workflow |
| pyproject.toml, uv.lock | Locked Python dependencies |
| .github/workflows/simulator.yml | CI simulator verification |

## 19. Last-minute revision order

1. Memorize the 30-second explanation and section 2 numbers.
2. Draw the system architecture and explain where the 10M Transformer actually runs.
3. Be able to derive joint DOF, input sizes, parameter counts and the physics loss.
4. Explain PPO's actor, critic, clipping, gamma and GAE lambda.
5. Memorize the two reward-hacking examples and discount comparison.
6. Quote recovery, wave, patrol and imitation results with their task-specific denominators.
7. Explain the camera-model training plan, physical deployment gap and how to measure the next improvement.

The detailed [training guide](../training/README.md) and [simulator guide](../mujoco/README.md) provide additional reproduction commands.
