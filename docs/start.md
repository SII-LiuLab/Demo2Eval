# From one recording to a verified replay

[简体中文](start.zh-CN.md) · [Installation](setup.md) · [Command reference](guide.md) · [Refinement](refinement.md)

Use this guide to replay measured motion in Isaac Sim and decide whether a scene is ready for policy evaluation. Run the commands from the checkout root.

| Starting point | Next step |
|---|---|
| No hardware or data yet | [Run the synthetic example on CPU](../README.md#start-on-cpu). |
| A new recording | [Check the channels](#recording) and build a draft. |
| A calibrated scene and robot model | [Bind the inputs and replay](#replay). |
| An existing run directory | [Read the verdict](#verdict) or [locate the files](#workspace). |
| An accepted scene | [Compare policy timing](#policy). |

## Recording

`init` prepares a case for joint-position arms with one normalized parallel-gripper opening per arm. The current bridge supports one robot family per scene. A new hand, torque control or missing joint feedback needs an adapter. A video alone cannot determine actuator limits, unknown camera poses or metric size.

Set the shell variables below to your own paths. For the first CPU check, only `RECORDING`, `HARDWARE` and any required `BINDINGS` are needed.

| Shell variable | Point it at | Check |
|---|---|---|
| `RECORDING` | RoboDojo episode HDF5 or [supported recording directory](guide.md#select-a-real-recording) | Keep original timestamps, raw samples and camera identities. |
| `BINDINGS` | Local data mapping YAML | Omit the flag when the format is self-contained. Bind every arm and each omitted unit. |
| `HARDWARE` | Embodiment YAML | Use exported URDF and USD with matching links and actual finger travel. |
| `SCENE` | Completed scene YAML | Same episode, arms, calibrated cameras, legal reset and frozen task. |
| `RUNTIME_PYTHON` | [Native interpreter](setup.md#native-runtime) | Use the venv entry point, including for symlinked interpreters. |
| `BUDGET` | Local copy of [the budget](../configs/budget.yaml) | Set a positive GPU budget in hours and a disk limit. |

For nominal hardware descriptions, see [Piper](../configs/robots/piper.yaml), [Piper X](../configs/robots/piper_x.yaml) and [ARX X5](../configs/robots/arx_x5.yaml). Copy one locally, bind the URDF and USD, then verify the joint order, finger signs and hardware revision. If `missing_model_files` is nonempty, you can inspect the recording draft but must supply the missing files to bind the native scene.

### 1. Map the signals

<details>
<summary>Example YAML for a two-joint arm and parallel gripper</summary>

These two files illustrate a two-joint arm. Replace every name and value from the actual recording and hardware. The gripper signal ranges from closed to open. The physical coordinates can have opposite signs. Use the actual joint limits for native replay.

**Recording bindings**

```yaml
episode: recording_001
joints:
  left: [joint1, joint2]
joint_unit: rad
gripper_unit: normalized_opening
provenance: {kind: measured, source: "Replace with the actual channel definition"}
```

**Hardware description**

```yaml
family: example_arm
urdf: model.urdf
usd: model.usd
base_link: base_link
tool_link: flange
arm_joints: [joint1, joint2]
fingers:
  - {joint: finger_a, closed: 0, open: 0.04}
  - {joint: finger_b, closed: 0, open: -0.04}
tool_offset_m: [0, 0, 0]
opening_command_range: [0, 1]
provenance: {kind: estimated, source: "Replace with the hardware revision and measurement"}
```

</details>

Keep the URDF and USD together with matching names, for example `model.urdf` and `model.usd`. Hardware paths are relative to the description. Check the [transmission contract](../demo2eval/domain/embodiment.py) for revolute fingers and measured nonlinear opening curves. For bimanual input, use distinct arm names and one set of recorded samples per arm. Use the actual source rate when timestamps are absent and document any estimate. Never reconstruct a clock from a convenient video FPS.

When motor joints and contact pads differ, set `contact_links: [left_inner_finger, right_inner_finger]` in the embodiment YAML using the actual URDF and captured link names. This selects the bilateral contact channels. Keep the driver mapping in `fingers`. A single-driver gripper without a pad binding exposes whole-arm contact only.

### 2. Check the recording on CPU

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --output workbench/draft
```

Read `workbench/draft/intake.json`. Check the instruction and episode ID, joint order, first readings, sample counts, time spans and missing inputs. `scene.draft.yaml` is deliberately incomplete. Unknown fields require a measurement or a labeled prior. Retain source hashes and do not edit the recording.

### 3. Complete the metric scene

Follow [seed preparation](guide.md#prepare-the-seed-scene). Use one world frame in metres, joints in radians, and quaternions in xyzw order. Establish the base poses, camera intrinsics and fixed or link-mounted extrinsics. Check views outside the fit set. Confirm that the camera sees past its own housing.

Bind visual geometry, collision pieces and mass properties separately. Check support height, openings and finger clearances against more than one view. Use observed reset frames, never the final pose. Define the instruction, ordered interactions, release and stable support before replay. Keep one counterexample and one valid alternate completion. Use `kind: diagnostic` with `predicate_version: model-admission-1` and `objects: []` if no task evaluator exists. Such a scene can collect contacts but cannot be certified.

**Before binding a scene**, save your edits in a separate YAML file and point `SCENE` to it. Give each `init` command a new output directory. After the first launch, use the same run directory and ledger for that experiment.

<details>
<summary>Optional · reuse a calibrated rig for a different demonstration</summary>

Set `STATION` to a YAML file with `world_frame`, `sensors` and an `arms` mapping keyed by arm name. Each arm contains only `pose`, `actuators`, `provenance` and optional `gravity_compensation`. You can specify `physics_dt_s` and `solver`. Leave out previous joint resets, objects, predicates and outcomes. Check camera and base calibration against the new recording.

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --station "$STATION" \
  --python "$RUNTIME_PYTHON" --robodojo "$PWD/RoboDojo" \
  --budget "$BUDGET" --output workbench/rig-check
```

The result is an object-free diagnostic scene bound to the new measured start. Add the observed objects and task in a copy, then bind that file with `--scene`. Use exactly one of `--station` and `--scene`.

</details>

## Replay

### 4. Bind inputs and preflight

Install the [native runtime](setup.md#native-runtime) first. Copy `configs/budget.yaml` to a local path, set a positive `gpu_hours` allowance, and point `BUDGET` at that copy. The shipped example allows CPU work only.

```bash
uv run --no-sync demo2eval init "$RECORDING" \
  --bindings "$BINDINGS" --embodiment "$HARDWARE" --scene "$SCENE" \
  --python "$RUNTIME_PYTHON" --robodojo "$PWD/RoboDojo" \
  --budget "$BUDGET" --output workbench/case
uv run --no-sync demo2eval --workbench workbench refine workbench/case/case.yaml \
  --output workbench/case/run --check
```

The initializer reads frame-zero joint and gripper values from measured state. It writes a new copy of the scene, a case, an intake report and `source-start.json`. It does not change your source scene. It checks declared identities, camera sizes, native model inputs and replay drives. Source hashes establish identity, not the correctness of estimated poses.

If an earlier ledger exists elsewhere, add `--history /path/to/ledger.sqlite` for each one. If a measured reset lies outside a nominal joint limit, verify the hardware definition first. `--initial-joint-tolerance-rad` documents a justified reset envelope up to 0.02 rad. It does not clip the trajectory. Inspect `registration_conflict`, unknowns and clearance minima even when preflight exits successfully. To enforce the support check, set `support_instance` in the case before the first run.

### 5. Run and diagnose the seed

```bash
uv run --no-sync demo2eval --workbench workbench refine workbench/case/case.yaml \
  --output workbench/case/run --until-round 1 --no-dashboard
```

A checkpoint records where the run stopped. Inspect the latest round in `workbench/case/run/run.json`. Once capture finishes, read the scene, native report and paired images together.

```bash
ROUND=workbench/case/run/rounds/001
uv run --no-sync demo2eval diagnose --scene "$ROUND/scene.yaml" --rollout "$ROUND"
```

<details>
<summary>Diagnose a missed grasp, a slip or an occluded camera</summary>

With a saved `contacts.npz`, query a window locally. Replace the example body, links and seconds with the identities in your capture. Check simultaneous opposing loads and the time the object loses support.

```bash
uv run --no-sync demo2eval diagnose --scene "$ROUND/scene.yaml" --rollout "$ROUND" \
  --subject brush --window 8.3 12.6 --partners left/gripper_link1 left/gripper_link2 \
  --palm-link left/gripper_base
```

| Observation | Next action |
|---|---|
| Missing or mismatched channels | Correct the mapping at the source. Keep measured state and action targets distinct. |
| Contact on one side only | Check mount, fingertip geometry, gripper travel and object location before adjusting friction. |
| Two pads load, then the object stays on the table | Inspect support loss, opposed loads, handle cross-section and slip at the same time. |
| Lower image error but black wrist views | Inspect camera housing and clipping. Reject the camera fit if it loses visibility. |
| Native success but no paired images | Restore the missing evidence before comparing appearance. |

</details>

<a id="verdict"></a>
### 6. Verify the adopted round

```bash
uv run --no-sync demo2eval verify workbench/case/run
```

A successful check reports `first_verified_start` and `adopted_round`. One counts native starts for the recording across the supplied ledgers. The other identifies the selected scene in this run.

| Result | Interpretation and next step |
|---|---|
| `success` | Check the adopted round and the paired images. Confirm that the predicate covers the real instruction. |
| `failure` | The task missed a required condition. Start with the earliest visible mismatch. |
| `unverified` | Read `physics.checks`. A stack can stand at the end even when the gripper penetrated a block by more than 1 mm. |
| `unavailable` | Inspect the native job log and inputs before changing the scene. |

To try one change, use a [local proposal](guide.md#submit-a-local-proposal) or an [authorized agent](refinement.md#roles-and-memory). A short run with `--diagnostic-until-s` spends a start and cannot certify a scene. Standard verification requires a qualified success within the first five starts. For a run declared with `engineering: true`, use `verify --engineering` and report `first_five_eligible` separately.

## Policy

### 7. Compare two clocks

Start with the [paired controller setup](setup.md#optional-asyncsim-controller) and [policy endpoint](setup.md#policy-servers-and-checkpoints). Use the [paired commands](guide.md#run-a-closed-loop-policy). Pass `--async-config` for both conditions, using the sync and async profiles respectively. Replace example delays with measurements.

Fix the scene, reset, predicate, camera identities, endpoint, checkpoint, seed, station profile, Serial and Direct. Inspect `interface_accepted`, the applicable timing audit and task success separately. Keep failures in the trial record. A timing mismatch invalidates a timing comparison even if the task succeeds.

<a id="workspace"></a>
## Run directories and permissions

The [initializer](../demo2eval/cli/initialize_case.py) binds a copy of the scene. The [replay loop](../demo2eval/refinement/loop.py) writes each candidate to its own round. The [verifier](../demo2eval/refinement/verify.py) checks the selected result against the archived inputs.

The examples set `--workbench workbench` and `--output workbench/case/run`. These paths are independent. Give each experiment an empty output directory. Resume with the same directory and ledger.

| Path | Writer and contents |
|---|---|
| `workbench/case/` | `init` creates the intake, initial scene and source hashes. Retain the recording and its configuration. |
| `workbench/case/run/` | The host writes `inputs.json`, `case.yaml`, `run.json`, a RoboDojo `backend/` copy, measurements and resource records. |
| `run/rounds/NNN/` | Each round gets a new `scene.yaml`, `runtime/`, trajectories, videos and scores. Optional subdirectories include `scene_architect-1/`, `scene_architect-2/`, `reviewer/` and `tools/`. |
| `workbench/ledger.sqlite`, `runs/`, `refine/` | The runner records jobs, snapshots, resource use and recording locks. Pass prior ledgers via `--history` across workbenches. |
| Other paths | The dashboard uses the checkout’s `workbench/.dashboard` or a user state directory. Temporary files, Isaac, GPU and model caches can live elsewhere. Optional CLI image generation first writes to the Codex image directory. |

The [model](../demo2eval/refinement/agent.py) returns a structured observation request, experiment or stop reason. The host checks the [measured parent](../demo2eval/refinement/proposal.py) and [editable fields](../demo2eval/refinement/candidate.py) such as instance poses, materials, permitted physics and camera parameters. Ordinary edits cannot change the recording, robot, task or scored geometry. Geometry preparation requires a separately declared and reviewed tool. Each new scene retains its parent and input hashes.

The default loop leaves source code, recordings, prompts and shared methods alone. Operator paths, tools and runtimes determine where files go. Filesystem and network isolation apply only to [supported tools configured for isolation](refinement.md#isolation). `--check` can create the workbench directory. `--prepare-only` can run tools and model calls. Neither starts the next full replay.
