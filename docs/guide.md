# Demo2Eval user guide

[Bring a new robot or recording](start.md) · [Adapter interfaces](#adapter-interfaces)

[Contact diagnostics, segmentation and bilingual offline review](refinement.md)

[简体中文](guide.zh-CN.md) · [Environment setup](setup.md) · [Replay gallery](../README.md)

Run the commands from the checkout root. This guide follows one case from a
recording to an accepted replay. Install the base Python host for the first
example. For native replay, complete the Isaac Sim and robot bundle steps in
[environment setup](setup.md).

## Run the CPU example

```sh
uv run --no-sync demo2eval doctor
uv run --no-sync python examples/offline.py workbench/first
uv run --no-sync demo2eval adapt workbench/first/mapping.yaml --output workbench/first/synthetic
uv run --no-sync demo2eval ingest workbench/first/synthetic --replay-source state --output workbench/first/ingest.json
```

The example creates `workbench/first/preview.glb` in metres, a synthetic source
export and a mapping file. `adapt` copies the RGB video, converts the declared
joint angles from degrees to radians, and records input hashes in
`synthetic/adaptation.json`. In `ingest.json`, expect one arm, one camera and 24
frames over about 1.92 seconds. Use a fresh output root to repeat the example.

## Select a real recording

Keep the recording and calibration files in a local directory. The following
examples use `workbench/example` for case inputs, results and the GPU ledger.

| Recording | Input to `ingest` | What to check first |
| --- | --- | --- |
| NPY/MP4 schema 1 | Episode directory | The metadata, camera MP4s, capture timestamps and arm arrays have matching identities and lengths. |
| RoboDojo HDF5 | Episode file | Use `--bindings` for channel names, units and timing choices. An `encoded_color` entry with `order: BGR`, an `evidence` file and a `provenance` claim corrects a camera whose decoded red and blue channels are independently known to be reversed. |
| DROID raw | Episode directory | Retain `trajectory.h5` and the declared MP4s. Check view serials, camera clock mappings and the arm channel order in the bindings. |
| Another numeric export | Mapping YAML | Use the adapter template to bind original arrays, clocks and one MP4 per camera into the NPY/MP4 layout. |

For an unfamiliar export, copy the mapping example and edit its paths and
episode before starting. Set its output directory name to the declared episode.
Use real integer Unix nanoseconds for the arm and real Unix milliseconds for
the camera. Keep gripper opening in [0, 1] under the declared mapping.
[Recording mapping example](../configs/adapt.example.yaml)

```sh
mkdir -p workbench/example
cp configs/adapt.example.yaml workbench/example/mapping.yaml
# Fill in the mapping. Use example-episode as its episode if you keep the path below.
uv run --no-sync demo2eval adapt workbench/example/mapping.yaml --output workbench/example/example-episode
uv run --no-sync demo2eval ingest workbench/example/example-episode --replay-source state \
  --output workbench/example/ingest.json
```

For a supported recording with explicit bindings, point `RECORDING` and
`BINDINGS` to your files. Drop the bindings flag for a self-contained export.

```sh
uv run --no-sync demo2eval ingest "$RECORDING" --bindings "$BINDINGS" \
  --replay-source action --output workbench/example/ingest.json
```

Read the receipt before constructing the scene. Check the episode ID, camera
samples, arm names and available controls. Choose a source that exists in the
recording. `wire` refers to sent commands, `action` to recorded action targets,
and `state` to recorded feedback. In the native case, `state-trajectory`
interpolates measured arm state for servo targets. Set `gripper_source` in the
case if the gripper uses a different channel source. Record that choice with
the result. Keep capture timestamps when video presentation FPS differs.

## Prepare the seed scene

Save the initial scene as `workbench/example/scene.yaml`. Its `case` must equal
the episode reported by intake. Use one right-handed metric world frame.
Translations and dimensions are in metres, quaternions use XYZW, and camera
optical axes use right, down and forward. Provide `[fx, fy, cx, cy]`, image
dimensions and the calibrated camera pose or mount.

Bind the robot's initial joint and gripper state to the recording and match it
to the USD bundle and embodiment. Give each physical object an instance, pose,
visual and collision representation. Check contact surfaces, mass and friction.
Set the task object names and success predicate from the task definition. Record
the provenance of geometry or poses that you estimated. `source_start` is
optional source and seed provenance with SHA256 hashes.

For a YAM recording in the NPY/MP4 layout, `seed-yam` assembles a seed from
your model source, object catalog, initial state, priors and task definition.
The scaffold below is for `stack_blocks` or `stack_blocks_medium`. Replace
the example IDs, hashes, observations and priors with your recording's values.
Set `EPISODE` to the recording directory and `YAM_MODELS` to the matching
i2rt checkout. In the catalog, identify each object by its observed camera
and frame and record the source video's SHA256. Copy the measured first
feedback row into the robot reset in `initial.yaml`. Use the same object names
in the catalog, initial state and task. Record the basis for estimated poses,
camera calibration and hardware priors. [YAM templates](../examples/yam-stack/)

```sh
mkdir -p workbench/example
cp examples/yam-stack/*.yaml workbench/example/
# Fill the four copied YAML files using your recording before invoking seed-yam.
uv run --no-sync demo2eval seed-yam "$EPISODE" \
  --model-source "$YAM_MODELS" \
  --catalog workbench/example/catalog.yaml \
  --initial-state workbench/example/initial.yaml \
  --priors workbench/example/priors.yaml \
  --task workbench/example/task.yaml \
  --output workbench/example/scene.yaml
```

On success the command writes `scene.yaml`. For input errors, correct the
identified field in the copied YAML or underlying recording binding. For
another task, match the shape, context and predicate to that task. The built-in
YAM initializer also accepts `put_the_coin_into_the_bin2` and
`put bottles in bin`. Other recordings can supply a case-specific scene.

For another embodiment, supply its matching robot description, USD bundle and
finger transmission in the scene. The environment guide covers robot asset
preparation and runtime paths. [Native runtime and robot assets](setup.md#native-runtime)

## Configure a case and a budget

Create local copies of these templates. Keep an existing `configs/local.yaml`
if your installation is already configured.

```sh
mkdir -p workbench/example
cp -n configs/local.example.yaml configs/local.yaml
cp -n configs/refine.example.yaml workbench/example/case.yaml
cp -n configs/budget.yaml workbench/example/budget.yaml
```

1. Set `isaac_python`, `robodojo` and `robot_asset` in `configs/local.yaml` to
   the installed paths. The case template reads those aliases.
2. In `case.yaml`, set `scene`, `recording` and `budget` to the real files or
   recording directory. `${project}` is the checkout root. Plain relative case
   paths resolve from the case file's directory.
3. Use `state-trajectory` and the `replay` hard servo profile for embodied runs. Set `gripper_source` for a separate recorded stream. Add
   `bindings` if required. Enter task and contact subject names from the scene
   when you supply `contact_subjects`.
4. Set `agents: null` for edits and review from the CLI. Choose a small
   `max_rounds` for the first run, such as three. A started native replay uses a
   round even if it fails. The GPU ledger also records queueing and preparation.
5. In `budget.yaml`, give native replay a finite positive `gpu_hours` based on
   episode length and candidate count. The example budget starts at zero for the
   CPU path. Set `artifacts_gb` according to the capture storage available.

Use `source_outcome: unknown` if you have no label for the original episode.
This field records the source outcome and leaves the native predicate responsible
for each replay's outcome. The default budget is five. With no eligible candidate a run stops after five starts.
`early_stop: null` disables the plateau check after success. The Scene Architect proposes the scene change or requests one batch of observations. Only paired, physically qualified results go to the comparison reviewer. See [the decision protocol](refinement.md). After a blocked decision, inspect its receipt before submitting a local proposal. A repeated invocation will not silently resubmit an uncertain model request.

The replay profile tracks joint feedback with zero-delay force drives and retains
effort and velocity limits. This project's minimum stiffness is 1600 for arms and
5000 for grippers, with minimum damping 40. Preflight checks the requested gains.
The replay audit compares the realized PhysX values. Policy evaluation retains
its own controller settings.

`--check` reports sampled finger collision geometry over a horizontal static box
named `table`. Set `support_instance` to an identified surface to block
non-diagnostic launches with over 1 mm of nominal overlap. Check `unobserved`
for missing measurements. Native contact measurements remain authoritative.

Run `uv run --no-sync demo2eval verify workbench/example/run` on a finished run.
It checks original inputs, task and physics evidence per round, camera coverage and
file hashes. The run needs an eligible success by the fifth native start and a
successful adopted round. Use the same ledger and list prior ledgers in `historical_ledgers`. Identical recorded bytes can be recognized across paths.

## Check the bindings and replay the seed

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --check

uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --until-round 1
```

The first command reports the task, episode, cameras, control sources,
round budget and watchdog bounds. Fix mismatches in the case or scene before
starting the second command. The second command runs the seed and checkpoints
after the first round when another round remains in the budget.

Keep the case, its output directory and the ledger together. A typical run contains:

```text
workbench/example/
  case.yaml                  Local input case
  budget.yaml                Native replay allowance
  ledger.sqlite              Jobs, GPU usage, and status
  run/
    inputs.json              Frozen paths and content hashes
    run.json                 Rounds, checkpoints, and selection
    rounds/001/
      scene.yaml             Scene used by this round
      replay.yaml            Native outcome and physics audit
      replay.npz             Clocks, control, motion, and contacts
      visual.yaml            Scores when matched frames are available
      top.mp4                One replay video per captured camera
      pairs/                 Saved matching source and replay frames
```

Only the files reached in a round are present. Use the round status and native
report together to tell a preparation or simulator failure from a completed
task failure.

## Review in the replay workbench

Both `refine` and `dashboard` register runs in the same local viewer for this
checkout. By default it listens on `http://127.0.0.1:8768/`. The workbench
continues to serve saved runs after a command exits. The printed link selects
the newly registered run.

```sh
uv run --no-sync demo2eval dashboard workbench/example/run --open
uv run --no-sync demo2eval dashboard workbench/example/run workbench/another-case/run
uv run --no-sync demo2eval dashboard
```

Choose a run and camera. **Latest** follows new rounds. Select a round in
the table to hold it. The task result, physics checks and adopted round are
separate decisions. The table shows mean SSIM across cameras and wall time
for replay and scoring.

For full frame sequences the player links the two videos by frame progress.
The slider uses replay video seconds. Some recordings encode a different
playback rate from the acquisition clock. Choose **Frame pairs** or **Events**
and click a sheet to inspect capture times. An event can use the nearest
recorded exposure. Offline reports contain verified sheets only.

| Panel | What to check |
|---|---|
| Physics | Inspect failed and unknown checks, penetration and tracking error. Peak lift is the highest simulated z minus its initial value. Net shift is the 3D distance from start to finish. Both are in mm. |
| Contacts | Check each arm and object for load duration, drift relative to the hand during unsupported motion and peak normal force. |
| Camera | Compare frame counts, maximum absolute capture offset and image metrics for this camera. Regions use estimated masks when available. Temporal residual measures change in adjacent image differences. |
| Review | Read the decision, change and proposed next step. Cache read rate divides reported hits by input tokens across calls with both counts. Open artifacts in the live viewer. |

A dash means missing evidence. Motion in simulation alone cannot establish
real-world trajectory error or policy agreement.

Pass `--open-dashboard` to `refine` to open the browser as replay starts.
Use `--no-dashboard` for a replay command that runs without a viewer.
`dashboard --remove workbench/example/run` removes an entry and preserves the run
files and the URLs of other runs. A damaged record shows an error on its own
entry. Use `dashboard --stop` to close the viewer and retain its saved run list. When
the default port is occupied, choose another with `dashboard --port 8770`
and use `refine --dashboard-port 8770` for the corresponding replay. The
viewer code and layout are the same on either port.

## Refine the scene

Use a structured proposal or a declared tool to make one interpretable
change against a measured round. Keep the recording and physics inputs fixed
for an appearance comparison.

### Submit a local proposal

Add new local assets to `assets` in the case before referencing them. Save
the proposal as `workbench/example/edit.json`. This example assumes round 1
has a `table` asset with an existing material.

```json
{
  "parent": 1,
  "change": "Adjust table roughness",
  "evidence": "Compare the overhead view at reset and left wrist at release",
  "edits": [
    {"path": "/assets/table/material/roughness", "value_json": "0.42"}
  ]
}
```

`value_json` is the replacement value serialized as a JSON string. Supply the
complete material object if the asset has none. Protected geometry and
unregistered assets are checked before replay.

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --proposal workbench/example/edit.json --until-round 2
```

### Try a background

Install [FlashWorld and its renderer](setup.md#flashworld-and-the-rasterizer).
Copy the [background packet](../configs/reconstruction/background.example.yaml)
and fill in a clean 704×480 RGB image and calibrated query cameras in the
scene's metric frame. Specify independent audit views and camera-Z depth where
available. Bind the [tool profile](../configs/reconstruction/tools.example.yaml)
in the case. After a successful seed replay, request the configured candidate.

```sh
cp -n configs/reconstruction/background.example.yaml workbench/example/background-packet.yaml
# Fill in the packet and set tool_profile in the case before continuing.
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --tool local-flashworld --until-round 2
```

Use one candidate source per round. Use `background depth` with at least two
calibrated fitting views for a depth-based candidate. Check any proposed field
against the original views and the native task and physics reports.

#### Import an existing Atlas field

Use `demo2eval atlas import --help` to bind your saved plan and state, downloaded
SPZ, and local decoder. For a first Gaussian background, specify a raster
profile and the static classes it may replace. Run
`demo2eval atlas audit PLAN STAGED_DIR` on the imported field. Bind the resulting local manifest in
the case and compare the next native replay against the source recording.

### Save the adoption decision

Copy the measured round's `number` and `scene_sha256` from `run.json`. Save
the following fields as `workbench/example/review.json` and replace the
example findings with the evidence from your run.

```json
{
  "round_number": 2,
  "scene_sha256": "<copy the measured scene hash>",
  "assessment": "The tabletop finish is closer in the overhead and wrist views.",
  "evidence": "Checked reset and release frames. The native task and physical audits passed.",
  "priority": "Inspect room coverage in the displaced wrist view.",
  "remaining_gain": "meaningful",
  "preference": "candidate"
}
```

Use `incumbent` to retain the previous selection and
`insufficient_evidence` if the comparison is incomplete. For
`remaining_gain`, use `meaningful`, `marginal` or `unknown`. Record a local
review when `agents: null`.

```sh
uv run --no-sync demo2eval --workbench workbench/example refine workbench/example/case.yaml \
  --output workbench/example/run --review workbench/example/review.json --until-round 2
```

This saves the decision at the checkpoint. You can also include
`--review` with the next proposal or tool when you are ready to continue.

## Run a closed-loop policy

Start with a reviewed scene, its legal reset and task predicate, and a compatible joint policy endpoint. Configure all three environments using [the runtime setup](setup.md#optional-asyncsim-controller). Set `RUNTIME_PYTHON` and `ROBOT_USD` to the paths in your local bindings.

### Pick the simulation clock

| Configuration | Inference and physics | Cameras |
| --- | --- | --- |
| [YAM synchronous](../configs/yam-policy-sync.example.yaml) | `synchronous_wait` holds physical time until the model responds. | Aligned capture, zero configured delay. |
| [YAM asynchronous](../configs/yam-policy-async.example.yaml) | `fixed` models the declared response delay. PhysX advances during inference. | Independently phased capture and packet delivery. |

Both use ManiMux Serial + Direct and the [same YAM station profile](../configs/robots/yam_station_source_load.yaml). Serial controls when the next action chunk is requested. The simulation clock controls what happens while that request is outstanding. Ordinary `evaluate` without `--async-config` is useful for a native smoke test with `--fixture-mode probe` and has its own execution path.

### Run one bound pair

Copy the endpoint template. Fill in the URL, model action rate, instruction and camera aliases. The endpoint returns absolute joint angles in radians and one opening in `[0, 1]` per arm. Keep `target_interpolation: direct`. Match the scene's `left` and `right` YAM arm identities and calibrated finger axes to the station profile. The 100 Hz controller stream and 150 Hz simulated SDK are separate from the endpoint's action rate and the scene's physics rate.

```sh
cp -n configs/policy-endpoint.example.yaml workbench/example/policy-endpoint.yaml
```

```sh
for mode in sync async; do
  uv run --no-sync demo2eval --workbench workbench/example evaluate \
    --scene workbench/example/scene.yaml --robodojo "$PWD/RoboDojo" \
    --python "$RUNTIME_PYTHON" --robot-asset "$ROBOT_USD" \
    --policy-config workbench/example/policy-endpoint.yaml \
    --async-config "configs/yam-policy-$mode.example.yaml" \
    --output "workbench/example/eval-$mode/report.yaml"
done
```

The async template uses illustrative delays and three example sensor names. For a benchmark, copy it under the checkout, set the measured response and camera delays and the scene's sensor phases, then pass that file. Use either seconds or frames for each delay. Keep the endpoint, assets, reset, layout, seed, task predicate and control profile paired across modes. Save each trial's actual checkpoint, software revisions and resolved configuration.

### Read the result

| Check | Where to look |
| --- | --- |
| Rollout finished and met the interface contract | `complete` and `interface_accepted` in `report.yaml`. Read the native task outcome separately. |
| Synchronous time stayed frozen | `synchronous_timing.passed` and `frozen_waits` cover every delivered reply. |
| Async used real physics steps and independent RGB | `continuous_timing.passed` covers the workers, actual image skew and overlap for each delivered inference. `physics-intervals-ns.npy` holds measured step intervals. |
| Both used the same low-level control | Compare the resolved station profile, the `*-station-scene.yaml` and `policy-actuation.npz`. The trace records actual joint feedback and delivered drive targets. |

The bridge lives in [`adapters/backends/asyncsim.py`](../demo2eval/adapters/backends/asyncsim.py). [`policy_timing.py`](../demo2eval/simulation/policy_timing.py) checks timing, and [`yam_actuation.py`](../demo2eval/simulation/yam_actuation.py) implements the station controller. Demonstration `replay --source state-trajectory` follows the recorded achieved motion using the replay profile and scores the scene's native contacts and task outcome. [Recording and replay](#check-the-bindings-and-replay-the-seed)

## Export a scene bundle

Bind the reviewed scene, robot USD and deployment clock sources in the
[bundle example](../configs/bundle.example.yaml). Keep the output outside the
source robot directory. Use relative robot mesh and texture paths inside the
robot bundle.

```sh
cp configs/bundle.example.yaml workbench/example/bundle-source.yaml
# Fill in the case, resource paths and timing before exporting.
uv run --no-sync demo2eval bundle create workbench/example/bundle-source.yaml \
  --output workbench/example/deployment-bundle
uv run --no-sync demo2eval bundle check workbench/example/deployment-bundle
```

Use OpenUSD for dependency discovery, or declare the reviewed relative sidecars
under `robot_dependencies`. The check verifies the packaged resource hashes
and scene layout.

## Pause, resume, and investigate

Reusing the same case, workbench and output directory resumes the recorded
study. To request a checkpoint at a specific round, use `--until-round N`
with the absolute round number. During a running replay, create
`workbench/example/PAUSE` to request a safe pause after its current work.
Remove the marker before resuming.

Earlier admitted inputs retain their content hashes. At a checkpoint, you can
add new candidate assets while retaining the previous bytes. Create a new run
directory for a changed recording, native configuration, scoring protocol or
budget. Keep measured replay artifacts read-only.

| Situation | Where to look |
| --- | --- |
| The plan cannot read a recording or asset | Check intake, the path alias in `configs/local.yaml`, and the explicit episode and scene bindings. |
| A queued job has not started | Check the queue events in the shared ledger, available GPU memory and remaining allowance. |
| Replay stops during startup or dynamics | Review the job log, `progress.json` when present, and `replay.yaml`. Start with the first failed preparation or physical readback. |
| The scene looks wrong with successful physics | Inspect the matched frames by phase and camera. Use calibration overlays, native labels, renderer coverage and the optional depth diagnostics to isolate which asset needs work. |
| A completed run is missing from the viewer | Add that exact output directory through `demo2eval dashboard RUN_DIR`. Its ledger can live in a different workbench. |

For individual exports and diagnostics, use `demo2eval export-video --help`
and `demo2eval diagnose --help`.

## Adapter interfaces

Use the package entry points to connect a recording, a robot and a runtime.
After the [CPU example](../README.md#start-on-cpu), inspect the first frame
and its timestamp without loading a simulator.

```python
from pathlib import Path
from demo2eval.adapters import datasets

episode = datasets.read_episode(Path("workbench/first/synthetic"))
arm, camera = episode.arms[0], episode.sensors[0].name
timeline = datasets.command_timeline(episode, arm, "state")
origin = datasets.recording_origin(episode, [timeline])
times = datasets.camera_times(episode, camera, origin)
print(episode.episode, times[0], datasets.frame(episode, camera, 0).shape)
```

| Package | Entry points | Boundary |
|---|---|---|
| [datasets](../demo2eval/adapters/datasets/) | `read_episode` reads one recording. `read_case(root, identity, bindings=...)` also resolves an NPY/MP4 collection and checks the episode ID. | Return an `EvidenceBundle`. Preserve named channels, units, original timestamps and missing observations. |
| [robots](../demo2eval/adapters/robots/) | `load_hardware` reads an embodiment. `describe` binds it to a robot spec. `validate_source` checks the supplied assets. | Use `geometry_models` for kinematics and `gripper_adapter` for measured opening. Keep joint signs, limits and transmission calibration with the hardware. |
| [backends](../demo2eval/adapters/backends/) | `validate_hardware`, `snapshot` and `compile_bundle` prepare native replay. `bundle` handles distribution. `asyncsim` owns controller setup and clock audits. | Write into a dedicated runtime. Keep success predicates in [simulation](../demo2eval/simulation/) and adoption decisions in [refinement](../demo2eval/refinement/). |

For a new adapter, include a small reproducible input, the expected units,
one ambiguous or failing case and the command you ran. Report CPU and native
evidence separately. Keep raw recordings, machine paths and credentials out
of public examples. Pin the original revision for an unfinished run.
