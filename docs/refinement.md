# Contact-first scene refinement

[中文](refinement.zh-CN.md) · [Guide](guide.md) · [Setup](setup.md)

Use a clean checkout with the vision extra. Keep recordings, credentials and run output outside Git. The core path remains `ingest`, a source-bound scene, `refine`, then independent policy evaluation. A video without metric scale or calibrated control can support image measurements, but cannot certify a physical replay.

## Validate before launching

```sh
demo2eval doctor --case workbench/example/case.yaml
demo2eval doctor --tools configs/tools.yaml --require isaac
demo2eval --workbench workbench/example refine workbench/example/case.yaml --output workbench/example/run --check
```

`doctor --case` checks the recording and native input files and converts URDF visuals for explicit robot descriptions in the host interpreter. It reports `native_verified: false`. With `--tools` all named requirements must pass. Omitting `--require` checks the entire supplied catalog. Import and file probes do not certify model inference or a GPU.

Set `seed_run` to a measured run directory and use the original recording's ledger to continue from saved evidence. The host checks the original job and artifact hashes. `--prepare-only` checkpoints a validated candidate before launch. Resume with the same output directory. `max_rounds` budgets new launches. When the first five recording starts are exhausted, `engineering: true` permits further experiments while `verify` still checks first-five eligibility.

Supply the recording's other ledgers in `historical_ledgers`. Starts with a different path still count when the ledger attests the same recording bytes. If a saved candidate fails a cheap preflight, pass `--reject-prepared` a JSON receipt with `candidate_sha256` and `reason`. The draft and receipt remain available for review, and the operation consumes zero starts.

New `init` drafts specify a 2 ms physics step. Existing scenes keep their step. Check `plan.replay_clock` before launch. The SDK prefers 50 Hz rendering with 25 Hz camera and observation settings. It uses a compatible cadence or request-driven capture on other grids. The recording still supplies the timestamps for actions and images.

A convex part may be usable for replay even if it fails the 1 µm surface check. See `replayable`, `replay_limit_m` and `valid` in `collision-audit.json`. The capture limit is the smallest of 1 mm, 3% of the shortest declared dimension and one quarter of the seating clearance when specified, with a floor of 1 µm. An approximate capture remains unverified. Missing, invalid or multiple hulls still block replay.

## Decide from evidence

The [Scene Architect](../demo2eval/refinement/prompts/scene_architect.md) returns a single structured decision for one measured scene.

| Decision | Required information | What the host does |
|---|---|---|
| observe | Which uncertainty could change the experiment, up to two named readbacks and two camera/frame requests | Measure on saved trajectories, then send one follow-up only if evidence changed. |
| propose | Measured parent, one optional preparation, related edits, prediction and veto | Apply the edit once, check protected fields and reject repeated dynamics before launch. |
| stop | Missing fact or reason to finish | Save the checkpoint and last measured parent. |

After a repeated physical discrepancy the [source reader](../demo2eval/refinement/prompts/source.md) sees the original frames only. A separate [reviewer](../demo2eval/refinement/prompts/reviewer.md) compares two successful scenes at matched times and can abstain. Neither role can change the task verdict. A setup failure and a task failure require different responses. Repair setup before tuning the scene.

Keep the matching ledger, case and inputs together. A changed role, model, reasoning effort, schema, prompt or ordered image set cannot reuse a different response. If an interrupted request has no confirmed result, inspect the receipt before another submission. Use local edits to continue. If the recording or frozen protocol changes, start a separate run. A complete HTTP 200 response previously rejected by local validation can be parsed again on an identical request. The host checks the role, inputs, provider and response hashes and preserves the original receipt.

## Measure before editing

```sh
demo2eval sample "$RECORDING" --bindings "$BINDINGS" --camera cam_head --frames 0 --prompts bowl --output workbench/example/source.npz
"$VISION_PYTHON" -m demo2eval.adapters.models.perception mask workbench/example/source.npz "$SAM3_CHECKPOINT" workbench/example/masks.npz
PYTHONPATH="${DA3_API_ROOT:+$DA3_API_ROOT:}${PYTHONPATH:-}" \
  "$VISION_PYTHON" -m demo2eval.adapters.models.perception depth workbench/example/source.npz "$DA3_DIRECTORY" workbench/example/depth.npz
```

For a separately installed DA3 inference adapter, set `DA3_API_ROOT` to the directory containing `depth_anything_3`. Test the import of `depth_anything_3.api.DepthAnything3` in that environment. Some distributions load video export dependencies during import.

Run from the checkout or install the package in the worker. The mask worker needs SAM3, the depth worker needs Depth Anything 3. The worker expects local model files. Keep the full episode ID, including slashes. Masks use original pixels. Network depth has its own grid and is an uncalibrated prior. Use a separate scale reference and held views before adopting a metric correction.

Copy [the contact toolbox](../configs/reconstruction/contact.example.yaml) and adjust its inputs. Add `blender` to the paths in `configs/local.yaml`. Set `tool_profile` to the copied file. Only configure tools whose resources exist. `mask-fit` associates visible instances and changes reset XY and optionally yaw, conditional on the existing support plane. It checks contour error and IoU. A visible improvement is not a grasp measurement. In local mode, `auto: true` admits automatic mask, support and wrist fits. With agents enabled the Scene Architect chooses from the available tool cards. Explicit `--tool` and `--proposal` stay available.

`blender-form` reads a local JSON recipe. The following examples use metres. The declared physical asset supplies the envelope. The second example illustrates two openings, not a complete rack inventory.

```json
{"form":"vessel","wall_m":0.0025,"base_radius_m":0.032}
```

```json
{"form":"rack","wall_m":0.003,"bore_m":0.0275,"slots_xy_m":[[-0.02,0],[0.02,0]]}
```

These operations replace a visual asset only. Inspect the GLB and check actual imported collision shapes independently. Recalibrate before changing a physical prior. Keep a different task or solver configuration in a new output with the same cumulative budget. For gsplat, set `raster_cache` to a writable, prewarmed cache for the pinned backend. Verify a cold build with the renderer probe before a time-limited episode.

## Task evidence

- `sequence` with `ordered-relations-1` binds `sequence.instruction` to the recorded text and names bodies in `sequence.relations`. A `support` relation requires an upward native contact and face alignment for dynamic supports. A `cover` relation checks a hollow collision volume and its local `opening_axis`. Define the `present` and `absent` relations in each phase and set `distinct_covers` when items need separate lids. Shared conditions persist across transitions. Every phase must hold for `stable_s`, with release in the last phase. Verification recomputes the phase history from the signed pose and contact arrays.
- `upright` with `upright-1` requires distinct objects, local +Z toward the top, a `seating` specification with `support_z_m`, `tilt_deg` and `clearance_m`, release and sustained stability at the support.
- `insert` with `seated-inserts-1` adds a dynamic rack in `container`, rack-local `slots_xy_m`, `rim_z_m` and `insertion_m`. Use the measured seated bottom Z in rack coordinates as `support_z_m`. Each axis must intersect a distinct opening, the lowest surface must meet depth and seat tolerances, the rack must be stable, the hands released and arms home. These are reconstruction protocols and need a task-specific comparison to the official rubric.
- `sort` with `sorted-baskets-1` maps each object to its own basket via `destinations`. Each basket needs a floor and four tapered wall hulls. All assignments, support paths, releases, home poses and stability checks must hold together.
- `hang` with `threaded-loops-1` uses a free rack as `container`. Set `hanging.support` to its static support, `support_z_m` to the tabletop height and `pegs_m` to rack-local endpoint pairs. For each opening, set `half_width_m` along local Y and define its convex outline `xz_m` on the negative Y face. The positive face shares that outline by default. For different outlines, supply `positive_xz_m` as well. The evaluator then checks the peg axis between the faces for obstructions. Verify both outlines against the collision mesh. Each distinct peg must cross both aperture faces while the rack supports the released items above the table and the arms are home.
- `diagnostic: true` is required for a diagnostic-only scene. Use `diagnostic_until_s` for a short keyframe run from legal reset. Neither can be promoted. Enable `capture_contacts: true` for optional per-point impulses. It adds memory and storage cost.
- `best_diagnostic_round` is an exploration parent only. `best_round` keeps the adopted eligible version. `score_best_round` records the successful SSIM leader. Inspect `task.status`, physical checks and comparisons even when a run has finished.

## Roles and memory

Leave `agents: null` for local use. For an explicitly authorized HTTPS Responses provider, supply `DEMO2EVAL_RESPONSES_URL` (base URL including the API version) and `SUB2API_API_KEY` in the calling process only. Credentials do not belong in YAML. This mode transfers the selected review images and prompt to that provider. The separate CLI transport is still available for local Codex and texture operations.

```yaml
agents:
  transport: responses
  model: gpt-6.3-astra
  architect_effort: max
  reviewer_effort: max
  timeout_s: 480
  event_first: true
```

<a id="cache"></a>
### Separate three kinds of reuse

| Layer | Match | Work saved |
|---|---|---|
| Local role receipt | Same call directory, role, transport, model, effort, prompt, schema, ordered images and verified response | The entire request. Only confirmed replies can be recovered. |
| Measurements and scenes | A measurement binds its parent, capture, implementation, inputs and arguments. Whole-scene and dynamics hashes serve separate checks. | Repeated measurements or physics replays with unchanged dynamics. Diagnostic rules differ. |
| Provider prefix | The provider controls reuse. Requests put the role, physics fields and tool inventory before the task, parent, images and current evidence. New close-ups and feedback come last. | May reduce input computation. Upload, reasoning and output still take time. |

Inspect `provider.usage`, `first_event_s`, `first_output_s` and `elapsed_s` in `rounds/NNN/scene_architect-*/receipt.json`. Compute **Σ cached_tokens / Σ input_tokens** over calls reporting both counters. Report missing counters, timeouts and total wait separately. Matching `prompt_cache_key` values cannot guarantee a hit. For slow first output, inspect reasoning usage and queuing. Measure startup, simulation and scoring separately.

For a two-link gripper, `nominal_reset_reach` reports the nearest initial object and the bounding-box separation of both fingers at each of the first twelve closing strokes. The object can move during contact. A zero separation alone cannot establish a grasp.

The GPU ledger does not cap model spending. Set provider-side spending limits and a replay budget before starting.

Enable `event_first` to include an original reset view in the physical decision. The context contains the measured parent, current discrepancy, two recent outcomes and up to two relevant counterexamples. Repeated failures and the retained parent can draw on older evidence. Native evidence stays on disk. The follow-up has the same binding plus its new observations.

Use `contact-audit` for load, timing and relative motion, `collision-readback` for the collision inventory or a local clearance window, and `control-audit` for applied targets. A request with `contact_window` names a subject, partners, and start/end in seconds. A typical request is shown below. Use the actual identifiers from your capture.

```json
{
  "kind": "observe",
  "evidence": "Did both fingers load before the object lost table support?",
  "trial_verdict": "unmeasured",
  "experiment": null,
  "closeups": [],
  "measurements": [{
    "tool_id": "contact-audit",
    "measurement_rounds": [1],
    "contact_window": {
      "subject": "brush", "partners": ["left/gripper_link1", "left/gripper_link2"],
      "start_s": 8.3, "end_s": 9.7, "palm_link": "left/gripper_base",
      "opening_threshold": null, "reference_axis_local": null
    }
  }]
}
```

`pad-surface` is an optional GPU probe. The [tool catalog](../demo2eval/refinement/tools/catalog.py) records capability and capture requirements. Only trusted local tools are supported. An environment allowlist and process group do not provide filesystem or network containment. For an untrusted executable, use a separate isolated environment. CLI sessions disable shell, plugins and web search. Only the [texture task](../demo2eval/refinement/prompts/texture.md) can request image generation. Hosted backends receive the selected text and images. Review their contents and spending limits first.

## Check spatial alignment and choose a tool

Use original pixels at their capture times. If several views drift together, inspect the world frame, support height and clocks. For a wrist-only offset, compare stationary corners with moving fingertips. A fingertip alone cannot identify the relative poses of the camera, robot base and object.

| Question | Tool or field | What to check |
|---|---|---|
| Shape and occlusion | `closeups` | Specify the camera, original frame, pixel box and question. Inspect the matched source and replay. |
| Calibration and layout | `camera-registration`, `planar-registration` | The first suggests a mount or fixed pose and focal length. The second checks an object on a known plane. |
| Contact and handoff | `control-audit`, `contact-audit`, `collision-readback` | Check control timing, then bilateral loading for each hand. One receiving finger touching the object cannot establish a transfer. |
| Rigid appearance | `blender-form` | Changes the GLB only. Check the collision envelope, openings, mass distribution and grip separately. |
| Static Gaussians | `atlas-plan`, `background-artifact` | Check the offline RGBD packet and upload size. Bind a registered metric field after physical success. |

Declare only available operations in the tool profile. Choose a tolerance before fitting based on the image scale and the permitted spatial error. The example uses ten pixels.

```yaml
actions:
  - id: wrist-check
    operation: camera-registration
    camera: cam_left_wrist
    target: station
    reference: ${project}/workbench/example/landmarks.yaml
    max_rmse_px: 10
    aim: Compare projected fingertips and table landmarks on disjoint frames.
```

Annotate all views using [CameraReference](../demo2eval/domain/protocol.py). Bind the episode, metric frame and hashes of the original streams. Pair each `point_m` in world or `robot/link` coordinates with its `pixel_xy`. Use at least two `fit` frames and one disjoint `check` frame per view. The target camera needs at least six fitting points spanning two spatial directions. Use undistorted pinhole inputs. Fit a local translation, rotation and shared focal scale. A `suggestion` requires both splits to pass and held error to decrease. The estimate remains conditional on landmarks, clocks and kinematics. A reviewer preference citing an unseen camera or frame becomes insufficient evidence.

For fiber surfaces, give `blender-form` a metric STL backing in `mesh` and a JSON recipe in `reference`. This example grows 720 visual strands along local +Y around the patch midpoint `center_m`. The combined dimensions must match the asset. Use separate collision parts for the effective contact surface. Bending, compression and stiffness need independent modeling.

```json
{"form":"filaments","counts":[60,12],"strands_per_tuft":6,"center_m":[0,0.02,0],"size_m":[0.10,0.04,0.02],"fiber_rgb":[0.006,0.31,0.57]}
```

Use the local Atlas packet for this exact scene as the `reference` of an `atlas-plan` action. The model has no submit capability. Only an operator with data and cost approval should use the [Atlas CLI](../demo2eval/cli/atlas.py) to submit. Check world frame, hashes, foreground exclusion and occlusion boundaries before using a field.

<a id="isolation"></a>
### Isolate local preparation

On Linux, install Bubblewrap with working user namespaces. Set `isolated: true` on a file-only preparation in the tool profile. This example expects a proposal with the matching episode and a measured parent containing the table. Choose it with `refine --tool table-finish`.

```yaml
actions:
  - id: table-finish
    operation: scene-edits
    target: table
    reference: ${project}/workbench/example/table-edit.json
    isolated: true
    auto: false
```

The worker gets read-only system libraries, Python environment, package, scene and required files. It uses private temporary storage, a fresh environment and a separate network namespace. Only the attempt directory persists writes. Missing bwrap, undeclared dependencies or unsupported operations fail without a host fallback. Supported operations include scene-edits, support-fit, mask-fit, fitted-visual, blender-form, blender-shell and registered file-only geometry fits. Bind absolute resource paths. Use trusted code and configurations. This option does not isolate in-process numeric readbacks, GPU jobs or hosted providers.

### Interpret contacts

`early_load` compares object and palm motion through the first 10 mm of palm rise after both pads register force. Check support, opposing forces and relative motion together. Insertion diagnostics compare the measured tip position at the opening with a rigid carry from the first sustained unsupported load. These signals inform diagnosis only. Check that the recording demonstrates the requested sequence and identities before interpreting an unsuccessful replay.

Check `task_components.actor_contacts.precontact_motion` in `diagnose` for bodies that moved at least 1 mm before the first recorded robot contact. Displacement is relative to the first body pose. A null `first_robot_s` covers the full trace. The first loads through the 1 mm onset are in `prior_contacts_s`. The `load_path` entries show a possible contact sequence through other measured bodies. The sequence alone cannot establish causality. Compare the video and support movement to distinguish free rolling, indirect pushes and intentional motion. This cue has no effect on scoring.

If the task ends in failure with all parts in place, inspect `predicate_protocol.settling` for home, release and uninterrupted dwell. The `motion_window` in `diagnose` checks only terminal speeds and lists the last violations by body. An entry in `unchanged_pose_above_limit` means the transform stayed fixed over the window despite an excessive speed reading. Check the solver readback and keep both measurements.

New scenes default to `solver.stabilization: false`. Stabilization under low-energy contact can freeze a pose while a velocity remains nonzero. Scene writers now store this setting explicitly. Scene documents without it retain the historical value `true`. Specify it when writing YAML by hand.

Optional `physics.linear_damping` and `physics.angular_damping` apply continuously from reset. Omit them for backend defaults. Ground changes in independent motion measurements and check both the loaded values and free-motion decay.

If PhysX changes a thin cylinder’s outline, try `collision_cooking.cylinder_sectors: 64` in a separate initial scene. Each original facet bounds a triangular prism. Preserve SI dimensions, center of mass and inertia. Check the loaded shapes and runtime cost, including possible CPU fallback.

## Method Engineer and cross-task reuse

The [Method Engineer](../demo2eval/refinement/prompts/method_engineer.md) runs on request. The first command sends summaries of distinct failed scenes to the first run’s configured model. Check authorization first. Review the draft and try its registered operation on fixed validation cases before running the second command.

```sh
demo2eval method RUN_A RUN_B --name recover-rim --version 1 --output draft.yaml
demo2eval method VALIDATION_A VALIDATION_B --validate draft.yaml --output reviewed.yaml
```

Validation requires two distinct recordings. Each adopted candidate must pass native verification, match the operation receipt, parent and task, and improve the measured scores within the existing tolerances. Review the case selection, budgets and scope before explicitly adding the reviewed file to `methods`. The host loads up to three applicable records. Retain the runs and hashes. Independently audit externally authored records. The release reuses registered implementations. It never generates or deploys tool code automatically.

## Verify, observe and export

`verify` requires a full native success within the first five starts and a verified adopted success. These can be different rounds. Use `verify --engineering` only for explicitly declared engineering continuations. A new output directory does not reset recording history.

```sh
demo2eval verify workbench/example/run
demo2eval dashboard workbench/example/run
demo2eval dashboard workbench/example/run --export workbench/review.html
```

`demo2eval export-video --episode EPISODE --rollout ROUND --output comparison.mp4` streams all native camera videos without a full RGB array. Use `--frames` for a complete frame buffer. Failed rounds require `--diagnostic` and keep their original result in the manifest.

The [replay workbench](guide.md#review-in-the-replay-workbench) opens in English and follows registered runs. Switch languages on the page or use `?lang=en` or `?lang=zh-CN`. The offline HTML embeds verified comparison images and evaluation summaries. It uses a new output path and does not poll. Review content and permissions before sharing. The public site is independent.
