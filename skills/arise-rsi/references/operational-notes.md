# Native reconstruction diagnostics

## Bind execution evidence

Freeze the complete replay profile: timestep, solver iterations/flags, drive gains and
effort limits, gravity compensation, control source and collider representation. Read it
back natively. Small-body stability can change even when images and poses are identical;
strengthening numerical fidelity is distinct from changing the task's stability predicate.

Keep R, identified C and policy P separate. R initially binds the admitted baseline;
an explicit source-supported `replay_response` may revise its arm response without
changing C/P. `control.fit target_profile=replay` fits that effective R prior on declared
non-contact fit/check windows. Preserve hardware ceilings, delays, commands and resets;
validate the resulting R revision and retain working actor/contact prefixes. A lower
full-trajectory residual does not establish a successful grasp or cover a later approach.
Use named actor contacts and matched event images to locate that later discrepancy.

Use Experiment.propose(..., run_id=...) for executed-source provenance and
--robot-from-run RUN_ID for exact robot dependencies. Keep every native report in its own
directory: runtime preparation beside a report is mutable. A scene match alone cannot
establish matching mass, collision geometry or code. Inspect archived hashes before reuse.

Choose wire, state, state-trajectory or action explicitly. Wire is sampled sent commands,
not a full motor log. State-trajectory is offline PCHIP with derivatives and future samples.
Do not expose it as policy input. A force limiter can separate wire and high-level gripper
targets; inspect both before interpreting a contact opening as a position command.

For a frozen-scene transfer, rerun the original successful source before attributing a
new failure to the episode. Preserve its complete replay drive profile; measured-trajectory
success does not establish original-action success. Check initial object directions and
wrists as well as the anchor-view centroid. A successful parent's image/world residual can
support a labelled relative-placement hypothesis, not a claim of accurate calibration.
Use a later clear view of a static receptacle only with explicit stationarity evidence.
Keep outcome-guided pose trials distinct from untouched test cases, including small
placement hypotheses inside source annotation uncertainty.

## Layout handoff to AsyncSim

Use `arise layout` for CPU image-to-world registration and standard `CaseInitialization`
outputs. AsyncSim owns reset, clocks and execution; the ARISE backend attaches native
readback through its existing `add_reset_handler`, before the runtime becomes READY.
Keep perception/fitting in reconstruction rather than duplicating it in AsyncSim.

With a photograph of the known parent under the same fixed rig, `LayoutRecipe.reference`
can transfer the observed XY/yaw change while retaining the parent's registration residual.
Supply `reference.image` and its `provenance`; use a group `reference_detection` when the
parent needs a different source region. The final transferred pose is rescored against the
target, including the inherited residual. A successful replay does not waive a failed pixel
gate. This route is conditional on unchanged support/rest pose and shared registration;
it is not corrected camera calibration or independently observed full six-DoF recovery.

A symmetric silhouette does not identify orientation. Where a visible edge or slot supports
it, provide `directions[photograph_stem][anchor]` with two `local_points_m`, their two
source `pixels_xy`, `tolerance_deg` and `provenance`. The axis is undirected (180-degree
ambiguity remains). A group `yaw_span_rad: 0` locks an evidenced prior; it does not measure
the yaw. Keep coupled parts in one group so their relative transform is preserved.
Mark incomplete detections `visibility: partial`; the complete-silhouette fitter rejects
them. Use a clear observation with recorded stationarity evidence, or the existing
multiview assembly route, rather than fitting an occluding gripper as the object's edge.

Add source-supported wrist checks through `additional_checks[photograph_stem]`, a list of
`{camera, masks, directions}` (`directions` optional). Each NPZ uses `<instance>_reference`
boolean masks at that camera's resolution. Full projected silhouettes require unoccluded
support; neither absent masks nor unobserved parts prove agreement. The generated alignment
row's `native_check` contains the primary and additional views and their direction evidence.
`evaluate-batch` passes that exact check to `--layout-check` for every strategy/repeat;
legacy single-view alignment files remain supported. Native acceptance uses actual settled
body poses and actual camera transforms, with every declared view required to pass. A
layout rejection is invalid initialization, separately recorded from a completed task failure.
These geometric checks do not certify rendered appearance or motion-time wrist calibration.

For learned-policy control, compare sampled wire targets and measured source joints against
native tracking before long success-rate runs. SDK gains alone do not identify the plant:
gravity feedforward also depends on its model inertia and payload. A small stationary bias
can accumulate across delta-action chunks. Source quasistatic residuals can constrain an
effective correction, conditional on gains/inertia; check temporal holdouts and native wire
tracking before policy use. Keep raw commands separate from gravity-biased drive references.
The opt-in force-PD drive-bias mode bounds their combined torque with stable implicit
integration. An explicit stiff wrist servo at a coarse timestep needs its own stability check.

Recover normalized jaw endpoints from paired normalized/raw motor records and an explicit
metric transmission; URDF travel is not necessarily the calibrated hardware opening. Verify
both delivered commands and measured policy feedback. Preserve the legacy adapter for its
retained regressions; normalization correction alone does not authorize changing release
criteria. Reuse ManiMux's actual Direct/Smooth executor and gap-hold API. Smooth is a separate
execution condition when the cited real deployment used Direct, not proof of hardware parity.

A nominal SDK screw-pitch/force conversion is not metric jaw calibration. Check proposed
travel against source self-finger projections at open and partial apertures before changing
the physical transmission. Associate each visible part explicitly and keep occluded pixels
unknown while preserving positive source support. Report errors at native resolution;
fitting at half resolution halves the numerical pixel values. Accept mount proposals only
after checks on different recorded times, with intrinsics and metric geometry fixed.

A source gripper action, sampled wire target and achieved aperture may differ after the
SDK's adaptive force limiter. Do not infer the deployed force setting from a newer SDK's
default. Quasistatic wire/feedback residuals can constrain motor effort conditional on PD;
transmission friction and normal grip force remain distinct. Reflect gains, effort and
passive friction through the same declared transmission. Inspect native body velocities
and finger/object contacts around release before changing object friction. Contact traces
are host diagnostics, never policy observations; servo sampling may miss shorter impulses.

Compare released-object velocity with the instantaneous tool-point velocity from native
joint position/velocity as well as the commanded trajectory. Release XY error alone ignores
flight; a ballistic extrapolation is a conditional diagnostic, not policy intent or a new
success rule. Motion of the object while the tool is nearly stationary can expose contact
transmission rather than arm tracking. Check finer physics steps as a numerical-convergence
condition while keeping policy/servo clocks, physical parameters and full acceptance fixed.

Optional contact parameters must survive both construction and legal actor recreation, and
must disappear when disabled in a refreshed layout. Inspect the effective active-collider
bindings, not only the authored asset material. Live PhysX tensors may also contain disabled
visual/query-shape slots: zero entries do not identify a faulty active collider. Check required
collider coverage separately, retain the raw slots and disclose unindexed/live-damping limits.

Binary demonstration labels do not imply a binary policy executor. Resolve the supplied
session's active executor, adapter mapping and motion limits; a Smooth gripper block is
dormant under Direct. Check fractional apertures through the loaded executor before adding
thresholds. In the inspected i2rt limiter, opening means requested aperture exceeds measured
aperture, not crossing a fixed 0.5 boundary. Preserve raw policy requests, delivered targets
and measured opening separately. A steady source wire/feedback offset can support an
explicit quasistatic effort sensitivity test with temporal holdout; a constant effort cap
does not reproduce the SDK's adaptive limiter or identify the deployed normal grip force.

New embodiment adapters declare joint names, units, gripper signs and transmission, tool
frames, actuators and mounts. URDF availability does not establish dual-base or camera
calibration. Check nominal joint limits against the preserved raw feedback; do not clip
feedback or silently broaden a CAD envelope. Unsupported hardware fails explicitly.

Inspect actual loaded inertia, including empty links. Some importers assign a default
mass to a purely virtual mimic driver. compile_virtual_gripper in the robot-description
adapter can re-express a reviewed empty leaf through a physical finger. Its original
driver bounds must map exactly to the unchanged primary bounds. Verify all retained body
frames, inertia and geometry, then reimport and replay independently; hardware actuation
and gripper calibration remain separate evidence.

## Recording and render throughput

For a real-policy handoff, inspect the supplied runtime contract before using a replay
scene as an evaluation start. Demonstration first-frame joints and a policy's configured
home reset are distinct conditions. Bind checkpoint, normalization, decoder, task prompt,
camera identities, action interval, execution horizon and legal reset independently.
Check source image times against the actual feedback interval before fitting. RecordedRig
currently uses the scene start for leading images: a policy reset is not source evidence.
Prefer covered source frames; an evidenced leading hold remains an estimated pose.
Validate wrist calibration against both self geometry and stationary world objects across
different arm configurations. A base translation fitted at the parked pose may hide a mount
error and fail on approach. Retain component tradeoffs and raw errors; a self-only proxy is
not complete world registration. Any revised diagnostic protocol must remeasure both parents
and candidates and cannot relax frozen task acceptance. Reject joint geometry, table height
or object-scale proposals that improve fitting frames but fail held-out observations.
Preserve the original replay scene. `bundle install --initialization` creates an owned
candidate with declared object poses, camera calibration or robot reset, without changing
the task, actuator parameters or source bundle. Keep unknown calibration labelled.

Managed local policies use a registered interpreter/library tool and the original XPolicyLab
Model factory. Model loading and native evaluation share one owned job and resource budget;
no neural dependencies enter Isaac. Preserve measured state and generated-target traces.
Distinguish source 30 Hz action samples from a 100 Hz hardware servo. Direct 30 Hz target
holding is an explicit pilot condition, not exact reproduction of the latter controller.
Nondefault control modes require an advertised native-runtime capability.

For ordinary batch repetitions, use `BatchPlan.repetitions` and preserve the supplied
model configuration, including its inference RNG seed. `repeat_seeds` is an explicit model
RNG sweep, not an environment-layout seed or a repetition counter. Record the effective
model seed and reset behavior; fixed-seed repetitions test repeatability, not independent
randomized success rate. Preserve historical sweeps under their original protocol.

Separate camera capture-to-availability, inference response, and command delivery delays.
One policy frame and one servo frame have different durations. Use explicit seconds for
measured durations; a controlled response delay is distinct from wall inference cost.
Compare committed model rows, intended servo interpolation and native drive targets before
retuning gains. Account for the physical tick and diagnostic sampling phase when interpreting
command latency; a sampled trace alone cannot identify a hardware delay within that tick.

Inspect textured-face UV area in the actual imported asset. A planar projection can leave
box side faces with zero-area UVs, even when the top view looks correct. Reuse the mesh asset
importer for face UVs and hard normals, retaining the same texture pixels and independent
analytic collider. Check native bounds, mass, collision roles and close views before policy
testing. One improved rollout does not establish a causal texture benefit: freeze the
positive condition, repeat complete evaluations, and then check other layouts.

Policy rate and physics rate are separate deployment conditions. Keep a successful replay's
physics timestep unless a complete regression admits its replacement. For retained YAM,
600/1200 Hz failed bottle/coin grasps despite passing clock checks. The admitted 30 Hz
evaluation profile retains 500/1000 Hz and rounds cumulative deadlines up to physical ticks:
34/34/32 or 34/33/33 ms, no accumulated drift, at most one tick late. Report this as nominal
30 Hz with quantization, not uniform 33.333 ms or real-time throughput. SDK camera frequency
in request-triggered mode is its render capacity; delivered images follow the policy clock.
Read back both and inspect action/observation/native-time traces. Rendering must not step.

When servo state is faster than RGB, reuse only a received packet with the same episode,
stream and sequence. Preserve snapshot time/age metadata and consumer-owned payloads;
reset fences the cache. Byte-identical transport/component checks and native timing are
separate from policy success. Keep the selected physics backend: Fabric/readback or
device changes need complete contact regression even if solver attributes match.

Under manual virtual timing, inference_only_vision can keep servo snapshots state-only
and retrieve RGB at request admission. Server capture and recording still run on the
declared camera clock. History-dependent strategies and external command controllers
must retain their observation contract; the optimization rejects those paths. Check
request images, clocks, commands and camera production, then measure native wall time.
Reduced transport bytes are not equivalent to the same reduction in evaluation cost.
Read only task bodies for numeric task traces; room inventories belong to initialization.

For a long batch that must survive conversational interruption, run its top-level owner
under a one-shot user service and record the unit/plan in the ledger. Keep the existing
Runner worker-lifetime and cleanup protections. Recover only owned abandoned run IDs
with recover --run; an interrupted trial is not a policy failure. Retain partial evidence
and resume through the same batch ledger rather than silently starting another experiment.

Exercise chunks through the existing Dojo evaluator: current observations, explicit camera
aliases, canonical pack/unpack, native termination, recording and a full episode. A hold
fixture means measured absolute targets, not absolute zero joint angles. Empty-policy
interface acceptance is distinct from task success or checkpoint validation. Preserve the
checkpoint's own action semantics, normalization and image preprocessing at handoff.

Replay captures only cameras due at the current source timestamp through `capture_rgb`.
The same render fence and physical-clock guard remain active; policy observation still
collects its declared cameras. Preserve every source index, including repeated native
capture times. Do not merge different camera times, drop scientific recording frames,
change resolution/samples or add physical steps to report a speed gain.

Compare complete physical arrays, source/capture indices and clocks, semantic buffers and
RGB against the parent under the same scene/render profile. Record actual wall time,
requested camera counts and the renderer identity. Raw buffers establish pixel parity;
video encoding and independent scene quality have separate evidence. Use one owned output
directory per run and keep benchmark costs separate from scene/method improvement.

## Geometry and contact

Inspect initial support height, actual finger contact patches, cavities and clearances
before tuning friction or force. Later pre-contact views can resolve an initially hidden
object only with explicit stationarity and time evidence. Missing masks do not establish
object count. Small reprojection error does not prove metric depth or camera correctness.

For bowls and vessels, distinguish the outer foot from the interior flat floor and side
profile. A long object can rest on the sloped interior above the lowest floor. Fit one
shared rim to source contours; equal image angles or ellipse extrema are not stereo
correspondences. Explicit bucket `floor_m` and `inner_bottom_radius_m` parameters decouple
these surfaces. Preserve source-backed XY/orientation and derive a legal support pose from
geometry; review the actual post-reset pose in every view with calibration uncertainty.

Separate failed pickup from failed settling after release. An ideal cylinder can omit a
visible cap, clip or flat and introduce artificial rolling. Restore supported functional
geometry before changing friction, damping or the frozen stability threshold. If a convex
proxy is intentionally faceted, quantify its error against the visual shape and verify
the native cooked solid against that declared proxy; do not bypass cooking checks.

Inspect loaded colliders and cooked solids. Thin features can be simplified despite an
intended hull setting. Coordinate conditioning and explicit convex partitions may preserve
the exact solid; compare face/edge/corner surfaces, not only vertex lists. Preserve inertia
and source dimensions. Freeze every compound collision resource.

Check the actual scene solver, per-actor CCD and drive type. Global CCD does not enable
individual actors. Force and acceleration drives use different gain units. Changing either
protocol invalidates a behavior comparison and needs complete replay. Reset settles objects
before writing measured robot state, then refreshes kinematics/render state without stepping.

Use short contact/tracking diagnostics to reject jams. Require full duration and repeated
legal resets afterward. A successful local contact or completed process is not task success.
Record noisy resting velocities and support contacts before altering mass or friction.

Read back native rigid mass and inertia before a mass comparison. An analytic box should
have the inertia implied by its declared dimensions and uniform-density mass hypothesis;
changing only mass while retaining an old inertia is invalid. Preserve cameras, geometry,
contact and controller settings in a one-factor comparison. Improved task success does
not identify real mass; unweighed values remain explicit sensitivity hypotheses.

## Optics and observations

Resolve the referenced ManiMux task, station and demonstration camera records before
searching optical parameters. Keep supplied intrinsics fixed, including unequal fx/fy,
principal point, resolution and camera identity. A null mount is unknown extrinsics;
model-to-robot base transforms are not camera calibration. Check the native delivered
projection and held-out source views separately. Recompute photo-derived 3D resets when
their reference camera changes, using the same source masks and acceptance thresholds.

Use lock_intrinsics in the shared multiframe camera fitter when reference K is supplied.
Constrain a wrist mount with static surroundings through different arm poses as well as
self-tool geometry, then check unused frames and independent entities. Source RGB may
precede the first measured joint feedback: exclude that interval or provide an explicit
source-backed bootstrap. A policy's home reset must not silently supply source camera FK.
Table boundaries also depend on table geometry; a residual alone cannot identify which
transform is wrong. Preserve rejected calibration proposals and their conflicting evidence.

When the defect is pitch/depth, the mounted fitter can freeze unused axes with zero bounds.
Camera-frame translation uses the lens optical axes; pitch is local camera-x rotation.
Keep supplied K fixed, state the coordinate frame and validate unused source views before
native policy testing. Source-compatible uncertainty candidates remain hypotheses, even
if a later policy rollout succeeds. Do not use success rate alone to identify extrinsics.

Prepare neural visual references before the native physics tensor views initialize.
RoboDojo creates scene instances during its first reset; only then resolve and supersede
their visual visibility in the already-attached layer. Keep the session layer stack stable
after actor creation. Test USD composition against Isaac's bundled bindings as well as
standalone USD. Report pre-existing scene errors and reject new ones. Fatal job markers
must stop owned workers promptly, preserving the primary error when SDK cleanup also fails.

Run native optics probes before appearance fitting. Effective projection can differ from
accepted unequal-focal settings. Test independent 3D markers and full-frame context; local
self-tool silhouettes alone do not fix a camera. Do not compensate with delivered-image warps.
Projection-implementation fixtures must isolate their markers from task occluders, then
restore exact visibility opinions. Do not move source-camera hypotheses to clear synthetic
fiducials. Actual scene visibility and alignment are separate checks on unmodified renders.
An invalid fixture before observation comparison is a tool failure, not an effective RSI round.

Review source masks and the actual projected boundaries before accepting a camera fit.
Hue-based object censoring can erase a wood table of similar colour, and large interiors
can hide an incorrect edge in a mean mask score. Use directly visible static line constraints
when appropriate: a partial table edge constrains a projected line, not invented corner
correspondences. Keep geometry uncertainty explicit, check unused times, and verify the
resulting native images. Missing edges are unknown, never fabricated fitting observations.

For an occluded self-tool, exclude the source occluder from both target and predicted
visibility; deleting only target pixels can penalize correctly hidden CAD. Freeze any
reference correction separately and remeasure parent and candidate on the same support.
Review stationary-track identity before imposing a plane: similar-colour task objects
can enter texture tracks at another height or move. If the plane is unmeasured, triangulate
points from fitting times and check unused times without fitting the camera to that check.
Report parallax and conditional uncertainty; improved pixel residuals are not measured
hand-eye accuracy. Check the imported camera transform and native tool image independently.
Filled-mask distances can hide large edge offsets; report actual contour errors separately,
excluding artificial visibility boundaries. If open-tool views align but a closed view does
not, check recorded opening against image geometry before compensating with a fixed camera
transform. An image-equivalent opening is a diagnostic, not replacement robot feedback.

Check camera clipping against any modeled enclosure and read ranges in stage metres.
Rendering and pose readback add no physics steps. Policy buffers expose only permitted
camera images, sensor identity, timestamp, calibration and causal robot observations.
Future actions, evaluator truth and task-object ground truth stay outside that interface.

Dense source frames may share one physical tick. Keep distinct frame IDs and unchanged
nondecreasing capture times; same-time SDK poses must agree. Index poses by capture identity.
Do not add timestamp jitter or extra physical steps to satisfy a strictly ordered consumer.

Check material switches and delivered pixels. Path-tracing selection can be reset by a
realtime AA helper. Clear PET and opaque printing need distinct transmission handling;
extra ray depth alone does not diagnose dark-body shadows. Retain native labels and physical
trace when probing rendering. Source-derived colours remain radiance estimates.

Tool/model dependencies stay outside Isaac. Register interpreters, libraries, resources and
versions; shared interpreter symlink targets do not imply the same virtual environment.
Source freezing includes the complete package, prompts and renderer UI. Optional model
acquisition pins source/bytes/SHA and respects the download budget. Presence, invocation,
valid inference and supported reconstruction remain distinct readiness levels.
## Learn from source coverage before fitting

Uniform temporal samples can all show the same mechanism state. Inspect the actual joint
and gripper ranges in selected frames; add source-motion/opening-diverse fitting times
without consuming or moving frozen check times. Improved held-frame silhouette alignment
is evidence for that rig fit, not proof of contact accuracy. Keep incomplete class masks
explicit: a mask that labels one finger is not absence truth for another visible finger.
Use supported part/visibility references or improve source prompts before optimization.

Tiny objects can have an edge uncertainty comparable to their image width. Preserve the
source annotation's uncertainty and raw overlap; use an explicitly versioned support-band
protocol when that uncertainty is propagated. A nonempty certain source core is required.
Do not compensate for uncertain/blurred masks by inflating collision geometry or lowering
an active experiment's gate. Compare proposals with the original native camera resolution.

An accepted tiny-object mask fit is not a uniquely identified reset. If source uncertainty
or shape symmetry admits several initial poses, a scene agent may test a small number of
explicit source-compatible hypotheses before declaring a reusable tool gap. Keep the
nominal dimensions and support geometry unless their own evidence warrants a change;
check the alternative in the native images and full interaction. Do not infer an initial
pose from a later EE/grasp position or call the successful hypothesis measured truth.

## Resting-contact diagnosis

Use the saved fitting trace before another full render. Separate support gaps/overlap,
release and continuous still-time failures; endpoint height alone cannot identify them.
Compare native angular velocity with quaternion differences at the recorded physical times.
The latter is an interval average, not the same instantaneous quantity. Small total pose
excursion does not establish a readback bug or justify replacing acceptance velocities.

When convergence is the hypothesis, open a new host-frozen comparison with explicit
numerical_search admission. It permits only a finer step and more solver iterations within
the declared limits; algorithm, CCD, stabilization, hardware, material, task and clocks
remain fixed. A numerical-only comparison also freezes episode layout and appearance.
Remeasure the parent and proposal, retain a successful control, and check runtime cost.
Never tune a frozen scene session's solver or smooth velocities to manufacture stability.
Finer integration can also change discrete servo/contact behavior throughout the task.
A better resting trace or lower penetration never substitutes for preserved pickups,
placements and successful controls. Keep useful partial proposals without publishing them
as a general improvement; close an unproductive numerical route and return to source evidence.
