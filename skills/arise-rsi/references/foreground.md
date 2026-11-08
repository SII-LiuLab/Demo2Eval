# Reusable foreground reconstruction and editing

Prefer registered AffordCraft retrieval and bounded local refinement. A partial local cache
returns only available entries; acquisition does not require the whole library. Use SAM 3D
Objects for masked mesh/texture generation when admitted, and Hunyuan as an optional backup.
SAM3 segmentation is distinct. GS-only output is insufficient: the SAM 3D adapter requests
mesh postprocessing and texture baking, and rejects missing UV/color textures. Runtime and
checkpoint readiness are separate from actual inference evidence.

Follow draft → matched multi-view render → defect → local Blender/material edit → native
comparison. Use `asset.compare` to protect reliable geometry and inspect effective USD
materials after import. Keep the parent after a bounded unsuccessful route. Texture edits
preserve poses, mechanisms and collider data; geometry repairs receive separate evidence.

Use an editable asset scaffold, fitting observations and independent native checks.
The deliverable is a scene-ready asset and its measured result, not a plausible preview.
Keep case identities, annotations, camera inventories and iteration numbers outside this skill.

## Choose the scaffold and the failed stage

Inspect object identity, useful views, occlusion, metric frame/scale evidence, support,
openings, grasp surfaces and any movable parts. Reuse ImageFitPlan/ObjectObservation and
the recording contracts; do not invent another universal observation format. Missing scan
surface is unknown, not empty space. A masked photograph is not an amodal shape.

Prefer the best existing reconstruction or a compatible library asset when it explains
the evidence. Category and bounding proportions only shortlist candidates. Compare
instance appearance and function before choosing one. A drawer needs the right mechanism,
not merely the right silhouette. Generation is another initializer when a suitable local
backend is admitted; inference completion does not certify its shape, units or physics.

Use `asset.preview` and `asset.retrieve` for an owned, host-staged visual shortlist.
Preview normalization is for retrieval, not metric registration. DINOv2 CLS cosine over
two previews proposes candidates; inspect their actual sections, shoulders, openings and
parts before selection. A high score does not justify adopting incompatible geometry.
Keep preview failures explicit and declare the indexed subset. Composite EGL alpha over
the same background as the query; a black/white background mismatch can change ranking.

Route by the defect rather than by a task name:

- Opaque rigid objects: silhouette/proportions, distinctive parts, UVs and PBR appearance.
- Transparent/reflective objects: geometry, pigment, optical shell and illumination
  separately; reflected background must not become albedo. Resolve front/back surface
  ambiguity with another view before projecting a photograph onto a surface.
- Articulated assets: retain links, joint identities/axes/limits and configuration. A
  flattened mesh cannot validate articulation. Use a dedicated adapter or report the gap.
- Supports and containers: inspect feet, contact faces, interior clearances and openings.
  A visually convincing filled cavity is not a usable container.

## Give the coding agent useful evidence

Provide the selected case/stage, immutable parent, target instance, remaining budget,
permitted fitting images/masks and their camera/time identities, useful geometry summaries,
current paired renders, closed routes and one concrete unresolved defect. Preserve exact
intrinsics, full FOV, crop transforms and world/asset axes. Estimated depth and poses remain
estimates. Do not expose held observations, final scores or future commands to the editor.
Select informative fitting observations across time as well as cameras. A moving object
needs an observation-specific object pose before its pixels/points enter a canonical
asset; camera poses alone are insufficient. A simulator's predicted object pose can
initialize this fit but is not independent source truth. Prefer visible markings,
openings and contact changes over many redundant views of the same occluded surface.
For cylindrical labels, fit visible label rims/outline before unwrapping; silhouette alone
does not identify axial roll. Nonoverlapping front/back artwork needs a declared orientation
prior. Keep a per-texel observed-coverage map and use a simple material prior in unseen areas.
Separate object-frame, source-pose-estimated appearance diagnostics from strict task-camera
alignment. A better diagnostic label render does not validate scene calibration or policy RGB.

Use `asset.inspect` for parts, materials and compact geometry evidence. Use source and
clay/orbit views to resolve structure; these do not establish alignment with the scene.
The agent can author a small CPU/Blender asset program inside its workspace. Keep such
object-specific construction in the candidate, rather than adding category branches to
core reconstruction. Reuse parameterized programs when they materially aid later edits.
For a variant of an existing catalog object, preserve its resolved semantic identity and
task instance binding. `Asset.class_label` falls back to the asset name when
`semantic_class` is unset; renaming that asset can therefore change its class. Set the
variant's `semantic_class` to the parent's `class_label` and rebind the geometry/reset.
A rejected metadata contract is a setup failure, not a failed physical hypothesis.

For common edits, prefer the fixed `asset.edit_material` operation. Exact material names
come from inspection; `asset.compare` diagnoses what changed without aligning or rescaling
the candidate. Arbitrary image textures need real UVs; a solid color is not an unwrap.
Imported visuals use named `visual_materials`; changing the legacy `asset.material` does
not edit those bindings. Check the effective shader inputs in `native.inspect`, including
imported parts and surface bands, before counting a parameter edit as a tested candidate.
Procedural `surface_bands` partition the original surface; they do not overlay a second
shell. A full-height atlas crossing a band must use the same metric UV convention on both
disjoint parts. A transparent band removes that region's pigment rather than exposing an
underlying copy. Inspect the authored atlas and native image before blaming UVs: poorly
registered donors can create duplicated artwork inside one connected print component.
Color samples from photographs are sRGB, whereas glTF factors are linear. Encoding fixes
and physical reflectance estimation are different questions.
Recompile the consuming scene's layout/configuration when objects change. Reusing an
admitted robot USD does not justify copying another task's actor inventory or saved layout.

## Edit, inspect, decide

Keep the best parent as a rollback point. Repair the highest-value supported defect:
missing structure, fused opening, wrong proportions, UV placement or material transport.
Do not stop at a trivial shader change when an evidenced structural defect is repairable.
Preserve reliable regions and the common frame; registration and shape editing are distinct.

Classify each candidate's consequences. Material/UV changes require native image checks.
Visual geometry needs projection and visual-to-collision consistency checks. Changes to
support, contact geometry, cavity, inertia or mechanism return to geometry/physics validation
before appearance acceptance. Do not preserve an incorrect collider simply to keep success.

Before trusting a new importer/material route, check a null import against its original
under the same capture mode and renderer. Reuse that tool regression for unchanged routes;
do not repeat it for every tint. Match camera, lighting, resolution and time when comparing
parent and candidate. Inspect all useful views, task phases, object foreground and boundaries.
For agent-authored GLB, apply the internal Z-up to glTF Y-up conversion once at export,
then load it through the actual importer and compare metric bounds and orientation with
the authored mesh. A successful file load alone misses a sideways container. Preserve
collision geometry separately and verify it directly when replacing only the visual asset.
Remove source moving objects from a static surface donor before baking. Otherwise the
source pen can remain painted in a bowl while the simulated pen moves away. Record the
completed region as a prior; local inpainting does not recover an observed empty surface.
Do not bake cast shadows into an interaction-surface diffuse atlas. Check the real atlas
and effective native shader: a clean remote room reconstruction can conceal a damaged
local support texture. Replacing the support appearance requires explicit shared-field
ownership; retaining a second Gaussian paper/shadow layer reintroduces the old artifacts.
Check changing native support shading at fixed cameras outside actor silhouettes, while
the static field and atlas remain fixed. This diagnoses dynamic shading, not real shadow
accuracy or complete relighting of Gaussian clutter.
Prefer a continuous object-fixed atlas over per-triangle donor choices when visibility
leaves discontinuous patches. Check close wrist views for seams, magnification and baked
highlights; a source-radiance texture is not a recovered BRDF.
Include differently textured objects together in the native regression. Isolated asset
tests can miss cross-asset texture aliasing; authored image basenames must be asset-scoped.
Verify actual RGB against the authored colors before changing an asset to compensate.
Keep encoding/geometry diagnostics separate from photographic scores and full acceptance.

Reject regressions or return to an upstream uncertainty; retain unchanged assets when
the evidence supports no further edit. A single hue threshold or mean background SSIM
cannot rank the complete object. Short native diagnostics guide selection; the selected
scene still needs a complete legal replay and actual simulator-camera observations.
Task success and equality with an old simulation trace do not establish agreement with
the real object's motion. Inspect observed trajectories/silhouettes, contact timing and
resting configurations across phases; unmeasured physical properties remain unknown.
Equal source collision meshes and inertia do not prove an unchanged native rollout.
After replacing the visual mesh graph, compare loaded properties and complete replay;
reject the candidate if physical success regresses, even when its static images improve.
Check `asset_collision_boundaries` before attributing this to numerical sensitivity. The
RoboDojo geometry wrapper can create a root collider from visual surfaces when its layout
collision flag is enabled. ARISE disables that root flag, explicitly disables render-mesh
collision, and authors/binds physical materials on declared collider children. Use native
ray hits when diagnosing the effective contact surface; enable scene-query support and
advance a legal physics step before treating a missing hit as evidence.
Reuse the admitted robot USD with `refresh_admitted_layout` only for the same actor inventory.
It refreshes initial poses and physical coefficients; camera mounts/inventory still need
compilation. Read effective contact coefficients, not just the YAML. A stale copied layout
can turn a proposed friction or pose edit into a no-op. Failed setup/no-op jobs are tool
failures rather than evaluated reconstruction hypotheses.

For transparent assets, inspect clay geometry before textures: a generator may emboss
printed labels or reflected highlights into the mesh. Check holes, shell thickness,
normals, and the native optical path depth; more triangles alone are not an improvement.
Declare path_max_bounces/path_transmission_bounces in the render profile when testing
multiple PET walls. Verify the loaded values and whether the background actually supports
secondary rays. USD rectangular emitters shine along local -Z; verify their direction
before attributing a failed illumination trial to the material. These checks do not
recover unmeasured lighting or make a generated shape physically valid.

Assess changes per object. Retain supported improvements independently and roll back
failed objects; improved container color does not establish bottle reconstruction quality.

## Keep repeated work small

Reuse a supported scaffold, prepared asset catalog and admitted robot runtime. Batch several
independent material edits into one scoped CLI turn, but record decisions per object. Supply
compact source/native face crops and exact pixel coordinates rather than asking the editor
to rediscover them from every full video. Keep construction parameters separate from code.

`asset.surface_patch` rectifies an owned photograph's four ordered interior corners into a
new PNG and reports the pixel transform and sRGB/linear medians. It does not recover pose,
unobserved faces or albedo. An opaque face can use this small initializer without generation
or retrieval. A cylindrical print still needs source-pose/rim registration before sampling;
`arise.reconstruction.texturing` provides only donor sampling and circular atlas primitives.
Do not use its circular envelope for faceted or articulated assets.

A shadowed donor can make the native asset too dark even with correct sRGB encoding. Use
one bounded, recorded material correction from corresponding native/source face interiors;
do not fit per-camera shader colors. Specular highlights, different instances and unmeasured
illumination confound this estimate. A shape/support mismatch returns to geometry instead
of receiving more color corrections. Native first-frame checks screen transport defects;
selected candidates still need all task phases and complete physical replay.

Retain the selected background field during foreground comparisons. Include editor time,
source preparation, queueing, native startup/capture, composition and export in costs. A
subsecond patch operation or a fast catalog query is not end-to-end reconstruction time.

Keep one ledger row per evaluated candidate: parent, defect, competing hypotheses,
edit, tool/asset/config versions, image/result paths, elapsed/cumulative time, metric
deltas, decision and next question. Use compact NPZ for numeric trajectories. Reuse
existing evidence storage rather than adding per-step manifests or hash layers.

## What is learned from existing work

- [GATOR, sections 3.5 and A.4](https://arxiv.org/html/2610.11215v1): initialize with an
  asset; make local geometry/UV/material repairs with matched render feedback. Its
  generation model is separate from this editing workflow. Its reported agent budget
  excludes export; ARISE's end-to-end timing includes it.
- [USDCraft, sections 3.2–3.4](https://arxiv.org/html/2610.11322v1): give the model compact
  geometric evidence and an executable asset program, then recheck the compiled geometry.
  Coarse section bounds are useful inspection, not its full axial encoding or cavity proof.
- [AffordCraft](https://github.com/AffordCraft/AffordCraft): retrieve by appearance and
  mechanism compatibility, preserve articulated structure, and separate construction checks
  from independent physics validation. A geometry-only shortlist is not DINO retrieval.
- [RoboSnap](https://arxiv.org/html/2607.06699v1): register reconstructed foreground into
  one metric scene and check physical initialization. An attractive isolated asset does
  not establish contact, placement or camera alignment in its consuming scene.

Consult the live tool catalog for available implementations. Adopting a paper's workflow
does not establish that its generator, SDK, benchmark quality or timings are reproduced.
