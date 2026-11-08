# Appearance in one shared world

## Selectable background quality routes

FlashWorld plus 3DGUT is a preferred quality candidate, not a fixed order, qualification
ladder or dependency chain. The owner and expert reviewer select, skip, combine or reject
operations from observed image/geometry/coverage and execution feedback. A useful existing
field may need only real-view fitting or cleanup; a mesh may be the better supported route.
Use the current review, method-development and experience records for missing capabilities,
attempts, adoption/rejection reasons and downstream effects. Retain the best runnable parent
when one route fails. The procedures below describe available choices, not a scheduler.

Use `background.refine` with typed requests in `arise/reconstruction/background_refine.py`:
`select`, `prepare`, `compose`, `partition`, `coverage`. Selection reports clarity,
foreground visibility and time/pose diversity; the owner still reviews chosen frames.
Preparation marks holes and bounded outpaint, then supplies the exact `provider.generate`
imagegen request. The native bridge uses a traced coding-plan CLI session and its built-in
image generation, without a desktop app pipe or API key. Source uploads still require host
authorization. Failure retains the parent and another route.

Composition requires a completed provider-job receipt and restores every unmasked source
pixel. Keep the generated support map when rectifying/baking into shared geometry. Use one
anchor with consistent supporting views rather than independently redesigned backgrounds.
Coverage samples all declared top/wrist query poses and reports unbacked frusta; it does
not certify the rest of the room. Cleanup tests complete Gaussian covariance support.
Plane projection needs explicitly selected surface rows, an evidenced plane and stated
uncertainty. Distant radiance, native geometry and collisions keep separate ownership and
receipts. Generated-area plausibility never counts as observed-area accuracy.

`prepare.intrinsics` binds the input raster's calibration. Padding preserves focal lengths
and shifts the principal point by the recorded pixel transform; absent K remains unknown.
Upstream cropping/resizing must update K and retain its source-to-plate transform. Match
FlashWorld's first query to the actual 704x480 conditioning raster, not to the uncropped
source. Its optional `conditioning_intrinsics` checks this binding. Keep original demo RGB,
camera/mask identities and static-pixel support for real-observation fitting. A resized
provider output is normalized to the requested plate before observed pixels are restored;
this does not calibrate a changed crop or recover unseen geometry.

## Backend roles and agent access

FlashWorld proposes a generated Gaussian initialization from admitted conditioning images
and a query camera path. Query poses are not extra observations; generated geometry and
hidden content remain priors. 3DGUT fits Gaussian appearance/geometry against admitted
static observations. The runtime renderer, such as gsplat or the official tracer, delivers
camera images from the resulting field; rendering does not perform either reconstruction.
These are selectable capabilities, not a mandatory sequence for every case.

Read the active host catalog and case resources before proposing a call. FlashWorld's
adapter alone does not expose an agent tool. `background.generate` requires a frozen
`recipe_flashworld` and local weights. Prepare an owned 704x480 clean plate, 24 metric
camera queries and a request that names only admitted episode/camera IDs. It runs fresh
text and field workers; query cameras and completed pixels remain priors. Preserve real
static pixels, exclude the full interaction region and review the completed plate before
using it. A generated field needs the admitted shared-world renderer and native occlusion
checks before assessment. `background.fit` requires an admitted
`recipe_3dgut_fit` with frozen fitting data and installed dependencies. Hand off missing
admission instead of bypassing the runtime tool boundary. Record actual calls, their
inputs and owned field outputs, then submit the scene that consumes those outputs.
An inherited field is an input prior, not a new generation or fitting round. For a
three-camera study, trace conditioning images, fitting observations, textures and seed
fields back to those three admitted streams; camera query trajectories may be synthetic.

S2C-3D is an optional quality candidate for scene-specific repair-model adaptation and
cross-view-consistent Gaussian refinement ([official implementation](https://github.com/yyyoungs/S2C-3D)).
Inputs are sparse permitted real images; reuse our admitted metric cameras and masks via
an explicit adapter rather than silently replacing them with Pi3 estimates. Upstream's
`phase3/gs/gs.pth` needs a documented camera/gauge, covariance and SH conversion before
using existing partition, coverage and native depth composition. Keep textured metric
support/collision meshes in the interaction region. Audit mask use across every loss,
disable GUI/unmanaged child stages, and run through existing bounded jobs and checkpoints.
The catalogue entry is disabled: source pin, complete weight/dependency inventory, terms,
conversion and local runtime/quality tests are not admitted. RTX4090 paper results are
not verification on this host. No S2C-specific orchestrator or mandatory installation is
introduced. Before acquiring any new source, model or dependency, obtain approval for an
itemized source/version, purpose, estimated bytes, terms, installed-resource reuse and
isolated-environment impact; unknown size/terms must stay unknown until reviewed.

## Prepare scene and observations

Establish camera identity, clock, common metric gauge and geometry before fitting colour.
Before choosing a new fitting route, read its primary paper and official input/renderer
code. Check static-scene assumptions, per-camera calibration, complete FOV, reference
splits, output gauge and the exact GPU/software stack. Prefer an unchanged published
algorithm with explicit adapters. A legacy wheel, a model's parameter count or another
GPU's timing is not a local capability test. Keep the selected version/recipe in the case
record and tool registry, rather than a time-sensitive model catalogue in this skill.
Inspect original RGB masks: missing segmentation is not missing geometry. A visible edge
under occlusion only bounds shape. Use late peripheral wrist observations for room coverage,
but stationary views add little triangulation and refracted pixels are unreliable geometry.

Separate a surface's geometric outline from its visible texture support. Occluders and
missing depth can make a segmentation boundary ragged; using that mask as a mesh silhouette
creates real holes and stair steps even without Gaussians. Isolate mesh-only and field-only
native renders first. Fit a supported shared outline, preserve the collision representation,
and keep observed/extrapolated atlas texels explicit. Inspect static context relative to the
support plane before treating every white patch as a Gaussian floater.
Inspect the actual support atlas before another field fit. A texture containing filled
triangle fans, object residues or cast shadows remains dirty after Gaussian removal.
For a supported flat interaction surface, a reviewed generated clean plate can initialize
one continuous non-emissive diffuse mesh. Retain its synthetic provenance; use original
evidence for geometry and cameras. Let native lighting cast moving shadows, and exclude
conflicting field support in the same metric region. Preserve independently supported
static clutter and check all views. Generated geometry and a plausible clean photograph
do not establish the real support outline or reflectance.
Do not treat small covariance or height above a fitted plane as a requirement for valid
static clutter. Cloth folds, tape rims and their contact regions can contain legitimate
large or low particles. Protect source-consistent context before exclusion and compare
each nearby static object with the parent, including its edges. Restore exact parent rows
when pruning damages context; increasing training steps does not undo a destructive filter.
Keep case-specific source annotations in the experiment, not embodiment/task branches in
the shared rendering code.
Audit the actual consumed training images and masks. A generated clean plate used as a
GLB material has not retrained the Gaussian field. A background fit that still supervises
the original container, paper shadows or residues can learn a second foreground layer.
When a completion is admitted as a fitting prior, preserve real static-context pixels,
project it through the same estimated metric surface, save its generated-pixel support,
and keep original held/evaluation RGB unchanged. Match the official train/render branch.
Low-texture clean RGB alone does not locate a surface in depth. For an independently
supported planar surface, project only admitted surface Gaussians and their covariance
onto the declared plane as an explicit initialization prior. Preserve appearance/opacity
and unselected rows; check native occlusion again after fitting. Never apply a plane
constraint to arbitrary objects or call its assumed height measured geometry.

When actual stereo is available, check rectification and source frame association first.
Keep left/right consistency, unknown pixels and calibration uncertainty explicit. A depth
scale fitted to the candidate support plane is a conditioned prior, not an independent
depth metric. Observed static surfaces may be represented by meshes with source-radiance
textures while the room retains a Gaussian field; this does not identify material BRDFs
or certify collisions for visual-only clutter.

Freeze ImageFitPlan before depth inference or Gaussian seeds. Held observations must not
enter joint geometry, initialization or fitting. Predictions and generated hole completion
remain priors. Preserve observed pixels and label generated regions and their fraction.

Use the layered sequence in [RoboSnap](https://arxiv.org/html/2607.06699v1) as a concrete
reference: remove the complete interaction region, reconstruct textured physical assets
and clean visual context separately, register both, settle contact geometry, then render
both from the same camera and composite by depth. On multiview recordings, use real context
observations where available; a large generative world model is not a prerequisite.
Audit the mask and completed image before inference. Poor completion must not become a
colour target. A depth-only checkpoint is not a Gaussian decoder; admit its actual output
and own-camera rendering before metric registration, novel-view tests or task promotion.

The interaction exclusion includes support surfaces such as the table and robot platform,
not only moving objects. Union source object/support masks with projected hypotheses, fill
enclosed holes, and inspect the result. Preserve physical supports in the foreground layer.
Keep observed, generated and ignored pixels explicit; seed geometry only from observed
static evidence. Independent image completions do not establish consistent hidden geometry.
RoboSnap's background stage generates a camera-controlled exploration video before lifting
it to one field. Independent 2D completions plus a photometric fit are not an equivalent
replacement. When observed coverage is insufficient, admit a published, geometry-conditioned
view generator first; validate its trajectories and common geometry before scene fitting.

## Diagnose Gaussian structure before appearance

Before loading full learned weights, exercise the exact published dependency pin and the
actual GPU renderer branches used by the forward pass, including packed RGB-plus-depth
and quantized tensor dtypes. Meta architecture checks do not establish these interfaces.
Fingerprint diagnostic buffers as typed, bounded byte streams instead of duplicating
weights or casting unsupported NumPy dtypes. Record setup failures separately from
scene-quality iterations and preserve completed raw inference for independent diagnosis.
Freeze authored compiler inputs and versions; generated JIT headers and caches are derived
outputs. If a job fails provenance checks, retain its failed status, audit every changed
input, and independently assess retained outputs before making any scientific claim.

At coordinate boundaries, validate rigid cameras before removing floating-point rotation
roundoff. Preserve translation, scale, covariance and all SH bands, and retain strict SH
algebra checks. Compare original and restored renders at every supplied camera. When
importing an SH field, bind its degree to both model storage and the tracer's compile-time
radiance degree; an inconsistent stride can cause device memory faults.

Check observation coverage, camera/CAD alignment, depth, covariance scales and directional
colour before pruning a dirty field. Low training loss can hide fog shells, enormous splats,
uncertain geometry and unsupported displayed regions. A narrow training ROI cannot certify
a room-sized render. Inspect the field without fitting masks as well: excluded interaction
regions can grow floaters while observed-region scores improve. Reject such a field
before native composition; use the same pixel support for depth-order comparisons. Compare fitting and held views in the same projection and pixel scope.

Inspect source-derived interaction masks before colour fitting. A native CAD mask is only
a proposal: source foreground outside its silhouette can be learned into the background.
Keep mask changes in fitting support; preserve frozen evaluation support. Better background
SSIM with unchanged boundary error is not a successful refinement of the transition.

Before changing native compositing, render the exported field with the official renderer at
the same declared cameras, without target-conditioned colour correction. If the same ghosts
occur there, address input support, coverage, calibration or field geometry first. Report
allocator memory separately from measured whole-device memory; neither fitting-camera
quality nor smaller covariance tails establishes actual simulator-camera acceptance.
Include room-sized volume bounds, non-unit rotation parameters and full trained fields in
native interface checks. Isolate the field in the actual task/cameras before attributing
all mismatch to transport. A small RGB/opaque fixture cannot validate background geometry;
check that reconstructed background depth does not intrude into the physical interaction
region. SDK matte proxies and colour profiles cannot correct an inconsistent field.

Check camera-center conditioning and full orientation residuals when registering branches.
Nearly collinear centers leave global roll weakly constrained. Use explicit geometry or
orientation evidence, and reject inconsistent transforms instead of trusting center error.
The Gaussian registration module transforms covariance, all SH bands and CV cameras together;
its projection/radiance invariance tests validate the conversion, not the estimated gauge.
Some model APIs replace reported cameras after inference without moving their Gaussians.
Inspect the actual output convention and verify a common transform before composition.

Use the pinned official trainer for current fitting. The retired experimental trainer is
available through Git/run snapshots, not a second active training implementation. Record
the actual optimization interval separately from the imported parent's training step.
Keep seed resources and rasterization conventions identical at export.

Test projection and ray tracing separately before a long fit. A 3DGUT field can fit
source pixels closely yet fail badly under 3DGRT/NuRec at nearby wrist poses. Render the
same PLY with both official branches at the same source and SDK poses. If the ray-traced
branch reproduces the native defect, changing export bounds, masks or training length
alone is insufficient. Use the official deployment-matched branch and retain its kernel,
SH, pose and fitting-support settings. Inspect the resulting native images before promotion.
Fitting SSIM is still not held-view or complete-task acceptance.

A confirmed planar wall or door stays planar. Do not bend it to compensate camera error.
Use one geometry for native collision, mesh export and Gaussian support. Inspect parallax,
occlusion, free views and temporal stability; opacity coverage is not geometric accuracy.

## Compose and render

Admit exported fields through actual simulator-camera RGB with fixed metric fixtures.
Volume bounds must cover the decoded covariance support, including precision conversion;
center-only bounds can clip whole particles. Preserve the particle payload while testing
format adapters. Verify rendering leaves the physical clock unchanged. RGB/projection and
opaque occlusion checks do not establish proxy shadows, refraction or semantic/depth AOVs.
Referenced USDZ root-layer application settings are not inherited automatically. Read back
the registered-compositing inverse flags and the actual tone-map/exposure profile. Validate
photographic radiometry separately from particle projection and foreground invariance.

Use SDK native capture poses and exact clocks via NativeTraceRig. Older trace FK requires
explicit selection and parity against moving SDK poses. Demonstration FK does not identify
the pose that rendered a simulated foreground image.

Inspect depth order, alpha holes, foreground residues and background/foreground radiance
mismatch. Background-side feathering can repair a seam; it cannot repair wrong geometry,
missing coverage or mismatched lighting. Individual Gaussian coefficients are not a clean
texture atlas. Do not bake them as per-point colour and call that photographic radiance.
An opacity-weighted mean depth is not the first opaque surface. One Gaussian RGB/alpha/depth
tuple cannot correctly order particles on both sides of a mesh. Keep that compositing
limitation explicit; an opaque mesh fixture validates units, not a complete room field.
Where supported by observations, assign an interaction surface to one explicit mesh and
remove conflicting static field support in the shared 3D region. Inspect covariance support,
protect observed clutter, and verify every camera; center-only pruning or unconditional
foreground priority does not establish correct occlusion.

An offline GS/native composite preserves native foreground transport. Transparent objects
can therefore retain the old background. It does not establish new refraction, relighting
or the policy's actual camera output. Validate online observations separately.

## Materials and acceptance

For foreground selection, structural/UV/material editing and review, read
[the foreground workflow](foreground.md). The transport and radiometry checks below
also apply to shared scene appearance.

Keep UVs in metric object coordinates. Exclude foreground, self-tool, refraction and cast
shadow contamination from albedo estimates. Preserve frame, scale, collision and inertia
for material edits. Use strong asset priors and matched camera/light edit-render-review.

Separate light, BRDF, texture, exposure and response. Inspect delivered pixels, not only
settings. Native transmission has an enable switch; a linear red-channel mask can be
silently replaced by an MDL alpha-channel default. Check printing on a clear substrate.
glTF color factors are linear. Convert sampled photographic sRGB before using a constant
factor, or keep it in an explicitly sRGB image with a white factor. A small solid-color
texture avoids dark-color quantization through an RGBA8 material adapter. Correct encoding
does not identify albedo independently of illumination; retain that uncertainty.

Compare every camera and task phase, with foreground, background and boundary metrics.
Keep SSIM, PSNR, LPIPS, silhouette/boundary error and temporal stability distinct. Predicted
depth cannot serve again as independent geometry truth. Source masks stay outside delivered
rendering and frozen scoring. Exported GLB contains meshes/materials; GS remains separate.
Use the case-admitted appearance.audit operation for compact local diagnosis. Its saved
report binds concrete resources and frame identities; sparse references and legacy source
byte gaps remain unknown. It performs no fitting, rendering, physical or policy acceptance.

## Generative context admission

Distinguish RGB conditioning images from requested camera poses. A single-image generator
can query many views without observing their content. Reproduce an author's public example
with its exact resolution, camera path, conditioning index, seed, scheduler and renderer pin
before diagnosing a real recording. Smooth query paths do not prove correct hidden layout;
super-resolution cannot supply missing room constraints. Report each changed interface or
conditioning rule separately from reproduction of the published method.

When adding a real fitting view as an experimental model condition, bind its exact image,
camera identity, pose, intrinsics and generated/observed support. Preserve the unchanged
single-image path and random stream, and validate one exported field from all original
full-FOV cameras. Report fitting metrics as fitting metrics. Re-estimate a common metric
registration for the new field; a previous field's scale is not automatically transferable.
An inverse coordinate conversion is not evidence that predicted depth is metrically true.

For native radiometry, compare a background-only simulator capture to the official field
renderer at the actual SDK pose. Hold exposure, pixels, geometry and masks fixed while
changing one declared profile. Persist the tonemap operator in the scene contract, reapply
it after neural setup and check it after warmup. Keep an unset profile backward compatible.
A low radiometric error validates transport, not room geometry or foreground materials.

Define the required camera envelope from the intended policy views and their motion, not
from the number of physical cameras or an arbitrary room volume. Prioritize visible-room
parallax, occlusion, foreground boundaries and temporal consistency in that envelope.
Unobserved space and invisible below-table particles remain diagnostic scope; a clean
render at a supplied camera does not certify a nearby visible surface's depth. For a
three-camera ablation, exclude external camera imagery from condition construction and
candidate selection, freeze held wrist times, and state whether calibration was inherited.

Interactive previews must bind the delivered field and GLB to one metric coordinate frame,
apply the glTF axis conversion exactly once, preserve anisotropic covariance and SH, and
check decoded samples. A screen-space background-region replacement is not mesh/Gaussian
occlusion. Use explicit mesh depth testing for spatial inspection and label browser light,
transmission and splat depth approximations separately from actual simulator rendering.

### Generative-room regression checks

Start a new camera/layout regime with the author's unmodified single-image forward and
preprocessing. A successful extra-condition adapter on one case does not establish its
quality on another. Preserve crop/resize and K together; query views are not additional
observations. Separate implementation parity from recovered geometric correctness.

When mesh colors disappear in a hybrid image, render the same foreground without GS
before changing materials. A generated support layer can occlude correctly shaded meshes.
The interaction workspace needs one explicit geometric representation; photometric fitting
cannot establish free space or fix unconstrained depth. A declared spatial partition must
retain its replacement geometry, source-pixel support and unobserved-region limitations.

For a color-only comparison, bind the same initial particles, cameras and static fitting
support. Freeze position, rotation, scale, density and density-control strategies; verify
retained geometry numerically. Compare against full optimization in native views and time
phases, not training loss. Report iterations actually executed and reject degraded views.

Semantic surface support must come from reviewed segmentation or explicit surface
annotation. Projecting an image ray onto a plane does not make its pixel belong to
that plane. Never manufacture an all-image table mask for an external room view;
inspect the source-pixel/donor overlay before baking. Floor, cables and unrelated
clutter painted onto a proxy can resemble transparency even with an opaque shader.

Keep collision proxies visually distinct from reconstructed surfaces. The existing
explicit native-instance supersession can hide a proxy without changing collision,
but hidden-proxy and no-GS ablations must be checked before choosing a replacement.
Do not promote a contact proxy into a textured visual table merely to fill a GS hole.
Compare the official field renderer and native transport on matched cameras and
common opaque background support before diagnosing export corruption. This test
excludes foreground boundaries and does not certify all-view rendering equivalence.

Inspect the support atlas itself during layer isolation. Unrelated cloth or other clutter
painted into a table texture can hide gaps in a translucent Gaussian layer. Replacing that
atlas with a correct continuous support surface may reveal a separate geometry or opacity
failure; compare the layers before treating the revealed hole as an exporter defect.

Associate object instances across views before constructing a context mesh. A semantic
class mask can contain several separate objects; unioning all masks for "cloth" can join
different garments and select incompatible texture donors. Color can help diagnose an
instance mismatch, but is not a general replacement for instance association or depth.
Support-plane constraints and opaque underlays remain estimated geometry candidates.
Reject them when they create spikes, remove visible objects or worsen held views; do not
publish them as a generic repair solely because they make the table boundary continuous.

Isolate the native mesh layer when a Gaussian hybrid appears to stain opaque robot surfaces.
Compare the same field at actual SDK poses through its official renderer. A foreground-
protected diagnostic can distinguish layer contamination from mesh material defects, but
it does not establish correct scene depth or an online policy camera. Retain all-view
results when testing covariance-support exclusion, native render modes or documented depth
proxies; reject them if they remove supported structure or fail to fix the contamination.

Verify which pixels actually reach fitting. A completed texture on a mesh does not clean
the Gaussian training images. Keep generated fitting regions separate from observed
static objects and held evaluation images; record their fraction and actual new steps.
For an independently supported plane, `project_to_plane` can constrain selected means and
covariances while retaining radiance and untouched rows. It is an explicit geometry prior,
not recovered depth. Native-volume checks must include covariance extent: centres outside
an object can still have tails passing through it. Reject changes that flatten neighbouring
static objects, and inspect complete camera/time coverage after a short layer diagnostic.

## Reuse a working procedure without shrinking its evidence

Recover a missing reviewed worker from its original Runner source archive before
reimplementing it. Keep the restored bytes and attribution, then move case identities,
condition counts and annotations into explicit input data. A multiview latent-conditioning
extension remains an extension; do not label it the official single-image forward.

Record actual source conditions, static-loss observations and synthetic camera queries
separately. Match the primary image, query trajectory, seed, model and loss support when
comparing conditioning modes. Recover complementary camera coverage, not merely a target
image count. An evenly spaced sample can miss the useful outward-looking wrist views.
Declare any new fitting inventory before use and remeasure both arms on it; keep held
pixels outside generation and fitting.

Inspect a multi-donor atlas in the native cameras before full capture. Footprint-weighted
photographs can improve detail while introducing low-frequency colour patches. A coherent
anchor with mask-normalized, confidence-weighted high-frequency detail is a supported
candidate to test, not an acceptance guarantee. Object texture needs genuine local face
UVs and a native collision-boundary check; a constant colour is not restored wood grain.

Keep scheduling separate from scoring semantics. The current LocalLPIPS scorer defaults
to CPU; it must not reserve the GPU queue unless its actual device changes. A recovered
score must bind the same captured videos, weights and source clocks. Generated Slang/JIT
headers are derived outputs rather than authored immutable inputs. Retain a failed job
when such a boundary fails, audit the exact original file view, and independently verify
any retained field instead of rewriting its status.

Stage retention and method publication are separate decisions. Better average or worst-
view LPIPS does not erase a top-view regression beyond a frozen tolerance. Report Pareto
candidates, missing regional support and remaining floaters. Same-station asset transfer
in a fresh session is useful evidence, but does not prove a new reconstruction procedure,
a cold unseen-task result or inheritance of a formally published method.
