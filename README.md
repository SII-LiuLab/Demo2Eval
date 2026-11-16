# ARISE

ARISE reconstructs physically interactive simulation scenes from robot demonstrations.
A scene agent chooses hypotheses, tools and candidate worlds. The host executes bounded
jobs, measures outcomes and retains runnable candidates. On demand, a method agent develops
reusable procedures that are compared, archived and used in later scenes.

This public source distribution contains the runtime, portable configuration and agent
operating skills. Internal reports, tests, development scripts, recordings, solved scenes,
fitted installation profiles, model weights and machine-specific configuration are excluded.

## Install

Use Linux, Python 3.11+ and [uv](https://docs.astral.sh/uv/). Run from this checkout:

```sh
uv sync --locked --extra vision --extra policy-client
cp -n configs/local.example.yaml configs/local.yaml
uv run --locked arise --help
uv run --locked arise doctor
```

Edit the ignored local configuration to bind your Codex CLI, simulator and selected tool
environments. `/configure/...` entries are placeholders. No automatic model download or
GPU workload runs during installation. The portable tool registry requires no weights;
native execution and optional model routes require separately installed resources and an
explicit finite run budget. Keep perception/generation environments separate from Isaac.

## Scene and method research

```sh
uv run --locked arise rsi --config CASE_HARNESS --group GROUP --experiment NAME
uv run --locked arise develop --config METHOD_CONFIG --experiment NAME
uv run --locked arise study check --config STUDY_CONFIG
uv run --locked arise study run --config STUDY_CONFIG --experiment NAME
```

These uppercase arguments are source-bound configuration paths and identifiers. No
ready-made real-robot case, accepted method archive or policy checkpoint is included.
Declare the demonstration, permitted cameras, object catalog, embodiment, initial-state
evidence, task predicate, deployment and data splits before evaluating a candidate.
The templates in `configs/` describe the contracts; put concrete cases in `workbench/`.

Run the complete source demonstration as soon as a candidate is executable. Locate
the first physical divergence, repair it and repeat the full replay. Visual scores,
local contact and method publication do not replace the physical task result.

The two research loops share persistent receipts:

1. **Scene loop:** inspect permitted evidence, choose a hypothesis or tool, construct a
   shared metric world, assess it and retain the best runnable candidate with its deficits.
2. **Method loop:** turn reusable defects into program/tool/guidance proposals, compare
   exact parent and candidate archives, publish supported revisions and execute them on
   later sources. Rejected branches and their evidence remain available.

Independent expert review is optional and bounded. Its advice enters subsequent decisions
and method opportunities; adoption/rejection, actions, observed outcomes and versioned
experience are recorded separately. The selected scene policy fixes the expert-call quota
and timeout. Identical requests reuse saved results, including failures. Unavailable review
does not block other work. A scene owner continues useful independent tests while optional
review is pending.
The monitoring page reports saved candidates, measurements, captures, expert work
and run state. Missing evidence remains explicit. Frozen batches pin both method
and experience and disable new cross-scene learning, including when independent evaluation
is performed separately.

Codex CLI sessions record the selected model/effort, exact session identity, input hashes,
public actions, elapsed time and token usage or unresolved reservations. Resume preserves
the original budget. Committed method publication is reconciled across interruptions;
expired work returns its checkpoint without launching another evaluation. Scientific
stalls, infrastructure failures and valid task failures remain distinct.

## Reconstruction and evaluation tools

Tools are selected by the evidence, without a fixed mandatory sequence. Bind only the
routes admitted for the run, then inspect their dependencies:

```sh
uv run --locked arise doctor --tools configs/tools.research.yaml --probe
uv run --locked arise doctor --tools configs/tools.optional.yaml --probe
```

| Purpose | Available integration routes |
| --- | --- |
| Metric geometry and calibration | CAD, DA3, VGGT-Omega, source masks, camera/initialization fitting |
| Foreground assets | AffordCraft retrieval, SAM 3D Objects, Blender refinement; optional Hunyuan fallback |
| Background appearance | Selected fitting views, GPT Image generation/editing, observed-pixel restoration, FlashWorld initialization, 3DGUT/gsplat fitting, workspace partition and moving-camera coverage |
| Execution alignment | Source command/feedback trajectories, bounded bilateral PD/friction/gravity identification, separate replay and policy profiles |
| Native evidence | Isaac/RoboDojo execution, contact/readback audits, multi-view captures and AsyncSim deployment integration |
| Evaluation | Regional/temporal visual diagnostics, scoped expert review, full layout replay and sparse frozen-policy trials |

`configs/tools.research.yaml` lists native/model requirements. `configs/tools.optional.yaml`
adds provider and retrieval routes whose paths must be configured explicitly. A declared
tool or existing checkpoint does not establish successful inference or case acceptance.

FlashWorld with real-observation-constrained 3DGUT fitting is a preferred background
candidate. Agents may skip, combine or replace operations according to image, geometry,
coverage and execution feedback. Prepared image padding updates the camera principal
point; cropping and resizing must retain the corresponding calibration. FlashWorld can
check the conditioning intrinsics against its first query camera. S2C-3D is listed as a
disabled refinement candidate requiring an approved environment, adapter and local
verification; it is not an installed tool or a required dependency.

The image-generation adapter uses an isolated, traced Codex CLI with its native image tool
when available; it does not borrow a desktop task's identity or credentials. A configured
file-based provider bridge is another route. Selected source-image uploads need explicit
authorization. Generated regions remain priors, and original observed/evaluation pixels
retain their identities. Local LaMa is an optional completion fallback.

There are no mandatory pretrained weights for the portable CPU core. CAD/Blender processing
and observed-view Gaussian fitting need software and source data, not a generic scene
checkpoint. Acquire neural weights only for chosen routes: SAM 3 for masks; SAM 3D Objects
for masked mesh/texture generation; DA3/VGGT-Omega for geometry priors; DINOv2 for retrieval;
LPIPS/AlexNet for perceptual evaluation; and LaMa, FlashWorld or Hunyuan when selected.
SAM 3 segmentation and SAM 3D Objects are separate integrations. Registry source links and
resource lists identify the relevant upstream projects. Keep access terms, revisions,
hashes and acquired weights outside Git.
Before acquiring new sources, weights or dependencies, obtain approval for an itemized
source/version, purpose, estimated size, terms and environment impact. Prevent implicit
first-run downloads; inspection of official documentation does not install a tool.

## Evidence and data boundaries

One world serves every camera. Layout reset uses each episode's permitted initial evidence;
objects subsequently move through native physics. State replay, command replay and policy
closed loop provide different evidence. Firm replay servos are separate from the plant
used in policy evaluation. Higher simulated success alone is not better real-to-sim
agreement, and expert opinion cannot supply native success labels.

Freeze policy/checkpoint and transforms, deployment clocks, layout distributions and task
predicates before measuring policy agreement. Keep validation/test feedback outside
development and preserve uncertainty. This distribution provides engineering mechanisms;
it does not certify a new task, visual reconstruction, controller or policy success rate.

The root allowlist in `.gitignore` keeps development and research material out of this
publication. `AGENTS.md` and `skills/arise-rsi/` are retained because runtime agents read
them. Local configuration and all acquired/generated resources remain ignored.

## Licensing

This repository does not include a source-code license. External code, weights,
recordings and assets retain their own terms; consult their original sources before use.
No third-party weights, private policy checkpoint, demonstration or solved scene is
redistributed here.
