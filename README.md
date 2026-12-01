<h1 align="center">Demo2Eval</h1>
<p align="center"><strong>From a single demonstration to simulation-based robot policy evaluation</strong></p>

<p align="center">
  <a href="#policy-results">Paper results</a> ·
  <a href="#reconstructed-scenes">Scene gallery</a> ·
  <a href="docs/guide.md">User guide</a> ·
  <a href="docs/setup.md">Environment setup</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

An object on a conveyor continues to move between camera capture and the
robot's next command. A simulator that predicts performance on the robot
needs to reproduce that interval along with the scene geometry. Demo2Eval
reconstructs an interactive Isaac Sim task from one three-view demonstration
and uses AsyncSim to evaluate policies under deployment timing.

## Reconstructed scenes

![Three matching DROID camera views of the real scene, the previous Atlas replay and the renewed foreground](docs/media/atlas-droid-room.jpg)

**DROID donut transfer with Atlas.** The three rows show the recorded scene, the
initial Atlas replay and the foreground refinement at the same source frame.
The latest replay includes calibrated tabletop and cardboard colors, a
textured pizza slice, a source-fitted glaze outline, both table supports,
a glossy plate and rounded props. The near equipment platform occludes the
lower shelf by depth. The complete transfer passed the native task and physics
checks.

[![Bottles into a bin, with real footage above the Isaac Sim replay in three matched views](docs/media/bottle-comparison.gif)](docs/media/bottle-comparison.mp4)

**Bottles into a bin.** The wrist and overhead views pair the same source
frames across the recording and replay. The reconstructed bottles use refitted
labels and transparent PET materials. [Full 24-second comparison](docs/media/bottle-comparison.mp4)

## From demonstration to evaluation

### Scene reconstruction

The three camera streams describe the workcell. The robot model and available
calibration register the cameras and task objects in a shared metric frame.
Interactive meshes carry collision geometry, and a static Gaussian field can
supply the room appearance. Each round replays timestamped arm and gripper
references and records tracking, contacts, and task completion in PhysX.
Time-matched images at grasp, transport, and release guide the next edit.

### Asynchronous execution

AsyncSim advances physics while the policy computes. Each observation stream
samples independently. The policy can therefore receive images and states
captured at different times in the same request. ManiMux coordinates inference
and action handoff with XPolicyLab. When a chunk runs out, the controller holds
its last target until the next chunk is ready.

## Policy results

The authors report a comparison of synchronous and asynchronous simulation on four
reconstructed tasks with two real-trained policies, π0.5 and XR1. The two
simulation schedules use common scene, camera, checkpoint, controller, and
scoring settings. Independent physical robot trials provide the reference.
The metrics below weight the eight task–policy pairs equally.

| Agreement with physical trials | Synchronous | Asynchronous |
| --- | ---: | ---: |
| Mean absolute success-rate error (percentage points) ↓ | ≈11.69 | **≈6.68** |
| Pearson correlation ↑ | 0.8966 | **0.9442** |
| Spearman correlation ↑ | 0.8264 | **0.9458** |
| Mean maximum rank violation ↓ | 0.1335 | **0.0419** |

For π0.5 on conveyor pickup, success was 13.3% in synchronous simulation and
26.7% with asynchronous execution, matching the physical result of 26.7%.
Bottle placement retained a gap for the same policy, with 30.0% success in
both simulation modes and 50.0% on the robot.

A separate RoboDojo experiment examined timing sensitivity in π0.5 and OpenWAM.
On the 15 tasks per policy selected for the largest sync–async gaps, the mean
absolute task-wise differences were 7.44 and 7.84 percentage points,
respectively. Refreshing observations at the inference boundary and pausing
after chunk exhaustion together reduced the equal-model deviation from the
synchronous reference by 26.2%.

## Run a study

1. Install the host environment and run the synthetic CPU example. [Setup](docs/setup.md#install-the-project-host) · [CPU walkthrough](docs/guide.md#run-the-cpu-example)
2. For a recording, initialize the pinned RoboDojo fork and bind the matching robot and scene. [Native setup](docs/setup.md#native-runtime) · [Replay walkthrough](docs/guide.md)
3. To compare policy rollouts, add AsyncSim, its pinned ManiMux integration and a compatible endpoint. Both modes use Serial and Direct. [Source versions](docs/setup.md#source-repositories-and-versions) · [Paired evaluation](docs/guide.md#run-a-closed-loop-policy)

The paper experiments also require task checkpoints, trial inputs and deployment
measurements. [Policy inputs](docs/setup.md#policy-servers-and-checkpoints) ·
[Reconstruction tools and weights](docs/setup.md#downloads-and-model-weights)

The manuscript *Demo2Eval: From a Single Demonstration to Faithful Real-World
Robot Policy Evaluation* reports the timing study in Tables I–II and the
physical-trial comparison in Table III and the accompanying analysis.

[Apache-2.0](LICENSE)
