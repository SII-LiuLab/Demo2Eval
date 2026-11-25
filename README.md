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

[![Bottles into a bin, with the real robot above the reconstructed replay in three matched views](docs/media/bottle-comparison.gif)](docs/media/bottle-comparison.mp4)

**Bottles into a bin.** The real demonstration is above the Isaac Sim replay.
Each column pairs the same left-wrist, overhead or right-wrist frame. The
reconstruction includes refitted bottle labels, transparent PET and the
bucket's rolled rim. The replay completed the placement task.
[Watch the full 24-second comparison](docs/media/bottle-comparison.mp4)

![Baseline and Atlas versions of the same DROID exterior frame](docs/media/atlas-droid-room.jpg)

**Atlas on a DROID reconstruction.** The paired exterior views show the same
source frame in the baseline and Atlas rooms. Across all three cameras, mean
PSNR rose from 12.475 to 13.312 dB. Both replays passed placement and the native
physical audits.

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

The user guide starts with a CPU intake example and follows a recording through
native replay, review and checkpointing. A separate bottle run shows local
FlashWorld background reconstruction. [User guide](docs/guide.md) ·
[Environment setup](docs/setup.md) · [Downloads and weights](docs/setup.md#downloads-and-model-weights) ·
[Background workflow](docs/guide.md#try-a-background)

The closed-loop adapter takes an independently installed AsyncSim/ManiMux
runtime and a compatible policy endpoint. The walkthrough includes both
configuration files and a launch command. The paper experiments require
separate policy checkpoints, trial inputs and deployment conditions.
[Run a closed-loop policy](docs/guide.md#run-a-closed-loop-policy)

The manuscript *Demo2Eval: From a Single Demonstration to Faithful Real-World
Robot Policy Evaluation* reports the timing study in Tables I–II and the
physical-trial comparison in Table III and the accompanying analysis.

[Apache-2.0](LICENSE)
