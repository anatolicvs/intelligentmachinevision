# Lesson: A Robot-Use Agent on the SO-101 with the RUA Server (`integrations/rua/`)

**Status:** the real RUA server runs here against a simulated arm. No real arm, no camera and no language model run here.
Fixed rules stand in for the model. Section 14 lists each part that did not run.

## 1. Overview

### 1.1 One-page summary

A language model can use a robot as a tool, as it uses a calculator or a browser.
The model does not send motor currents. It sends a job: an ordered list of moves and gripper commands.
A server between the model and the motors checks each job, runs it, and reports what happened.
The model reads the report and decides the next job.
The name of this pattern is a robot-use agent ([essay of Phillip Isola](https://web.mit.edu/phillipi/www/writing/robot-use-agents.html)).

RUA ([`third_party/rua`](https://github.com/Hebbian-Robotics/rua/tree/3aca310b13071b718f7368f0d44dd48371b04a82), Hebbian Robotics, MIT license) is such a server for the SO-101 arm.
Its language is Rust. It has clients for Python, TypeScript, Rust and the shell.

**Analogy (ours).** A pilot talks to air traffic control.
The pilot files a flight plan. The controller checks its form before the aircraft moves.
During the flight, the controller clears one leg at a time, with the radar picture of that moment.
One frequency has one voice. A second pilot who talks on it gets no clearance.
Here the agent is the pilot, the job is the flight plan, and the RUA server is the controller.

This folder connects RUA to the SO-101 model that the repository already uses.
The lesson has five stages. Each stage has code, a test and one measurement.

| Stage | Idea | Our file | Upstream |
|---|---|---|---|
| 1. Plant socket | The server sends targets. A simulator answers with the measured state. | [`plant.py`](plant.py) | `docs/simulators.md` 50-83, `server-core/src/sim_plant.rs` 28 |
| 2. Compiler | The server checks the structure of a job before a motor moves. | [`jobs.py`](jobs.py) | `server-core/src/compiler.rs` 63-421 |
| 3. Runtime | The server checks each step again, against the live joints. | [`demo.py`](demo.py) `scene_two_stage` | `server-core/src/server_api/runtime.rs` 26, 284 |
| 4. Agent loop | Observe, propose, read the typed outcome, repair. | [`agent.py`](agent.py) | `README.md` 38-44, `examples/python/agent_quickstart.py` |
| 5. Authority | One holder of the lease moves the arm. Stop is open to all. | [`demo.py`](demo.py) `scene_lease`, `scene_fence` | `docs/control-model.md` 14-31 |

Measured on 2026-12-08 on host `node-2076` (Intel Xeon Silver 4114, CPU only).
Sources: [`results/compile_oracle.json`](results/compile_oracle.json) and [`results/session.json`](results/session.json).

| Question | Answer |
|---|---|
| Does the real server drive our MuJoCo arm? | Yes. 2520 control steps, 50.4 s of simulated time, 52.0 s of wall time. |
| Do the server and our model describe the same arm? | Yes. The two tool points differ by one fixed 19.9 mm along the tool axis. Spread over 6 poses: 0.002 mm. |
| Does our rebuild of the compiler decide as the server? | Yes, in 39 of 39 jobs: 15 compiled, 23 rejected, 1 malformed. |
| Do we name a command as the server does? | Yes. 16 of 16 command names (SHA-256) are equal. |
| Does a job that compiles always run? | No. One job compiled and then stopped in preparation. One repair made it run. |
| Does a preview depend on where the arm is? | Yes. The server accepted 1, 6 or 9 of the same 15 targets, from three start poses. |
| Does the arm hit the table when the goal is below it? | No. The move ended early with status `limited`. The lowest tool point of the plant was 22.3 mm above the table. |
| Does a move arrive at the requested time? | Yes. For an arrival time of 4 s, the targets moved for 4.00 s. |
| Can two clients move the arm at once? | No. The second client got exit code 4, `lease_held_elsewhere`. The server accepted its `stop`. |
| What does power off do? | The plant gets no torque. The tool point fell from 209.9 mm to 18.8 mm. |

![Three records of one run: a timed move, a goal below the table, and power off](figures/01_session.png)

### 1.2 Quick reference

| Component | What it does | Code |
|---|---|---|
| Plant link | Unix socket, one JSON object for each line, three message kinds. | [`plant.py:49`](plant.py) to [`:126`](plant.py) |
| Plant physics | Menagerie SO-101 in MuJoCo: targets in, joint state out. | [`plant.py:156`](plant.py) `MenagerieArm` |
| Plant loop | Hello, then: read a step, advance the physics, send the state. | [`plant.py:271`](plant.py) `serve` |
| Session | Starts the server and the plant. Gives the HTTP interface and the client. | [`session.py:55`](session.py) `Session` |
| Compiler rebuild | Stage 1 of a job in Python, with the server texts. | [`jobs.py:317`](jobs.py) `compile_job` |
| Command name | SHA-256 over step index, arm and command. | [`jobs.py:304`](jobs.py) `source_operation_id` |
| Scripted agent | Four fixed rules that read the outcomes of the server. | [`agent.py`](agent.py) |
| Demo | Nine scenes against the real server. Writes the results and the figure. | [`demo.py`](demo.py) |
| Server configuration | One simulated arm with the stock SO-101 profile. | [`server.json`](server.json) |
| Build script | Tool environment, robot description, build of server and client. | [`build_upstream.sh`](build_upstream.sh) |

### 1.3 Source rule

Each fact about RUA names an upstream file, relative to `third_party/rua`, at commit `3aca310`.
Each number comes from a file in [`results/`](results) or from a named log in section 14.
Each analogy is ours and has the mark "(ours)".

### 1.4 Neighbors in this repository

| Neighbor | Relation |
|---|---|
| [`integrations/ros2`](../ros2) | It drives the same Menagerie SO-101 at the joint level. RUA adds jobs, guards and typed outcomes above that level. |
| [`agents/spatialclaw_workflow`](../../agents/spatialclaw_workflow/README.md) | The same method: fixed code stands in for the model. There the tools are hand-made. Here the tools belong to a real server. |
| [`integrations/robodojo`](../robodojo/README.md) | A policy server: the policy computes each action. RUA splits the work the other way: the agent sends a job and the server computes the motion. |
| [`integrations/exploy`](../exploy/README.md) | It exports a policy as one ONNX file. RUA can run an ONNX policy of kind `so101_pose_v1` (`docs/simulation.md` 65). No policy of this repository has that interface. |

## 2. Terms

| Term | Meaning |
|---|---|
| Agent | The program that decides the next job. Upstream: a language model. Here: fixed rules. |
| Job | An ordered list of steps. One job has 1 to 1024 steps (`server-core/src/compiler.rs` 33). |
| Step | A map from arm name to command. All arms of one step start together (`contracts/src/job.rs` 131-136). |
| Command | A move, a gripper opening, a return to the home pose, or a joint stream (`contracts/src/job.rs` 46-94). |
| Compiler | Stage 1. It checks the structure of a job. It reads no robot state. |
| Runtime | Stage 2. It prepares each step against the live joint state and admits it. |
| Outcome | How one command ended: `completed`, `stopped`, `stopped_short`, `tripped` and 5 more (`docs/control-model.md` 32-69). |
| Trace | The stored record of one job run: source, compiled job, outcome (`GET /job-runs/{id}/trace`). |
| Lease | The right to move the arms. One client holds it. It ends 15 s after the last renewal (`server-core/src/lease.rs` 25). |
| Revision | A counter of one arm. It moves when an interlock changes. A job can name the revision that it expects. |
| Preview | A question to the server: where would the tool go for this pose? Nothing moves. |
| Plant | The thing that the motor controller drives: a real arm, or a simulator behind a socket. |
| Model units | Millimeters and degrees. The model sees them. The wire uses meters and radians (`docs/model-output.md` 9-13). |

## 3. Core Architecture

```mermaid
flowchart TB
    subgraph OURS["Ours (Python)"]
        AG["agent.py<br/>4 fixed rules"]
        JB["jobs.py<br/>compiler rebuild"]
        PL["plant.py<br/>MuJoCo, Menagerie SO-101"]
    end
    subgraph UP["Upstream (Rust, third_party/rua)"]
        CLI["hebbian-rua<br/>command-line client"]
        API["Server HTTP interface"]
        CMP["Robot Use Compiler<br/>stage 1: structure"]
        ART["Compiled job<br/>immutable"]
        RUN["Robot Use Runtime<br/>stage 2: live state"]
        ADM["Admission<br/>lease, revision"]
        CTL["Motor controller process<br/>50 Hz, guards"]
    end
    AG -->|"preview, job (mm, deg)"| CLI
    CLI -->|"HTTP + lease"| API
    API --> CMP --> ART --> RUN --> ADM --> CTL
    CTL -->|"step: targets, seconds, powered"| PL
    PL -->|"state: positions, velocities, efforts"| CTL
    CTL -.->|"outcome"| API
    API -.->|"typed outcome, trace"| AG
    JB -.->|"same decision? test"| CMP
```

The upstream part of the diagram follows `docs/architecture.md` 14-36.

| Property | Value | Source |
|---|---|---|
| Control rate | 50 Hz, one step each 0.02 s | `profiles/so101-common.toml` 27 |
| Physics steps for each control step | 4, at a time step of 0.005 s | [`plant.py:150`](plant.py), Menagerie `so101.xml` 2 |
| Joint speed limit | 2.5 rad/s | `profiles/so101-common.toml` 56 |
| Acceleration and jerk limit | 5.0 rad/s² and 80.0 rad/s³ | `profiles/so101-common.toml` 49-50 |
| Settled error | 0.05 rad | `profiles/so101-common.toml` 40 |
| Table guard | surface at 0.0 m, leeway 0.01 m | `profiles/so101-common.toml` 23-24 |
| Compiled jobs that the server keeps | 128 | `server-core/src/server_api/compiled_jobs.rs` 15 |
| Schema version of a compiled job | 3 | [`results/compile_oracle.json`](results/compile_oracle.json) |

## 4. Prerequisites

| Need | Why | How |
|---|---|---|
| Submodule `third_party/rua` | Server source, schema, profiles. | `git submodule update --init third_party/rua` |
| Submodule `third_party/mujoco_menagerie` | The SO-101 model of the plant. | `git submodule update --init third_party/mujoco_menagerie` |
| pixi environment `pora` | Python 3.11, MuJoCo, NumPy, pytest. | Part of this repository. |
| Rust 1.100.1, mold, protoc, libudev | The build of the server. | [`build_upstream.sh`](build_upstream.sh) gets them from conda-forge. |
| Network for the first build | Rust crates and the SO-101 description. | The script downloads them one time. |

The build puts all files outside the repository, below `$IMV_DATA/rua`.
The offline tests need no build.
The lesson does not use the Python package `hebbian-rua` of PyPI. That package needs glibc 2.39 or newer (`README.md` 186).

## 5. Quickstart

Run all commands from the repository root.

1. Get the two submodules.

   ```bash
   git submodule update --init third_party/rua third_party/mujoco_menagerie
   ```

2. Run the offline tests.

   ```bash
   pixi run --frozen -e pora python -m pytest -q integrations/rua
   ```

3. Build the upstream server and client. The first build takes about 7 minutes.

   ```bash
   bash integrations/rua/build_upstream.sh
   ```

4. Run the demo against the real server.

   ```bash
   source tools/env.sh
   export RUA_SERVER=$IMV_DATA/rua/target/debug/hebbian-rua-server
   export RUA_CLI=$IMV_DATA/rua/target/debug/hebbian-rua
   pixi run --frozen -e pora python -m integrations.rua.demo --host node-test --out /tmp/rua-demo
   ```

5. Run the tests again. Now the live tests run too.

   ```bash
   source tools/env.sh
   export RUA_SERVER=$IMV_DATA/rua/target/debug/hebbian-rua-server
   export RUA_CLI=$IMV_DATA/rua/target/debug/hebbian-rua
   pixi run --frozen -e pora python -m pytest -q integrations/rua
   ```

The demo prints `compile: 39 of 39 decisions equal the server`.
Without `--out`, the demo writes into `results/` and `figures/` of this folder.

## 6. Stage 1: the plant socket

The RUA server has no physics engine (`docs/simulators.md` 3-4).
In simulator mode it opens one Unix socket for each arm and waits.
A simulator connects and sends a hello: the protocol version, the joint names and the start state.
Then the two sides repeat one exchange 50 times each second.
The server sends a step: position targets, a duration, and the power state.
The simulator moves its physics forward by that duration and answers with the measured state.

**Analogy (ours).** A driving instructor sits beside a student in a car with two sets of pedals.
The instructor says "20 km/h, for the next second". The car does what cars do. The student reads the speedometer aloud.
The instructor never looks under the hood. Any car with a speedometer works.

Our plant is the SO-101 of MuJoCo Menagerie, the model that [`integrations/ros2`](../ros2) also drives.
Upstream downloads another model file for its own example. The joint names of the two models are equal.

| Rule of the contract | Our code | Upstream source |
|---|---|---|
| The server listens. The simulator connects to `<arm>.plant.sock`. | [`plant.py:92`](plant.py) | `docs/simulators.md` 40, 59-60 |
| UTF-8 JSON, one object for each line. | [`plant.py:49`](plant.py) | `docs/simulators.md` 59 |
| Hello: `protocol_version` 1, joint names with the gripper last. | [`plant.py:54`](plant.py) | `server-core/src/sim_plant.rs` 61-70 |
| Arm vectors do not hold the gripper. | [`plant.py:59`](plant.py) | `contracts/src/sim_plant.rs` 11-19 |
| `powered: false` means no actuator torque. | [`plant.py:195`](plant.py) | `docs/simulators.md` 76-77 |
| Effort is in percent of the rated load. | [`plant.py:226`](plant.py) | `contracts/src/sim_plant.rs` 7-8 |

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q integrations/rua -k "wire or line or schema or plant_loop or power or load"
```

**Observe.** The server of the recorded run read these joints before `enable`: 0.021, -1.667, 1.557, 1.284, -1.554 rad.
That is the rest pose of the plant: the arm lies folded on the table and needs no torque.
The server mode was `disabled`. After `enable` it was `holding` ([`results/session.json`](results/session.json), first four keys).

The second check uses two models of one arm.
The server computes the tool point from its URDF. MuJoCo computes it from the Menagerie file.
The demo moved the arm to 6 poses and compared the two points.

| Quantity | Value |
|---|---|
| Distance between the two tool points, each of 6 poses | 19.9 mm |
| The difference, seen from the tool | 0.0, 0.001, -19.9 mm |
| Largest change of that difference over the 6 poses | 0.002 mm |

So the two files describe the same joint chain. They only mark the tool point at two places on the tool axis.
A mirrored joint or a wrong link length makes that difference change with the pose.

**Teach back.**

1. Who opens the socket, and who connects?
2. Why does the step hold a duration?
3. What must a simulator do for `powered: false`?

**Gap check.**

- Our first plant kept its motor gains while the server said `powered: false`. The arm did not fall. A test found it ([`tests/test_rua.py`](tests/test_rua.py), `test_an_arm_without_power_falls`).
- A hello with one joint 0.098 rad outside its limit made the motor controller of the server leave. This occurred in 2 of 2 starts (log `open_cases.json`, section 14). We did not find the cause in the source.
- The effort rule of the plant is the servo rule of the profile, not a motor model. The load is the lead of the target times a slope, with a cap at 100 percent.

## 7. Stage 2: the compiler

The server handles a job in two stages.
Stage 1, the compiler, looks only at the job and at the description of the arm.
It needs no lease and moves nothing (`contracts/src/job.rs` 322).
The answer is a compiled job or a diagnostic with a place: step and arm.

**Analogy (ours).** A post office clerk checks a parcel form.
The clerk checks that each field has a value and that the country exists.
The clerk does not know if the street is open today. The driver finds that out later.

[`jobs.py`](jobs.py) rebuilds stage 1 in Python.
It is small because stage 1 is small: the shapes of the four commands, their limits, and the timing rule.

| Rule | Text of the diagnostic | `compiler.rs` |
|---|---|---|
| At most 1024 steps | `A job may contain at most 1024 steps` | 33-37 |
| A joint goal has one finite value for each joint | `Joint targets must be finite and match the configured joint count` | 235-241 |
| A speed is positive | `A joint speed must be positive and finite` | 313 |
| A gripper opening is in 0 to 1 | `A gripper opening must be finite and between 0 and 1` | 317 |
| All points have a time, or no point has one | `Set at_seconds on every waypoint and the goal, or omit all times` | 395 |
| Times increase | `at_seconds must strictly increase from waypoint to goal` | 404 |
| A joint stream stands alone | `Joint streaming requires a one-step, single-arm job` | 188 |

The compiler turns arrival times into one smallest duration for each section of a move.
Example: a waypoint at 1 s and a goal at 3 s.
The sections last 1 s and 2 s (`compiler.rs` 406).

The compiler also names each command.
The name is the SHA-256 hash of the step index, the arm and the command (`compiler.rs` 128-130).
A revised job keeps the names of its unchanged commands. So the server knows which commands are new.

**Do.**

```bash
pixi run --frozen -e pora python - <<'EOF'
from integrations.rua import jobs

targets = {"arm": {"joint_count": 5, "supports_joints": True, "supports_pose": True, "has_gripper": True}}
good = jobs.job({"arm": jobs.joints_move([0.1, -0.5, 0.5, 0.2, 0.0])})
bad = jobs.job({"arm": jobs.joints_move([0.1, -0.5, 0.5, 0.2])})
print(jobs.compile_job(good, targets)["steps"][0]["arm"]["source_operation_id"])
print(jobs.describe(jobs.compile_job(bad, targets)["diagnostics"][0]))
EOF
```

The first line is `2c7c89d505e0bf8150bdca51b7a20af1f025b3ef3772c87e036a61ba7d75f4f9`.
The real server gives the same name to this command ([`results/compile_oracle.json`](results/compile_oracle.json), case `joint move`).

**Observe.** The demo sent 39 jobs to `POST /jobs/compile` of the real server and to our rebuild.

| Answer of the server | Jobs | Our rebuild gives the same answer |
|---|---|---|
| Compiled | 15 | 15 |
| Rejected with a diagnostic | 23 | 23, with equal step, arm and text |
| Malformed (HTTP 422) | 1 | 1 |
| Command names (SHA-256) compared | 16 | 16 equal |

**Teach back.**

1. Which facts does the compiler need: the job, the arm description, the joint angles?
2. Why does a compiled job help a reviewer?
3. A job has a waypoint at 2 s and a goal at 5 s. Which durations does the compiler store?

**Gap check.**

- The rebuild does not check a pose orientation (`compiler.rs` 253). It does not build the name of a pose command.
- The rebuild has no reuse cache (`compiler.rs` 106-141).
- The number text must equal the Rust text. `1e-05` in Python is `0.00001` in the server. [`jobs.py:230`](jobs.py) converts it.

## 8. Stage 3: the runtime and the live state

A compiled job is not a promise.
Stage 2 takes one step at a time. It plans the step from the joints that the arm has at that moment.
Then it admits the step, waits for the outcome of each command, and goes to the next step.
A step that did not reach its target ends the job (`server-core/src/server_api/runtime.rs` 755-812).

**Analogy (ours).** A navigation device accepts each address that exists.
On the road it plans again at each junction, from the place where the car is.
A closed bridge shows up there, not at the moment of typing.

Each failure names its stage (`contracts/src/job.rs` 343-375):

| Stage of the failure | Meaning | Seen in the recorded run |
|---|---|---|
| `preparation` | The step is not possible from the live state. Nothing moved. | Yes: a waypoint needs a stop. |
| `admission` | The controller did not accept the step. | Yes: a wrong revision. |
| `admission_unknown` | The answer of the controller is missing. The arm may have moved. | No. |
| `execution` | A command ran and did not reach its target. | Yes: a limited move, a stopped move. |
| `cancellation`, `authority`, `runtime` | Cancel, lost lease, internal fault. | No. |

**Do.**

```bash
source tools/env.sh
export RUA_SERVER=$IMV_DATA/rua/target/debug/hebbian-rua-server
export RUA_CLI=$IMV_DATA/rua/target/debug/hebbian-rua
pixi run --frozen -e pora python -m integrations.rua.demo --host node-test --out /tmp/rua-demo
```

**Observe.** Scene `two_stage` of [`results/session.json`](results/session.json).
The arm stood with the shoulder pan at 20 degrees.
The job was one move through a waypoint at 5 degrees to a goal at 10 degrees.

| Attempt | Steps | Stage 1 | Stage 2 |
|---|---|---|---|
| 1 | 1 | compiled | stopped in `preparation`: `stop_required_waypoint_indices` is `[0]` |
| 2, after the repair | 2 | compiled | `completed` |

The shoulder pan must turn back at the waypoint. A continuous move cannot do that.
The same job is correct from a start below 5 degrees. Only the live state decides.

Scene `start_pose` shows the same fact for previews.
The demo asked for the same 15 low targets from three start poses.

| Start pose (degrees) | Accepted | Refused: table guard | Refused: self-collision |
|---|---|---|---|
| 10, -30, 30, 0, 0 | 1 | 6 | 8 |
| 0, -57, 57, 29, 0 | 6 | 6 | 3 |
| 0, -90, 80, 60, 0 (tucked) | 9 | 6 | 0 |

The six targets below the table fail from each start. The others depend on the path from the start pose.

Scene `timing` shows what the runtime does with a speed cap and with an arrival time.

| Move | Targets moved for | Fastest target speed | Final joint error |
|---|---|---|---|
| Speed cap 30 degrees/s | 0.84 s | 0.5236 rad/s, which is 30.0 degrees/s | 0.0005 rad |
| Arrival time 4 s | 4.00 s | 0.0887 rad/s | 0.0005 rad |
| No cap, no time | 0.60 s | 1.1706 rad/s | 0.0005 rad |

**Teach back.**

1. A job compiled. Name two reasons why it can still stop.
2. In which stage does the server need the joint angles?
3. Why is `admission_unknown` worse than `preparation` for an agent?

**Gap check.**

- We did not rebuild stage 2. It needs the planner, the guards and the motor loop of the server.
- One job with a waypoint and arrival times failed in preparation (log `open_cases.json`). The detail names a calculator error of the trajectory library. We did not find a rule for it. The demo uses arrival times without waypoints.
- The table guard checks the model of the server, not our plant. Section 6 shows that the two agree on the joint chain.

## 9. Stage 4: the agent loop

The agent sees the robot only through answers of the server.
So each answer serves a reader that decides: a status, a stage, a reason, a text with advice.
The upstream default tools for a model are `run_job`, `preview_pose`, `stop` and `observe_robot` (`docs/write-your-own-loop.md` 250).

**Analogy (ours).** A blind climber works with a guide at the foot of the wall.
The climber says the next grip. The guide answers "too far left" or "that one holds".
The climber is only as good as the words of the guide.

No language model runs here. [`agent.py`](agent.py) has four fixed rules that read the same answers.

| Rule | Reads | Repair | Changes |
|---|---|---|---|
| 1 | Preview text names the table guard | Raise the target by 20 mm | The target |
| 2 | Preview text says "beyond the arm's reach" | Pull the target 10 percent toward the base | The target |
| 3 | Preview text names a self-collision | Move to the tucked pose, ask again | The start pose |
| 4 | Field `stop_required_waypoint_indices` | End a step at each listed waypoint | The job structure |

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q integrations/rua -k "rule or answers or agent"
```

**Observe.** Scene `table` of [`results/session.json`](results/session.json).
The agent asked for three points 30 mm below the table and for one point outside the reach.

| Asked (mm) | Previews | Decisions | Reached (mm) |
|---|---|---|---|
| 220, -60, -30 | 4 | raise, raise, tuck, run | 219.9, -59.9, 9.9 |
| 220, 0, -30 | 3 | raise, raise, run | 219.6, 0.0, 9.9 |
| 220, 60, -30 | 3 | raise, raise, run | 219.9, 59.9, 9.9 |
| 520, 0, 150 | 2 | pull, run | 467.9, 0.0, 149.5 |

No target changed without a reason from the server.
Scene `blind` sent the low goal without a preview.
The command ended as `completed` with goal status `limited`, and the job stopped in stage `execution`.
The server reported the tool at 254.4, 0.0, 7.3 mm. So a missing preview costs a failed job, not a collision.

**Teach back.**

1. Which of the four rules reads a typed field, and which read text?
2. What does rule 3 change that rules 1 and 2 do not change?
3. Why does the server send advice as text?

**Gap check.**

- The rules know four reasons. Each other reason ends the loop with "give up". A model reads each text.
- No camera runs here. The agent does not see the table or an object.
- The four targets and the rule numbers (20 mm, 10 percent) are hand-made. They show the loop. They are no benchmark.

## 10. Stage 5: who may move the arm

Three things keep two programs from fighting over one arm.

| Mechanism | Rule | Source |
|---|---|---|
| Lease | One client holds the right to move. It ends when the client stops renewing it. Then the arms stop. | `docs/control-model.md` 14-31 |
| Stop | In our run, a client without the lease stopped the arm. | [`results/session.json`](results/session.json), scene `lease` |
| Revision | A job can name the arm revision that it saw. The server refuses an older view. | `contracts/src/job.rs` 152-154 |

**Analogy (ours).** A meeting has one talking stick. Only the holder speaks.
A person who leaves the room loses the stick.
The fire alarm needs no stick.

**Do.** Run the demo of section 8. Read the scenes `lease`, `fence` and `power` in the results file.

**Observe.**

| Scene | What we did | Answer of the server | Effect in the plant |
|---|---|---|---|
| `lease` | A second client sent a move during a slow job. | Exit code 4, `lease_held_elsewhere` | No new target |
| `lease` | The second client sent `stop`. | Exit code 0, `completed` | The first job ended as `stopped`, stage `execution` |
| `fence` | A job named revision 1. The arm was at revision 0. | Stopped in `admission`, reason `stale_revision` | Target travel 0.0 rad |
| `fence` | The same job named revision 0. | `completed` | Target travel 0.349 rad |
| `power` | `disable` | Mode `disabled` | 127 steps without power. Tool point from 209.9 mm to 18.8 mm. |

**Teach back.**

1. A client holds the lease and crashes. What happens to the arm?
2. Why is `stop` open to a client without the lease?
3. What does a revision protect against?

**Gap check.**

- The revision stayed 0 in the whole run, also after `disable` and `enable`. So the test sends a wrong number. We made no real stale view.
- We did not test the end of a lease by time, the handoff, or `lease revoke`.

## 11. How upstream explains and shows itself

| Means | Where | What we took from it |
|---|---|---|
| One sentence for each of the four objects: job, compiled job, runtime, trace | `README.md` 30-33 | The stage order of this lesson |
| A table "I want to ... / Start here" | `README.md` 48-55 | The question table of section 1.1 |
| One Mermaid diagram of the server | `docs/architecture.md` 14-36 | The upstream half of the diagram in section 3 |
| A failure table: event, response, what the client sees | `docs/control-invariants.md` 53 | The stage table of section 8 |
| A browser viewer with a 3D arm and the job history | `examples/typescript/viewer` | Not used. Section 14. |
| A skill file for coding agents that use the client | `.agents/skills/rua-cli/SKILL.md` | The idea: the shell client is the agent interface |
| Outcome texts with advice ("raise the target") | Server answers | Rules 1 to 3 of the agent |

## 12. What is upstream's and what is ours

| Item | Owner |
|---|---|
| Server, compiler, runtime, guards, planner, motor controller, command-line client | Upstream, built from `third_party/rua`, unchanged |
| SO-101 description of the server (URDF, meshes) | Upstream download, pinned by SHA-256, in an ignored folder of the submodule |
| The plant contract, the schema, each diagnostic text, each outcome text | Upstream |
| [`server.json`](server.json) | The configuration of `docs/simulators.md` 15-24, unchanged |
| The SO-101 model of the plant | MuJoCo Menagerie, `third_party/mujoco_menagerie`, unchanged |
| [`plant.py`](plant.py): wire code, MuJoCo loop, power handling, effort report | Ours. The loop follows `examples/mujoco_sim/sim_plant.py` 149-194. |
| [`jobs.py`](jobs.py): the compiler rules in Python | Ours. The rules and the texts follow `server-core/src/compiler.rs`. |
| [`agent.py`](agent.py): the four rules | Ours |
| [`session.py`](session.py), [`demo.py`](demo.py), the tests, the results, the figure | Ours |
| Each analogy | Ours |

## 13. API/Interface

| Call | Input | Output |
|---|---|---|
| `python -m integrations.rua.plant WORK_DIRECTORY [--arm NAME] [--log FILE]` | The work directory of a running server | Serves the plant until the server leaves |
| `python -m integrations.rua.demo --host LABEL [--work-directory DIR] [--out DIR]` | `RUA_SERVER`, `RUA_CLI` | `results/*.json`, `figures/01_session.png`. Exit code 0 when all compile decisions are equal. |
| `plant.MenagerieArm(start_pose, load_slopes)` | Joint angles in rad | `.apply(step)`, `.advance(seconds)`, `.state()`, `.tool_position()` |
| `plant.PlantLink.connect(work_directory, arm)` | Path, arm name | `.send(message)`, `.read_step()`, `.close()` |
| `plant.serve(link, arm)` | A link and an arm | The number of answered steps |
| `session.Session(work_directory=None)` | A short path, or none | `.cli(...)`, `.run_job(job, purpose)`, `.get(path)`, `.post(path, body)`, `.state()` |
| `jobs.compile_job(job, targets)` | Job in wire units, arm description | `{"kind": "compiled", ...}` or `{"kind": "rejected", "diagnostics": [...]}` |
| `jobs.source_operation_id(step, arm, command)` | Step index, arm name, command | 64 hexadecimal characters |
| `agent.reach(rua, arm, position_mm)` | A session, a target in mm | The list of decisions |
| `agent.run_with_repair(rua, arm, job, purpose)` | A job in model units | The list of attempts |

Configuration:

| File or variable | Key | Value |
|---|---|---|
| [`server.json`](server.json) | `arms.arm.profile` | `so101-sim-only-no-real-arm` |
| [`server.json`](server.json) | `controllers.main.deployment.mode` | `simulator` |
| Environment | `RUA_SERVER` | Path of `hebbian-rua-server` |
| Environment | `RUA_CLI` | Path of `hebbian-rua` |
| [`plant.py:37`](plant.py) | `REST_POSE` | -0.0037, -1.7453, 1.5765, 1.3296, -1.5536 rad |

The work directory needs a short path: a Unix socket path has a limit near 100 bytes ([`session.py:34`](session.py)).

## 14. Verification

All runs: 2026-12-08, host `node-2076`, CPU only. No GPU job ran. The lesson needs no GPU.

| Check | Command | Result |
|---|---|---|
| Our tests, with the built server | `pixi run --frozen -e pora python -m pytest -q integrations/rua` with `RUA_SERVER` and `RUA_CLI` | 107 passed |
| Our tests, without the server | The same command without the two variables | 102 passed, 5 skipped |
| Demo | `python -m integrations.rua.demo --host node-2076` | 39 of 39 compile decisions equal, exit code 0 |
| Upstream build | `cargo build --locked -p hebbian-rua-server -p hebbian-rua` | Finished in 6 min 48 s, log `build_server.log` |
| Upstream unit tests | `cargo test --locked -p hebbian-rua-core -p hebbian-rua-server --lib` | 329 passed and 1 ignored (core), 13 passed (server), log `test_core2.log` |
| Upstream client tests | `cargo test --locked -p hebbian-rua-server --test sdk cli::` | 13 passed, 35 filtered out, log `test_sdk_cli.log` |

The three logs and `open_cases.json` are in `$IMV_DATA/rua/logs`, outside the repository.

What each group of our tests compares:

| Group | Tests | Compared with |
|---|---|---|
| Wire | 13 | The upstream JSON schema, the upstream Python models, a fake server on a real socket |
| Physics | 13 | Plain NumPy for the effort rule, the MuJoCo clock, the joint ranges of the model |
| Compiler | 66 | The recorded answers of the real server (39), known Rust number texts (19), plain arithmetic |
| Agent rules | 3 | Hand-made answers |
| Recorded run | 7 | The limits of the profile, the facts of `results/session.json` |
| Live | 5 | The real server: joints, compiler, a move, the tool point, a wrong revision |

### What did not run, and what the tests do not cover

| Part | State | Reason |
|---|---|---|
| A real SO-101 | Did not run | No arm on this machine. The profile `so101-sim-only-no-real-arm` drives no hardware. |
| A language model as the agent | Did not run | We sent nothing to a model provider. Fixed rules stand in. |
| Cameras, LiveKit, recordings | Did not run | The server ran with `--local-only-no-remote-cameras`. We did not build the media companion `hebbian-rua-media`. |
| The browser viewer | Did not run | It needs Node (`.nvmrc`) and a browser. |
| The ONNX policy path | Did not run | It needs a policy of kind `so101_pose_v1` and an ONNX Runtime library. Upstream ships no model (`docs/simulation.md` 65-98). |
| The Python package of upstream | Did not run | The wheel needs glibc 2.39. This machine has 2.34. We use the shell client and HTTP. |
| The upstream MuJoCo example | Did not run | It needs that Python package. Our plant takes its place. |
| Two arms in one step | Did not run | The configuration has one arm. |
| `rehome` from the rest pose | Failed | `Saved gripper opening was not reached (target -0.035 rad)`. Exit code 1. Log `open_cases.json`. Not studied. |
| A timed move through a waypoint | Failed | Stage `preparation`, reason `invalid_target`, `Calculator error` of the trajectory library. Log `open_cases.json`. Not studied. |
| The full upstream test suite | Not run | `cargo test --workspace` also builds the camera crate, which needs libwebrtc and clang 21. |
| `cargo test -p hebbian-rua-core` alone | Does not build | A serde feature of `uuid` is missing in that build. With the server package it builds. |
| Sim to real | Not shown | A job that works on this plant is no proof for a real arm. |
