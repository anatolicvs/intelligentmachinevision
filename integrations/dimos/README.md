# Lesson: An Operating System Between an Agent and a Robot, DimOS on the SO-101 (`integrations/dimos/`)

A language model can call a robot in the same way that it calls a calculator.
Then something must stand between the model and the motors.
That thing lists what the robot can do, runs one request at a time, and reports what happened.
DimOS is such a system. This lesson puts our simulated SO-101 behind it and measures what it does.

## 1. Overview

### 1.1 One-page summary

DimOS ([`third_party/dimos`](https://github.com/dimensionalOS/dimos/tree/c9c55956296f7c888237c26cdcca18ccdbd7729e), Dimensional Inc., Apache-2.0, version 0.0.16) calls itself an "agentic operating system for physical space".
It splits a robot program into **modules**. Each module runs in its own process.
Modules exchange data on typed **streams** and call each other by RPC.
A module marks a method with `@skill`. DimOS then offers that method to a language model as a tool.
The tool interface is the Model Context Protocol (MCP): JSON-RPC 2.0 over HTTP.

**Analogy (ours).** Think of a restaurant kitchen.
Each cook has one station and one kind of work. That is a module.
Plates move between stations on fixed rails. Those are streams.
The menu tells the guest what the kitchen can do, in the language of the guest. That is the tool list.
The waiter takes one order, gives it to the right station and brings the answer back. That is the MCP server.
One stove has one cook at a time. That is the capability lock.
The analogy stops at safety: a kitchen has a head chef who watches each station, and DimOS has none.

| Question | Answer | Evidence |
|---|---|---|
| Does our SO-101 work behind the real DimOS? | Yes. Six skills of ours run as MCP tools. | [`results/dimos.json`](results/dimos.json), 4 live tests |
| Does an agent reach a goal through it with no LLM? | Yes, on two paths: our scripted agent and the DimOS agent with replayed answers. | section 9 |
| What does the path cost? | 2.49 ms for one call that does no work (median of 100). | section 7 |
| Does DimOS keep two motions apart? | Yes, with one lock per capability name. | section 8 |
| Does DimOS check that a motion is safe? | No. Its own safety page says so. | section 11 |
| Is it ready for our SO-101 hardware? | No. No DimOS driver commands the servos of the SO-101. | section 11 |

![Four camera images of one pick and place](figures/scene_strip.png)

The figure shows one run of the skills `pick` and `place` in MuJoCo ([`figures.py`](figures.py)).

### 1.2 Quick reference

| Part | What it does | Our code | Upstream code |
|---|---|---|---|
| Robot | SO-101 and one box in MuJoCo; four scripted motions | [`world.py`](world.py) `TableWorld` | none |
| Skills | The work of the robot as six named actions | [`skills.py`](skills.py) `TableRobot`, `TableSkills` | [`skill_result.py:34`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/skill_result.py#L34) |
| Mark | Marks a method as a tool | [`mechanism.py`](mechanism.py) `skill` | [`annotation.py:126`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/annotation.py#L126) |
| Tool record | Turns a signature and a docstring into a JSON schema | [`mechanism.py`](mechanism.py) `tool_record` | [`module.py:529`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/module.py#L529) |
| Lock | Gives each capability one holder | [`mechanism.py`](mechanism.py) `CapabilityLock` | [`capabilities.py:52`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/capabilities.py#L52) |
| Endpoint | Answers `initialize`, `tools/list`, `tools/call` | [`mechanism.py`](mechanism.py) `Endpoint` | [`mcp_server.py:248`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L248) |
| DimOS modules | Our robot as a real DimOS application | [`dimos_app.py`](dimos_app.py) `So101Skills`, `JointLogger`, `Session` | [`demo_capabilities.py`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/demos/demo_capabilities.py) |
| Scripted agent | Five fixed rules in place of an LLM | [`agent.py`](agent.py) `ScriptedAgent` | none |
| Replayed model | Recorded model answers for the DimOS agent | [`fixtures/move_box.json`](fixtures/move_box.json) | [`mock_model.py:35`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/testing/mock_model.py#L35) |
| Demo | Runs the scenes and writes the results | [`demo.py`](demo.py) | none |

### 1.3 Source rule

Each fact about DimOS names an upstream file at commit `c9c5595`. Each link opens that file at that commit.
Each number comes from a file in [`results/`](results) or from a named log in section 16.
A statement with the mark **(doc)** comes from an upstream document. We did not test it.
Each analogy is ours and has the mark "(ours)".
The digest `dimos.md` is a private note. It holds the full reading notes.

### 1.4 Neighbors in this repository

| Neighbor | Relation |
|---|---|
| [`integrations/rua`](../rua/README.md) | The same task with another design: the agent sends a typed job, and a server checks it. Section 12 compares the two. |
| [`agents/spatialclaw_workflow`](../../agents/spatialclaw_workflow/README.md) | The same method: fixed code stands in for the model. There the tools are hand-made. |
| [`integrations/serving_reliability`](../serving_reliability/README.md) | It measures a policy server under load. This lesson measures a tool server for single calls. |
| [`hardware/rebot_b601_dm`](../../hardware/rebot_b601_dm/README.md) | DimOS ships a driver for this arm, tier alpha **(doc)**. We did not test it. |

## 2. Terms

| Term | Meaning |
|---|---|
| Module | One part of a robot program. In DimOS it runs in a worker process. |
| Stream | A typed channel between modules. An output connects to each input with the same name and type. |
| Skill | A method that an agent can call. It has a docstring and typed arguments. |
| Tool record | What the agent sees of a skill: a name, a text and a JSON schema of the arguments. |
| MCP | Model Context Protocol. This lesson uses three of its methods: `initialize`, `tools/list`, `tools/call`. |
| Capability | A named resource, here `movement`. One tool holds it at a time. |
| Instant skill | A skill that ends when its method returns. |
| Background skill | A skill that returns early and works on, until its stop tool ends it. |
| Blueprint | A list of modules with their settings. It describes one application. |
| Azimuth | The angle of the box around the pan axis of the arm, in degrees. Zero is the keyframe position. |
| Grasp circle | The circle around the pan axis on which the scripted grasp works. Its radius is 0.1819 m. |
| Sweep | A slow turn of the pan joint, 0.5 rad to each side. It stands for any long motion. |

## 3. Core Architecture

```mermaid
flowchart LR
    subgraph Agents
        SA[ScriptedAgent<br/>agent.py]
        DA[DimOS Agent<br/>replays fixtures/move_box.json]
    end
    subgraph Path A: our model, one process
        EP[Endpoint<br/>mechanism.py]
        TS[TableSkills<br/>skills.py]
    end
    subgraph Path B: the real DimOS, three processes
        MCP[McpServer<br/>HTTP, port from Session]
        SK[So101Skills module<br/>dimos_app.py]
        JL[JointLogger module]
    end
    TR[TableRobot<br/>skills.py] --> W[TableWorld<br/>MuJoCo SO-101 and box]
    SA -- JSON-RPC, function call --> EP --> TS --> TR
    SA -- JSON-RPC, HTTP --> MCP
    DA -- JSON-RPC, HTTP --> MCP
    MCP -- RPC over Zenoh --> SK --> TR
    SK -- stream joint_state --> JL
```

The scripted agent sends the same requests on both paths.
Path A needs MuJoCo and NumPy. Path B needs DimOS.
The offline tests compare path A with recorded answers of path B. The live tests compare the two directly.

## 4. Prerequisites

| Need | For | Value |
|---|---|---|
| Submodule `third_party/mujoco_menagerie` | Both paths | The SO-101 model with the box scene (Apache-2.0) |
| Environment `pora` of this repository | Path A, figures, offline tests | MuJoCo 4.0.1, NumPy 2.4.6 in our run |
| Submodule `third_party/dimos` | Path B | Commit `c9c5595`; the lesson needs no Git LFS data |
| `uv` | Path B | It installs DimOS from the lock file of upstream |
| Disk | Path B | 5.9 GB for the environment, 719 MB for a source copy (our run) |
| GPU, LLM key, robot | No part of this lesson | The lesson runs on a CPU, with no key and no hardware. |

## 5. Quickstart

Run each block from the repository root.

Path A, our model of the mechanism:

```bash
git submodule update --init third_party/mujoco_menagerie
pixi run --frozen -e pora python -m integrations.dimos.demo
pixi run --frozen -e pora python -m pytest -q integrations/dimos
```

Path B, the real DimOS. The first block builds the environment once:

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/dimos
export DIMOS_HOME=$HOME/dimos_env
mkdir -p $DIMOS_HOME/src
git -C third_party/dimos archive HEAD | tar -x -C $DIMOS_HOME/src
(cd $DIMOS_HOME/src && UV_PROJECT_ENVIRONMENT=$DIMOS_HOME/venv CIBUILDWHEEL=1 uv sync --frozen --python 3.12 --no-default-groups --extra sim --extra agents --extra web --extra visualization)
uv pip install --python $DIMOS_HOME/venv/bin/python pytest==8.3.5
```

```bash
export DIMOS_HOME=$HOME/dimos_env
$DIMOS_HOME/venv/bin/python -m integrations.dimos.demo --dimos
$DIMOS_HOME/venv/bin/python -m pytest -q integrations/dimos
```

| Choice in the install | Reason | Source |
|---|---|---|
| A source copy outside the submodule | The build writes generated message files into the source tree. | [`setup.py`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/setup.py) |
| `CIBUILDWHEEL=1` | Without it the build uses `-march=native`. The result then runs on one CPU type only. | [`setup.py`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/setup.py) |
| `--no-default-groups` | The default group `tests` needs `pyaudio`, and `pyaudio` needs the system header `portaudio.h`. | log `uv_sync.log`, section 16 |
| Four extras | `sim` gives MuJoCo, `agents` the LangGraph agent, `web` the MCP server. | [`pyproject.toml`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/pyproject.toml) |

## 6. Stage 1: a skill is a method with a text

The agent never sees the code of a robot. It sees a list of tool records.
DimOS builds each record from a method: the name, the docstring and the type hints.
So the docstring is the interface. A vague docstring gives a tool that the model uses badly.
A skill returns a plain statement of what it did and what it measured.
It does not judge the result. The agent reads the statement and decides.

**Analogy (ours).** A vending machine shows a label and a slot for each product.
The buyer reads the label and the slot shape. The buyer never opens the machine.
A wrong label sells the wrong drink, and the machine works as designed.

| Rule | Our code | Upstream source |
|---|---|---|
| `@skill` marks the method and stores `uses` and `lifecycle`. | [`mechanism.py`](mechanism.py) `skill` | [`annotation.py:73-153`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/annotation.py#L73-L153) |
| The schema comes from the signature. | [`mechanism.py`](mechanism.py) `tool_record` | [`module.py:529-558`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/module.py#L529-L558) |
| The list entry holds `name`, `inputSchema`, `description` and `_meta`. | [`mechanism.py`](mechanism.py) `Tool.listing` | [`mcp_server.py:103-120`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L103-L120) |
| A result holds `message`, `duration_ms` and `metadata`. | [`mechanism.py`](mechanism.py) `Report` | [`skill_result.py:15-62`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/skill_result.py#L15-L62) |

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q integrations/dimos -k "mark or record or text or tool_records"
```

**Observe.** This is the record of our skill `place`, as the real DimOS sent it ([`results/upstream_oracle.json`](results/upstream_oracle.json)):

```json
{"name": "place",
 "inputSchema": {"properties": {"azimuth_deg": {"title": "Azimuth Deg", "type": "number"}},
                 "required": ["azimuth_deg"], "type": "object"},
 "description": "Carry the held box to the azimuth in degrees (-100 to 100), put it down and open the jaw.",
 "_meta": {"dimos/uses": ["movement"], "dimos/lifecycle": "instant"}}
```

Our `tool_record` gives the same six records, field for field (`test_our_tool_records_equal_those_of_dimos`).
The real server lists ten tools: our six, `joint_report`, and three of its own (`agent_send`, `list_modules`, `server_status`).

**Teach back.**

1. Which three things of a method does the agent see?
2. Why does a skill not return "success"?
3. Where does the range "-100 to 100" reach the agent?

**Gap check.**

- The schema knows types, not ranges. The range of `azimuth_deg` lives in the docstring and in the skill code.
- Our `tool_record` supports four argument types. Upstream uses pydantic and supports more.
- A skill without a docstring is an error in our model. We did not test what upstream does with one.

## 7. Stage 2: the path of one tool call

One call crosses four borders in DimOS.
The agent sends JSON over HTTP to the MCP server.
The server calls the skill by RPC, over the transport, in the worker process of the module.
The skill moves the robot. The answer returns the same way.

**Analogy (ours).** A hotel guest calls the front desk for a taxi.
The desk calls the taxi company, and the company sends a driver.
The guest waits for the ride, not for the two phone calls. But each call adds a short, fixed time.

| Rule | Our code | Upstream source |
|---|---|---|
| A request without `id` gets no answer. | [`mechanism.py`](mechanism.py) `Endpoint.handle` | [`mcp_server.py:248-272`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L248-L272) |
| An unknown method gives the error code -32601. | [`mechanism.py`](mechanism.py) `Endpoint.handle` | [`mcp_server.py:272`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L272) |
| A fault in a skill becomes an answer with `isError`. | [`mechanism.py`](mechanism.py) `Endpoint._call` | [`mcp_server.py:206-215`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L206-L215) |
| A result goes out as text and as a JSON object. | [`mechanism.py`](mechanism.py) `Endpoint._call` | [`mcp_server.py:225-240`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L225-L240) |

**Do.**

```bash
export DIMOS_HOME=$HOME/dimos_env
$DIMOS_HOME/venv/bin/python -m integrations.dimos.demo --dimos
```

**Observe.** The demo measured each stage of the scene `busy` against the real DimOS ([`results/dimos.json`](results/dimos.json)).

| Stage | Time |
|---|---|
| Build of the application: workers, modules, wiring (scene `free`) | 2.12 s |
| `initialize` | 1.85 ms |
| `tools/list` | 1.21 ms |
| `look`, a skill that does no physics: round trip, median of 100 calls | 2.49 ms |
| `look`: round trip, 95th percentile | 3.42 ms |
| `pick`: time inside the skill, median of 3 calls | 164.4 ms |
| `pick`: time that the path adds, median of 3 calls | 3.91 ms |
| One agent turn with the replayed model: 7 tool calls | 0.518 s |

![Time inside each skill and time that the path adds](figures/latency.png)

The left panel shows the work of each skill. The right panel shows what HTTP, RPC and the process border add.
The added time stays between 3.27 and 4.04 ms for the five tools of this scene. It does not grow with the work.
In our model the same `look` call takes 0.0499 ms, because no process border exists ([`results/model.json`](results/model.json)).

**Teach back.**

1. Name the four borders that one tool call crosses.
2. Why is the added time the same for `look` and for `pick`?
3. Is 3 ms a problem for an LLM agent? Is it a problem for a 500 Hz control loop?

**Gap check.**

- All times come from one shared login node with other load. Treat them as an order of magnitude.
- The skill runs MuJoCo faster than real time. On hardware a pick takes seconds, and the path cost matters less.
- We measured one client. We did not measure parallel calls.
- The transport was Zenoh on one host. We did not measure two hosts.

## 8. Stage 3: who may move the arm

Two tools can ask for the same motor at the same time.
DimOS prevents this with a lock. A skill names the capabilities that it uses.
The MCP server gives each capability to one tool at a time.
A second tool gets a refusal. The refusal is a normal answer with a text, not an error.
The text names the holder and the way out. So the agent can act on it.

**Analogy (ours).** A workshop has one key for the lathe.
A worker takes the key, works, and hangs it back.
A second worker finds the hook empty and reads the tag: who has the key.
The key says nothing about how to use the lathe safely.

| Case | Behavior | Upstream source |
|---|---|---|
| The capability is free. | The call runs. The server frees the capability when the skill returns. | [`mcp_server.py:217-222`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L217-L222) |
| An instant tool holds it. | The new call waits up to 30 s. | [`mcp_server.py:57`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L57) |
| A background tool holds it. | The new call gets a refusal at once. | [`mcp_server.py:136-186`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/mcp/mcp_server.py#L136-L186) |
| The same tool calls again. | The new call takes the hold over. An old token frees nothing. | [`capabilities.py:109-134`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/capabilities.py#L109-L134) |
| A background tool stops. | The module sends a stop frame on a stream. The server then frees the hold. | [`module.py:637`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/module.py#L637) |

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q integrations/dimos -k "lock or background or refus or sweep"
```

**Observe.** The scene starts a sweep and then asks for a pick. The real DimOS answered:

```text
Cannot start 'pick': capability 'movement' is held by 'start_sweep'. Call the appropriate stop tool first, then retry.
```

Our model can switch the lock off. That shows what the lock prevents ([`results/model.json`](results/model.json)).

| Scene | Lock | Result |
|---|---|---|
| `busy` | on | The agent stops the sweep, picks and places. Final error -0.7 degrees. |
| `busy_no_lock` | off | The pick runs during the sweep. The jaw misses and pushes the box from 40.0 to 44.0 degrees. The run fails. |

Our lock made the same decision as the registry of DimOS in 400 random steps (`test_live_our_lock_follows_the_registry_of_dimos`).
The hold of a background tool ends when a stream frame arrives, not when the stop tool returns.
We called a movement tool directly after the stop, 20 times. DimOS refused 0 of 20.

**Teach back.**

1. Why is a refusal not an error?
2. What happens when `start_sweep` runs twice and `stop_sweep` runs once?
3. Which question does the lock not answer?

**Gap check.**

- Upstream declares one capability name, `movement`. A finer split, for example arm and gripper, is your own work.
- The lock lives in the MCP server. A module that calls another module by RPC does not pass it.
- The registry has no expiry for a hold. We did not test what happens when a background module dies.
- Zero refusals in 20 trials do not prove that the release is free of a race.

## 9. Stage 4: the agent loop

An agent repeats three actions: read the tools, call one tool, read the answer.
An LLM picks each call. For tests we need the same loop with no LLM.
This lesson has two such agents, and they differ in one important way.

| Agent | What picks the next call | Reads the answers | Code |
|---|---|---|---|
| Scripted agent | Five fixed rules | Yes | [`agent.py`](agent.py) `ScriptedAgent` |
| DimOS agent with a replayed model | The next entry of a JSON file | No | [`fixtures/move_box.json`](fixtures/move_box.json), [`agent.py:290-299`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/agent.py#L290-L299) |
| DimOS agent with a real LLM | The model | Yes | Not run in this lesson |

**Analogy (ours).** A cook can work from a checklist or from a tape.
The checklist says: taste, then add salt when it needs salt.
The tape says: add salt now, whatever the soup is like.
Both cooks need no chef. Only the first one notices a salty soup.

The five rules of the scripted agent:

| Rule | Condition | Tool |
|---|---|---|
| observe | No fresh observation | `look` |
| clear | The lock refused the last call | The stop tool of the holder |
| put down | The jaw holds the box | `place` |
| fetch | The box is more than 2 degrees from the goal | `pick` |
| rest | The box is at the goal | `home`, then stop |

After a `place` that misses, the agent moves its next command by the measured error.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.dimos.demo
```

**Observe.** The scene `busy`: the box starts at 40 degrees, the goal is -30 degrees, a sweep runs ([`results/model.json`](results/model.json)).

| Step | Rule | Tool | Answer |
|---|---|---|---|
| 1 | observe | `look` | The box lies on the table at azimuth 40.0 degrees. A sweep is running. |
| 2 | fetch | `pick` | Cannot start 'pick': capability 'movement' is held by 'start_sweep'. |
| 3 | clear | `stop_sweep` | The sweep stopped. |
| 5 | fetch | `pick` | Picked the box at azimuth 40.0 degrees. It is at height 0.114 m. |
| 7 | put down | `place(-30.0)` | Put the box down. It lies at azimuth -33.4 degrees, -3.4 degrees from the target. |
| 9 | fetch | `pick` | Picked the box at azimuth -33.4 degrees. It is at height 0.115 m. |
| 11 | put down | `place(-26.6)` | Put the box down. It lies at azimuth -30.7 degrees. |
| 13 | rest | `home` | The arm is at home. |

The steps 4, 6, 8, 10 and 12 are `look` calls.

![Height of the box over one run](figures/box_height.png)

The first place of a run lands -3.56 degrees from its target on average (7 starts, range -3.7 to -3.4).
The box turns in the jaw during the lift. One correction removes most of that error.

| Measure | Value | Source |
|---|---|---|
| Runs that reach the goal, 7 starts times 5 goals | 35 of 35 | [`results/model.json`](results/model.json), `grid` |
| Mean steps for one run | 9.77 | the same |
| Largest final error | 0.7 degrees | the same |
| Scripted agent against the real DimOS, scene `busy` | 13 steps, 1 refusal, final error -0.1 degrees | [`results/dimos.json`](results/dimos.json) |
| DimOS agent with the replayed model, the same scene | 7 tool calls, 1 refusal, final error -3.5 degrees | the same, `replayed_model_agent` |

The replayed model stops after one place. It cannot see the error of -3.5 degrees.
The scripted agent reads the error and places a second time.

The path with a real LLM exists and we did not run it. It needs a key in the environment of your shell:

```bash
export DIMOS_HOME=$HOME/dimos_env
DIMOS_AGENT_MODEL=gpt-4o BOX_AZIMUTH_DEG=40 $DIMOS_HOME/venv/bin/python -m integrations.dimos.dimos_app
```

Then send a request from a second shell with the upstream command `dimos agent-send "Move the box to azimuth -30 degrees."`.
An OpenAI model reads `OPENAI_API_KEY`. A name such as `ollama:qwen3:8b` selects a local model and needs no key **(doc)**.

**Teach back.**

1. What does the scripted agent do with a refusal?
2. Why does the replayed model end 3.5 degrees from the goal?
3. Which of the three agents can a unit test use? Which one can test the judgment of a model?

**Gap check.**

- The two different final errors (-0.7 and -0.1 degrees) come from two MuJoCo versions, 4.0.1 and 3.10.0.
- The grasp is a script for a box on one circle. It is no planner, and it uses no camera.
- A test with a scripted agent says nothing about how well an LLM uses the same tools.
- The rule "clear" stops any holder. A real agent must first ask whether it may stop that work.

## 10. Stage 5: modules, streams and blueprints

A DimOS application is a list of modules.
A module declares each stream as a typed attribute: `joint_state: Out[JointState]`.
A second module declares `joint_state: In[JointState]`.
DimOS connects the two, because the name and the type are equal. No line of ours names a topic.

**Analogy (ours).** Two devices with the same plug fit together.
Nobody writes a wiring plan for a USB cable. The shape of the plug is the plan.

| Rule | Our code | Upstream source |
|---|---|---|
| A stream is a typed class attribute. | [`dimos_app.py`](dimos_app.py) `So101Skills`, `JointLogger` | [`stream.py:200`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/stream.py#L200), [`:339`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/stream.py#L339) |
| `autoconnect` joins blueprints. Streams match by name and type. | [`dimos_app.py`](dimos_app.py) `table_blueprint` | [`blueprints.py:671`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/coordination/blueprints.py#L671), [`module_coordinator.py:863`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/coordination/module_coordinator.py#L863) |
| `build` starts workers, deploys modules, wires streams and starts each module. | [`dimos_app.py`](dimos_app.py) `Session` | [`module_coordinator.py:461`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/coordination/module_coordinator.py#L461) |
| The default transport is Zenoh. | [`dimos_app.py`](dimos_app.py) `Session` | [`global_config.py:97`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/core/global_config.py#L97) |

**Do.**

```bash
export DIMOS_HOME=$HOME/dimos_env
$DIMOS_HOME/venv/bin/python -m pytest -q integrations/dimos -k live
```

**Observe.** In the scene `free` the module `JointLogger` received 600 joint states from the robot module ([`results/dimos.json`](results/dimos.json)).
The two modules ran in two worker processes. The data crossed the process border on Zenoh.
The live test checks that the pan angle in these messages went below -0.3 rad, as the motion did.

**Teach back.**

1. What makes two streams connect?
2. Where does the physics run: in the MCP server or in the robot module?
3. What must a script contain before it builds a blueprint?

**Gap check.**

- A script that builds a blueprint needs the guard `if __name__ == "__main__":`. The workers start by forkserver and import the script again.
- With the LCM transport and no terminal, DimOS ran `sudo -n ip link set lo multicast on` on our host and did not ask. The call failed. See section 11.
- Our `Session` runs the upstream checks first and stops with the reason ([`dimos_app.py`](dimos_app.py) `refuse_system_changes`).
- We set a private Zenoh domain for each run. We did not test two DimOS runs on one host without it.

## 11. What DimOS gives a robotics team

The column "Measured here" holds only what this lesson ran.
A cell with **(doc)** rests on upstream documents and code that we read and did not run.

| Need | What DimOS gives | Measured here | What this repository has | Verdict |
|---|---|---|---|---|
| Skill library | `@skill` on a method; 78 skills in 29 upstream files (our count) | Six skills of ours served; records equal to our model | Typed jobs in [`rua`](../rua/README.md); hand-made tools in [`spatialclaw_workflow`](../../agents/spatialclaw_workflow/README.md) | **Use.** The cost of one skill is a docstring and type hints. |
| Agent planning | A LangGraph agent, MCP for any client, a replay mode ([`agent.py:101`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/agent.py#L101)) | Replayed agent: 7 tool calls in 0.518 s. No real LLM. | Scripted agents in `rua` and `spatialclaw_workflow` | **Use with care.** The default model needs a paid key. We did not test model quality. |
| Spatial memory | Recorded streams in SQLite with search by time, place and embedding ([`sqlite.py:52`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/memory/store/sqlite.py#L52)) **(doc)** | Nothing | No such store | **Use with care.** It fills a gap of ours, and we ran none of it. |
| Navigation | Costmaps, planners, navigation skills that hold `movement` ([`navigation.py:125`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/agents/skills/navigation.py#L125)) **(doc)** | Nothing | [`plain_slam`](../plain_slam/README.md), [`ros2`](../ros2) | **Use with care.** The demos need recordings from Git LFS. |
| Teleoperation | Quest and PICO over WebXR, keyboard, leader arms; a hosted service with a key **(doc)** | Nothing | None | **Use with care.** Not tested. The hosted part sends data to a company service. |
| Multi-robot | Blueprints for two arms; a document on distributed runs **(doc)** | Nothing | None | **Not ready** to judge. We found no fleet-level lock or scheduler. |
| Simulation | A MuJoCo module, DimSim, Habitat, replay ([`mujoco_sim_module.py:318`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/simulation/engines/mujoco_sim_module.py#L318)) | Mock control stack ran at 100 Hz. `xarm-sim` failed: missing extra. | MuJoCo lessons, Menagerie SO-101 | **Use with care.** Robot assets come from Git LFS, and the arm simulation needs a heavy extra. |
| Hardware drivers | Go2 and xArm stable, G1 beta, reBot B601-DM alpha ([`README.md:100-137`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/README.md#L100-L137)) **(doc)** | Nothing: no hardware | A MuJoCo model of the B601-DM; the SO-101 through `rua` | **Use with care** for the B601-DM. **Not ready** for the SO-101: the Feetech layer only reads ([`arm.py:17-21`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/robot/manipulators/feetech/arm.py#L17-L21)). |
| Observability | `duration_ms` in each result, logs, an LLM trace folder, recording to SQLite or MCAP **(doc)** | `duration_ms` and logs used in this lesson | Job trace in `rua`; monitor in [`serving_reliability`](../serving_reliability/README.md) | **Use with care.** The parts that we used worked. We did not test recording. |
| Safety gates | One lock per capability name | Refusal tested live. No lock: the run fails. | Compiler, lease, revision fence and stop in `rua` | **Not ready** as the only gate. See below. |

The three strongest uses for us:

1. A skill library with almost no glue code. The class `So101Skills` has 53 lines for six tools and one stream.
2. Agent tests with no key. The replay mode and MCP make each agent run repeatable.
3. A wide driver set behind one interface, with a driver for the arm of [`hardware/rebot_b601_dm`](../../hardware/rebot_b601_dm/README.md) **(doc)**.

The three largest gaps:

1. No safety layer. The upstream safety page states: "Software stop is not a safety stop" ([`safety/index.md:12`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/docs/platforms/safety/index.md#L12)). The lock checks a name, not a motion.
2. It changes the host on its own. Without a terminal it runs `sudo` fixes and does not ask ([`base.py:90-125`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/protocol/service/system_configurator/base.py#L90-L125), [`prompt.py:27-38`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/dimos/utils/prompt.py#L27-L38)).
3. Weight and age. Our environment has 240 packages and 5.9 GB with no torch. The version is 0.0.16.

## 12. DimOS beside RUA

Both systems put a server between an agent and an SO-101. They make opposite choices.

| Aspect | RUA ([`integrations/rua`](../rua/README.md)) | DimOS (this lesson) |
|---|---|---|
| What the agent sends | One typed job: an ordered list of moves | One tool call at a time |
| Check before motion | A compiler checks each job against the limits of the arm | None. The skill code decides. |
| Who may move | A lease. It ends when the client stops renewing it. | A capability hold. It ends when the tool returns or stops. |
| A stale view of the robot | The server refuses a job with an old revision | No such check |
| Stop | Each client can stop the arm | Each background tool has its own stop tool |
| Refusal that we measured | `lease_held_elsewhere`, exit code 4 | `Cannot start 'pick': capability 'movement' is held by 'start_sweep'.` |
| Trace | Each job has typed outcomes with a stage and a reason | Text answers, `duration_ms`, logs |
| Hardware reach | The SO-101 | Quadrupeds, a humanoid, several arms, a drone **(doc)**; not the SO-101 |
| Beyond the arm | Nothing | Perception, memory, navigation, teleoperation **(doc)** |
| Weight | One Rust server and small clients | A Python framework with 240 packages in our install |
| License | MIT | Apache-2.0 |

A team can use both. DimOS gives the agent the wide tool set.
A skill of DimOS can send a job to RUA, and RUA then guards the motors.
We did not build that bridge.

## 13. How to run the original

| Command | What it does | State here |
|---|---|---|
| `dimos list` | Lists the blueprints | Ran: 193 lines |
| `dimos run coordinator-mock` | A control stack with a mock arm | Ran 21 s at 100 Hz, clean stop |
| `dimos mcp list-tools` | Lists the tools of a running application | Ran against our application: our tools appear |
| `dimos mcp call place --arg azimuth_deg=-30` | Calls one tool | Ran against our application: the box moved |
| `dimos run xarm-sim` | An xArm in MuJoCo | Failed: `xacro` is missing; it needs the extra `manipulation` |
| `dimos --simulation run unitree-go2` | A Go2 in MuJoCo **(doc)** | Not run: needs robot assets from Git LFS |
| `dimos --replay run unitree-go2` | Replay of a recorded Go2 run **(doc)** | Not run: needs recordings from Git LFS |
| `dimos --simulation run unitree-go2-agentic` | The Go2 with an LLM agent **(doc)** | Not run: needs `OPENAI_API_KEY` |

Run the first two commands in the environment of section 5:

```bash
export DIMOS_HOME=$HOME/dimos_env
cd $DIMOS_HOME/src
$DIMOS_HOME/venv/bin/dimos list
$DIMOS_HOME/venv/bin/dimos --viewer none run coordinator-mock
```

Start our application in one shell, from the repository root. Stop it with Ctrl-C.

```bash
export DIMOS_HOME=$HOME/dimos_env
BOX_AZIMUTH_DEG=40 $DIMOS_HOME/venv/bin/python -m integrations.dimos.dimos_app
```

Call it with the upstream client from a second shell:

```bash
export DIMOS_HOME=$HOME/dimos_env
$DIMOS_HOME/venv/bin/dimos mcp list-tools
$DIMOS_HOME/venv/bin/dimos mcp call pick
$DIMOS_HOME/venv/bin/dimos mcp call place --arg azimuth_deg=-30
```

The upstream install script sets up system packages ([`README.md:159-162`](https://github.com/dimensionalOS/dimos/blob/c9c55956296f7c888237c26cdcca18ccdbd7729e/README.md#L159-L162)). We did not run it.

## 14. What is upstream's and what is ours

| Item | Origin |
|---|---|
| Modules, streams, blueprints, MCP server, capability registry, agent, replay model | Upstream, used unchanged from the submodule |
| The SO-101 model and the box scene | MuJoCo Menagerie, Apache-2.0, used from its submodule |
| `world.py`, `skills.py`, `agent.py`, `demo.py`, `figures.py`, the tests | Ours |
| `mechanism.py` | Ours. It rebuilds four upstream parts from their behavior. It copies no upstream line. |
| `dimos_app.py` | Ours. It follows the patterns of two upstream files that its docstring names. |
| The refusal text and the protocol answers in `mechanism.py` | The words of upstream, because the tests compare them |
| No file of upstream is in this folder. | |

## 15. API/Interface

| Name | File | Use |
|---|---|---|
| `TableWorld(box_azimuth_deg)` | [`world.py`](world.py) | `pick()`, `place(azimuth_deg)`, `home()`, `start_sweep()`, `observe()`, `render()` |
| `TableRobot` | [`skills.py`](skills.py) | The same work with a statement and values for each action |
| `skill`, `Report`, `tool_record` | [`mechanism.py`](mechanism.py) | Mark a method; return a result; build a tool record |
| `CapabilityLock` | [`mechanism.py`](mechanism.py) | `acquire(capabilities, tool_name, token)`, `release(token)`, `snapshot()` |
| `Endpoint(*containers, enforce=True)` | [`mechanism.py`](mechanism.py) | `handle(request)` answers one JSON-RPC request |
| `Client(send)` | [`agent.py`](agent.py) | `initialize()`, `tools()`, `call(name, **arguments)` |
| `ScriptedAgent(client)` | [`agent.py`](agent.py) | `run(goal_azimuth_deg)` returns a summary; `transcript` holds each step |
| `So101Skills`, `JointLogger` | [`dimos_app.py`](dimos_app.py) | DimOS modules |
| `table_blueprint(...)` | [`dimos_app.py`](dimos_app.py) | The application; `fixture` or `model` adds the agent |
| `Session(...)` | [`dimos_app.py`](dimos_app.py) | `with Session() as s:` then `s.send(request)` or `s.ask(text)` |

| Results file | Written by | Content |
|---|---|---|
| [`results/model.json`](results/model.json) | `demo.py` | Three scenes, a grid of 35 runs, the trace of the box height |
| [`results/dimos.json`](results/dimos.json) | `demo.py --dimos` | Two scenes, stage times, the replayed agent, the release trials |
| [`results/upstream_oracle.json`](results/upstream_oracle.json) | `demo.py --dimos` | Answers of the real DimOS for the offline tests |

## 16. Verification

All runs: 2026-12-08, host `node-2076`, a shared login node, CPU only, at most 2 processes. No GPU job ran.

| Check | Command | Result |
|---|---|---|
| Our tests, lesson environment | `pixi run --frozen -e pora python -m pytest -q integrations/dimos` | 28 passed, 4 skipped |
| Our tests, DimOS environment | `$DIMOS_HOME/venv/bin/python -m pytest -q integrations/dimos` | 32 passed |
| Demo, our model | `python -m integrations.dimos.demo` | 35 of 35 grid runs succeed |
| Demo, real DimOS | `python -m integrations.dimos.demo --dimos` | 2 of 2 scenes succeed, log `demo_dimos.log` |
| Upstream tests, first group | `pytest -n 2` on 8 files for skills, lock, MCP server, streams and blueprints | 113 passed, log `upstream_tests_a.log` |
| Upstream tests, second group | `pytest -n 2 dimos/core dimos/agents dimos/simulation/engines dimos/protocol` | 1461 passed, 6 failed, 7 skipped, 10 errors, log `upstream_tests_b.log` |
| Upstream mock stack | `dimos --viewer none run coordinator-mock` | 100 Hz for 21 s, log `run_coordinator-mock.log` |
| Upstream client on our application | `dimos mcp list-tools`, `dimos mcp call` | Tools listed, box moved, log `app_cli.log` |

The logs are outside the repository.

| Number in this README | Log |
|---|---|
| 240 packages | `uv_sync2.log` |
| 5.9 GB and 719 MB | `sizes.log` |
| 193 lines of `dimos list` | `dimos_list.log` |
| 78 skills in 29 files; 53 lines of `So101Skills` | `counts.log` |

What each group of our tests compares:

| Group | Tests | Compared with |
|---|---|---|
| Mechanism | 9 | Hand-made cases for the mark, the schema, the lock and the endpoint |
| Recorded DimOS | 4 | The answers of the real DimOS in `results/upstream_oracle.json` |
| World | 8 | A rotation by hand, the circle geometry, a second identical run |
| Scripted agent | 4 | The three scenes and the two limits of the agent |
| Results files | 3 | A new run of each scene; the numbers that this README quotes |
| Live | 4 | The real DimOS: its registry, its schema builder, its MCP server, its agent |

### What did not run, and what the tests do not cover

| Part | State | Reason |
|---|---|---|
| A real LLM | Not run | No paid call in this lesson. The path is in section 9. |
| Hardware | Not run | No robot. |
| Go2, G1 and replay simulation | Not run | The data comes from Git LFS. We did not download it. |
| `dimos run xarm-sim` | Failed | `ImportError`: `xacro` is missing. It belongs to the extra `manipulation`. |
| Default test group of upstream | Not installed | `pyaudio` needs the system header `portaudio.h`. |
| 11 upstream WebRTC tests | Failed or errors | Our environment lacks the extra `webrtc`. |
| 2 upstream tests of native modules | Errors | They call `git rev-parse`. Our source copy is no git checkout. |
| 2 upstream skill test files | Import errors | Our environment lacks `googlemaps` and `unitree_webrtc_connect`. |
| 1 upstream reload test | Failed, then passed | Its child process found the system Python. With the environment on `PATH` it passes. |
| The other upstream folders | Not run | We ran 4 top-level folders of the test tree. |
| Perception, memory, navigation, teleoperation, imitation learning, evals | Not tested | Section 11 marks each such cell with **(doc)**. |
| The LCM transport outside pytest | Stopped by our guard | DimOS wants `sudo` for loopback multicast on our host. |
