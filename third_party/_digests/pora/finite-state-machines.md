# Finite State Machines

Source: <https://porabook.com/book/finite-state-machines/>. Part IV, Robot Decision Making, Chapter 16.
Notebook folder: none. `third_party/pora-exercises` has no `ch16` directory.

## Core Idea

Parts I to III give the robot motion, perception and a state estimate.
A mission also needs a layer that selects the task mode: navigate, grasp, deliver, recover.
A finite state machine (FSM) is the simplest model of this layer.
It has a finite set of states, and an input moves it from one state to the next.
Keep one mental model: a table of hand-written rules, `(state, input) -> (next state, output)`.
The table is clear and verifiable, but it has no cost, no probability and no learning.

## Chapter Map

```mermaid
flowchart TD
    A[16.1 Formal model: states, inputs, outputs, next-state function] --> B[Mealy output: state and input]
    A --> C[Moore output: state only]
    B --> D[Example: parking gate controller]
    A --> E[16.2 Complexity grows with the system]
    E --> F[16.2.1 State minimization by partition refinement]
    E --> G[16.2.2 Hierarchical FSM: super-states]
    E --> H[16.2.3 Composition: cascade, parallel, feedback]
    A --> I[16.3 Limits: scale, brittleness, no optimality, no uncertainty]
    I --> J[Chapter 17: optimization and MDPs]
    I --> K[Chapters 18 and 19: learning from data]
```

| Section | What it establishes |
|---|---|
| 16.1 Mathematical model | The FSM tuple. Mealy and Moore output conventions. The state diagram. |
| 16.2 Architectures | FSM complexity does not scale well. Three techniques manage it. |
| 16.2.1 State minimization | Partition refinement merges equivalent states. |
| 16.2.2 Hierarchical FSMs | Super-states and generalized transitions (Statecharts). |
| 16.2.3 Compositions | Cascade, parallel and feedback connections of two machines. |
| 16.3 Limitations | Four limits that motivate MDPs and learning. |

## Key Results

1. **FSM definition.** An FSM has a finite set of states $`S`$, an input alphabet $`I`$ and an output alphabet $`O`$.
   It has a next-state function $`n : S \times I \to S`$ and an initial state $`s_0 \in S`$.
   The chapter assumes a deterministic machine with discrete time $`t = 0, 1, 2, \dots`$ and $`s_{t+1} = n(s_t, i_t)`$.

2. **Mealy machine.** The output depends on the current state and the current input:

```math
o : S \times I \to O, \qquad o_t = o(s_t, i_t)
```

   In the diagram, each edge has the label input/output. The chapter uses this convention.

3. **Moore machine.** The output depends only on the current state:

```math
\tilde o : S \to O, \qquad o_t = \tilde o(s_t)
```

   In the diagram, each node has its output. Each edge has only an input.

4. **Parking gate example (Mealy).**

   | Set | Elements |
   |---|---|
   | $`S`$ | Down, Raising, Up, Lowering |
   | $`I`$ | CAR_DETECTED, CAR_CLEARED, GATE_AT_TOP, GATE_AT_BOTTOM, TICK |
   | $`O`$ | RAISE, LOWER, HOLD |

   Example rules: $`n(\text{Down}, \text{CAR\_DETECTED}) = \text{Raising}`$ with output RAISE. $`n(\text{Raising}, \text{GATE\_AT\_TOP}) = \text{Up}`$ with output HOLD.
   TICK is a periodic control-cycle event. It lets the machine command continuous motion between two events.
   The gate position is continuous. The FSM is a discrete abstraction above it.

5. **State equivalence.** Two states are equivalent if two conditions hold for each input string.
   They produce the same output sequence. They move to equivalent states.

6. **State minimization by partition refinement.**
   1. Group the states by their outputs. This is the initial partition.
   2. Split each block if the next states of its members are in different blocks for some input.
   3. Repeat step 2 until no block splits.
   4. Merge the states in each block.

   The result is a minimal machine with the same input-output behavior.
   Example: the detector for the sequences 010 and 110 has seven states. Refinement gives four.
   The four states are Reset, $`\{0,1\}`$, $`\{00,10\}`$ and $`\{01,11\}`$.

7. **Hierarchical FSM (Statechart).** A super-state groups related states. A generalized transition enters or leaves a super-state.
   Use it to share one transition between many states, for example one emergency-stop transition.
   Compared with a flat FSM, it gives modularity, abstraction and reuse.

8. **Cascade composition.** For $`M_1 = (S_1, I_1, O_1, n_1, o_1, s_{1,0})`$, $`M_2 = (S_2, I_2, O_2, n_2, o_2, s_{2,0})`$ and a wiring map $`\rho : O_1 \to I_2`$, the machine $`M = M_2 \circ_\rho M_1`$ has

```math
S = S_1 \times S_2, \quad I = I_1, \quad O = O_2, \quad s_0 = (s_{1,0}, s_{2,0}),
```

```math
n((s_1,s_2), i) = \big(n_1(s_1,i),\; n_2(s_2, \rho(o_1(s_1,i)))\big), \qquad o((s_1,s_2), i) = o_2(s_2, \rho(o_1(s_1,i))).
```

   $`M_1`$ processes the external input. Its output is the input of $`M_2`$.

9. **Parallel composition.** For two machines with the same input alphabet $`I`$, the machine $`M = M_1 \parallel M_2`$ has

```math
S = S_1 \times S_2, \quad O = O_1 \times O_2, \quad n((s_1,s_2), i) = (n_1(s_1,i), n_2(s_2,i)), \quad o((s_1,s_2), i) = (o_1(s_1,i), o_2(s_2,i)).
```

   Both machines read the same input at the same time. The state space is the product $`S_1 \times S_2`$.

10. **Feedback composition.** A part of the output goes back to the input.
    The closed-loop machine is well-defined if the induced equations have a unique solution. If not, the composition is ill-formed.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| FSM as task layer | A designer can list each relevant situation and response. | The number of states grows combinatorially with the factors that influence a decision. |
| FSM as task layer | The environment is structured and predictable. | A new object or an unexpected sensor reading has no rule. The behavior is brittle. |
| FSM as task layer | A permitted behavior is sufficient. | The FSM has no cost or reward. It cannot compare two actions. |
| Deterministic FSM | Inputs are certain events. | Sensor noise and stochastic outcomes need beliefs. An FSM cannot update a belief. |
| State minimization | Equivalence of input-output behavior. | It removes redundant states only. It does not reduce the true complexity of the task. |
| Hierarchical FSM | Related states share transitions. | The chapter states that these techniques do not remove the core limits. |
| Feedback composition | The loop equations have a unique solution. | An ill-formed loop has no defined behavior. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Mealy FSM | Judgment: the recording loop of `imitation_learning/scripts/record_teleop_demos.py`. States `IDLE` and `REC`. Inputs `record`, `end_episode`, `reset`, `escape`. | Draw its state diagram before you record data. It prevents lost episodes. |
| Mealy FSM | Judgment: `imitation_learning/scripts/dagger_eval.py` has a policy mode and a takeover mode. The takeover key is the input. | Add the reset-rollout transition to the same diagram. |
| TICK input | The control step of `so101/deploy/run.py` (`--control_freq_hz`). | Treat each control step as a TICK in your supervisor. |
| FSM as safety layer | Not in the repositories as an explicit FSM. `prospects.md` says classical logic stays as a safety layer around a learned policy. | Judgment: write a supervisor for the real arm. States: Idle, Homing, Running, Stopped. |
| FSM as scripted expert | Not used directly. | Judgment: a scripted reach, grasp, lift, place machine can generate simulation demonstrations for ACT. |
| Task phases of pick-and-place | The RL policy has no explicit phases. The reward terms `reward_reaching`, `reward_cube_lift`, `reward_cube_to_target` shape them. | Compare: an FSM writes the phases as states. PPO learns them from the reward. |
| State minimization | Not used directly. | Useful for digital logic and protocol design. |
| Hierarchical FSM | Not used directly. | Useful when the supervisor grows. Put all running modes in one super-state with one stop transition. |
| Cascade and parallel composition | Not used directly. | Useful to reason about two supervisors, for example one for the arm and one for the camera. |
| Limits of FSMs | The reason for stages 6 to 8 of the learning path in `NAVIGATION.md`. | Use an FSM for mode logic. Use a learned policy for contact and vision. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| None. Problem 1 is a hand-written exercise. | Define $`S`$, $`I`$, $`O`$, $`n`$, $`s_0`$ and a Mealy output function for a machine of your choice. Draw the diagram. | 1 |

Judgment: use the real-arm supervisor from the table above as your machine for Problem 1.

Self-check questions:

1. What is the difference between a Mealy machine and a Moore machine?
   A Mealy output depends on state and input. A Moore output depends on the state only.
2. When are two states equivalent?
   They give the same outputs for each input string and move to equivalent states.
3. What is the state set of a cascade or a parallel composition?
   The product $`S_1 \times S_2`$.
4. Name the four limits of FSMs.
   Poor scaling, brittle behavior in new situations, no notion of optimality, no model of uncertainty.

## Further Reading

1. Sipser (1996). Textbook on the theory of computation.
2. Harel (1987). The paper that introduced Statecharts.
3. Alur (2015). Formal textbook on hierarchical and concurrent state machines and hybrid systems.
4. Kaelbling et al. (2011). Course on AI for robotics that applies these concepts.
