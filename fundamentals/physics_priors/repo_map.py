"""The map: each class of the survey taxonomy against the code of this repository.

One `Row` for each class. A row names the code that does the idea (`anchors`), the numbers
that the lesson of that code measured (`numbers`), the gap, and 2 to 4 references of the catalog.
`report.py` turns the rows into MAP.md. The tests check each anchor, each number and each key.

Source of the classes: Piccinini et al., arXiv 2609.22319, Sec. 3 to 6, and the README of the
catalog. The sentences in this file are ours.
"""

from dataclasses import dataclass

OURS = "fundamentals/physics_priors/results/physics_priors_results.json"
ACTUATION = "physical_ai/lesson14_actuation_gap/figures/results.json"
TWIN = "integrations/real2worlds2real/results/lesson.json"
FLOW = "fundamentals/flow_matching/figures/flow_matching_results.json"
XSOMA_GRADIENT = "integrations/xsoma/results/toy_gradient.json"
XSOMA_LEARNING = "integrations/xsoma/results/toy_learning.json"
MPC = "fundamentals/iterative_mpc/figures/iterative_mpc_results.json"

# State of a class in this repository.
STATES = {
    "here": "A lesson of this repository does the idea and measures it.",
    "new": "This lesson adds a small example.",
    "near": "A lesson has a part of the idea, but no learner with this prior.",
    "gap": "Nothing in this repository.",
}


@dataclass(frozen=True)
class Anchor:
    """A line of code in this repository. `pattern` is a text of that line."""

    path: str
    pattern: str


@dataclass(frozen=True)
class Number:
    """One measured value: a results file and the keys to the value.

    A key is a name, a list position, or a dict that selects the list item with these fields.
    """

    path: str
    keys: tuple
    form: str = "{:.3g}"
    scale: float = 1.0


@dataclass(frozen=True)
class Row:
    id: str
    route: str  # guided, encoded, informed or software
    name: str  # the name of the class in the survey
    section: str  # section of the paper
    heading: str  # heading of the class in the README of the catalog
    family: str  # family path of the catalog
    group: str  # sub-section label of the catalog, or ""
    simple: str
    survey: str
    state: str
    lesson: str  # folder of the lesson in this repository, or ""
    here: str  # may hold {0}, {1}, ...: the values of `numbers`
    anchors: tuple
    numbers: tuple
    gap: str
    references: tuple


def ours(*keys):
    return Number(OURS, keys)


LEARNERS = ("e1_three_doors", "learners")
LAGRANGE = ("e5_lagrangian", "learners")

ROWS = (
    # ------------------------------------------------------------------ physics-encoded: the architecture
    Row(
        id="encoded/lagrangian", route="encoded", name="Lagrangian learning models", section="3.1",
        heading="### Lagrangian Learning Models", family="physics-encoded/lagrangian-learning-models", group="",
        simple="The network learns the energy of the robot. A fixed formula turns the energy into forces.",
        survey="The model holds the Euler-Lagrange equations. It learns the Lagrangian, or its inertia and potential terms.",
        state="new", lesson="fundamentals/physics_priors",
        here="Stage 2 trains a Lagrangian network for a cart with a pole. "
             "Outside the data range its error is {0}; the plain network has {1}.",
        anchors=(Anchor("fundamentals/physics_priors/lagrangian.py", "def learned_mass("),
                 Anchor("fundamentals/physics_priors/lagrangian.py", "def lagrange_terms(")),
        numbers=(ours(*LAGRANGE, "lagrangian", "rmse_outside", "mean"), ours(*LAGRANGE, "black_box", "rmse_outside", "mean")),
        gap="No robot arm, no friction term and no real data.",
        references=("delan_lutter2019", "lnn_2020", "cadelac_iros25", "felan"),
    ),
    Row(
        id="encoded/hamiltonian", route="encoded", name="Hamiltonian learning models", section="3.2",
        heading="### Hamiltonian Learning Models", family="physics-encoded/hamiltonian-learning-models", group="",
        simple="The same idea with positions and momenta. The network learns the total energy.",
        survey="The model learns the total energy. A symplectic or port-Hamiltonian structure gives energy conservation and passivity.",
        state="near", lesson="fundamentals/mujoco_basics",
        here="The MuJoCo lesson tests the energy drift of a simulator, not of a learned model. It has no results file.",
        anchors=(Anchor("fundamentals/mujoco_basics/tests/test_mujoco_basics.py",
                        "def test_a_smaller_timestep_keeps_the_energy_closer_to_constant"),),
        numbers=(),
        gap="No learned Hamiltonian, no port-Hamiltonian model and no energy-shaping controller.",
        references=("hnn", "Zhong2020Symplectic", "port_hnn_lie_control"),
    ),
    Row(
        id="encoded/model-structured", route="encoded", name="Model-structured learning architectures", section="3.3",
        heading="### Model-Structured Learning Architectures", family="physics-encoded/model-structured-architectures",
        group="",
        simple="Each layer or connection stands for one physical effect. The data set the numbers.",
        survey="Physical principles give the layers, the connections or the constraints. The model does not use a full mechanics formalism.",
        state="near", lesson="integrations/real2worlds2real",
        here="The lesson fits the friction of a physics model from one tracked motion. "
             "The median error falls from {0} % to {1} %.",
        anchors=(Anchor("integrations/real2worlds2real/calibration.py", "def twin_fit_slide("),),
        numbers=(Number(TWIN, ("slide", "summary", "parameter_error_median", "default"), "{:.1f}"),
                 Number(TWIN, ("slide", "summary", "parameter_error_median", "twin_loop"), "{:.2f}")),
        gap="The fitted model has one or two numbers. No network with physical layers.",
        references=("Pfrommer2020", "Sutanto2020", "chrosniak2024deep", "mungiello2026_roboracer"),
    ),
    Row(
        id="encoded/neural-ode", route="encoded", name="Neural ODEs and variational integrator networks", section="3.4",
        heading="### Neural ODEs and Variational Integrator Networks",
        family="physics-encoded/neural-odes-and-variational-integrators", group="",
        simple="The network gives the rate of change. An integrator turns the rates into a motion.",
        survey="A network is the right side of a differential equation. Or the update rule is an integrator that keeps the geometry of the flow.",
        state="near", lesson="fundamentals/flow_matching",
        here="The flow-matching lesson integrates a learned velocity field with Euler steps. "
             "The error falls with the step count to the power {0}.",
        anchors=(Anchor("fundamentals/flow_matching/fields.py", "def euler("),
                 Anchor("fundamentals/physics_priors/routes.py", "def rollout(")),
        numbers=(Number(FLOW, ("e2_step_count", "euler_error_order"), "{:.2f}"),),
        gap="That field has no physics prior. No integrator here keeps energy or momentum.",
        references=("knode_mpc", "duruisseaux2023lie", "pmlr-v144-havens21a"),
    ),
    Row(
        id="encoded/hybrid/subsystems", route="encoded", name="Hybrid: learning complex subsystems", section="3.5.1",
        heading="#### Learning Complex Subsystems", family="physics-encoded/hybrid-physics-learning",
        group="learning-complex-subsystems",
        simple="Physics models the robot. A fitted part models the one piece that is hard to write down.",
        survey="A learned model replaces one subsystem, for example tire forces, friction or contact. The other parts stay analytical.",
        state="here", lesson="physical_ai/lesson14_actuation_gap",
        here="Lesson 14 keeps the MuJoCo arm and fits the servo from logs of a real SO-101. "
             "The elbow error on 46 held-out motions falls from {0} to {1} degrees.",
        anchors=(Anchor("physical_ai/lesson14_actuation_gap/solution.py", "def fit_fopdt("),
                 Anchor("physical_ai/lesson14_actuation_gap/solution.py", "def backlash(")),
        numbers=(Number(ACTUATION, ("ledger", "Menagerie servo", 2), "{:.3f}"),
                 Number(ACTUATION, ("ledger", "MuJoCo + model + play", 2), "{:.3f}")),
        gap="The servo model has three numbers for each joint. No network, no tire model and no contact model.",
        references=("djeumou2023", "Kim2022", "Acosta2018drift"),
    ),
    Row(
        id="encoded/hybrid/residual", route="encoded", name="Hybrid: residual learning", section="3.5.2",
        heading="#### Residual Learning", family="physics-encoded/hybrid-physics-learning", group="residual-learning",
        simple="A physics model gives the first answer. A network adds the correction.",
        survey="A learned term on top of a physics-based model absorbs unmodeled dynamics, parameter errors and simplifications.",
        state="new", lesson="fundamentals/physics_priors",
        here="Stage 1 adds a network to a nominal pendulum. "
             "Outside the data range its error is {0} rad/s²; the plain network has {1}.",
        anchors=(Anchor("fundamentals/physics_priors/routes.py", 'return out + a0 if kind == "encoded" else out'),),
        numbers=(ours(*LEARNERS, "encoded", "rmse_outside", "mean"), ours(*LEARNERS, "black_box", "rmse_outside", "mean")),
        gap="One pendulum. No Gaussian process residual in a predictive controller, as in the racing papers.",
        references=("Nguyen2010", "hewing2018cautious", "Kabzan2019", "zeng2019tossingbot"),
    ),
    Row(
        id="encoded/hybrid/sensor", route="encoded", name="Hybrid: learned sensor pre-processing", section="3.5.3",
        heading="#### Learning-Based Sensor Pre-Processing for Physics-Based Models",
        family="physics-encoded/hybrid-physics-learning", group="sensor-pre-processing",
        simple="A network cleans the raw sensor signal. A physics-based filter then makes the estimate.",
        survey="A network processes raw sensor measurements. Its output feeds a physics-based estimator such as a Kalman filter.",
        state="near", lesson="fundamentals/mcl",
        here="The localization lesson has the physics-based filter. It has no learned front end.",
        anchors=(Anchor("fundamentals/mcl/mcl.py", "class MCL:"),),
        numbers=(),
        gap="No network in front of a Kalman filter or a particle filter.",
        references=("Kim2021_integrated", "Bertipaglia2024"),
    ),
    Row(
        id="encoded/topology", route="encoded", name="Physics-encoded topology learning", section="3.6",
        heading="### Physics-Encoded Topology Learning", family="physics-encoded/topology-learning", group="",
        simple="The method finds which terms are in the equation. It selects a few terms from a list of candidates.",
        survey="The method learns the structure of the model from a library of candidate terms, with sparsity or physical constraints.",
        state="gap", lesson="",
        here="",
        anchors=(), numbers=(),
        gap="No sparse regression and no equation learner. A sparse fit of the pendulum of stage 1 is the next small example.",
        references=("Sahoo2018", "Purnomo2023", "Zolman2025", "Paparazzo2025"),
    ),
    Row(
        id="encoded/neural-operators", route="encoded", name="Physics-encoded neural operators", section="3.7",
        heading="### Physics-Encoded Neural Operators", family="physics-encoded/neural-operators", group="",
        simple="Lift the state into more coordinates, where the motion is linear. Physics shapes the lift.",
        survey="The model maps functions to functions. The governing equations or a physical structure are part of the operator.",
        state="near", lesson="fundamentals/iterative_mpc",
        here="The MPC lesson makes a new linear model in each cycle. "
             "One Euler step of that model is {0} mm off.",
        anchors=(Anchor("fundamentals/iterative_mpc/model.py", "def linearize("),),
        numbers=(Number(MPC, ("E1_model", "euler_error_one_step_mm"), "{:.1f}"),),
        gap="No Koopman model: one linear model in lifted coordinates for the whole range.",
        references=("Abraham2017", "Haggerty2023", "Wang2024"),
    ),
    Row(
        id="encoded/other/motion-planning", route="encoded", name="Architectures for robot motion planning",
        section="3.8.1", heading="#### Architectures for Robot Motion Planning",
        family="physics-encoded/other-architectures", group="motion-planning",
        simple="The last layer of the planner makes each output a motion that the robot can do.",
        survey="The architecture is for planning and prediction. Its output layers enforce feasible or smooth trajectories.",
        state="near", lesson="fundamentals/flow_matching",
        here="The flow-matching lesson generates a chunk of 50 waypoints. No layer checks the limits of a robot.",
        anchors=(Anchor("fundamentals/flow_matching/action_chunk.py", "def flow_sample("),),
        numbers=(),
        gap="The action generators here have no output layer that enforces limits or dynamics.",
        references=("ni2023ntfields", "Karle2023", "Viereck2018"),
    ),
    Row(
        id="encoded/other/bio-inspired", route="encoded", name="Bio-inspired architectures", section="3.8.2",
        heading="#### Bio-inspired Architectures", family="physics-encoded/other-architectures", group="bio-inspired",
        simple="The network takes its structure from brains: how animals see, select an action and store a place.",
        survey="The architecture borrows structure from biological perception, action selection and neural representation.",
        state="gap", lesson="", here="", anchors=(), numbers=(),
        gap="Nothing. The class is small in the catalog.",
        references=("plebe2020road", "dalio2023complex"),
    ),
    Row(
        id="encoded/other/symmetry", route="encoded", name="Symmetry-aware architectures", section="3.8.3",
        heading="#### Symmetry-Aware Architectures", family="physics-encoded/other-architectures", group="symmetry-aware",
        simple="If the scene turns, the action turns with it. The network has this rule built in.",
        survey="The architecture uses the symmetry groups of the robot. Noether's theorem links such a symmetry to a conservation law.",
        state="near", lesson="perception",
        here="A perception script classifies wrist images with features that ignore the roll angle. It has no results file.",
        anchors=(Anchor("perception/click3r_and_bispectrum_lab.py", "class BispectrumWristClassifier("),),
        numbers=(),
        gap="No equivariant policy. The flow and diffusion policies here must learn each rotation from data.",
        references=("wang2024equivariant", "symmetry_rl_legged_2024", "yang2024equibot"),
    ),
    # ------------------------------------------------------------------ physics-informed: the loss
    Row(
        id="informed/neural-networks", route="informed", name="Physics-informed neural networks", section="4.1",
        heading="### Physics-Informed Neural Networks", family="physics-informed/neural-networks", group="",
        simple="A plain network. During training, one more loss term punishes answers that break the equation.",
        survey="A conventional network trains with a residual loss from the governing equations. At inference it is an ordinary network.",
        state="new", lesson="fundamentals/physics_priors",
        here="Stage 1 adds the nominal pendulum to the loss. Outside the data range the error is {0} rad/s². "
             "The prior alone has {1}, so the learner copies the prior there.",
        anchors=(Anchor("fundamentals/physics_priors/routes.py", "return data + weight * jnp.mean("),),
        numbers=(ours(*LEARNERS, "informed", "rmse_outside", "mean"), ours("e1_three_doors", "prior_alone", "rmse_outside")),
        gap="No partial differential equation and no derivative of the network in the loss.",
        references=("nicodemus2022physics", "Saviolo2022", "Sanyal2023RAMPNet", "Antonelo2024"),
    ),
    Row(
        id="informed/neural-operators", route="informed", name="Physics-informed neural operators", section="4.2",
        heading="### Physics-Informed Neural Operators", family="physics-informed/neural-operators", group="",
        simple="The same loss idea, for a network that maps a whole function to a function.",
        survey="A neural operator trains with physics-based residual losses, where measured data are too sparse.",
        state="gap", lesson="", here="", anchors=(), numbers=(),
        gap="Nothing. No operator network in this repository.",
        references=("Ristich2025", "Kamath2026", "Chen2024"),
    ),
    Row(
        id="informed/other-loss", route="informed", name="Other loss and reward functions", section="4.3",
        heading="### Other Types of Loss and Reward Functions",
        family="physics-informed/other-loss-and-reward-functions", group="",
        simple="Other penalties during training: contact, stability, a motion that the robot can do, or a shaped reward.",
        survey="The objective encodes a physical requirement that is not an equation residual. Shaped rewards of reinforcement learning count too.",
        state="near", lesson="integrations/xsoma",
        here="The xsoma lesson trains a policy with a fall signal in its loss. "
             "With the signal {0} of 5 runs pass; without the signal and the penalty {1} of 5 pass.",
        anchors=(Anchor("integrations/xsoma/imagination.py", "def fall_flag("),),
        numbers=(Number(XSOMA_LEARNING, ("variants", "default", "summary", "passed"), "{:d}"),
                 Number(XSOMA_LEARNING, ("variants", "no_penalty_none", "summary", "passed"), "{:d}")),
        gap="The fall signal is a task term. No loss here checks that a generated motion obeys the dynamics.",
        references=("bouvier2025ddat", "Serifi2024Robot", "shang2026roboscape"),
    ),
    # ------------------------------------------------------------------ physics-guided: inputs, data, representations
    Row(
        id="guided/structured-inputs", route="guided", name="Physical models as structured inputs", section="5.1",
        heading="### Physical Models as Structured Inputs to Learning Algorithms",
        family="physics-guided/structured-inputs", group="",
        simple="A physics model computes a number. The network gets it as one more input.",
        survey="A physics-based model computes features for a learner. The network sees physical quantities, not raw signals.",
        state="new", lesson="fundamentals/physics_priors",
        here="Stage 1 gives the nominal acceleration to the network as a third input. "
             "Outside the data range the error is {0} rad/s²; the plain network has {1}.",
        anchors=(Anchor("fundamentals/physics_priors/routes.py", "columns.append(a0 / SCALE[2])"),),
        numbers=(ours(*LEARNERS, "guided", "rmse_outside", "mean"), ours(*LEARNERS, "black_box", "rmse_outside", "mean")),
        gap="One feature of one pendulum. No vehicle model or drone model gives the feature.",
        references=("degroote2021neural", "hong2023physics", "graber2018hybrid"),
    ),
    Row(
        id="guided/features-and-data", route="guided", name="Physics-guided features and training data", section="5.2",
        heading="### Physics-Guided Features & Training Data", family="physics-guided/features-and-data", group="",
        simple="Physics selects the inputs or makes the training data, for example with a calibrated simulator.",
        survey="Physics priors select the input features, or design and curate the training data.",
        state="here", lesson="integrations/real2worlds2real",
        here="The lesson trains a policy on demonstrations from calibrated simulator worlds. "
             "The success share is {0} % with 1 world and {1} % with 10 worlds.",
        anchors=(Anchor("integrations/real2worlds2real/cousins.py", "def make_cousins("),),
        numbers=(Number(TWIN, ("cousins", "table", {"worlds": 1}, "success_rate_mean"), "{:.1f}", 100.0),
                 Number(TWIN, ("cousins", "table", {"worlds": 10}, "success_rate_mean"), "{:.1f}", 100.0)),
        gap="No design of excitation trajectories. No physics-based repair of generated demonstrations.",
        references=("robinson2022", "Xu2025PARC", "Jin2025DiffGen"),
    ),
    Row(
        id="guided/geometric", route="guided", name="Geometric learning", section="5.3",
        heading="### Geometric Learning", family="physics-guided/geometric-learning", group="",
        simple="A rotation does not live on a straight line. The inputs and outputs keep that shape.",
        survey="The mapping of inputs and outputs keeps the non-Euclidean geometry of the data: rotations, manifolds, SPD matrices.",
        state="near", lesson="integrations/cosmos3",
        here="The Cosmos integration documents a rotation as 6 numbers, from the upstream code. It has no measurement of it.",
        anchors=(Anchor("integrations/cosmos3/README.md", "Rotation as 6 numbers"),),
        numbers=(),
        gap="The flow-matching lesson works in flat space. A rotation target needs the manifold form of the method.",
        references=("james2022bingham", "chen2023", "wang2022learning"),
    ),
    Row(
        id="guided/frequency", route="guided", name="Frequency-domain learning", section="5.4",
        heading="### Frequency-Domain Learning", family="physics-guided/frequency-domain-learning", group="",
        simple="Turn the signal into frequencies. Keep the frequencies that the physics of the system explains.",
        survey="The signal goes to the frequency domain. The class counts only if physical properties select the kept components.",
        state="near", lesson="fundamentals/ergodic_control",
        here="The ergodic lesson compares distributions by Fourier coefficients. It does that for control, not for a learner.",
        anchors=(Anchor("fundamentals/ergodic_control/metric.py", "class FourierBasis:"),),
        numbers=(),
        gap="No learner with frequency inputs.",
        references=("shah2016encoding", "falco2019representing", "wu2025individualized"),
    ),
    Row(
        id="guided/world-representations", route="guided", name="Physically consistent world representations",
        section="5.5", heading="### Physically Consistent World Representations",
        family="physics-guided/world-representations", group="",
        simple="A world model predicts what comes next. Added structure keeps its predictions physical.",
        survey="World and video models have explicit mechanisms, for example occupancy, 3D structure or state conditioning.",
        state="near", lesson="integrations/xsoma",
        here="The xsoma lesson learns a world model of a cart with a pole. "
             "Its policy gradient agrees with the gradient through the true physics: cosine {0}.",
        anchors=(Anchor("integrations/xsoma/imagination.py", "def wm_rollout("),),
        numbers=(Number(XSOMA_GRADIENT, ("stages", "400", "cosine_model_to_physics"), "{:.4f}"),),
        gap="That model has no physics prior. No video or 3D world model here has a physics check.",
        references=("pin_wm_2025", "Mao2025RobotLF", "Yuan2023PhysDiff", "Yang2025GenieDrive"),
    ),
    Row(
        id="guided/diffusion", route="guided", name="Physics-guided diffusion-based generation", section="5.6",
        heading="### Physics-Guided Diffusion-based Generation", family="physics-guided/diffusion", group="",
        simple="A generative model draws a motion step by step. Physics steers each step during sampling.",
        survey="Physics steers the generation: kinematics, feasible dynamics or contact constraints act as guidance during sampling.",
        state="here", lesson="fundamentals/flow_matching",
        here="Stage 6 of the flow-matching lesson pushes samples out of a forbidden disc during sampling. "
             "The share of samples in the disc falls from {0} % to {1} %.",
        anchors=(Anchor("fundamentals/flow_matching/guidance.py", "def constraint_guided("),),
        numbers=(Number(FLOW, ("e5_guidance", "constraint", 1, "share_inside_forbidden_disc"), "{:.1f}", 100.0),
                 Number(FLOW, ("e5_guidance", "constraint", -1, "share_inside_forbidden_disc"), "{:.1f}", 100.0)),
        gap="The constraint is a disc in a plane. No kinematics model and no dynamics model gives the guidance.",
        references=("Du2025DynaGuide", "Ma2024Hierarchical", "tucker2026pi"),
    ),
    Row(
        id="guided/neural-operators", route="guided", name="Physics-guided neural operators", section="5.7",
        heading="### Physics-Guided Neural Operators", family="physics-guided/neural-operators", group="",
        simple="A Koopman model where physics selects the lifted coordinates.",
        survey="First-principles knowledge constructs the observables or the lifted coordinates of a Koopman operator.",
        state="gap", lesson="", here="", anchors=(), numbers=(),
        gap="Nothing. No Koopman model in this repository.",
        references=("Mamakoukas2021", "Zinage2022"),
    ),
    # ------------------------------------------------------------------ software
    Row(
        id="software", route="software", name="Software tools", section="6",
        heading="## Software Tools", family="software", group="",
        simple="Libraries for these methods: differentiable simulators, equation discovery, physics-informed training.",
        survey="Open-source libraries, frameworks and differentiable simulators for physics-embedded robot learning.",
        state="near", lesson="fundamentals/gpu_physics",
        here="The GPU physics lesson steps a pendulum with Warp, which the catalog lists. Its tests need another environment.",
        anchors=(Anchor("fundamentals/gpu_physics/warp_basics.py", "def simulate_warp("),),
        numbers=(),
        gap="No example with PySINDy, DeepXDE or TorchDyn. No gradient through Warp.",
        references=("Macklin2024Warp", "Freeman2021Brax", "deSilva2020PySINDy", "Lu2021DeepXDE"),
    ),
)

# The open problems of the survey (Sec. 7 and 8) against what this repository measured.
PROBLEMS = (
    ("Challenge 1: how strongly must the prior constrain the learner?",
     "Stage 1, E4. The weight of the physics term moves the error inside the data range from {0} to {1} rad/s².",
     (ours("e4_loss_weight", "rows", {"weight": 0.01}, "rmse_inside", "mean"),
      ours("e4_loss_weight", "rows", {"weight": 10.0}, "rmse_inside", "mean")),
     "fundamentals/physics_priors"),
    ("Challenge 3: what does a wrong prior do?",
     "Stage 1, E2. With a prior that is 50 % too soft, the encoded learner has {0} rad/s² outside the data range. "
     "With the exact prior it has {1}.",
     (ours("e2_prior_quality", "rows", {"prior": "50 % too soft, no friction"}, "learners", "encoded", "rmse_outside", "mean"),
      ours("e2_prior_quality", "rows", {"prior": "exact"}, "learners", "encoded", "rmse_outside", "mean")),
     "fundamentals/physics_priors"),
    ("Challenge 3: sim-to-real transfer",
     "A shove planned with the default friction lands within 2 cm in {0} % of 50 tries. With the fitted friction: {1} %.",
     (Number(TWIN, ("transfer", "default", "success_rate"), "{:.0f}", 100.0),
      Number(TWIN, ("transfer", "twin_loop", "success_rate"), "{:.0f}", 100.0)),
     "integrations/real2worlds2real"),
    ("Challenge 5: how do you measure physical consistency?",
     "Stage 2, E5. A free swing of the plain network changes the real energy by {0} J in its best seed. "
     "The Lagrangian network stays below {1} J in each seed.",
     (ours(*LAGRANGE, "black_box", "energy_range_j", "min"), ours(*LAGRANGE, "lagrangian", "energy_range_j", "max")),
     "fundamentals/physics_priors"),
    ("Direction 3: differentiable pipelines and the quality of their gradients",
     "16 rollouts through a learned model agree with cosine {0}. 4,096 score-function rollouts reach {1}.",
     (Number(XSOMA_GRADIENT, ("stages", "400", "estimates", "pathwise_model", "pairwise_cosine", 0), "{:.2f}"),
      Number(XSOMA_GRADIENT, ("stages", "400", "estimates", "score_function", "pairwise_cosine", 4), "{:.2f}")),
     "integrations/xsoma"),
)

# Open problems with no measurement in this repository.
NOT_MEASURED = (
    ("Direction 1: combine two or three routes in one learner", "Each learner of stage 1 uses one route."),
    ("Direction 2: physics-aware foundation models", "The policies in `vla/` have no physics prior."),
    ("Direction 4: contact-rich tasks", "Both examples of this lesson have no contact."),
    ("Direction 6: systems with many joints", "The two examples have 1 and 2 degrees of freedom."),
    ("Challenge 6: formal safety guarantees", "No proof of stability or safety for a learned model."),
)


def by_id():
    return {row.id: row for row in ROWS}


def reference_keys():
    keys = []
    for row in ROWS:
        keys.extend(k for k in row.references if k not in keys)
    return keys
