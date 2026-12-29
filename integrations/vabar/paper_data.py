"""The published numbers that the lesson checks, with the place of each.

PAPER  S. Xie, K. Chen, U. Yoo and others, "VABAR: A Variational Automation Benchmark
       for Agentic Robotics", arXiv:2611.06881 (version 1, 2026-11-04).
PAGE   https://berkeleyautomation.github.io/vabar-website/ (read 2026-12-08).
DOCS   third_party/VABAR/docs/benchmark.md at the pinned commit.

Nothing in this file is a measurement of this repository.
"""

CELLS = (
    "tool_sorting/L1", "tool_sorting/L2", "tool_hanging/L1", "tool_hanging/L2",
    "gear_meshing/L1", "gear_meshing/L2", "syringe_packing/L1", "syringe_packing/L2",
    "cable_insertion/L1", "cable_insertion/L2", "cable_routing/L1", "cable_routing/L2",
)

INSTANCES = 30  # instances for each cell (PAPER, section "Baselines")
INSTANCES_ILA = 40  # the Isaac Lab-Arena column uses its own 40 instances (DOCS, section "Results")

# PAPER, table "Task performance comparison across VABAR tasks and difficulty levels".
# (success rate in %, median cycle time of the successful trials in s). None: the paper prints N/A or a dash.
TABLE_RESULTS = {
    "human_newton": {  # a-i. GaP (Human w/ Newton): the graph that a person wrote
        "tool_sorting/L1": (47.1, 421.6), "tool_sorting/L2": (33.7, 913.8),
        "tool_hanging/L1": (86.7, 86.1), "tool_hanging/L2": (81.7, 158.4),
        "gear_meshing/L1": (100.0, 165.9), "gear_meshing/L2": (90.0, 235.5),
        "syringe_packing/L1": (87.0, 228.8), "syringe_packing/L2": (63.0, 472.3),
        "cable_insertion/L1": (86.7, 78.8), "cable_insertion/L2": (30.0, 74.2),
        "cable_routing/L1": (46.7, 116.0), "cable_routing/L2": (46.7, 189.8),
    },
    "human_ila": {  # a-ii. GaP (Human w/ ILA): the same kind of graph on Isaac Lab-Arena
        "tool_sorting/L1": (20.0, 555.0), "tool_sorting/L2": (None, None),
        "tool_hanging/L1": (67.5, 98.3), "tool_hanging/L2": (50.0, 138.3),
        "gear_meshing/L1": (87.5, 198.9), "gear_meshing/L2": (80.0, 381.3),
        "syringe_packing/L1": (52.5, 939.0), "syringe_packing/L2": (40.0, 1810.0),
        "cable_insertion/L1": (97.5, 104.9), "cable_insertion/L2": (17.5, 118.8),
        "cable_routing/L1": (50.0, 145.9), "cable_routing/L2": (5.0, 151.5),
    },
    "claude_code": {  # b. Claude w/ Newton: a coding agent with no skill library
        "tool_sorting/L1": (0.0, None), "tool_sorting/L2": (0.0, None),
        "tool_hanging/L1": (16.7, 96.2), "tool_hanging/L2": (10.0, 190.8),
        "gear_meshing/L1": (0.0, None), "gear_meshing/L2": (0.0, None),
        "syringe_packing/L1": (0.0, None), "syringe_packing/L2": (0.0, None),
        "cable_insertion/L1": (0.0, None), "cable_insertion/L2": (0.0, None),
        "cable_routing/L1": (3.3, 120.7), "cable_routing/L2": (0.0, None),
    },
    "gap": {  # c. GaP w/ Newton: the graph that the same model wrote with the skill library
        "tool_sorting/L1": (26.7, 134.2), "tool_sorting/L2": (13.3, 232.3),
        "tool_hanging/L1": (33.3, 81.5), "tool_hanging/L2": (10.0, 270.9),
        "gear_meshing/L1": (70.0, 156.6), "gear_meshing/L2": (60.0, 284.1),
        "syringe_packing/L1": (33.3, 371.1), "syringe_packing/L2": (12.1, 652.2),
        "cable_insertion/L1": (36.7, 79.0), "cable_insertion/L2": (23.3, 80.5),
        "cable_routing/L1": (36.7, 50.8), "cable_routing/L2": (13.3, 120.3),
    },
}

# PAPER, table "Failure modes across VABAR difficulty levels": (perception, grasp, motion) in % of the failures.
TABLE_FAILURES = {
    "tool_sorting/L1": (37.8, 51.4, 10.8), "tool_sorting/L2": (56.4, 28.7, 14.9),
    "tool_hanging/L1": (0.0, 0.0, 100.0), "tool_hanging/L2": (21.4, 28.6, 50.0),
    "gear_meshing/L1": None, "gear_meshing/L2": (7.1, 21.4, 71.4),
    "syringe_packing/L1": (0.0, 0.0, 100.0), "syringe_packing/L2": (57.9, 0.0, 42.1),
    "cable_insertion/L1": (50.0, 0.0, 50.0), "cable_insertion/L2": (0.0, 4.0, 96.0),
    "cable_routing/L1": (27.3, 45.5, 27.3), "cable_routing/L2": (5.3, 31.6, 63.2),
}

# DOCS, section "Results", column "This release": the reference graph again, range over repeated runs, in %.
RELEASE_RANGE = {
    "tool_sorting/L1": (72, 81), "tool_sorting/L2": (57, 64), "tool_hanging/L1": (98, 100), "tool_hanging/L2": (83, 93),
    "gear_meshing/L1": (98, 100), "gear_meshing/L2": (89, 92), "syringe_packing/L1": (87, 90),
    "syringe_packing/L2": (47, 63), "cable_insertion/L1": (100, 100), "cable_insertion/L2": (67, 80),
    "cable_routing/L1": (50, 77), "cable_routing/L2": (40, 70),
}

# DOCS, section "What a cell costs", column "Solved": whole instances of 30, range over repeated runs.
RELEASE_SOLVED = {
    "tool_sorting/L1": (7, 12), "tool_sorting/L2": (0, 2), "tool_hanging/L1": (29, 30), "tool_hanging/L2": (21, 26),
    "gear_meshing/L1": (29, 30), "gear_meshing/L2": (21, 23), "syringe_packing/L1": (26, 27),
    "syringe_packing/L2": (14, 19), "cable_insertion/L1": (30, 30), "cable_insertion/L2": (20, 24),
    "cable_routing/L1": (15, 23), "cable_routing/L2": (12, 21),
}

# PAGE, figure 3: eight coding models, the same skill library, held-out success per object in %, mean of 5 runs.
# (zero-shot, after two rounds of feedback). The page prints the second number. The first number is not printed:
# it is read from the position of the small circle in the chart, so it can be off by half a point.
FIGURE3_HUMAN = {"overall": 82, "tool_hanging": 87, "syringe_packing": 90, "gear_meshing": 100,
                 "cable_insertion": 87, "cable_routing": 47}
FIGURE3 = {
    "overall": {"Opus 5.5": (67, 77), "Opus 5": (45, 74), "Fable 5.1": (44, 64), "GPT-6 Sol": (33, 53),
                "GPT-6 Astra": (43, 48), "Sonnet 5": (45, 46), "Kimi K3": (39, 46), "DeepSeek V4": (38, 44)},
    "tool_hanging": {"Opus 5": (22, 60), "Opus 5.5": (25, 55), "Fable 5.1": (24, 32), "Kimi K3": (0, 2),
                     "Sonnet 5": (0, 0), "GPT-6 Sol": (0, 0), "GPT-6 Astra": (0, 0), "DeepSeek V4": (0, 0)},
    "syringe_packing": {"Fable 5.1": (49, 56), "Kimi K3": (30, 55), "Opus 5.5": (46, 50), "Opus 5": (28, 35),
                        "Sonnet 5": (32, 34), "GPT-6 Sol": (30, 30), "GPT-6 Astra": (20, 30), "DeepSeek V4": (20, 30)},
    "gear_meshing": {"Opus 5.5": (100, 100), "Opus 5": (100, 100), "Sonnet 5": (100, 100), "GPT-6 Astra": (100, 100),
                     "DeepSeek V4": (100, 100), "Fable 5.1": (67, 100), "Kimi K3": (97, 97), "GPT-6 Sol": (50, 50)},
    "cable_insertion": {"Opus 5.5": (85, 100), "Opus 5": (0, 100), "GPT-6 Sol": (0, 100), "Fable 5.1": (0, 50),
                        "GPT-6 Astra": (15, 30), "Sonnet 5": (25, 25), "DeepSeek V4": (0, 12), "Kimi K3": (0, 0)},
    "cable_routing": {"GPT-6 Sol": (83, 83), "GPT-6 Astra": (80, 80), "Opus 5.5": (79, 79), "Fable 5.1": (79, 79),
                      "DeepSeek V4": (70, 77), "Opus 5": (73, 73), "Kimi K3": (69, 73), "Sonnet 5": (67, 72)},
}

# PAGE, case study "the syringe jam", table 1: the same 30 cluttered trays with 176 syringes, one run for each trial.
# (trials solved, syringes posted). The page gives the syringes of sweep s6 only as "64%".
SWEEPS = {
    "s6": {"change": "before the unjam recovery", "solved": 8, "posted": None, "posted_percent": 64},
    "s7": {"change": "unjam recovery, half-turn grasp, tilt-check fix", "solved": 13, "posted": 137, "posted_percent": 78},
    "s8": {"change": "stricter blocked threshold, stricter candidate filter, slower turns", "solved": 16, "posted": 152,
           "posted_percent": 86},
}
SWEEP_TRIALS, SWEEP_SYRINGES = 30, 176
