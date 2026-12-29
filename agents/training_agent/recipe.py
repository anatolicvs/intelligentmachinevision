# SPDX-License-Identifier: Apache-2.0
"""The settings of one training, and the values that are allowed."""
import math
import random

# name: (kind, lowest or list of values, highest, meaning)
SETTINGS = {
    "lr": ("log", 1e-5, 1e-2, "learning rate of AdamW, one cycle over the training"),
    "batch": ("choice", [256, 512, 1024, 2048, 4096], None, "examples in one step"),
    "width": ("choice", [128, 256, 512, 1024], None, "numbers in a layer of the network"),
    "depth": ("int", 1, 6, "residual blocks of the network"),
    "dropout": ("float", 0.0, 0.5, "share of the numbers that are set to zero in the training"),
    "noise": ("float", 0.0, 0.1, "random change of the observation in the training; the table is 2 units wide"),
    "weight_decay": ("log", 1e-6, 1e-1, "pull of the weights towards zero"),
    "ema": ("choice", [0.0, 0.99, 0.999, 0.9999], None, "the policy uses a running mean of the weights; 0.0 is the last weight"),
    "frames": ("int", 1, 4, "observations that the policy sees, newest last"),
    "horizon": ("int", 4, 32, "actions that the policy predicts"),
    "execute": ("int", 1, 16, "actions that the robot carries out before it asks again; at most `horizon`"),
    "denoise": ("int", 1, 50, "steps from noise to an action"),
}


def check(recipe: dict) -> str:
    """What is wrong with a recipe. An empty text means that the training can start."""
    if set(recipe) != set(SETTINGS):
        return f"missing {sorted(set(SETTINGS) - set(recipe))}, unknown {sorted(set(recipe) - set(SETTINGS))}"
    for name, (kind, low, high, _) in SETTINGS.items():
        value = recipe[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{name} must be a number"
        if kind == "choice" and value not in low:
            return f"{name}={value} is not one of {low}"
        if kind != "choice" and not low <= value <= high:
            return f"{name}={value} is outside {low} to {high}"
        if kind == "int" and value != int(value):
            return f"{name}={value} must be a whole number"
    return "execute is larger than horizon" if recipe["execute"] > recipe["horizon"] else ""


def draw(rng: random.Random) -> dict:
    """A random recipe: every allowed value has the same chance."""
    while True:
        r = {}
        for name, (kind, low, high, _) in SETTINGS.items():
            if kind == "choice":
                r[name] = rng.choice(low)
            elif kind == "int":
                r[name] = rng.randint(low, high)
            elif kind == "float":
                r[name] = round(rng.uniform(low, high), 4)
            else:
                r[name] = float(f"{math.exp(rng.uniform(math.log(low), math.log(high))):.3g}")
        if not check(r):
            return r
