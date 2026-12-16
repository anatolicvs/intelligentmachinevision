# SPDX-License-Identifier: Apache-2.0
"""The data splits and run plan of the fine-tuning study, and the box targets of the Florence-2 comparison."""

import math
import re

from integrations.policy_api import dl, finetune, florence, pins


def test_validation_shots_leave_the_train_split_only():
    src, shot = next(iter(pins.VAL_SHOTS.items()))
    shot = shot[0]
    assert finetune.split_of({"split": "train", "source": src, "shot": shot}, val=True) == "val"
    assert finetune.split_of({"split": "train", "source": src, "shot": shot}, val=False) == "train"
    assert finetune.split_of({"split": "test", "source": src, "shot": shot}, val=True) == "test"
    assert finetune.split_of({"split": "train", "source": src, "shot": shot + 99}, val=True) == "train"


def test_subsets_are_nested_and_sized():
    items = list(range(238))
    sizes = {}
    prev = None
    for f in (0.1, 0.25, 0.5, 1.0):
        s = finetune.subset(items, f, seed=0)
        sizes[f] = len(s)
        if prev is not None:
            assert set(prev) <= set(s)          # a larger fraction only adds clips
        prev = s
    assert sizes == {0.1: 24, 0.25: 60, 0.5: 119, 1.0: 238}
    assert finetune.subset(items, 0.001, seed=0) and len(finetune.subset(items, 0.001, seed=0)) == 1


def test_plan_changes_one_factor_at_a_time():
    runs = dl.plan()
    assert len({r["name"] for r in runs}) == len(runs) == 12
    for r in runs:
        diff = {k for k in ("rank", "lr", "fraction") if r[k] != dl.BASE[k]}
        assert diff <= {r["group"] if r["group"] != "size" else "fraction"}
        assert len(diff) == (0 if r["group"] == "seed" else 1)


def _locs(text):
    return [int(k) for k in re.findall(r"<loc_(\d+)>", text)]


def test_fixed_target_uses_bins_of_a_thousandth():
    w, h = florence.SIZE
    box = [0.0, 0.0, w - 1, h - 1]
    expect = [0, 0, math.floor((w - 1) / (w / 1000)), math.floor((h - 1) / (h / 1000))]
    assert _locs(florence.target_text("pile", box, florence.SIZE)) == expect
    assert max(expect) <= florence.BINS - 1
    # 100 / 1.28 = 78.1, 100 / 0.72 = 138.9, 1000 / 1.28 = 781.25, 600 / 0.72 = 833.3 (no value near a bin edge)
    assert _locs(florence.target_text("pile", [100, 100, 1000, 600], (1280, 720))) == [78, 138, 781, 833]


def test_pixel_target_leaves_the_token_range():
    w, h = florence.SIZE
    k = _locs(florence.pixel_target_text("pile", [w / 2, h / 2, w - 1, h - 1]))
    assert k == [int(w / 2), int(h / 2), int(w - 1), int(h - 1)]
    assert max(k) > florence.BINS - 1          # 1279 is no <loc_k> token of Florence-2
    # The processor reads k as a bin: the pixel x = w/2 comes back as (w/2 / 1000) * w, not w/2.
    assert abs((k[0] + 0.5) / florence.BINS * w - w / 2) > 100
