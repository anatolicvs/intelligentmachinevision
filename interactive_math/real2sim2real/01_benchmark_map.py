# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def chain_success(rates):
    """Success of a chain whose stage i passes with the conditional rate rates[i] (chain rule of probability)."""
    return float(np.prod(np.asarray(rates, dtype=float)))


@app.function
def cumulative(rates):
    """The share of episodes still alive after each stage: the running product of the stage rates."""
    return np.cumprod(np.asarray(rates, dtype=float))


@app.function
def truth_swap(p_stage, rest):
    """Success with the plugin of one stage and with its truth plugin, the rest of the chain fixed.

    The truth plugin gives the exact answer, so its stage passes with rate 1. Returns (plugin, truth, ratio).
    """
    plugin, truth = rest * p_stage, rest * 1.0
    return plugin, truth, truth / plugin


@app.function
def simulate_chain(rates, n, seed):
    """n seeded episodes through the chain. Returns the number of episodes that pass every stage."""
    rng = np.random.default_rng(seed)
    alive = np.ones(n, dtype=bool)
    for p in rates:
        alive &= rng.random(n) < p
    return int(alive.sum())


@app.function
def measured():
    """Numbers of the benchmark runs, copied from real2sim2real/results/ (file and key beside each value)."""
    return {
        "tidybot_heldout": (200, 200),      # tidybot_expert_synthetic.json heldout_seeds_1000_1199 successes, episodes
        "tidybot_recorded": (50, 50),       # tidybot_expert_synthetic.json recorded_seeds_0_49
        "g1_heldout": (200, 200),           # g1_expert_tabletop_r2s.json heldout_seeds successes, episodes
        "g1_walk_falls": (0, 100),          # g1_loco.json runs[seed3].eval.conditions.no_payload falls, episodes
        "lift_mu_002": (0, 20),             # g1_expert_tabletop_r2s.json friction_ablation["0.02"]
        "lift_mu_005": (20, 20),            # g1_expert_tabletop_r2s.json friction_ablation["0.05"]
        "absrel_dw0": 0.03044,              # recon_synthetic.json by_depth_weight["0"].depth_absrel_mean.mean
        "absrel_dw01": 0.01681,             # recon_synthetic.json by_depth_weight["0.1"].depth_absrel_mean.mean
        "kitchen_shift_m": 5.26e-6,         # public_scan_kitchen.json settle.bodies[0].shift_m
    }


@app.function
def fit_width(svg, max_px=1000):
    """The SVG scaled to the width of the page: drop its fixed size, keep its viewBox."""
    head, rest = svg.split(">", 1)
    kept = [w for w in head.split(" ") if not w.startswith(("width=", "height="))]
    return " ".join(kept) + f' style="width:100%;max-width:{max_px}px;height:auto">' + rest


@app.function
def chain_svg():
    """The chain of the benchmark as a tile figure (shared/flow_figure.py, figure r2s-chain)."""
    # --- begin generated SVG: interactive_math/real2sim2real/figures.py ---
    return r'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1550 942" width="1550" height="942" role="img" aria-labelledby="r2s-chain-title r2s-chain-desc">
<title id="r2s-chain-title">The real2sim2real chain</title>
<desc id="r2s-chain-desc">Photos become a metric physics scene: capture, poses, metric, segment, assets, physics, curate and export. A splat branch from the metric stage gives the appearance: recon, an optional refine and the Isaac USD export. The robot stage adds TidyBot, the G1 or OpenArm with a pick-and-place or a remove-and-hold task, scripted demonstrations train a pi0.5 LoRA policy, and held-out seeds evaluate it.</desc>
<defs><marker id="r2s-chain-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="791.0" y="22.0" width="718.0" height="272.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="1150.0" y="66.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="700" fill="#1b1b1b" text-anchor="middle">Appearance: a Gaussian splat</text>
<rect x="41.0" y="312.0" width="1468.0" height="272.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="69.0" y="356.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="700" fill="#1b1b1b">Real to sim: photos to a physics scene</text>
<rect x="1041.0" y="602.0" width="468.0" height="272.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="1275.0" y="646.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="700" fill="#1b1b1b" text-anchor="middle">Scene files</text>
<rect x="41.0" y="602.0" width="968.0" height="272.0" rx="16" fill="none" stroke="#1b1b1b" stroke-width="2.5" stroke-dasharray="9 7"/>
<text x="525.0" y="646.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="700" fill="#1b1b1b" text-anchor="middle">Sim to policy</text>
<path d="M210.0 436.0 L336.0 436.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M460.0 436.0 L586.0 436.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M710.0 436.0 L836.0 436.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M960.0 436.0 L1086.0 436.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M1210.0 436.0 L1336.0 436.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M1460.0 436.0 L1516.0 436.0 Q1526.0 436.0 1526.0 446.0 L1526.0 716.0 Q1526.0 726.0 1516.0 726.0 L1464.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M1340.0 726.0 L1204.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M1100.0 726.0 L964.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M840.0 726.0 L714.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M590.0 726.0 L464.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M340.0 726.0 L214.0 726.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M710.0 436.0 L765.0 436.0 Q775.0 436.0 775.0 426.0 L775.0 156.0 Q775.0 146.0 785.0 146.0 L836.0 146.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M960.0 146.0 L1086.0 146.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<path d="M1210.0 146.0 L1346.0 146.0" fill="none" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s-chain-head)"/>
<rect x="840.0" y="86.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(859.2 105.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="3.5"><ellipse cx="36" cy="40" rx="24" ry="12" transform="rotate(-30 36 40)" fill="#fff" fill-opacity="0.35"/><ellipse cx="62" cy="36" rx="20" ry="10" transform="rotate(25 62 36)" fill="#fff" fill-opacity="0.5"/><ellipse cx="50" cy="62" rx="28" ry="13" transform="rotate(10 50 62)" fill="#fff" fill-opacity="0.3"/><ellipse cx="30" cy="70" rx="14" ry="8" transform="rotate(50 30 70)" fill="#fff" fill-opacity="0.6"/><ellipse cx="72" cy="66" rx="15" ry="9" transform="rotate(-40 72 66)" fill="#fff" fill-opacity="0.45"/></g></g>
<g transform="translate(936.0 166.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="900" y="246.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Recon</text>
<text x="900" y="272.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">gsplat or 3DGUT</text>
<rect x="1090.0" y="86.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(1109.2 105.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 88 L60 42" stroke-width="7"/><path d="M72 10 L76 24 L90 28 L76 32 L72 46 L68 32 L54 28 L68 24 Z" fill="#fff"/><path d="M38 18 V28 M33 23 H43 M86 58 V66 M82 62 H90" stroke-width="3.5"/></g></g>
<g transform="translate(1186.0 166.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="1150" y="246.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Refine</text>
<text x="1150" y="272.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">ArtiFixer, optional</text>
<rect x="1350.0" y="96.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1366.0 112.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 8 H50 L64 22 V90 H14 Z M50 8 V22 H64"/><path d="M38 56 H90 M78 44 L90 56 L78 68" stroke-width="6"/></g></g>
<text x="1400" y="246.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Isaac USD</text>
<text x="1400" y="272.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">splat and bodies</text>
<rect x="90.0" y="376.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(109.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 32 H32 L40 20 H60 L68 32 H90 V82 H10 Z"/><circle cx="50" cy="56" r="17" fill="#db6a2a"/><circle cx="50" cy="56" r="7"/><path d="M76 42 H82" stroke-width="4"/></g></g>
<text x="150" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Capture</text>
<text x="150" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">photos, K, poses, depth</text>
<rect x="340.0" y="376.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(359.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="400" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Poses</text>
<text x="400" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">ARKit, COLMAP, VGGT</text>
<rect x="590.0" y="376.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(609.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M30 84 V14 M22 24 L30 12 L38 24"/><path d="M14 84 H90 M80 76 L92 84 L80 92"/><path d="M46 84 V76 M62 84 V76 M78 84 V78" stroke-width="3.5"/><path d="M30 84 L72 42 M60 40 L74 40 L74 54" stroke-width="4"/></g></g>
<text x="650" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Metric</text>
<text x="650" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">metres, +Z up, floor</text>
<rect x="840.0" y="376.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(859.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="10" y="12" width="80" height="76" rx="4" stroke-dasharray="9 7" stroke-width="4"/><path d="M30 74 C22 58 30 34 48 30 C66 26 78 40 72 56 C68 68 60 76 46 78 C38 79 33 78 30 74 Z" fill="#fff"/></g></g>
<g transform="translate(936.0 456.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="900" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Segment</text>
<text x="900" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">Florence-2, SAM 2.1</text>
<rect x="1090.0" y="376.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(1109.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"><path d="M44 10 L78 28 L44 46 L10 28 Z"/><path d="M10 28 V66 L44 86 V46"/><path d="M78 28 V44"/><circle cx="72" cy="70" r="20" fill="#f2b200"/><path d="M62 70 L70 78 L83 62" stroke-width="6"/></g></g>
<text x="1150" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Assets</text>
<text x="1150" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">meshes, convex parts</text>
<rect x="1340.0" y="376.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(1359.2 395.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M34 36 C34 14 66 14 66 36"/><path d="M22 46 C22 38 78 38 78 46 L86 84 C86 90 14 90 14 84 Z" fill="#fff"/><text x="50" y="76" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="22" font-weight="700" fill="#f2b200" stroke="none" text-anchor="middle">kg</text></g></g>
<text x="1400" y="536.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Physics</text>
<text x="1400" y="562.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">mass, friction</text>
<rect x="1340.0" y="666.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(1359.2 685.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="24" r="6" fill="#fff"/><path d="M32 24 H86"/><circle cx="18" cy="50" r="6" fill="#fff"/><path d="M32 50 H72"/><circle cx="18" cy="76" r="6" fill="#fff"/><path d="M32 76 H80"/></g></g>
<text x="1400" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Curate</text>
<text x="1400" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">Movable, Support, Fixed</text>
<rect x="1100.0" y="676.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1116.0 692.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 8 H50 L64 22 V90 H14 Z M50 8 V22 H64"/><path d="M38 56 H90 M78 44 L90 56 L78 68" stroke-width="6"/></g></g>
<text x="1150" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Export</text>
<text x="1150" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">MJCF, URDF, settle</text>
<rect x="840.0" y="666.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(859.2 685.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 90 H62 M24 90 V80 H52 V90"/><path d="M38 80 V66 L26 38 L66 20"/><circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/><path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/></g></g>
<text x="900" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Robot</text>
<text x="900" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">TidyBot, G1, OpenArm</text>
<rect x="590.0" y="666.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(609.2 685.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="10" y="18" width="80" height="64" rx="5"/><rect x="16" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="16" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><path d="M42 38 L62 50 L42 62 Z" fill="#fff"/></g></g>
<text x="650" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Demos</text>
<text x="650" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">friction grasps only</text>
<rect x="340.0" y="666.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(359.2 685.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(436.0 746.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="400" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Train</text>
<text x="400" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">pi0.5 LoRA</text>
<rect x="90.0" y="666.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(109.2 685.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"><path d="M14 10 V86 H92" stroke-width="5"/><path d="M22 22 C30 56 40 64 52 68 S76 74 88 75" stroke-width="5"/><path d="M22 78 C34 74 42 60 52 46 S72 26 88 24" stroke-width="4" stroke-dasharray="7 6"/></g></g>
<text x="150" y="826.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="21" font-weight="400" fill="#1b1b1b" text-anchor="middle">Eval</text>
<text x="150" y="852.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="16" font-weight="400" fill="#5b5b5b" text-anchor="middle">held-out seeds</text>
<g transform="translate(90 892.0) scale(0.8636)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="138" y="918.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" fill="#1b1b1b">runs on a GPU</text>
</svg>
'''
    # --- end generated SVG ---


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the success of a chain follow from its stages?",
         "It is the product of the conditional pass rates of the stages (chain rule of probability)."),
        ("Why can a chain never beat its weakest stage?",
         "Each factor is at most 1, so the product is at most the smallest factor."),
        ("What does a truth plugin give?",
         "The exact answer of the synthetic scene for its stage: that stage then passes with rate 1."),
        ("Success rises from S to S' when you swap one stage for its truth plugin. What was that stage's rate?",
         "p = S / S'. The ratio of the two successes isolates one stage."),
        ("How do you find the reason for a tool in the chain?",
         "Name the simpler way first, then the case where it fails. The tool is the answer to that failure."),
        ("Why does each stage write only into its own folder?",
         "A later stage then reads one selected output, so you can swap one plugin and keep the rest fixed."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Chain rule of probability",
         "Chain rule: the probability of A and B equals P(A) times P(B given A)."),
        ("T2", "Truth plugin gives the exact answer",
         "A truth plugin writes the exact answer of the synthetic scene for its stage."),
        ("T3", "Stages talk only through files",
         "A plugin reads only the selected outputs of earlier stages and writes only into its own folder."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Success is a product of rates", ["T1", "T3"]),
        ("B", "Truth swap isolates one stage", ["S", "T2"]),
        ("O", "Read each row as one question", ["B"]),
        ("R", "Each tool answers one failure", ["O"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two steps pass with probability 0.9 each, the second given the first. What is the chance that both pass?",
         "0.81", ["0.9", "1.8", "0.45"],
         "Multiply: 0.9 times 0.9 is 0.81 (chain rule). Adding gives 1.8, which is no probability. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "A test layout was never used to record a demonstration. What is it called here?",
         "A held-out seed", ["A recorded seed", "A truth plugin", "A training frame"],
         "Held-out seeds (1000 and up) never appear in the demonstrations (seeds 0 to 49). "
         "If this was new, read [Evaluation](13_evaluation.py), section 1."),
        (1, "Three stages pass with 0.9, 0.8 and 0.5. What is the success of the chain?",
         "0.36", ["0.5", "0.73", "2.2"],
         "The product 0.9 times 0.8 times 0.5 is 0.36. The answer 0.5 takes the weakest stage alone; "
         "0.73 is the mean of the three rates."),
        (1, "In that chain you raise the best stage from 0.9 to 1.0. What is the new success?",
         "0.40", ["0.46", "0.36", "0.50"],
         "The product becomes 1.0 times 0.8 times 0.5 = 0.40. The answer 0.46 adds 0.1 to the success instead of "
         "multiplying."),
        (2, "One stage plugin passes 0.8 and the rest of the chain gives 0.5. Success with the plugin and with its truth plugin?",
         "0.40 and 0.50", ["0.50 and 0.50", "0.80 and 1.00", "0.40 and 0.40"],
         "With the plugin: 0.5 times 0.8 = 0.40. With the truth plugin the stage passes with rate 1: 0.5 times 1 = 0.50. "
         "The answer 0.80 and 1.00 forgets the rest of the chain."),
        (2, "A truth swap raises the success from 0.30 to 0.60. What was the pass rate of the swapped plugin?",
         "0.5", ["0.3", "0.6", "0.9"],
         "The ratio of the two successes is 1 / p, so p = 0.30 / 0.60 = 0.5. The answer 0.3 reads the success "
         "of the chain as the rate of one stage."),
        (4, "Five photos show a counter from very different sides. Matching corners gives no cameras. What does the chain try?",
         "A network that reads all photos at once", ["More steps of the same matching", "A sharper splat of the same photos"],
         "The photos share too few corners, and more steps do not add any. VGGT reads all photos at once and gives the cameras in one pass."),
        (4, "A robot repeats a failed grasp in the same way. Why does the chain use another motion?",
         "The cause is still there", ["The motors need a pause", "The camera needs more light"],
         "If the thing stands 2 cm away from its planned place, the same motion misses it again."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


@app.function
def test_chain_product_matches_monte_carlo():
    # 400,000 seeded episodes: the success count has a standard error of about 0.0008 in rate.
    # A tolerance of 0.005 (six standard errors) fails a correct product with p < 1e-8.
    rates = [0.95, 0.8, 0.6]
    n = 400_000
    rate = simulate_chain(rates, n, seed=5) / n
    assert abs(rate - chain_success(rates)) < 0.005


@app.function
def test_success_never_exceeds_the_weakest_stage():
    rng = np.random.default_rng(2)
    for _ in range(200):
        rates = rng.random(rng.integers(1, 8))
        assert chain_success(rates) <= rates.min() + 1e-15
        assert np.all(np.diff(cumulative(rates)) <= 1e-15)


@app.function
def test_truth_swap_ratio_is_one_over_the_stage_rate():
    for p, rest in [(0.8, 0.5), (0.25, 0.9), (1.0, 0.3)]:
        plugin, truth, ratio = truth_swap(p, rest)
        assert abs(plugin - p * rest) < 1e-15 and abs(truth - rest) < 1e-15
        assert abs(ratio - 1.0 / p) < 1e-12


@app.function
def test_measured_numbers_agree():
    m = measured()
    # The friction ablation brackets the lift threshold mu* = weight / squeeze of 09_friction_grasp.py:
    # weight 2.4525 N, mean squeeze 87.78 N at mu 0.02 (g1_expert_tabletop_r2s.json).
    mu_star = 2.4525 / 87.78
    assert 0.02 < mu_star < 0.05
    assert m["lift_mu_002"][0] == 0 and m["lift_mu_005"][0] == m["lift_mu_005"][1]
    assert m["absrel_dw01"] < m["absrel_dw0"]
    assert m["tidybot_heldout"][0] == m["tidybot_heldout"][1] and m["g1_walk_falls"][0] == 0


@app.function
def test_chain_figure_is_current():
    # The SVG constant must equal what shared/flow_figure.py renders now. Runs from a repository checkout.
    import pathlib
    import sys

    tools = pathlib.Path(__file__).resolve().parents[2] / "shared"
    if not (tools / "flow_figure.py").exists():
        return
    sys.path.insert(0, str(tools))
    import flow_figure

    assert chain_svg() == flow_figure.render(flow_figure.FIGURES["r2s-chain"][0])


@app.function
def test_fit_width_keeps_the_view_box():
    svg = '<svg xmlns="x" viewBox="0 0 300 100" width="300" height="100" role="img"><g/></svg>'
    out = fit_width(svg)
    assert 'viewBox="0 0 300 100"' in out and 'width="300"' not in out and 'height="100"' not in out
    assert out.endswith("<g/></svg>") and "width:100%" in out


@app.function
def test_quiz_answers():
    assert abs(chain_success([0.9, 0.9]) - 0.81) < 1e-12
    assert abs(chain_success([0.9, 0.8, 0.5]) - 0.36) < 1e-12
    assert abs(chain_success([1.0, 0.8, 0.5]) - 0.40) < 1e-12
    plugin, truth, _ = truth_swap(0.8, 0.5)
    assert abs(plugin - 0.40) < 1e-12 and abs(truth - 0.50) < 1e-12
    assert abs(0.30 / 0.60 - 0.5) < 1e-12
    assert abs(np.mean([0.9, 0.8, 0.5]) - 0.7333) < 1e-3


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            # The real2sim2real benchmark: one question for each stage

            A phone scan of a table becomes a MuJoCo scene, and a robot learns to pick and place in it.
            The chain has fourteen stages, from photos to a trained policy. An optional gate tests each thing before the robot meets it.
            One success rate at the end cannot tell which stage failed.
            So the benchmark gives every stage its own question, its own measure and an exact upper bound.

            | Where this idea lives in the repository | File |
            |:---|:---|
            | The benchmark and its start command | [`real2sim2real/README.md`](../../real2sim2real/README.md) |
            | All results and the protocol figure | [`real2sim2real/docs/results.md`](../../real2sim2real/docs/results.md) |
            | Stages in pipeline order | [`real2sim2real/core/bundle.py`](../../real2sim2real/core/bundle.py), the list `STAGES` |
            | The truth plugins (upper bounds) | [`real2sim2real/plugins/oracle.py`](../../real2sim2real/plugins/oracle.py) |
            | The dispatcher: one record per run | [`real2sim2real/core/dispatch.py`](../../real2sim2real/core/dispatch.py) |

            Read the chain below from the camera at the top left.
            The middle row turns photos into a physics scene; the bottom row runs from right to left.
            The top row branches off for the appearance; its refine stage is optional.
            """),
            mo.Html(fit_width(chain_svg())),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The chain multiplies

    A robot episode needs a usable scene, a grasp that holds and a policy that acts well.
    How do three stage numbers combine into one success rate?
    Take the share of scenes that pass. Of those, take the share where the grasp works.
    The chain rule (T1) turns this counting into a product.
    Each stage reads only what earlier stages wrote (T3), so its rate is conditional on them.
    The success of the chain is

    $$S = p_\text{scene} \cdot p_\text{grasp} \cdot p_\text{policy}.$$

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    rates = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"S &= \note{ps}{\tangle{ps}} \cdot \note{pg}{\tangle{pg}} \\"
                r"&\quad \cdot \note{pp}{\tangle{pp}}"
                r"\end{aligned}"
            ),
            parameters={
                "ps": {"value": 0.95, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "pg": {"value": 0.90, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "pp": {"value": 0.60, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "ps": "scene stages pass",
                "pg": "grasp holds, given the scene",
                "pp": "policy acts, given both",
            },
            theme="light",
        )
    )
    return (rates,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rates):
    _v, _v0 = rates.values, rates.committed_values
    _r = [_v["ps"], _v["pg"], _v["pp"]]
    _r0 = [_v0["ps"], _v0["pg"], _v0["pp"]]
    _names = ["start", "scene", "grasp", "policy"]
    alive = [1.0, *cumulative(_r).tolist()]
    _before = [1.0, *cumulative(_r0).tolist()]
    chain_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: names, label: "after the stage" },
            y: { domain: [0, 1.12], grid: true, label: "share of episodes still alive" },
            marks: [
                Plot.barY(rows, { x: "stage", y: "alive", fill: "#a23b78", fillOpacity: 0.85 }),
                Plot.line(before, { x: "stage", y: "alive", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.text(rows, { x: "stage", y: "alive", text: "label", dy: -8, fill: "#222222" }),
            ],
        })
        """,
        variables={
            "rows": [{"stage": n, "alive": float(a), "label": f"{a:.2f}"} for n, a in zip(_names, alive)],
            "before": [{"stage": n, "alive": float(a)} for n, a in zip(_names, _before)],
            "names": _names,
        },
        width=560,
        height=280,
    )
    mo.vstack(
        [
            rates,
            chain_plot,
            mo.md(
                rf"""
                $S = {_r[0]:.2f} \cdot {_r[1]:.2f} \cdot {_r[2]:.2f} = {chain_success(_r):.3f}$.
                The weakest stage passes {min(_r):.2f}, and the chain can never beat it.
                The dashed gray line shows the chain before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (alive,)


@app.cell(hide_code=True)
def _(alive, mo, rates):
    _v = rates.values
    _m = measured()
    mo.md(rf"""
    **Analogy.** A relay race with three runners. The team finishes only if every runner hands on the baton.
    A fast first runner cannot make up for a dropped baton later.

    **Do.** Predict first, then drag to check:

    1. Set all three rates to 0.90. Is the success above or below 0.75?
    2. Raise the best stage to 1.00. How much does $S$ gain?
    3. Raise the weakest stage by the same amount. Which change helps more?

    **Observe.** Now {alive[-1] * 100:.1f} % of the episodes survive all three stages.
    The policy rate {_v["pp"]:.2f} caps the chain, whatever the scene does.
    In the runs of this folder the grasp stage holds. The TidyBot expert succeeds in
    {_m["tidybot_heldout"][0]} of {_m["tidybot_heldout"][1]} held-out seeds.
    The G1 expert succeeds in {_m["g1_heldout"][0]} of {_m["g1_heldout"][1]}.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_chain = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_chain])
    return (check_chain,)


@app.cell(hide_code=True)
def _(check_chain, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_chain.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The truth swap: one stage at a time

    Section 1 leaves a problem. The chain success is low: which stage is to blame?
    The synthetic tabletop knows every answer: object shapes, masses, roles.
    A truth plugin writes that exact answer (T2), so its stage passes with rate 1.
    Swap one stage plugin for its truth plugin and keep the rest of the chain $q$ fixed (T3).
    The success moves from $q\,p$ to $q$. The ratio gives the stage alone:

    $$\frac{S_\text{truth}}{S_\text{plugin}} = \frac{q}{q\,p} = \frac{1}{p}.$$
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    swap = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"S_\text{plugin} &= \note{qq}{\tangle{q}} \cdot \note{pp}{\tangle{p}} \\"
                r"S_\text{truth} &= \tangle{q} \cdot 1"
                r"\end{aligned}"
            ),
            parameters={
                "q": {"value": 0.60, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
                "p": {"value": 0.70, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={"qq": "rest of the chain", "pp": "the stage plugin"},
            theme="light",
        )
    )
    return (swap,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, swap):
    _q, _p = swap.values["q"], swap.values["p"]
    plugin_s, truth_s, ratio = truth_swap(_p, _q)
    _n = 200
    _k_plugin = simulate_chain([_q, _p], _n, seed=11)
    _k_truth = simulate_chain([_q, 1.0], _n, seed=11)
    swap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: null },
            y: { domain: [0, 1], grid: true, label: "success rate" },
            marks: [
                Plot.barY(rows, { x: "run", y: "rate", fill: "color" }),
                Plot.dot(sim, { x: "run", y: "rate", fill: "#222222", r: 4 }),
                Plot.text(rows, { x: "run", y: "rate", text: "label", dy: 16, fill: "#ffffff", fontSize: 13 }),
            ],
        })
        """,
        variables={
            "rows": [
                {"run": "with the plugin", "rate": float(plugin_s), "label": f"{plugin_s:.2f}", "color": "#a23b78"},
                {"run": "with the truth plugin", "rate": float(truth_s), "label": f"{truth_s:.2f}", "color": "#444444"},
            ],
            "sim": [
                {"run": "with the plugin", "rate": _k_plugin / _n},
                {"run": "with the truth plugin", "rate": _k_truth / _n},
            ],
        },
        width=480,
        height=280,
    )
    mo.vstack(
        [
            swap,
            swap_plot,
            mo.md(
                rf"""
                The swap lifts the success from {plugin_s:.2f} to {truth_s:.2f}: the ratio is {ratio:.2f}, so
                $p = 1 / {ratio:.2f} = {_p:.2f}$. The black dots count {_n} seeded episodes of each run:
                {_k_plugin} and {_k_truth} successes. Bars: the exact rates.
                """
            ),
        ],
        gap=0.6,
    )
    return (ratio,)


@app.cell(hide_code=True)
def _(mo, ratio):
    _m = measured()
    mo.md(rf"""
    **Analogy.** A cook doubts one ingredient. She bakes the same cake twice and changes only that ingredient.
    The difference in taste belongs to the ingredient alone.

    **Do.** Predict first, then drag to check:

    1. Set the stage plugin to 1.00. What does the swap change?
    2. Halve the rest of the chain. Does the ratio change?
    3. Find the plugin rate that makes the truth run twice as good.

    **Observe.** The ratio is now {ratio:.2f}, and it does not depend on the rest of the chain.
    The benchmark protocol compares plugins the same way. Truth assets carry the expert runs above.
    The dense depth loss cuts the depth error from {_m["absrel_dw0"]:.4f} to {_m["absrel_dw01"]:.4f}
    against the same photo-only plugin.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_swap = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_swap])
    return (check_swap,)


@app.cell(hide_code=True)
def _(check_swap, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_swap.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. One question for each stage

    The stages above become one table. Each row names the question of a stage, its measure, and the
    notebook that teaches it. The audit row is the guard inside the demos stage.
    Section 4 then lists the tools inside the stages, each with its reason.

    | Stage | Question | Measure | Notebook |
    |:---|:---|:---|:---|
    | capture | Do photos, intrinsics, poses and depth arrive in one layout? | layout checks of the reader | [cameras and frames](02_cameras_frames.py) |
    | poses | Where was each camera? | reprojection error in pixels | [poses from photos](03_poses_sfm.py) |
    | metric | Where is up, where is the floor, how long is a metre? | table height, floor tilt | [the metric world](04_metric_world.py) |
    | recon | Does the splat explain photos it never saw? | PSNR, depth AbsRel | [reconstruction](05_recon_depth_loss.py) |
    | refine | What fills the parts that no photo saw? | PSNR on hidden photos | [generated views back into one splat](36_artifixer3d_distillation.py) |
    | segment | Which pixels belong to which object? | mask IoU against the truth | [segmentation](06_segmentation_masks.py) |
    | assets | Which shape does each object have? | volume and position error | [assets](07_assets_convex.py) |
    | physics | How heavy is it, and does it rest? | mass error, settle drift | [physics](08_physics_mass_settle.py) |
    | export | Does the scene survive the way into another file format? | body count, start depth, frame change | [MJCF and URDF](42_mjcf_urdf_export.py), [USD](14_splat_to_usd.py) |
    | qualify | Does each thing survive a drop, a grip and 4 s of rest? | lift height, tilt, drift | [the gate](46_gate_before_the_robot.py) |
    | demos | Can a scripted robot pick by friction alone? | expert success, grip force | [friction grasp](09_friction_grasp.py) |
    | audit | Does any object move without a contact force? | audit violations | [no-shortcut audit](10_no_shortcut_audit.py) |
    | robot | Can the G1 walk while its arms move? | falls, velocity error | [G1 walking](11_g1_walking.py) |
    | train | Does a policy learn the task from the demos? | success on held-out seeds | [demos to policy](12_demos_to_policy.py) |
    | eval | How sure is a success rate? | Wilson 95 % interval | [evaluation](13_evaluation.py) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. One reason for each tool

    The chain holds many tools, and a list of their names explains none of them.
    So start with the simpler way, and ask where it fails. The tool is the answer to that failure.
    The rows below go through the chain in this order. Each link opens the notebook that computes the failure and the answer.

    ### From photos to a room in metres

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Match corners between the frames of a video | Plain walls and fast turns leave few corners. Frames get lost, or the path is wrong | A network that gives a pose for every frame, then a check: [poses from video](26_poses_from_video.py) |
    | Match corners between five photos | Photos from far apart share too few corners | A network that reads all photos at once: [VGGT](25_vggt_few_photos.py) |
    | Use the camera path as it comes | Photos fix the shape of a room and not its size | Depth of the phone or of a network: [LiDAR](20_arkit_lidar_capture.py), [Depth Anything 3](22_depth_anything_metric.py) |

    ### From a room to a picture from any place

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Show the photos themselves | The robot camera stands where no photo was taken | 3D Gaussians, fitted to the photos: [splatting](30_gaussian_splatting.py) |
    | Project each Gaussian with one linear map | A fisheye lens bends straight lines | Seven points through the true lens, or one ray for each pixel: [3DGUT](32_3dgut_unscented.py), [3DGRT](31_3dgrt_ray_tracing.py) |
    | Fit the photos that you have | Holes stay where no photo looked: [sparse views](33_sparse_views.py) | A generator fills only the holes: [ArtiFixer](34_artifixer_opacity_mixing.py) |
    | Start the fit from rough depth | A short fit ends far from its goal | The first guess of a network as the start: [predict or fit](37_predict_or_fit.py) |

    ### From a picture to separate things

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Find a thing by its name in one photo | One box is a direction and not a place, and it holds background too | Box, mask, and a vote of many photos: [Florence-2](23_florence2_grounding.py), [SAM 2.1](24_sam2_masks.py), [the vote](27_photos_vote.py) |
    | Collide the scanned surface as it is | MuJoCo uses the convex hull, so a mug loses its hollow | Several convex parts: [hulls](41_convex_hull_decomposition.py) |
    | Put a model where its points fit best | A half turn fits the points nearly as well | Draw the model and compare it with the photo: [which way round](44_which_way_round.py) |

    ### From things to physics

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Keep one touch point between two bodies | One point cannot balance a body, so it rocks and creeps | Several touch points: [touch points](45_touch_points.py) |
    | Trust a scene that looks right | Things float, sink, or are too heavy for the hand | A test of each thing: [settle test](43_settle_test.py), [the gate](46_gate_before_the_robot.py) |
    | Count every lifted thing | A program can glue the thing to the hand | Friction alone, and a guard: [friction grasp](09_friction_grasp.py), [audit](10_no_shortcut_audit.py) |

    ### From a scene to a robot that acts

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Plan one grasp at the estimated place | The place is wrong by some millimetres | Each grasp first in noisy copies of the scene: [preview](66_preview_a_grasp.py) |
    | Repeat a failed grasp | The cause of the failure is still there | Find out what happened, then choose the motion: [recovery](67_after_a_failed_pick.py) |
    | Practice the hardest case from the start | A beginner almost never succeeds, so little tells it what was good | Levels that get harder: [slippery hand](68_practice_with_a_slippery_hand.py) |
    | Copy perfect motions | Beside the perfect path the student may answer wrongly, and its mistakes grow | Small random errors in what the student reads: [noise in the lessons](69_noise_in_the_lessons.py) |
    | Let a language model move the arm | It answers too slowly, and it gets no metres to work with | The model fills a form, and code checks it: [from an order to a place](74_from_an_order_to_a_place.py) |

    ### From a number to a claim

    | The simpler way | Where it fails | What the chain uses |
    |:---|:---|:---|
    | Report one success rate | A few tries can be luck | An interval, and the same tries for both methods: [evaluation](13_evaluation.py) |
    | Take a simulated pick as proof | Plan and thing come from the same file, so a wrong place moves both | A check from outside the scene: [photos to a pick](73_photos_to_pick.py) |

    A good reason is no proof that a tool helps. Two ideas had a good reason and showed no clear gain for our policy.
    One is [many looks of one motion](65_one_motion_many_looks.py). The other is [a camera like an eye](75_sight_lessons_waiting.py).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_tools = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_tools])
    return (check_tools,)


@app.cell(hide_code=True)
def _(check_tools, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_tools.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why the chain multiplies": mo.md(r"""
            Why count step by step? An episode succeeds only if every stage passes, one after the other.
            Let $A_i$ be the event that stage $i$ passes. The chain rule (T1), used twice, gives

            $$P(A_1 \cap A_2 \cap A_3) = P(A_1)\,P(A_2 \mid A_1)\,P(A_3 \mid A_1 \cap A_2).$$

            Why conditional rates? A stage sees only the files of earlier stages (T3).
            So its pass rate is measured on the episodes that reached it.
            Each factor lies in $[0, 1]$, so the product is at most the smallest factor.
            The test `test_chain_product_matches_monte_carlo` checks the product with seeded episodes.
            """),
            "Derivation: the truth swap": mo.md(r"""
            Why can one swap isolate one stage? The truth plugin writes the exact answer (T2).
            Its stage then passes every episode: $P(A_i \mid \text{earlier}) = 1$.
            The other factors stay as they were, because the plugins of the other stages did not change (T3).
            Divide the two products. All common factors cancel and $1/p_i$ remains.
            The test `test_truth_swap_ratio_is_one_over_the_stage_rate` checks the identity.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** Your chain succeeds in 0.30 of the episodes. With truth assets it succeeds in 0.45.
            What is the pass rate of the asset plugin, and what does the rest of the chain give?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"The rest of the chain gives 0.45. The asset plugin passes $0.30 / 0.45 = 0.67$ of the episodes that reach it.")}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and its derivation.
            Then read the protocol figure of `real2sim2real/docs/results.md`: each row compares one thing at a time.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
