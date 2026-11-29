# Bispectrum (`geometric-intelligence/bispectrum`)

## Overview

**`bispectrum`** (*"bispectrum: Selective $`G`$-Bispectra Made Practical"*, Mathé, Myers Lantow, Mataigne & Miolane, **NeurIPS 2026**, [arXiv:2605.07270](https://arxiv.org/abs/2605.07270)) is a fast, exact, differentiable PyTorch library computing **complete (lossless) group-invariant representations** across 7 discrete and continuous symmetry groups. Unlike global average/max pooling over group orbits — which destroys relative phase and spatial structure (creating adversarial "orbit collisions" where distinct shapes pool to identical vectors) — the **$`G`$-bispectrum** cancels the group transformation $`g \in G`$ via triple harmonic products while **preserving 100% of signal structure**, allowing exact signal reconstruction up to $`g`$ via `bsp.invert(beta)`. Crucially, `bispectrum` implements **selective $`G`$-bispectra**, slashing classical complexity from $`\mathcal{O}(\vert G\vert^2) \to \mathcal{O}(\vert G\vert)`$ on finite groups and $`\mathcal{O}(L^3) \to \Theta(L^2)`$ on $`S^2`$ (`0.07–0.21 ms` per batch of 16 on GPU!).

| Item | Value |
|---|---|
| Project website | <https://johmathe.github.io/bispectrum/> (mirrored in `third_party/bispectrum-website/`) |
| Paper | [`research/bispectrum_2605.07270.pdf`](../../research/bispectrum_2605.07270.pdf) ([arXiv:2605.07270](https://arxiv.org/abs/2605.07270), NeurIPS 2026) |
| Upstream source code | `https://github.com/geometric-intelligence/bispectrum.git` (`third_party/bispectrum`, commit `fbda28f`) |
| License | MIT (`LICENSE`) |
| Repo integration | [`perception/click3r_and_bispectrum_lab.py`](../../perception/click3r_and_bispectrum_lab.py) (roll-invariant wrist-camera perception) & [`benchmarks/unified_policy_benchmark.py`](../../benchmarks/unified_policy_benchmark.py) (`BispectrumActVLA` policy benchmark) |

## All Seven Supported Symmetry Groups & Complexity

| PyTorch Module | Group $`G`$ Acting on Domain $`X`$ | Full Coefs | Selective Coefs | H100 Inf. (`batch=16`) | Robotics & Vision Application |
|---|---|---:|---:|---:|---|
| `CnonCn(n)` | Cyclic shifts $`\mathbb{Z}/n\mathbb{Z}`$ | $`\mathcal{O}(n^2)`$ (`8,256` @ 128) | $`\mathcal{O}(n)`$ (`128`) | `0.12 ms` (**68× faster**) | Periodic joint-ring / LiDAR 360° scan shift invariance (`TurtleBot3 Lime` `/scan`!) |
| `SO2onS1(n)` | Continuous $`\mathrm{SO}(2)`$ on circle $`S^1`$ | $`\mathcal{O}(n^2)`$ | $`\mathcal{O}(n)`$ | `0.12 ms` | Planar contour & polar grasp boundary descriptors |
| `TorusOnTorus(n1,n2)` | 2D periodic shifts $`\mathbb{T}^2`$ | `524,800` @ $`32^2`$ | `1,024` | `0.07 ms` | Translation-invariant image patch texture/phase features |
| `DnonDn(n)` | Dihedral rotations + reflections $`D_n`$ | $`\mathcal{O}(n^2)`$ | `245` @ $`D_{32}`$ | `0.48 ms` | Bilateral / mirror-symmetric gripper & part inspection |
| **`SO2onDisk(L)`** | **Planar rotations $`\mathrm{SO}(2)`$ on 2D disk $`D`$** | — | **$`\mathcal{O}(L)`$ (`76` @ $`L=16`$)** | **`0.21 ms`** (`0.04 ms` CPU!) | **Wrist-camera (`D405`) roll-invariant visual encoding for top-down grasping!** |
| `SO3onS2(lmax)` | 3D rotations $`\mathrm{SO}(3)`$ on sphere $`S^2`$ | $`\mathcal{O}(L^3)`$ | $`\Theta(L^2)`$ (`426` @ $`L=16`$) | `0.20 ms` (CUDA Graph) | Omnidirectional 360° / spherical point-cloud object recognition |
| `OctaonOcta()` | Chiral 3D cube rotations $`O`$ ($`\vert O\vert=24`$) | $`\mathcal{O}(\vert O\vert^2)`$ | `172` | `0.60 ms` | Voxel block (`nvblox` $`8^3`$) 90° discrete 3D orientation invariance |

## Key Mathematical Insight in `SO2onDisk` (`so2_on_disk.py`)

For a wrist-camera image patch $`f(r, \theta)`$ on the unit disk, the Disk Harmonic Transform (DHT) expands $`f`$ in Bessel-Fourier modes $`\psi_{n,k}(r,\theta) = c_{n,k} J_n(\lambda_{n,k} r) e^{i n \theta}`$, where $`a_{n,k} \mapsto e^{-i n \phi} a_{n,k}`$ under a planar camera/object rotation by $`\phi \in \mathrm{SO}(2)`$. Instead of computing all $`\mathcal{O}(m^2)`$ triple products, the **selective disk bispectrum** computes only $`\mathcal{O}(m)`$ couplings:

```math
b_{0,0,k} = a_{0,1}^2 \overline{a_{0,k}}, \qquad b_{2,n,k} = a_{1,1} \, a_{n,1} \, \overline{a_{n+1,k}}
```

Under any rotation $`\phi`$: $`(e^{-i\phi} a_{1,1})(e^{-in\phi} a_{n,1})\overline{(e^{-i(n+1)\phi} a_{n+1,k})} = e^{-i(1+n-(n+1))\phi}(\cdots) = b_{2,n,k}`$ — **identically invariant**, yet recursively invertible (`bsp.invert(beta)`) up to the single global angle $`\phi`$!

**Crucial Numerical Discovery (`so2_on_disk.py:26-40`):** Older disk harmonic libraries (`fle_2d`) kept $`\lfloor \pi L^2 / 4 \rfloor`$ modes (~25% above grid Nyquist), causing Vandermonde condition numbers $`\operatorname{cond}(\Phi) \approx 10^{16}`$ and catastrophic $`\mathcal{O}(1)`$ inversion blowup. `bispectrum` truncates strictly at the radial Nyquist limit $`\lambda_{n,k} \le \pi L / 2`$, keeping $`\operatorname{cond}(\Phi) \approx 2.0`$ and machine-precision conditioning!

## Intuitive Integration in `intelligentmachinevision`

Why does a robotics engineer care deeply about `bispectrum`?
1. **The Wrist-Camera Roll Trap on 6-DoF Arms (`reBot-Arm B601-DM`):** As `joint6` (`wrist_roll`, `±180°`) rotates the `RealSense D405` eye-in-hand camera, or when household objects lie at random yaw angles on the table, standard CNN/ViT encoders see completely different pixel activations unless trained with massive $`360^\circ`$ data augmentation.
2. **Sample-Efficient Equivariant/Invariant Policy Head (`BispectrumActVLA`):** Placing `SO2onDisk` on the wrist-camera crop extracts a compact `152-D` real/imag $`\mathrm{SO}(2)`$-invariant shape descriptor (plus the analytically extracted dominant harmonic phase $`\hat{\phi} = \arg(a_{1,1})`$ for gripper alignment!) in **<0.2 ms**.
3. **Verified Live in Our Testbed (`perception/click3r_and_bispectrum_lab.py` & `benchmarks/unified_policy_benchmark.py`):**
   - Trained ONLY on canonical $`\phi \in [-15^\circ, +15^\circ]`$ demonstrations, standard CNN BC collapses on unseen $`[45^\circ, 315^\circ]`$ object rotations, whereas `SO2onDisk` bispectral encoding maintains **>95% grasp accuracy across the full $`360^\circ`$ circle** with **zero rotational data augmentation**!
   - Similarly, `CnonCn(n=360)` gives shift-invariant 2D LiDAR ring descriptors for `TurtleBot3 Lime` place recognition regardless of robot heading!
