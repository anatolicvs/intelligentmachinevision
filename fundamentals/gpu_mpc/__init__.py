"""The linear algebra of MPCGPU in NumPy: KKT system, Schur complement, preconditioned conjugate gradient.

Source of the method: Adabag, Atal, Gerard, Plancher, "MPCGPU: Real-Time Nonlinear Model Predictive Control
through Preconditioned Conjugate Gradient on the GPU", ICRA 2024, arXiv 2309.08079.
Source of the code that this lesson explains: A2R-Lab/MPCGPU at commit 3a55f78 (MIT), in third_party/MPCGPU.
This package copies none of it. Each function is written from the equations and tested against a direct solve.
"""
