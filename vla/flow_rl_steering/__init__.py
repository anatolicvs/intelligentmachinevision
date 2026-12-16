# SPDX-License-Identifier: Apache-2.0
"""RL post-training of a frozen flow-matching policy: residual RL against noise-space steering (DSRL).

Lesson: README.md in this folder. Time convention of the flow (as in fundamentals/flow_matching/):
t = 0 is noise, t = 1 is the action chunk.
"""
