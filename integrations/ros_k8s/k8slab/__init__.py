# SPDX-License-Identifier: Apache-2.0
"""A Kubernetes lab without root: the official control plane, and a small node agent that runs real containers."""
import os

if "/usr/sbin" not in os.environ["PATH"].split(":"):        # `ip`, `nft` and `tc` are there; not every account has it in its path
    os.environ["PATH"] += ":/usr/sbin:/sbin"
