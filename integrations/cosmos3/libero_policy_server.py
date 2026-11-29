"""Start the LIBERO policy server of cosmos-framework without the gated guardrail models (ours).

Plain words: the upstream server loads two things at start: the policy, and a set of content
filters ("guardrails") for generated pictures and text. The filters are in the Hugging Face
repository ``nvidia/Cosmos-Guardrail1``. That repository needs a token and accepted terms.
Without them the server stops before it loads the policy:

    Error: Access denied. This repository requires approval.

The server does not use the filters for a policy request. It calls the model directly
(``action_policy_server_libero.py:1062-1072``) and returns numbers. The upstream RoboLab server
switches the filters off in its code for this reason (``action_policy_server_robolab.py:485-493``).
The LIBERO server has no such switch and no command-line flag for it
(``action_policy_server_libero.py:510-525``, default ``guardrails: bool = True`` in
``cosmos_framework/inference/common/args.py:965``).

This file changes nothing in the submodule. It imports the upstream server, sets
``guardrails=False`` in the setup values, and then runs the upstream ``main()``.
All command-line arguments are the arguments of the upstream server:

    python integrations/cosmos3/libero_policy_server.py --checkpoint-path DIR --host 127.0.0.1 --port 8000 ...

With a token that can read ``nvidia/Cosmos-Guardrail1`` this file is not necessary:
``python -m cosmos_framework.scripts.action_policy_server_libero`` then starts as upstream documents it.
"""

from __future__ import annotations


def patch_guardrails_off(server_module) -> None:
    """Make ``ActionServerArgs.build_setup_overrides`` of the given module return ``guardrails=False``."""
    original = server_module.ActionServerArgs.build_setup_overrides
    if getattr(original, "_cosmos3_guardrails_off", False):
        return

    def build_setup_overrides(self):
        overrides = original(self)
        overrides.guardrails = False
        return overrides

    build_setup_overrides._cosmos3_guardrails_off = True
    server_module.ActionServerArgs.build_setup_overrides = build_setup_overrides


def main() -> None:
    from cosmos_framework.scripts import action_policy_server_libero as upstream

    patch_guardrails_off(upstream)
    upstream.main()


if __name__ == "__main__":
    main()
