"""Start the openpi policy server for one checkpoint, on the loopback interface only.

The policy server holds the model on the GPU. A client sends an observation, the server sends actions.
openpi `scripts/serve_policy.py` (commit 215abfb, Apache-2.0) starts this server on all network interfaces, without a
password (serve_policy.py:111-116, host "0.0.0.0"). On a shared cluster each host could then send requests. A foreign
request also uses one noise sample of the policy, so it changes the evaluation.

This launcher makes the same three calls as serve_policy.py:92-94 and 111-117. The only change is the host: 127.0.0.1.
The LIBERO client runs on the same node, so the loopback interface is sufficient.

Run in the openpi environment (Python 3.11), not in the pixi environment:
  $OPENPI_ROOT/venv/bin/python vla/tools/libero_policy_server.py --config pi05_libero \
      --dir $OPENPI_ROOT/checkpoints/pi05_libero --port 8000
Two options change how numbers go in and come out. They must match the training of the checkpoint:
  --norm zscore       the published pi0_fast_libero. openpi trained it with mean and standard deviation. Since a later
                      commit, openpi serves every model except pi0 with quantiles (config.py:187), and the same
                      checkpoint then gets wrongly scaled states and actions (openpi issue 849).
  --extra-delta off   a checkpoint that was trained with `--data.no-extra-delta-transform`.
Health check: `curl http://127.0.0.1:8000/healthz` answers "OK" (openpi websocket_policy_server.py:86-88).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging


def adapted(config, norm: str, extra_delta: str):
    """The training config with another normalization or without the extra delta transform of the LIBERO actions."""
    data = config.data
    if extra_delta != "config":
        data = dataclasses.replace(data, extra_delta_transform=extra_delta == "on")
    if norm != "config":
        base, quantile = type(data), norm == "quantile"

        class WithNorm(base):
            def create(self, assets_dirs, model_config):
                return dataclasses.replace(super().create(assets_dirs, model_config), use_quantile_norm=quantile)

        data = WithNorm(**{f.name: getattr(data, f.name) for f in dataclasses.fields(data)})
    return dataclasses.replace(config, data=data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="pi05_libero", help="openpi training config name (src/openpi/training/config.py)")
    ap.add_argument("--dir", required=True, help="checkpoint directory with params/ and assets/")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="interface to listen on; keep the loopback interface on shared nodes")
    ap.add_argument("--norm", choices=["config", "zscore", "quantile"], default="config",
                    help="normalization of states and actions. Default: the value of the config")
    ap.add_argument("--extra-delta", choices=["config", "on", "off"], default="config",
                    help="extra delta transform of the LIBERO actions. Default: the value of the config")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as openpi_config

    config = adapted(openpi_config.get_config(args.config), args.norm, args.extra_delta)
    data = config.data.create(config.assets_dirs, config.model)
    policy = policy_config.create_trained_policy(config, args.dir)
    logging.info("policy %s from %s, quantile norm %s, extra delta %s, listening on %s:%d", args.config, args.dir,
                 data.use_quantile_norm, getattr(config.data, "extra_delta_transform", None), args.host, args.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
