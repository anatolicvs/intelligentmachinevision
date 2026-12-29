"""A local stand-in for the post-training service: the cookbook's loops run on your own GPU (ours).

The cookbook drives a remote service through two objects of the Together SDK: `ModelResourcesClient` (the GPUs with the
base model) and `SessionClient` (one adapter that trains on them). This file implements the part of both interfaces that
the cookbook calls. The trainer is PyTorch with PEFT LoRA adapters. The generator is vLLM, or plain `transformers` for
CPU tests. No request leaves the machine, and no API key is necessary.

    import local_session
    local_session.install(generator="vllm")          # the cookbook now provisions local resources
    from post_training_cookbook.grpo.train import train_single_turn
    train_single_turn(config)                        # the unchanged cookbook loop

Operations and their meaning (docs.together.ai/docs/post-training/concepts.md):

    generator.sample_batch            completions with the log-probability of each token, from the last synced weights
    trainer.forward                   log-probability of each target token, no gradient
    trainer.forward_backward          a built-in loss (losses.py), gradients accumulate
    trainer.custom_forward_backward   gradients of your loss with respect to the log-probabilities come in
    trainer.optim_step                clip, AdamW, clear the gradients
    trainer.weights_sync              publish the adapter to the generator

`sync_every=n` publishes only every n-th `weights_sync`. The generator is then up to n - 1 steps old, which is the
controlled version of the staleness that asynchronous collection causes.

Limits: LoRA sessions only (no full-weight training, no Muon), one GPU for each resource, synchronous weight publish.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import json
import math
import os
import pathlib
import queue
import shutil
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")   # the GPU kernels come from the locked package, not from the Hub at run time

import torch
from torch.utils.checkpoint import checkpoint

import losses

# The linear layers of Qwen3.5 that carry an adapter: attention, gated delta attention and MLP. The two small gate
# projections in_proj_a and in_proj_b (16 outputs) stay frozen. The service also trains an adapter on the output head by
# default (SDK field train_unembed); this file does not. The documentation does not name the other layers.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "out_proj"]
LORA_DEFAULTS = {"rank": 32, "alpha": 64, "dropout": 0.0}      # the defaults of the API reference (training-sessions-create)
READY, STOPPED = "MODEL_RESOURCES_STATUS_READY", "MODEL_RESOURCES_STATUS_STOPPED"
_RESOURCES: dict[str, "LocalResources"] = {}


# ---- one event loop for the process, as in the SDK -------------------------------------------------------------------
class _Loop:
    """Coroutines of every session run on one background event loop. Heavy work runs in worker threads."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def run(self, coro):
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, name="session-loop", daemon=True).start()
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()


_LOOP = _Loop()


# ---- batches ---------------------------------------------------------------------------------------------------------
def _tokens(model_input: dict) -> list[int]:
    return [t for chunk in model_input["chunks"] for t in chunk["encoded_text"]["tokens"]]


def micro_batches(samples: list[dict], max_tokens: int) -> list[list[int]]:
    """Indices of the samples, grouped by length so that (rows x longest row) stays at or below `max_tokens`.

    A sample that is longer than `max_tokens` forms its own group.
    """
    order = sorted(range(len(samples)), key=lambda i: len(_tokens(samples[i]["model_input"])))
    groups: list[list[int]] = []
    for i in order:
        length = len(_tokens(samples[i]["model_input"]))
        if groups and (len(groups[-1]) + 1) * length <= max_tokens:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def collate(samples: list[dict], device) -> dict[str, torch.Tensor]:
    """Right-pad a micro-batch. Keys: ids, attention, target, mask and, when present, old, adv, ref."""
    width = max(len(_tokens(s["model_input"])) for s in samples)
    out = {"ids": torch.zeros(len(samples), width, dtype=torch.long),
           "attention": torch.zeros(len(samples), width, dtype=torch.long),
           "target": torch.zeros(len(samples), width, dtype=torch.long),
           "mask": torch.zeros(len(samples), width)}
    optional = {"logprobs": "old", "advantages": "adv", "reference_logprobs": "ref"}
    for name, key in optional.items():
        if all(name in s["loss_fn_inputs"] for s in samples):
            out[key] = torch.zeros(len(samples), width)
    for row, sample in enumerate(samples):
        ids, rows = _tokens(sample["model_input"]), sample["loss_fn_inputs"]
        n = len(ids)
        for name, values in rows.items():
            if len(values["data"]) != n:
                raise ValueError(f"sample {row}: {name} holds {len(values['data'])} values for {n} input tokens")
        out["ids"][row, :n] = torch.tensor(ids)
        out["attention"][row, :n] = 1
        out["target"][row, :n] = torch.tensor(rows["target_tokens"]["data"])
        weights = rows.get("weights") or rows.get("mask")
        out["mask"][row, :n] = torch.tensor(weights["data"], dtype=torch.float32) if weights else 1.0
        for name, key in optional.items():
            if key in out:
                out[key][row, :n] = torch.tensor(rows[name]["data"], dtype=torch.float32)
    return {key: value.to(device) for key, value in out.items()}


# ---- trainer ---------------------------------------------------------------------------------------------------------
class LocalTrainer:
    """The `session.trainer` surface. Every operation takes the lock of the resource: sessions share one GPU."""

    def __init__(self, session: "LocalSession") -> None:
        self._s = session

    # log pi(target) at the positions with a nonzero mask, 0 elsewhere
    def _logprobs(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        res = self._s.resources
        with torch.autocast(res.device.type, dtype=res.dtype, enabled=res.device.type == "cuda"):
            hidden = res.backbone(input_ids=batch["ids"], attention_mask=batch["attention"], use_cache=False)[0]
        where = batch["mask"] != 0
        picked, target = hidden[where], batch["target"][where]

        def score(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            logits = res.lm_head(h.to(res.lm_head.weight.dtype)).float()
            return logits.gather(1, y[:, None])[:, 0] - logits.logsumexp(1)

        parts = [checkpoint(score, h, y, use_reentrant=False) if torch.is_grad_enabled() else score(h, y)
                 for h, y in zip(picked.split(res.logit_chunk), target.split(res.logit_chunk))]
        flat = torch.cat(parts) if parts else picked.sum(1)
        return torch.zeros_like(batch["mask"]).masked_scatter(where, flat)

    def _forward_only(self, samples: list[dict]) -> list[list[float]]:
        res, out = self._s.resources, [None] * len(samples)
        with res.training(self._s), torch.no_grad():
            for group in micro_batches(samples, 2 * res.max_batch_tokens):
                logp = self._logprobs(collate([samples[i] for i in group], res.device)).cpu()
                for row, i in enumerate(group):
                    out[i] = logp[row, :len(_tokens(samples[i]["model_input"]))].tolist()
        return out

    def forward(self, *, samples, loss=None, return_loss_fn_outputs: bool = True, timeout=None, interval=None):
        rows = self._forward_only(list(samples))
        outputs = [SimpleNamespace(tensors={"logprobs": SimpleNamespace(data=row, dtype="float32")}) for row in rows]
        return SimpleNamespace(loss=float("nan"), metrics={}, loss_fn_outputs=outputs)

    def forward_backward(self, *, samples, loss, return_loss_fn_outputs=None, timeout=None, interval=None):
        res, samples = self._s.resources, list(samples)
        lengths = [len(_tokens(s["model_input"])) for s in samples]
        trained = [sum(_weights(s)) for s in samples]
        totals = losses.Totals(batch=len(samples), width=max(lengths), trained=sum(trained))
        value, seen, metrics = 0.0, 0.0, {}
        with res.training(self._s):
            for group in micro_batches(samples, res.max_batch_tokens):
                batch = collate([samples[i] for i in group], res.device)
                part, part_metrics = losses.policy_loss(loss, self._logprobs(batch), batch, totals)
                if not torch.isfinite(part):
                    raise RuntimeError(f"non-finite loss {float(part)}")
                part.backward()
                value += float(part.detach())
                weight = float((batch["mask"] > 0).sum())
                seen += weight
                for key, number in part_metrics.items():
                    metrics[key] = metrics.get(key, 0.0) + weight * number
        metrics = {key: total / max(seen, 1.0) for key, total in metrics.items()}
        if metrics:
            metrics["loss/aggregate/active_fraction"] = seen / sum(lengths)
        return SimpleNamespace(loss=value, metrics=metrics, loss_fn_outputs=None)

    def custom_forward_backward(self, *, samples, gradients, timeout=None, interval=None):
        res, samples, gradients = self._s.resources, list(samples), [list(g["data"]) for g in gradients]
        if len(samples) != len(gradients):
            raise ValueError(f"{len(gradients)} gradient lists for {len(samples)} samples")
        with res.training(self._s):
            for group in micro_batches(samples, res.max_batch_tokens):
                batch = collate([samples[i] for i in group], res.device)
                grad = torch.zeros_like(batch["mask"])
                for row, i in enumerate(group):
                    if len(gradients[i]) != len(_tokens(samples[i]["model_input"])):
                        raise ValueError(f"sample {i}: the gradient length differs from the target length")
                    grad[row, :len(gradients[i])] = torch.tensor(gradients[i], device=res.device)
                # d/dtheta of sum_t g_t log pi(x_t), with g constant, is the chain rule of the custom loss.
                (self._logprobs(batch) * grad).sum().backward()
        return SimpleNamespace(metrics={})

    def optim_step(self, *, adam_params=None, muon_params=None, timeout=None, interval=None):
        if muon_params is not None:
            raise NotImplementedError("the local trainer has AdamW only")
        return self._s._optim_step(dict(adam_params or {}))

    def weights_sync(self, *, weight_sync_type: str = "WEIGHT_SYNC_TYPE_SYNCHRONOUS", timeout=None, interval=None):
        self._s._publish()
        return SimpleNamespace()

    async def forward_async(self, **kwargs):
        return await asyncio.to_thread(self.forward, **kwargs)

    async def forward_backward_async(self, **kwargs):
        return await asyncio.to_thread(self.forward_backward, **kwargs)

    async def custom_forward_backward_async(self, **kwargs):
        return await asyncio.to_thread(self.custom_forward_backward, **kwargs)

    async def optim_step_async(self, **kwargs):
        return await asyncio.to_thread(self.optim_step, **kwargs)

    async def weights_sync_async(self, **kwargs):
        return await asyncio.to_thread(self.weights_sync, **kwargs)


def _weights(sample: dict) -> list[float]:
    rows = sample["loss_fn_inputs"]
    weights = rows.get("weights") or rows.get("mask")
    return weights["data"] if weights else [1.0] * len(rows["target_tokens"]["data"])


# ---- generators ------------------------------------------------------------------------------------------------------
class TorchEngine:
    """Sampling token by token, without a cache, on the trainer's own model. For tests and small CPU runs."""

    def __init__(self, resources: "LocalResources") -> None:
        self.res = resources

    def publish(self, session: "LocalSession") -> None:
        """Copy the live adapter to the frozen copy that samples."""
        import peft

        state = {k: v.detach().clone() for k, v in
                 peft.get_peft_model_state_dict(self.res.model, adapter_name=session.adapter).items()}
        if session.synced not in self.res.model.peft_config:
            self.res.model.add_adapter(session.synced, session.peft_config)
        peft.set_peft_model_state_dict(self.res.model, state, adapter_name=session.synced)

    def submit(self, session: "LocalSession", prompt: list[int], n: int, params: dict, prompt_logprobs: bool):
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(self._sample(session, prompt, n, params, prompt_logprobs))
        except Exception as exc:  # noqa: BLE001 - the caller reads the error from the future
            future.set_exception(exc)
        return future

    def _sample(self, session, prompt, n, params, prompt_logprobs):
        res, ids = self.res, torch.tensor([prompt], device=self.res.device)
        temperature = float(params.get("temperature", 1.0))
        with res.sampling(session), torch.no_grad():
            scores = None
            if prompt_logprobs:
                logp = res.model(input_ids=ids).logits[0, :-1].float().log_softmax(-1)
                scores = [0.0] + logp.gather(1, ids[0, 1:, None])[:, 0].tolist()
            sequences = []
            for _ in range(n):
                tokens, logps, current, stop = [], [], ids, "STOP_REASON_LENGTH"
                for _ in range(int(params["max_tokens"])):
                    logits = res.model(input_ids=current).logits[0, -1].float()
                    pick = logits.argmax() if temperature == 0 else \
                        torch.multinomial((logits / temperature).softmax(-1), 1)[0]
                    tokens.append(int(pick))
                    logps.append(float(logits.log_softmax(-1)[pick]))     # at temperature 1, as vLLM reports it
                    if tokens[-1] in res.stop_ids:
                        stop = "STOP_REASON_STOP"
                        break
                    current = torch.cat([current, pick.view(1, 1)], 1)
                sequences.append((tokens, logps, stop))
        return sequences, scores

    def close(self) -> None:
        pass


class VllmEngine:
    """vLLM with continuous batching. One thread owns the engine; requests of all sessions and episodes share it."""

    def __init__(self, resources: "LocalResources", **options: Any) -> None:
        from vllm import EngineArgs, LLMEngine

        args = {"model": resources.model_path, "dtype": "bfloat16", "enable_lora": True, "max_lora_rank": 64,
                "max_loras": resources.max_sessions, "max_cpu_loras": 2 * resources.max_sessions,
                "gpu_memory_utilization": 0.35, "max_model_len": 4096, "enable_prefix_caching": False,
                "limit_mm_per_prompt": {"image": 0, "video": 0}, "seed": resources.seed, "disable_log_stats": True}
        args.update(options)
        self.engine = LLMEngine.from_engine_args(EngineArgs(**args))
        self.requests: queue.Queue = queue.Queue()
        self.adapters: dict[str, Any] = {}
        self.count = 0
        self.version = 0
        self.stopping = False
        self.thread = threading.Thread(target=self._serve, name="vllm-engine", daemon=True)
        self.thread.start()

    def publish(self, session: "LocalSession") -> None:
        """Write the adapter to shared memory and name the new folder in all later requests of the session."""
        from vllm.lora.request import LoRARequest

        self.version += 1
        folder = session.scratch / f"v{self.version}"
        session.save_adapter(folder)
        self.adapters[session.session_id] = LoRARequest(f"{session.session_id}-v{self.version}", self.version, str(folder))
        # A request in the queue still names an older folder: keep the last four versions.
        for stale in sorted(session.scratch.glob("v*"), key=lambda f: int(f.name[1:]))[:-4]:
            shutil.rmtree(stale, ignore_errors=True)

    def submit(self, session: "LocalSession", prompt: list[int], n: int, params: dict, prompt_logprobs: bool):
        future: concurrent.futures.Future = concurrent.futures.Future()
        self.requests.put((future, list(prompt), n, dict(params), prompt_logprobs, self.adapters[session.session_id]))
        return future

    def _serve(self) -> None:
        pending: dict[str, concurrent.futures.Future] = {}
        while not self.stopping:
            try:
                wait = not pending
                while True:
                    item = self.requests.get(timeout=0.2) if wait else self.requests.get_nowait()
                    wait = False
                    self._add(item, pending)
            except queue.Empty:
                pass
            # A caller can cancel its samples: the async loop of the cookbook does so before each validation.
            if cancelled := [name for name, future in pending.items() if future.cancelled()]:
                self.engine.abort_request(cancelled)
                for name in cancelled:
                    del pending[name]
            if not pending:
                continue
            try:
                for output in self.engine.step():
                    if output.finished and (future := pending.pop(output.request_id, None)):
                        result = self._result(output)
                        if future.set_running_or_notify_cancel():       # from here on, nobody can cancel it
                            future.set_result(result)
            except Exception as exc:  # noqa: BLE001 - every waiting caller must see the engine error
                for future in pending.values():
                    if future.set_running_or_notify_cancel():
                        future.set_exception(exc)
                pending.clear()

    def _add(self, item, pending) -> None:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        future, prompt, n, params, prompt_logprobs, adapter = item
        self.count += 1
        request = f"r{self.count}"
        sampling = SamplingParams(n=n, max_tokens=int(params["max_tokens"]), temperature=float(params.get("temperature", 1.0)),
                                  top_p=float(params.get("top_p", 1.0)), seed=params.get("seed"), logprobs=0,
                                  prompt_logprobs=0 if prompt_logprobs else None, detokenize=False,
                                  output_kind=RequestOutputKind.FINAL_ONLY)      # all n sequences in one message
        try:
            self.engine.add_request(request, TokensPrompt(prompt_token_ids=prompt), sampling, lora_request=adapter)
            pending[request] = future
        except Exception as exc:  # noqa: BLE001
            if future.set_running_or_notify_cancel():
                future.set_exception(exc)

    @staticmethod
    def _result(output):
        def flat(tokens, rows):
            return [float(row[token].logprob) for token, row in zip(tokens, rows)]

        sequences = [(list(c.token_ids), flat(c.token_ids, c.logprobs),
                      "STOP_REASON_STOP" if c.finish_reason == "stop" else "STOP_REASON_LENGTH")
                     for c in sorted(output.outputs, key=lambda c: c.index)]
        scores = None
        if output.prompt_logprobs is not None:
            scores = [0.0] + flat(output.prompt_token_ids[1:], output.prompt_logprobs[1:])
        return sequences, scores

    def close(self) -> None:
        self.stopping = True
        self.thread.join(timeout=10)
        with contextlib.suppress(Exception):
            self.engine.engine_core.shutdown()


class LocalGenerator:
    """The `session.generator` surface."""

    def __init__(self, session: "LocalSession") -> None:
        self._s = session

    def _submit(self, prompts, num_samples, sampling_params, prompt_logprobs):
        params = {"max_tokens": 64, **{k: v for k, v in dict(sampling_params or {}).items() if v is not None}}
        return [self._s.resources.engine.submit(self._s, _tokens(p), num_samples or 1, params, bool(prompt_logprobs))
                for p in prompts]

    @staticmethod
    def _wrap(result, version: int):
        sequences, scores = result
        return SimpleNamespace(
            sequences=[SimpleNamespace(tokens=t, logprobs=lp, stop_reason=s, routed_experts_key=None) for t, lp, s in sequences],
            prompt_logprobs=scores, policy_segments=[SimpleNamespace(start_token=0, version=version)])

    def sample_batch(self, prompts, num_samples=None, sampling_params=None, *, prompt_logprobs=None,
                     return_routed_experts=None, timeout=None, interval=None):
        version = self._s.applied_version
        futures = self._submit(list(prompts), num_samples, sampling_params, prompt_logprobs)
        results = [f.result(timeout=timeout) for f in futures]
        if short := [len(r[0]) for r in results if len(r[0]) != (num_samples or 1)]:
            raise RuntimeError(f"the engine returned {short[0]} sequences instead of {num_samples}")
        return [self._wrap(r, version) for r in results]

    def sample(self, prompt, num_samples=None, sampling_params=None, **kwargs):
        return self.sample_batch([prompt], num_samples, sampling_params, **kwargs)[0]

    async def sample_batch_async(self, prompts, num_samples=None, sampling_params=None, *, prompt_logprobs=None,
                                 return_routed_experts=None, timeout=None, interval=None):
        version = self._s.applied_version
        futures = await asyncio.to_thread(self._submit, list(prompts), num_samples, sampling_params, prompt_logprobs)
        results = await asyncio.wait_for(asyncio.gather(*map(asyncio.wrap_future, futures)), timeout)
        return [self._wrap(r, version) for r in results]

    async def sample_async(self, prompt, num_samples=None, sampling_params=None, **kwargs):
        return (await self.sample_batch_async([prompt], num_samples, sampling_params, **kwargs))[0]


# ---- session ---------------------------------------------------------------------------------------------------------
class LocalSession:
    """One LoRA adapter with its optimizer on a shared base model: the `SessionClient` surface of the SDK."""

    def __init__(self, resources: "LocalResources", lora_config: dict | None, resume: str | None, load_optimizer: bool | None):
        import peft

        self.resources = resources
        self.session_id = f"session-{uuid.uuid4().hex[:12]}"
        self.model_resources_id = resources.model_resources_id
        self.adapter = "a" + self.session_id[-12:]
        self.synced = self.adapter + "_synced"
        self.lora = {**LORA_DEFAULTS, **{k: v for k, v in dict(lora_config or {}).items() if v is not None}}
        self.peft_config = peft.LoraConfig(r=self.lora["rank"], lora_alpha=self.lora["alpha"], bias="none",
                                           lora_dropout=self.lora["dropout"], target_modules=resources.lora_targets,
                                           task_type="CAUSAL_LM")
        self.status = "TRAINING_SESSION_STATUS_RUNNING"
        self.step = 0
        self.target_version = self.applied_version = 0
        self.scratch = pathlib.Path(tempfile.mkdtemp(prefix=self.session_id, dir="/dev/shm" if os.path.isdir("/dev/shm") else None))
        with resources.lock:
            torch.manual_seed(resources.seed + len(resources.sessions))
            resources.add_adapter(self.adapter, self.peft_config)
            self.params = [p for n, p in resources.model.named_parameters() if f".{self.adapter}." in n]
            for p in self.params:
                p.data = p.data.float()
            self.optimizer = torch.optim.AdamW(self.params, lr=0.0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
            if resume is not None:
                self._load(resume, load_optimizer is not False)
        self.trainer = LocalTrainer(self)
        self._generator = LocalGenerator(self)
        if resources.engine is not None:
            self._publish(initial=True)

    @property
    def generator(self) -> LocalGenerator:
        if self.resources.engine is None:
            raise RuntimeError(f"Session {self.session_id} does not have generator capability")
        return self._generator

    # the optimizer and the weights
    def _optim_step(self, adam: dict) -> SimpleNamespace:
        with self.resources.lock:
            clip = adam.get("grad_clip_norm", 1.0)            # the API default; 0 turns clipping off
            norm = torch.nn.utils.clip_grad_norm_(self.params, clip if clip else math.inf)
            if not torch.isfinite(norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"non-finite gradient norm {float(norm)}")
            for group in self.optimizer.param_groups:
                group.update(lr=adam["learning_rate"], betas=(adam.get("beta1", 0.9), adam.get("beta2", 0.95)),
                             eps=adam.get("eps", 1e-8), weight_decay=adam.get("weight_decay", 0.0))
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
        self.resources.optimizer_log.append({"session": self.session_id, "step": self.step, "grad_norm": float(norm),
                                             "learning_rate": adam["learning_rate"]})
        return SimpleNamespace(metrics={"grad_norm": float(norm)}, step=self.step)

    def _publish(self, initial: bool = False) -> None:
        if self.resources.engine is None:
            return
        self.sync_calls = 0 if initial else self.sync_calls + 1
        if self.sync_calls % self.resources.sync_every:
            return
        self.target_version = 0 if initial else self.target_version + 1
        with self.resources.lock:
            self.resources.engine.publish(self)
        self.applied_version = self.target_version

    def save_adapter(self, folder: pathlib.Path) -> None:
        """Write the adapter in the PEFT format, which vLLM and `PeftModel.from_pretrained` read."""
        import peft
        from safetensors.torch import save_file

        folder.mkdir(parents=True, exist_ok=True)
        state = peft.get_peft_model_state_dict(self.resources.model, adapter_name=self.adapter)
        save_file({k: v.detach().to(torch.float32).cpu().contiguous() for k, v in state.items()},
                  str(folder / "adapter_model.safetensors"))
        config = self.peft_config.to_dict()
        config.update(base_model_name_or_path=self.resources.base_model, inference_mode=True,
                      target_modules=sorted(self.peft_config.target_modules))
        (folder / "adapter_config.json").write_text(json.dumps(config, indent=1, default=str))

    # checkpoints
    def _save(self, kind: str) -> SimpleNamespace:
        ref = f"ckpt-{kind}-{uuid.uuid4().hex[:12]}"
        folder = self.resources.checkpoint_dir / ref
        with self.resources.lock:
            self.save_adapter(folder)
            if kind == "training":
                torch.save({"optimizer": self.optimizer.state_dict(), "step": self.step}, folder / "trainer.pt")
        (folder / "session.json").write_text(json.dumps({"base_model": self.resources.base_model, "lora": self.lora,
                                                         "step": self.step, "kind": kind}, indent=1))
        return SimpleNamespace(id=ref, path=str(folder))

    def _load(self, ref: str, with_optimizer: bool) -> None:
        import peft
        from safetensors.torch import load_file

        folder = self.resources.checkpoint_dir / ref
        meta = json.loads((folder / "session.json").read_text())
        if meta["kind"] != "training":
            raise ValueError(f"{ref} is an inference checkpoint: a session starts from a training checkpoint")
        if meta["lora"]["rank"] != self.lora["rank"]:
            raise ValueError(f"{ref} has LoRA rank {meta['lora']['rank']}, the session has rank {self.lora['rank']}")
        peft.set_peft_model_state_dict(self.resources.model, load_file(str(folder / "adapter_model.safetensors")),
                                       adapter_name=self.adapter)
        if with_optimizer:
            state = torch.load(folder / "trainer.pt", map_location=self.resources.device, weights_only=True)
            self.optimizer.load_state_dict(state["optimizer"])
            self.step = state["step"]

    def create_training_checkpoint(self, **_):
        return self._save("training")

    def create_inference_checkpoint(self, **_):
        return self._save("inference")

    async def create_training_checkpoint_async(self, **_):
        return await asyncio.to_thread(self._save, "training")

    async def create_inference_checkpoint_async(self, **_):
        return await asyncio.to_thread(self._save, "inference")

    # life cycle
    def run(self, coro):
        return _LOOP.run(coro)

    def retrieve(self) -> SimpleNamespace:
        state = SimpleNamespace(trainer_step=str(self.step), target_weights_version=str(self.target_version),
                                applied_weights_version=str(self.applied_version), pending_publish=False)
        return SimpleNamespace(id=self.session_id, status=self.status, policy_state=state)

    async def retrieve_async(self) -> SimpleNamespace:
        return self.retrieve()

    def stop(self) -> None:
        if self.status.endswith("STOPPED"):
            return
        self.status = "TRAINING_SESSION_STATUS_STOPPED"
        with self.resources.lock:
            for name in (self.adapter, self.synced):
                if self.resources.model is not None and name in self.resources.model.peft_config:
                    self.resources.drop_adapter(name)
            self.params, self.optimizer = [], None
            self.resources.sessions.pop(self.session_id, None)
        shutil.rmtree(self.scratch, ignore_errors=True)

    def __enter__(self) -> "LocalSession":
        return self

    def __exit__(self, *_) -> None:
        self.stop()


# ---- resource --------------------------------------------------------------------------------------------------------
class LocalResources:
    """One base model on one device, shared by the sessions: the `ModelResourcesClient` surface of the SDK."""

    settings: dict[str, Any] = {}      # install() fills this; create() reads it

    def __init__(self, base_model: str, *, with_generator: bool, generator: str = "vllm", device: str | None = None,
                 checkpoint_dir: str | os.PathLike | None = None, max_batch_tokens: int = 32768, logit_chunk: int = 2048,
                 max_sessions: int = 5, seed: int = 0, sync_every: int = 1, gradient_checkpointing: bool = True,
                 engine_options: dict | None = None,
                 model=None, stop_ids: tuple[int, ...] = (), lora_targets: list[str] | None = None) -> None:
        self.base_model, self.seed, self.max_sessions = base_model, seed, max_sessions
        self.sync_every = sync_every          # publish only every n-th weights_sync: a stale generator on purpose
        self.model_resources_id = f"local-{uuid.uuid4().hex[:12]}"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16
        self.max_batch_tokens, self.logit_chunk = max_batch_tokens, logit_chunk
        self.lora_targets = lora_targets or LORA_TARGETS
        self.lock = threading.RLock()
        self.sessions: dict[str, LocalSession] = {}
        self.optimizer_log: list[dict] = []           # gradient norm before clipping; the cookbook does not record it
        self.status = READY
        self.with_generator = with_generator
        self.checkpoint_dir = pathlib.Path(checkpoint_dir or os.environ.get("PT_CHECKPOINTS") or tempfile.mkdtemp(prefix="pt_ckpt_"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.engine = None
        if with_generator and generator == "vllm":            # vLLM reserves its share of the GPU memory first
            self.model_path = _model_path(base_model)
            self.engine = VllmEngine(self, **(engine_options or {}))
        self._load_model(model, gradient_checkpointing)
        self.stop_ids = set(stop_ids)
        if with_generator and generator == "torch":
            self.engine = TorchEngine(self)
        _RESOURCES[self.model_resources_id] = self

    def _load_model(self, model, gradient_checkpointing: bool) -> None:
        if model is None:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(_model_path(self.base_model), dtype=self.dtype, attn_implementation="sdpa")
        self.base = model.to(self.device)
        self.base.requires_grad_(False)
        if gradient_checkpointing and self.device.type == "cuda":
            self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = None                     # the PEFT wrapper appears with the first adapter
        self.backbone, self.lm_head = self.base.model, self.base.lm_head

    def add_adapter(self, name: str, config) -> None:
        import peft

        if self.model is None:
            self.model = peft.get_peft_model(self.base, config, adapter_name=name)
        else:
            self.model.add_adapter(name, config)

    def drop_adapter(self, name: str) -> None:
        if len(self.model.peft_config) > 1:
            self.model.delete_adapter(name)
        else:                                 # without an adapter the PEFT wrapper cannot run: take it off
            self.base = self.model.unload()
            self.model = None
            self.backbone, self.lm_head = self.base.model, self.base.lm_head

    @contextlib.contextmanager
    def training(self, session: LocalSession):
        """Make the live adapter of `session` active in train mode, with the GPU to itself."""
        if session.status.endswith("STOPPED"):
            raise RuntimeError(f"session {session.session_id} is not active")
        with self.lock:
            self.model.set_adapter(session.adapter)
            self.model.train()
            yield

    @contextlib.contextmanager
    def sampling(self, session: LocalSession):
        with self.lock:
            self.model.set_adapter(session.synced)
            self.model.eval()
            yield

    # the SDK surface
    @classmethod
    def create(cls, *, base_model: str, lora_enabled: bool = True, optimizer_config=None, compute_config=None,
               api_key=None, base_url=None, ready_timeout=None, inactive_timeout=None) -> "LocalResources":
        if not lora_enabled or optimizer_config is not None:
            raise NotImplementedError("the local backend trains LoRA adapters with AdamW only")
        replicas = dict(compute_config or {}).get("num_generator_replicas", 1)
        start = time.monotonic()
        resource = cls(base_model, with_generator=replicas > 0, **cls.settings)
        print(f"[local] {resource.model_resources_id}: {base_model} on {resource.device}, "
              f"generator={'on' if resource.engine else 'off'}, ready in {time.monotonic() - start:.0f} s", flush=True)
        return resource

    @classmethod
    def attach(cls, *, model_resources_id: str, api_key=None, base_url=None) -> "_Attached":
        return _Attached(_RESOURCES[model_resources_id])

    def retrieve(self) -> SimpleNamespace:
        return SimpleNamespace(id=self.model_resources_id, status=self.status, base_model=self.base_model, lora_enabled=True,
                               compute_config=SimpleNamespace(num_generator_replicas=int(self.with_generator)))

    def create_session(self, *, display_name=None, metadata=None, resume_from_checkpoint_id=None, load_optimizer=None,
                       lora_config=None) -> LocalSession:
        with self.lock:
            if len(self.sessions) >= self.max_sessions:
                raise RuntimeError(f"resource {self.model_resources_id} holds {self.max_sessions} sessions already")
            session = LocalSession(self, lora_config, resume_from_checkpoint_id, load_optimizer)
            self.sessions[session.session_id] = session
        return session

    def detach(self) -> None:
        pass

    def stop(self, *, force: bool = False) -> None:
        if self.status == STOPPED:
            return
        for session in list(self.sessions.values()):
            session.stop()
        if self.engine is not None:
            self.engine.close()
        self.status = STOPPED
        self.base = self.model = self.backbone = self.lm_head = None
        _RESOURCES.pop(self.model_resources_id, None)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def __enter__(self) -> "LocalResources":
        return self

    def __exit__(self, *_) -> None:
        self.stop()


class _Attached:
    """A handle on a resource of somebody else: leaving the `with` block does not stop it."""

    def __init__(self, resource: LocalResources) -> None:
        self._resource = resource

    def __getattr__(self, name: str):
        return getattr(self._resource, name)

    def __enter__(self) -> "_Attached":
        return self

    def __exit__(self, *_) -> None:
        pass


class _LocalTogether:
    """`Together(...)` as `resolve_base_model` uses it: it reads the base model of an attached resource."""

    def __init__(self, **_) -> None:
        retrieve = lambda ref: _RESOURCES[ref].retrieve()  # noqa: E731
        self.post_training = SimpleNamespace(model_resources=SimpleNamespace(retrieve=retrieve))

    def __enter__(self) -> "_LocalTogether":
        return self

    def __exit__(self, *_) -> None:
        pass


def _model_path(name: str) -> str:
    if os.path.isdir(name):
        return name
    import pins

    return pins.model_path(name)


def install(**settings: Any) -> None:
    """Point the cookbook at this file. `settings` are keyword arguments of `LocalResources`."""
    from post_training_cookbook import multi_lora

    LocalResources.settings = settings
    multi_lora.ModelResourcesClient = LocalResources
    multi_lora.Together = _LocalTogether
