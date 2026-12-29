"""Measure the structure of the upstream RT-1 TransformerNetwork in the released configuration (ours).

Configuration: configs/transformer_mixin.gin:10-21 (8 layers, layer_size 128, 8 heads, feed_forward_size 512,
dropout 0.1, vocab 256, token_embedding_size 512, 6 steps, TokenLearner) and the action spec of
trained_checkpoints/rt1main/policy_specs.pbtxt. Random initial weights: the checks need no checkpoint.

  params            parameters of each part (trainable and not trainable), and the number of FiLM layers inside the
                    EfficientNet
  tokens            tokens for each image, each action, each step and each window
  feature_map       EfficientNet-B3 output: the graph with an unknown input size (as RT-1 builds it) and a fixed 300x300 graph
  attention_mask    which token kinds may attend to which (transformer_network.py:193-212)
  action_invariance transformer output for two different action-token inputs (transformer_network.py:635 zeroes them)
  inference_loop    transformer passes in one inference call, and the loop logits against one single pass
  loss_scale        action_loss against the mean token cross-entropy (transformer_network.py:383-388)

Run in the RT-1 environment of install_env.sh, from the repository root:
  "$RT1_HOME/venv/bin/python" integrations/robotics_transformer/network_checks.py \
      integrations/robotics_transformer/results/network_checks.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ inside the upstream submodule
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tf_agents.specs import tensor_spec  # noqa: E402

from robotics_transformer import transformer_network  # noqa: E402
from robotics_transformer.film_efficientnet import film_conditioning_layer, film_efficientnet_encoder  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SPEC_FILE = REPO / "third_party" / "robotics_transformer" / "trained_checkpoints" / "rt1main" / "policy_specs.pbtxt"
sys.path.insert(0, str(REPO / "vla"))
from vla_lab import rt_action_tokens as rt  # noqa: E402

GIN = dict(num_layers=8, layer_size=128, num_heads=8, feed_forward_size=512, dropout_rate=0.1,
           vocab_size=256, token_embedding_size=512, time_sequence_length=6, use_token_learner=True)


def count(variables) -> int:
    return int(sum(int(np.prod(v.shape)) for v in variables))


def main() -> None:
    out_json = Path(sys.argv[1])
    tf.random.set_seed(0)
    rng = np.random.default_rng(0)
    res = {"tensorflow": tf.__version__, "config": GIN, "action_order": list(rt.RT1_ACTION_ORDER)}
    t0 = time.perf_counter()
    specs = tensor_spec.from_pbtxt_file(str(SPEC_FILE))["collect_data_spec"]
    obs_spec = {k: specs.observation[k] for k in ("image", "natural_language_embedding")}
    action_spec = specs.action
    net = transformer_network.TransformerNetwork(input_tensor_spec=obs_spec, output_tensor_spec=action_spec,
                                                 crop_size=236, action_order=list(rt.RT1_ACTION_ORDER), **GIN)
    net.create_variables()
    res["build_seconds"] = round(time.perf_counter() - t0, 1)

    enc = net._image_tokenizer._tokenizer  # pylint: disable=protected-access
    film = [layer for layer in enc.net.layers if isinstance(layer, film_conditioning_layer.FilmConditioning)]
    res["params"] = {
        "all_variables": count(net.variables),
        "trainable": count(net.trainable_variables),
        "non_trainable": count(net.non_trainable_variables),
        "image_tokenizer_trainable": count(net._image_tokenizer.trainable_variables),
        "efficientnet_with_inner_film_trainable": count(enc.net.trainable_variables),
        "inner_film_layers": len(film),
        "inner_film_trainable": count([v for layer in film for v in layer.trainable_variables]),
        "conv1x1_trainable": count(enc.conv1x1.trainable_variables),
        "final_film_trainable": count(enc.film_layer.trainable_variables),
        "token_learner_trainable": count(net._image_tokenizer._token_learner.trainable_variables),
        "transformer_trainable": count(net._transformer.trainable_variables),
        "action_token_emb_trainable": count(net._action_token_emb.trainable_variables),
    }
    n_img, n_act, n_step = net._tokens_per_context_image, net._tokens_per_action, net._single_time_step_num_tokens
    res["tokens"] = {"tokens_per_context_image": n_img, "tokens_per_action": n_act, "tokens_per_step": n_step,
                     "tokens_per_window": net._all_num_tokens,
                     "state_spec": {k: list(v.shape) for k, v in net.state_spec.items()}}

    img = tf.random.uniform((1, 256, 320, 3))
    ctx = tf.random.uniform((1, 512), -1.0, 1.0)
    fixed = film_efficientnet_encoder.EfficientNet(1.2, 1.4, 300, 0.3, model_name="efficientnetb3_fixed",
                                                   include_top=False, weights=None, input_shape=(300, 300, 3))
    dynamic = film_efficientnet_encoder.EfficientNet(1.2, 1.4, 300, 0.3, model_name="efficientnetb3_dynamic",
                                                     include_top=False, weights=None)
    res["feature_map"] = {
        "rt1_encoder_output_for_256x320_input": list(enc(img, context=ctx, training=False).shape),
        "fixed_300x300_graph_output_shape": list(fixed.output_shape),
        "unknown_size_graph_output_on_300x300": list(dynamic(tf.zeros((1, 300, 300, 3)), training=False).shape),
    }

    m = net._default_attention_mask.numpy().astype(int)
    kind = np.array(["img" if (i % n_step) < n_img else "act" for i in range(m.shape[0])])
    step = np.arange(m.shape[0]) // n_step

    def allowed(q_kind, k_kind, rel) -> int:
        return int(sum(m[i, j] for i in np.where(kind == q_kind)[0] for j in np.where(kind == k_kind)[0]
                       if rel(step[i], step[j])))

    res["attention_mask"] = {
        "shape": list(m.shape),
        "upper_triangle_ones": int(np.triu(m, 1).sum()),
        "act_to_act_ones": allowed("act", "act", lambda a, b: True),
        "act_to_img_same_or_earlier_step_ones": allowed("act", "img", lambda a, b: b <= a),
        "act_to_img_same_or_earlier_step_pairs": int(sum(n_img * (s + 1) for s in step[kind == "act"])),
        "img_to_act_earlier_step_ones": allowed("img", "act", lambda a, b: b < a),
        "img_to_act_earlier_step_pairs": int(sum(n_act * s for s in step[kind == "img"])),
    }

    b, t = 2, GIN["time_sequence_length"]
    obs_train = {"image": tf.constant(rng.integers(0, 256, size=(b, t, 256, 320, 3)), tf.uint8),
                 "natural_language_embedding": tf.constant(rng.uniform(-1, 1, size=(b, t, 512)), tf.float32)}
    state_train = tensor_spec.sample_spec_nest(net.state_spec, outer_dims=[b])
    ctx_tokens, _ = net._tokenize_images(obs_train, state_train, training=False)
    mask = net._default_attention_mask
    a1 = tf.constant(rng.integers(0, 256, size=(b, t, n_act)), tf.int32)
    a2 = tf.constant(rng.integers(0, 256, size=(b, t, n_act)), tf.int32)
    o1 = net._transformer_call(ctx_tokens, a1, batch_size=b, training=False, attention_mask=mask)
    o2 = net._transformer_call(ctx_tokens, a2, batch_size=b, training=False, attention_mask=mask)
    original = net._assemble_input_token_sequence

    def without_zeroing(context_image_tokens, action_tokens, batch_size):
        emb = net._action_token_emb(tf.one_hot(action_tokens, net._vocab_size))
        seq = tf.concat([context_image_tokens, tf.expand_dims(emb, axis=-2)], axis=2)
        return tf.reshape(seq, [batch_size, -1, net._token_embedding_size])

    net._assemble_input_token_sequence = without_zeroing
    p1 = net._transformer_call(ctx_tokens, a1, batch_size=b, training=False, attention_mask=mask)
    p2 = net._transformer_call(ctx_tokens, a2, batch_size=b, training=False, attention_mask=mask)
    net._assemble_input_token_sequence = original
    res["action_invariance"] = {"max_abs_output_diff_as_released": float(tf.reduce_max(tf.abs(o1 - o2))),
                                "max_abs_output_diff_without_line_635": float(tf.reduce_max(tf.abs(p1 - p2)))}

    calls = {"n": 0}
    real_call = net._transformer_call

    def counting_call(*args, **kwargs):
        calls["n"] += 1
        return real_call(*args, **kwargs)

    obs_inf = {"image": tf.constant(rng.integers(0, 256, size=(1, 256, 320, 3)), tf.uint8),
               "natural_language_embedding": tf.constant(rng.uniform(-1, 1, size=(1, 512)), tf.float32)}
    state = tf.nest.map_structure(lambda s: tf.zeros([1] + list(s.shape), s.dtype), net.state_spec)
    net._transformer_call = counting_call
    _, new_state = net(obs_inf, step_type=None, network_state=state, training=False)
    net._transformer_call = real_call
    loop_logits = net.get_aux_info()["action_predictions_logits"]
    single = real_call(new_state["context_image_tokens"], tf.zeros([1, t, n_act], tf.int32), batch_size=1,
                       training=False, attention_mask=mask)
    single_logits = single[:, n_img - 1:n_img - 1 + n_act, :]
    res["inference_loop"] = {
        "transformer_calls_per_inference_call": calls["n"],
        "loop_logits_shape": list(loop_logits.shape),
        "max_abs_diff_loop_vs_single_pass_logits": float(tf.reduce_max(tf.abs(loop_logits - single_logits))),
    }

    acts = {}
    for k, s in action_spec.items():
        if s.dtype == tf.int32:
            acts[k] = tf.one_hot(rng.integers(0, s.shape[0], size=(b, t)), s.shape[0], dtype=tf.int32)
        else:
            lo, hi = float(np.asarray(s.minimum)), float(np.asarray(s.maximum))
            acts[k] = tf.constant(rng.uniform(lo, hi, size=(b, t, s.shape[0])), tf.float32)
    net.set_actions(acts)
    net(obs_train, step_type=None, network_state=state_train, training=False)
    loss = net.get_actor_loss()
    labels = net._action_tokenizer.tokenize(acts)
    out = net._transformer_call(ctx_tokens, labels, batch_size=b, training=False, attention_mask=mask)
    logits = tf.reshape(tf.gather(out, net._action_tokens_mask - 1, axis=1), [b, t, n_act, -1])
    ce = tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    ratio = tf.reduce_mean(ce, axis=-1) / loss
    net.set_actions(None)
    res["loss_scale"] = {"loss_shape": list(loss.shape), "expected_ratio_b_t_tokens_per_step": b * t * n_step,
                         "measured_ratio_min": float(tf.reduce_min(ratio)), "measured_ratio_max": float(tf.reduce_max(ratio)),
                         "mean_token_cross_entropy_random_init": float(tf.reduce_mean(ce)), "log_vocab": float(np.log(256))}
    res["total_seconds"] = round(time.perf_counter() - t0, 1)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("params", "tokens", "attention_mask", "action_invariance", "inference_loop",
                                          "loss_scale")}))


if __name__ == "__main__":
    main()
