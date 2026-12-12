"""Build the off-macOS fp16 ONNX archive directly from the pinned HuggingFace weights.

Constructs a text-only fp16 graph with:
- only `input_ids` and `attention_mask` inputs and one `sentence_embedding` output
  (no dead multimodal inputs, no unused `last_hidden_state` output, zero Memcpy nodes),
- zero-copy 5D broadcast GQA (`[B, nkv, groups, L, hd]` x `[B, nkv, 1, hd, L]`),
- 48 fused `SkipSimplifiedLayerNormalization` nodes (including fusing each layer's
  PLE residual with the next layer's input norm via RMSNorm's positive-scale invariance),
- 2D half-dim `RotaryEmbedding` and `FastGelu` with standard `Transpose` + `MatMul`
  (auto-fused to `FusedMatMul` by ORT Level3 while keeping non-CUDA EPs compatible),
- no all-zero sliding-window band mask (`sliding_window >= max_tokens`), and
- post-pool FP32 `embedding_projection` and L2 normalization.

Verifies the exported graph against the stock PyTorch fp32 reference on the fixed
sample across every bucket, then packages it deterministically as `tar.zst`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from transformers import AutoTokenizer
from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
    EmbeddingGemma2Model,
)

from .fetch import fetch_weights, sha256_file
from .package import write_archive
from .samples import fixed_samples
from .spec import EMBEDDING_DIM, ONNX_BUCKETS, ONNX_MIN_COSINE, SHORT_REVISION

NEG_MASK = -1e4
GRAPH_NAME = "model_fp16.onnx"


def build_graph(lm) -> onnx.ModelProto:
    """Build the clean text-only fp16 ONNX graph from `EmbeddingGemma2TextModel`."""
    cfg = lm.config
    max_tokens = ONNX_BUCKETS[-1]
    if cfg.sliding_window < max_tokens:
        raise RuntimeError(
            f"sliding_window {cfg.sliding_window} < max_tokens {max_tokens}; band mask required"
        )
    if cfg.hidden_size != 512 or lm.embedding_projection.out_features != EMBEDDING_DIM:
        raise RuntimeError(
            f"unexpected model dimensions: hidden={cfg.hidden_size}, "
            f"proj={lm.embedding_projection.out_features}"
        )

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    init_names: set[str] = set()

    def add_init(name: str, arr: np.ndarray) -> str:
        if name in init_names:
            raise RuntimeError(f"duplicate initializer {name}")
        init_names.add(name)
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    def node(
        op: str,
        inputs: list[str],
        outputs: list[str],
        name: str,
        domain: str = "",
        **attrs,
    ) -> None:
        nodes.append(helper.make_node(op, inputs, outputs, name=name, domain=domain, **attrs))

    def matmul_linear(x: str, weight_t: np.ndarray, prefix: str) -> str:
        w = add_init(f"{prefix}.weight_t", weight_t.astype(np.float16))
        out = f"{prefix}.out"
        node("MatMul", [x, w], [out], name=f"{prefix}.matmul")
        return out

    def rms_scale(mod, dim: int) -> np.ndarray:
        if mod.with_scale:
            return mod.weight.detach().float().numpy().astype(np.float16)
        return np.ones((dim,), dtype=np.float16)

    input_ids = helper.make_tensor_value_info(
        "input_ids", TensorProto.INT64, ["batch_size", "sequence_length"]
    )
    attention_mask = helper.make_tensor_value_info(
        "attention_mask", TensorProto.INT64, ["batch_size", "sequence_length"]
    )
    sentence_embedding = helper.make_tensor_value_info(
        "sentence_embedding", TensorProto.FLOAT, ["batch_size", EMBEDDING_DIM]
    )

    # Attention masks: FP32 for pooling, FP16 [B, 1, 1, 1, L] for 5D GQA scores.
    node("Cast", ["attention_mask"], ["mask_f32"], name="mask_cast_f32", to=TensorProto.FLOAT)
    node("Cast", ["attention_mask"], ["mask_f16"], name="mask_cast_f16", to=TensorProto.FLOAT16)
    one_f16 = add_init("c_one_f16", np.array(1.0, dtype=np.float16))
    neg_f16 = add_init("c_neg_f16", np.array(NEG_MASK, dtype=np.float16))
    axes_123 = add_init("c_axes_123", np.array([1, 2, 3], dtype=np.int64))
    node("Sub", [one_f16, "mask_f16"], ["inv_mask_f16"], name="inv_mask")
    node("Mul", ["inv_mask_f16", neg_f16], ["pad_1d"], name="pad_scale")
    node("Unsqueeze", ["pad_1d", axes_123], ["pad_mask"], name="pad_unsqueeze")

    # Precomputed 2D half-dim RoPE tables [max_tokens, hd // 2] per layer type.
    pos_zero = add_init("c_rope_pos0", np.array([0], dtype=np.int64))
    pos = torch.arange(max_tokens).unsqueeze(0)
    dummy = torch.zeros(1, max_tokens, cfg.hidden_size)
    rope_2d: dict[str, tuple[str, str]] = {}
    for layer_type in sorted(set(cfg.layer_types)):
        with torch.no_grad():
            cos, sin = lm.rotary_emb(dummy, pos, layer_type)
        cos_np = cos[0].float().numpy()
        sin_np = sin[0].float().numpy()
        half = cos_np.shape[-1] // 2
        rope_2d[layer_type] = (
            add_init(f"rope2d.{layer_type}.cos", cos_np[:, :half].astype(np.float16)),
            add_init(f"rope2d.{layer_type}.sin", sin_np[:, :half].astype(np.float16)),
        )

    # Pre-scaled word embeddings (embed_tokens.weight * embed_scale in FP32 -> FP16).
    emb_w = (
        lm.embed_tokens.weight.detach().float().numpy()
        * float(lm.embed_tokens.scalar_embed_scale)
    ).astype(np.float16)
    emb_w_name = add_init("embed_tokens.weight", emb_w)
    node("Gather", [emb_w_name, "input_ids"], ["x_emb"], name="embed_gather", axis=0)

    # Projection-only PLE: single GEMM with pre-scaled weights, then RMSNorm and split per layer.
    p = lm.ple
    ple_w_t = (
        p.per_layer_model_projection.weight.detach().float().numpy().T
        * float(p.per_layer_model_projection_scale)
    )
    ple_proj = matmul_linear("x_emb", ple_w_t, "ple.proj")
    ple_shape = add_init(
        "ple.reshape_shape",
        np.array([0, 0, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input], dtype=np.int64),
    )
    node("Reshape", [ple_proj, ple_shape], ["ple.4d"], name="ple.reshape")
    ple_s = add_init(
        "ple.norm.scale",
        rms_scale(p.per_layer_projection_norm, cfg.hidden_size_per_layer_input),
    )
    node(
        "SimplifiedLayerNormalization",
        ["ple.4d", ple_s],
        ["ple.norm.out"],
        name="ple.norm",
        axis=-1,
        epsilon=float(p.per_layer_projection_norm.eps),
    )
    ple_slices = [f"ple.layer.{i}.4d" for i in range(cfg.num_hidden_layers)]
    node(
        "Split",
        ["ple.norm.out"],
        ple_slices,
        name="ple.split",
        axis=2,
        num_outputs=cfg.num_hidden_layers,
    )
    axis_2 = add_init("c_axis_2", np.array([2], dtype=np.int64))
    ple_layers = []
    for i in range(cfg.num_hidden_layers):
        out = f"ple.layer.{i}"
        node("Squeeze", [ple_slices[i], axis_2], [out], name=f"ple.layer.{i}.squeeze")
        ple_layers.append(out)

    # Layer 0 input norm.
    h = "x_emb"
    in0_s = add_init("L0.in_norm.scale", rms_scale(lm.layers[0].input_layernorm, cfg.hidden_size))
    node(
        "SimplifiedLayerNormalization",
        [h, in0_s],
        ["L0.in_norm.out"],
        name="L0.in_norm",
        axis=-1,
        epsilon=float(lm.layers[0].input_layernorm.eps),
    )
    h_in_cur = "L0.in_norm.out"

    nh = cfg.num_attention_heads
    num_layers = cfg.num_hidden_layers
    for i, layer in enumerate(lm.layers):
        lp = f"L{i}"
        layer_type = cfg.layer_types[i]
        a = layer.self_attn
        hd = a.head_dim
        nkv = cfg.per_layer_config[i].num_key_value_heads
        groups = nh // nkv
        if a.scaling != 1.0:
            raise RuntimeError(f"layer {i}: unexpected attention scaling {a.scaling}")
        c2, s2 = rope_2d[layer_type]

        # Separate Q, K, V projections (no Split copies).
        q_out = matmul_linear(h_in_cur, a.q_proj.weight.detach().float().numpy().T, f"{lp}.attn.q")
        k_out = matmul_linear(h_in_cur, a.k_proj.weight.detach().float().numpy().T, f"{lp}.attn.k")
        v_out = matmul_linear(h_in_cur, a.v_proj.weight.detach().float().numpy().T, f"{lp}.attn.v")

        q4_sh = add_init(f"{lp}.attn.q4_sh", np.array([0, 0, nh, hd], dtype=np.int64))
        kv4_sh = add_init(f"{lp}.attn.kv4_sh", np.array([0, 0, nkv, hd], dtype=np.int64))
        qs = add_init(f"{lp}.attn.q_norm.scale", rms_scale(a.q_norm, hd))
        ks = add_init(f"{lp}.attn.k_norm.scale", rms_scale(a.k_norm, hd))
        vs = add_init(f"{lp}.attn.v_norm.scale", rms_scale(a.v_norm, hd))

        # Q/K/V RMSNorm before transpose for contiguous last-dim access.
        node("Reshape", [q_out, q4_sh], [f"{lp}.attn.q4"], name=f"{lp}.attn.q_r4")
        node(
            "SimplifiedLayerNormalization",
            [f"{lp}.attn.q4", qs],
            [f"{lp}.attn.q4n"],
            name=f"{lp}.attn.q_norm",
            axis=-1,
            epsilon=float(a.q_norm.eps),
        )
        node("Transpose", [f"{lp}.attn.q4n"], [f"{lp}.attn.qt"], name=f"{lp}.attn.q_tr", perm=[0, 2, 1, 3])
        node(
            "RotaryEmbedding",
            [f"{lp}.attn.qt", pos_zero, c2, s2],
            [f"{lp}.attn.qr"],
            name=f"{lp}.attn.q_rope",
            domain="com.microsoft",
            interleaved=0,
            num_heads=nh,
        )

        node("Reshape", [k_out, kv4_sh], [f"{lp}.attn.k4"], name=f"{lp}.attn.k_r4")
        node(
            "SimplifiedLayerNormalization",
            [f"{lp}.attn.k4", ks],
            [f"{lp}.attn.k4n"],
            name=f"{lp}.attn.k_norm",
            axis=-1,
            epsilon=float(a.k_norm.eps),
        )
        node("Transpose", [f"{lp}.attn.k4n"], [f"{lp}.attn.kt"], name=f"{lp}.attn.k_tr", perm=[0, 2, 1, 3])
        node(
            "RotaryEmbedding",
            [f"{lp}.attn.kt", pos_zero, c2, s2],
            [f"{lp}.attn.kr"],
            name=f"{lp}.attn.k_rope",
            domain="com.microsoft",
            interleaved=0,
            num_heads=nkv,
        )

        node("Reshape", [v_out, kv4_sh], [f"{lp}.attn.v4"], name=f"{lp}.attn.v_r4")
        node(
            "SimplifiedLayerNormalization",
            [f"{lp}.attn.v4", vs],
            [f"{lp}.attn.v4n"],
            name=f"{lp}.attn.v_norm",
            axis=-1,
            epsilon=float(a.v_norm.eps),
        )
        node("Transpose", [f"{lp}.attn.v4n"], [f"{lp}.attn.vt"], name=f"{lp}.attn.v_tr", perm=[0, 2, 1, 3])

        # Zero-copy 5D broadcast GQA: Q [B, nkv, g, L, hd], K/V [B, nkv, 1, L, hd].
        # Standard Transpose + MatMul is auto-fused to FusedMatMul by ORT Level3 on CUDA/CPU.
        q5_sh = add_init(f"{lp}.attn.q5_sh", np.array([0, nkv, groups, -1, hd], dtype=np.int64))
        node("Reshape", [f"{lp}.attn.qr", q5_sh], [f"{lp}.attn.q5"], name=f"{lp}.attn.q_r5")
        node("Unsqueeze", [f"{lp}.attn.kr", axis_2], [f"{lp}.attn.k5"], name=f"{lp}.attn.k_u5")
        node("Unsqueeze", [f"{lp}.attn.vt", axis_2], [f"{lp}.attn.v5"], name=f"{lp}.attn.v_u5")
        node("Transpose", [f"{lp}.attn.k5"], [f"{lp}.attn.k5t"], name=f"{lp}.attn.k5_tr", perm=[0, 1, 2, 4, 3])
        node("MatMul", [f"{lp}.attn.q5", f"{lp}.attn.k5t"], [f"{lp}.attn.scores"], name=f"{lp}.attn.qk")
        node("Add", [f"{lp}.attn.scores", "pad_mask"], [f"{lp}.attn.masked"], name=f"{lp}.attn.mask")
        node("Softmax", [f"{lp}.attn.masked"], [f"{lp}.attn.probs"], name=f"{lp}.attn.softmax", axis=-1)
        node("MatMul", [f"{lp}.attn.probs", f"{lp}.attn.v5"], [f"{lp}.attn.ctx5"], name=f"{lp}.attn.pv")
        ctx4_sh = add_init(f"{lp}.attn.ctx4_sh", np.array([0, nh, -1, hd], dtype=np.int64))
        node("Reshape", [f"{lp}.attn.ctx5", ctx4_sh], [f"{lp}.attn.ctx4"], name=f"{lp}.attn.ctx_r4")
        node("Transpose", [f"{lp}.attn.ctx4"], [f"{lp}.attn.ctx_t"], name=f"{lp}.attn.ctx_tr", perm=[0, 2, 1, 3])
        o_sh = add_init(f"{lp}.attn.o_sh", np.array([0, 0, nh * hd], dtype=np.int64))
        node("Reshape", [f"{lp}.attn.ctx_t", o_sh], [f"{lp}.attn.ctx3"], name=f"{lp}.attn.ctx_r3")
        attn_o = matmul_linear(f"{lp}.attn.ctx3", a.o_proj.weight.detach().float().numpy().T, f"{lp}.attn.o")
        pan = add_init(
            f"{lp}.post_attn_norm.scale",
            rms_scale(layer.post_attention_layernorm, cfg.hidden_size),
        )
        node(
            "SimplifiedLayerNormalization",
            [attn_o, pan],
            [f"{lp}.post_attn_norm.out"],
            name=f"{lp}.post_attn_norm",
            axis=-1,
            epsilon=float(layer.post_attention_layernorm.eps),
        )

        # Fused SkipSimplifiedLayerNormalization: res1 + pre_feedforward_layernorm.
        pfn = add_init(
            f"{lp}.pre_ffn_norm.scale",
            rms_scale(layer.pre_feedforward_layernorm, cfg.hidden_size),
        )
        node(
            "SkipSimplifiedLayerNormalization",
            [h, f"{lp}.post_attn_norm.out", pfn],
            [f"{lp}.pre_ffn_norm.out", "", "", f"{lp}.h1"],
            name=f"{lp}.res1_skip_sln",
            domain="com.microsoft",
            epsilon=float(layer.pre_feedforward_layernorm.eps),
        )

        # GeGLU MLP with separate gate/up MatMuls and FastGelu.
        gate_o = matmul_linear(
            f"{lp}.pre_ffn_norm.out",
            layer.mlp.gate_proj.weight.detach().float().numpy().T,
            f"{lp}.mlp.gate",
        )
        up_o = matmul_linear(
            f"{lp}.pre_ffn_norm.out",
            layer.mlp.up_proj.weight.detach().float().numpy().T,
            f"{lp}.mlp.up",
        )
        node("FastGelu", [gate_o], [f"{lp}.mlp.act"], name=f"{lp}.mlp.gelu", domain="com.microsoft")
        node("Mul", [f"{lp}.mlp.act", up_o], [f"{lp}.mlp.gated"], name=f"{lp}.mlp.mul")
        mlp_o = matmul_linear(
            f"{lp}.mlp.gated",
            layer.mlp.down_proj.weight.detach().float().numpy().T,
            f"{lp}.mlp.down",
        )
        pffn = add_init(
            f"{lp}.post_ffn_norm.scale",
            rms_scale(layer.post_feedforward_layernorm, cfg.hidden_size),
        )
        node(
            "SimplifiedLayerNormalization",
            [mlp_o, pffn],
            [f"{lp}.post_ffn_norm.out"],
            name=f"{lp}.post_ffn_norm",
            axis=-1,
            epsilon=float(layer.post_feedforward_layernorm.eps),
        )
        node("Add", [f"{lp}.h1", f"{lp}.post_ffn_norm.out"], [f"{lp}.h2"], name=f"{lp}.res2")

        # PLE block.
        b = layer.ple_block
        ple_g = matmul_linear(
            f"{lp}.h2",
            b.per_layer_input_gate.weight.detach().float().numpy().T,
            f"{lp}.ple.gate",
        )
        node("FastGelu", [ple_g], [f"{lp}.ple.act"], name=f"{lp}.ple.gelu", domain="com.microsoft")
        node("Mul", [f"{lp}.ple.act", ple_layers[i]], [f"{lp}.ple.gated"], name=f"{lp}.ple.mul")
        ple_o = matmul_linear(
            f"{lp}.ple.gated",
            b.per_layer_projection.weight.detach().float().numpy().T,
            f"{lp}.ple.proj",
        )
        ppn = add_init(
            f"{lp}.ple.norm.scale",
            rms_scale(b.post_per_layer_input_norm, cfg.hidden_size),
        )
        node(
            "SimplifiedLayerNormalization",
            [ple_o, ppn],
            [f"{lp}.ple.norm.out"],
            name=f"{lp}.ple.norm",
            axis=-1,
            epsilon=float(b.post_per_layer_input_norm.eps),
        )

        # Fuse PLE residual with the next norm via RMSNorm(c * x) == RMSNorm(x) for c > 0.
        ls = float(layer.layer_scalar.detach().float().item())
        if i + 1 < num_layers:
            next_mod = lm.layers[i + 1].input_layernorm
            next_name = f"L{i + 1}.in_norm"
        else:
            next_mod = lm.norm
            next_name = "final_norm"
        next_s = add_init(f"{next_name}.scale", rms_scale(next_mod, cfg.hidden_size))
        if ls > 0.0:
            if i + 1 < num_layers:
                node(
                    "SkipSimplifiedLayerNormalization",
                    [f"{lp}.h2", f"{lp}.ple.norm.out", next_s],
                    [f"{next_name}.out", "", "", f"{lp}.h3"],
                    name=f"{lp}.res3_skip_sln",
                    domain="com.microsoft",
                    epsilon=float(next_mod.eps),
                )
                if ls != 1.0:
                    ls_c = add_init(f"{lp}.layer_scalar", np.array(ls, dtype=np.float16))
                    node("Mul", [f"{lp}.h3", ls_c], [f"{lp}.h_out"], name=f"{lp}.scale")
                    h = f"{lp}.h_out"
                else:
                    h = f"{lp}.h3"
                h_in_cur = f"{next_name}.out"
            else:
                node(
                    "SkipSimplifiedLayerNormalization",
                    [f"{lp}.h2", f"{lp}.ple.norm.out", next_s],
                    ["h_final"],
                    name=f"{lp}.res3_final_sln",
                    domain="com.microsoft",
                    epsilon=float(next_mod.eps),
                )
        else:
            node("Add", [f"{lp}.h2", f"{lp}.ple.norm.out"], [f"{lp}.h3"], name=f"{lp}.res3")
            ls_c = add_init(f"{lp}.layer_scalar", np.array(ls, dtype=np.float16))
            node("Mul", [f"{lp}.h3", ls_c], [f"{lp}.h_out"], name=f"{lp}.scale")
            h = f"{lp}.h_out"
            out_name = f"{next_name}.out" if i + 1 < num_layers else "h_final"
            node(
                "SimplifiedLayerNormalization",
                [h, next_s],
                [out_name],
                name=next_name,
                axis=-1,
                epsilon=float(next_mod.eps),
            )
            h_in_cur = out_name

    # Post-pool FP32 masked mean pooling -> embedding_projection -> L2 normalization.
    node("Cast", ["h_final"], ["h_final_f32"], name="final_cast_f32", to=TensorProto.FLOAT)
    axis_m1 = add_init("c_axis_m1", np.array([-1], dtype=np.int64))
    axis_1 = add_init("c_axis_1", np.array([1], dtype=np.int64))
    node("Unsqueeze", ["mask_f32", axis_m1], ["mask_3d_f32"], name="mask_unsq_3d")
    node("Mul", ["h_final_f32", "mask_3d_f32"], ["h_masked_f32"], name="pool_mul")
    node("ReduceSum", ["h_masked_f32", axis_1], ["h_sum_f32"], name="pool_sum", keepdims=0)
    node("ReduceSum", ["mask_3d_f32", axis_1], ["m_sum_f32"], name="mask_sum", keepdims=0)
    eps_pool = add_init("c_eps_pool", np.array(1e-9, dtype=np.float32))
    node("Max", ["m_sum_f32", eps_pool], ["m_denom_f32"], name="mask_clamp")
    node("Div", ["h_sum_f32", "m_denom_f32"], ["pooled_512_f32"], name="pool_div")

    proj_w_t = lm.embedding_projection.weight.detach().float().numpy().T.astype(np.float32)
    proj_w_name = add_init("embedding_projection.weight_t", proj_w_t)
    node("MatMul", ["pooled_512_f32", proj_w_name], ["projected_768_f32"], name="embedding_proj")
    if lm.embedding_projection.bias is not None:
        proj_b = add_init(
            "embedding_projection.bias",
            lm.embedding_projection.bias.detach().float().numpy().astype(np.float32),
        )
        node("Add", ["projected_768_f32", proj_b], ["projected_768_bias"], name="embedding_proj_bias")
        proj_out = "projected_768_bias"
    else:
        proj_out = "projected_768_f32"

    node("Mul", [proj_out, proj_out], ["proj_sq"], name="l2_sq")
    node("ReduceSum", ["proj_sq", axis_m1], ["proj_ss"], name="l2_sum", keepdims=1)
    eps_l2 = add_init("c_eps_l2", np.array(1e-12, dtype=np.float32))
    node("Max", ["proj_ss", eps_l2], ["proj_ss_safe"], name="l2_clamp")
    node("Sqrt", ["proj_ss_safe"], ["proj_norm"], name="l2_sqrt")
    node("Div", [proj_out, "proj_norm"], ["sentence_embedding"], name="l2_div")

    graph = helper.make_graph(
        nodes,
        "embeddinggemma2_text",
        [input_ids, attention_mask],
        [sentence_embedding],
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def _verify(graph_path: Path, lm, tok) -> float:
    """Lowest cosine between the exported ONNX graph (CPU EP) and the PyTorch
    fp32 reference across every bucket of the fixed sample."""
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(graph_path), options, providers=["CPUExecutionProvider"])
    samples = fixed_samples(tok, ONNX_BUCKETS)
    worst = 1.0
    for bucket, docs in samples.items():
        ids = np.concatenate([d["input_ids"].numpy() for d in docs]).astype(np.int64)
        mask = np.concatenate([d["attention_mask"].numpy() for d in docs]).astype(np.int64)
        with torch.no_grad():
            hs = lm(
                input_ids=torch.from_numpy(ids),
                attention_mask=torch.from_numpy(mask),
            ).last_hidden_state
            m = torch.from_numpy(mask).unsqueeze(-1).float()
            ref = F.normalize((hs * m).sum(1) / m.sum(1), dim=-1).numpy().astype(np.float64)
        out = session.run(
            ["sentence_embedding"], {"input_ids": ids, "attention_mask": mask}
        )[0].astype(np.float64)
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        cos = (ref * out).sum(axis=1)
        print(f"bucket {bucket}: min cosine {cos.min():.9f}", flush=True)
        worst = min(worst, float(cos.min()))
    if worst < ONNX_MIN_COSINE:
        raise RuntimeError(f"exported graph diverges: min cosine {worst} < {ONNX_MIN_COSINE}")
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(prog="repo-search-convert-onnx")
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    hf_dir = fetch_weights(work_dir)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    full = EmbeddingGemma2Model.from_pretrained(
        hf_dir, attn_implementation="eager", dtype=torch.float32
    )
    lm = full.language_model.eval()
    del full
    gc.collect()

    model = build_graph(lm)
    out_dir = work_dir / "onnx"
    out_dir.mkdir(exist_ok=True)
    graph = out_dir / GRAPH_NAME
    data = out_dir / f"{GRAPH_NAME}_data"
    data.unlink(missing_ok=True)
    onnx.save(
        model,
        str(graph),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data.name,
        size_threshold=1024,
    )
    del model
    worst = _verify(graph, lm, tok)
    del lm
    gc.collect()

    manifest = {
        "model_id": f"onnx-{sha256_file(graph)}",
        "model": GRAPH_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "buckets": list(ONNX_BUCKETS),
    }
    staging = work_dir / "eg2-onnx-fp16.tar.zst"
    digest = write_archive(
        staging,
        [
            ("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()),
            ("tokenizer.json", hf_dir / "tokenizer.json"),
            (graph.name, graph),
            (data.name, data),
        ],
    )
    out = work_dir / f"eg2-onnx-fp16-{SHORT_REVISION}-{digest[:8]}.tar.zst"
    staging.rename(out)
    staging.with_suffix(staging.suffix + ".sha256").unlink()
    out.with_suffix(out.suffix + ".sha256").write_text(f"{digest}  {out.name}\n")
    print(
        f"archive {out.name} size={out.stat().st_size} sha256={digest} "
        f"model_id={manifest['model_id']} min_cosine={worst:.9f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
