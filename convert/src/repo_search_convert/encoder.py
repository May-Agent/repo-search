"""The traced torch module: EmbeddingGemma 2 text encoder at one fixed shape.

Attention is the eager path — explicit matmul + mask + softmax + matmul — because the
fused SDPA op does not compile for the Neural Engine. RoPE cos/sin tables are
registered as constant buffers so they bake into the model. For lengths within
``config.sliding_window`` (512), the bidirectional sliding-window band is identically
zero and omitted. Output is mean-pooled over the attention mask before the bias-free
``embedding_projection``, amax pre-scaled, then L2-normalized.
"""

import torch

NEG = -1e4


class Encoder(torch.nn.Module):
    def __init__(self, lm, length: int, batch_size: int = 1):
        super().__init__()
        self.lm = lm
        cfg = lm.config
        if cfg.sliding_window < length:
            raise RuntimeError(
                f"sliding_window ({cfg.sliding_window}) < length ({length}); band mask required"
            )
        if lm.embedding_projection.bias is not None:
            raise RuntimeError(
                "embedding_projection has a bias; cannot commute past masked mean pooling"
            )
        pos = torch.arange(length).unsqueeze(0)
        dummy = torch.zeros(1, length, cfg.hidden_size)
        for t in set(cfg.layer_types):
            cos, sin = lm.rotary_emb(dummy, pos, t)
            self.register_buffer(f"cos_{t}", cos)
            self.register_buffer(f"sin_{t}", sin)

        self.length = length
        self.batch_size = batch_size

    def attention(self, i, a, h, mask, cos, sin):
        cfg, B, L = self.lm.config, self.batch_size, self.length
        nh, hd = cfg.num_attention_heads, a.head_dim
        nkv = cfg.per_layer_config[i].num_key_value_heads
        q = a.q_norm(a.q_proj(h).view(B, L, nh, hd).transpose(1, 2))
        k = a.k_norm(a.k_proj(h).view(B, L, nkv, hd).transpose(1, 2))
        v = a.v_norm(a.v_proj(h).view(B, L, nkv, hd).transpose(1, 2))
        cos, sin, half = cos.unsqueeze(1), sin.unsqueeze(1), hd // 2
        q = q * cos + torch.cat((-q[..., half:], q[..., :half]), -1) * sin
        k = k * cos + torch.cat((-k[..., half:], k[..., :half]), -1) * sin
        if nkv != nh:
            k = k[:, :, None].expand(B, nkv, nh // nkv, L, hd).reshape(B, nh, L, hd)
            v = v[:, :, None].expand(B, nkv, nh // nkv, L, hd).reshape(B, nh, L, hd)
        w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * a.scaling + mask, dim=-1)
        o = torch.matmul(w, v).transpose(1, 2).reshape(B, L, nh * hd)
        return a.o_proj(o)

    def forward(self, input_ids, attention_mask):
        lm, cfg, B, L = self.lm, self.lm.config, self.batch_size, self.length
        x = lm.embed_tokens(input_ids)
        p = lm.ple
        ple = p.per_layer_projection_norm(
            (p.per_layer_model_projection(x) * p.per_layer_model_projection_scale)
            .view(B, L, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input))
        pad = ((1.0 - attention_mask) * NEG).view(B, 1, 1, L)
        h = x
        for i, layer in enumerate(lm.layers):
            t = cfg.layer_types[i]
            r = h
            h = layer.post_attention_layernorm(self.attention(
                i, layer.self_attn, layer.input_layernorm(h), pad,
                getattr(self, f"cos_{t}"), getattr(self, f"sin_{t}")))
            h = r + h
            r = h
            h = r + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            b = layer.ple_block
            g = b.act_fn(b.per_layer_input_gate(h)) * ple[:, :, i, :]
            h = h + b.post_per_layer_input_norm(b.per_layer_projection(g))
            h = h * layer.layer_scalar
        h = lm.norm(h)
        m = attention_mask.unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1)
        pooled = lm.embedding_projection(pooled)
        pooled = pooled / pooled.abs().amax(-1, keepdim=True)
        return pooled / torch.sqrt((pooled * pooled).sum(-1, keepdim=True))
