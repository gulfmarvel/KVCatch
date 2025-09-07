import torch, types
from transformers.models.llama.modeling_llama import LlamaAttention
import os
from ..kvuniversal import KVUniversal
from ..features import recency_map, entropy_gap, gradnorm_proxy_from_logits, gradnorm_proxy_from_hidden


def _maybe_window_kv_heads(past_key_value, stream_window: int, stream_ratio: float):
    """Window a fraction of KV heads (legacy tuple path) for LLaMA: keep last W tokens.
    past_key_value: tuple(k, v), each [B, H, T, D]
    """
    if past_key_value is None or not isinstance(past_key_value, (tuple, list)):
        return past_key_value
    k, v = past_key_value
    if k is None or v is None or k.dim() != 4 or v.dim() != 4:
        return past_key_value
    B, H, T, D = k.shape
    if stream_window <= 0 or stream_ratio <= 0.0 or H < 2:
        return past_key_value
    W = min(T, int(stream_window))
    S = max(1, int(round(H * float(stream_ratio))))
    if T <= W or S <= 0:
        return past_key_value
    R = H - S
    stream_idx = torch.arange(H - S, H, device=k.device)
    retr_idx = torch.arange(0, H - S, device=k.device)
    k_stream = k.index_select(1, stream_idx)[..., -W:, :]
    v_stream = v.index_select(1, stream_idx)[..., -W:, :]
    if R > 0:
        k_retr = k.index_select(1, retr_idx)
        v_retr = v.index_select(1, retr_idx)
        k_new = torch.cat([k_retr, k_stream], dim=1)
        v_new = torch.cat([v_retr, v_stream], dim=1)
    else:
        k_new, v_new = k_stream, v_stream
    return (k_new, v_new)


def patch_llama_attention(model, dim_z: int = 256, konly_ratio: float = None):
    device = next(model.parameters()).device
    kvu = KVUniversal(dim_z=dim_z, dim_y=model.config.hidden_size).to(device)
    orig_forward = LlamaAttention.forward
    # Determine a fixed mask of heads to treat as K_ONLY (approximate) per layer
    total_heads = getattr(model.config, "num_attention_heads", None)
    ratio = konly_ratio
    if ratio is None:
        try:
            ratio = float(os.environ.get("KVU_KONLY_RATIO", "0.0"))
        except Exception:
            ratio = 0.0
    # Streaming window knobs for LLaMA
    try:
        STREAM_W = int(os.getenv("KVU_LLAMA_STREAM_WINDOW", "0"))
    except Exception:
        STREAM_W = 0
    try:
        STREAM_RATIO = float(os.getenv("KVU_LLAMA_STREAM_RATIO", "0.0"))
    except Exception:
        STREAM_RATIO = 0.0

    def wrapped_forward(self, *args, **kwargs):
        want_attn = kwargs.get("output_attentions", False)
        hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
        # Optionally window KV heads for streaming groups
        if STREAM_W > 0 and STREAM_RATIO > 0.0:
            pkv = kwargs.get("past_key_value", None)
            pkv_new = _maybe_window_kv_heads(pkv, STREAM_W, STREAM_RATIO)
            if pkv_new is not pkv:
                kwargs = dict(kwargs)
                kwargs["past_key_value"] = pkv_new
        out = orig_forward(self, *args, **kwargs)
        # out: (attn_output, attn_weights, present_key_value)
        attn_output = out[0]
        attn_weights = out[1]
        present = out[2] if len(out) > 2 else None
        # Shapes: attn_output [B,T,Dim], attn_weights [B,NumHeads,T,T]
        try:
            B, T, Dim = attn_output.shape
            rec = recency_map(B, T, device)
            dH = entropy_gap(attn_weights) if want_attn else torch.zeros_like(rec)
            gnorm = gradnorm_proxy_from_hidden(attn_output)
            # build simple z from pre-attention hidden states (cheaper proxy for K-only)
            src = hidden_states if hidden_states is not None else attn_output
            z = torch.nn.functional.adaptive_avg_pool1d(src.transpose(1, 2), output_size=dim_z).transpose(1, 2)
            # mixture at full dimension
            y_mix, reg, a, g = kvu(attn_output, z, rec, dH, gnorm, lambda_gamma=1e-3, n=4)
            # Optional per-head K_ONLY ablation: replace selected heads with low-cost y_low
            if ratio and total_heads:
                H = total_heads
                hd = Dim // H
                h_mask = torch.zeros(H, dtype=torch.bool, device=attn_output.device)
                kcnt = max(1, int(H * min(max(ratio, 0.0), 1.0)))
                h_mask[:kcnt] = True  # deterministic first-k heads for reproducibility
                # compute y_low explicitly (set alpha=0)
                # reuse the previous low-cost computation from y_mix by recomputing without exact term
                a_broadcast = a  # [B,T,1]
                y_low = (y_mix - a_broadcast * attn_output) / (1 - a_broadcast + 1e-6)
                Y = attn_output.view(B, T, H, hd)
                Ymix = y_mix.view(B, T, H, hd)
                Ylow = y_low.view(B, T, H, hd)
                mask = h_mask.view(1, 1, H, 1)
                Yout = torch.where(mask, Ylow, Ymix)
                y = Yout.reshape(B, T, Dim)
            else:
                y = y_mix
            return (y, attn_weights if want_attn else None, present)
        except Exception:
            return out  # fall back to original if anything unexpected

    for name, module in model.named_modules():
        if isinstance(module, LlamaAttention):
            module.forward = types.MethodType(wrapped_forward, module)
    return model, kvu
