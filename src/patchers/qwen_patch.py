import torch, types
from transformers.models.qwen2.modeling_qwen2 import Qwen2SdpaAttention
from ..kvuniversal import KVUniversal
import os
from ..features import recency_map, entropy_gap, gradnorm_proxy_from_logits, gradnorm_proxy_from_hidden


def _maybe_window_kv_groups(past_key_value, stream_window: int, stream_ratio: float):
    """Window a fraction of KV groups (legacy tuple path): keep last W tokens for streaming groups.
    past_key_value: tuple(k, v), each [B, H_kv, T, D]
    """
    if past_key_value is None or not isinstance(past_key_value, (tuple, list)):
        return past_key_value
    k, v = past_key_value
    if k is None or v is None or k.dim() != 4 or v.dim() != 4:
        return past_key_value
    B, Hkv, T, D = k.shape
    if stream_window <= 0 or stream_ratio <= 0.0 or Hkv < 2:
        return past_key_value
    W = min(T, int(stream_window))
    S = max(1, int(round(Hkv * float(stream_ratio))))
    if T <= W or S <= 0:
        return past_key_value
    R = Hkv - S
    # choose last S groups as streaming
    stream_idx = torch.arange(Hkv - S, Hkv, device=k.device)
    retr_idx = torch.arange(0, Hkv - S, device=k.device)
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


def patch_qwen_attention(model, dim_z: int = 256):
    device = next(model.parameters()).device
    kvu = KVUniversal(dim_z=dim_z, dim_y=model.config.hidden_size).to(device)
    orig_forward = Qwen2SdpaAttention.forward
    # Optional per-head K_ONLY ablation ratio (approximate; post-projection segmentation)
    try:
        konly_ratio = float(os.environ.get("KVU_KONLY_RATIO", "0.0"))
    except Exception:
        konly_ratio = 0.0
    total_heads = getattr(model.config, "num_attention_heads", None)
    # streaming KV windowing knobs
    try:
        STREAM_W = int(os.getenv("KVU_QWEN_STREAM_WINDOW", "0"))
    except Exception:
        STREAM_W = 0
    try:
        STREAM_RATIO = float(os.getenv("KVU_QWEN_STREAM_RATIO", "0.0"))
    except Exception:
        STREAM_RATIO = 0.0

    def wrapped_forward(self, *args, **kwargs):
        want_attn = kwargs.get("output_attentions", False)
        # window KV groups on legacy tuple path
        if STREAM_W > 0 and STREAM_RATIO > 0.0:
            pkv = kwargs.get("past_key_value", None)
            pkv_new = _maybe_window_kv_groups(pkv, STREAM_W, STREAM_RATIO)
            if pkv_new is not pkv:
                kwargs = dict(kwargs)
                kwargs["past_key_value"] = pkv_new
        out = orig_forward(self, *args, **kwargs)
        attn_output = out[0]
        attn_weights = out[1]
        present = out[2] if len(out) > 2 else None
        try:
            B, T, Dim = attn_output.shape
            device = attn_output.device
            rec = recency_map(B, T, device)
            dH = entropy_gap(attn_weights) if want_attn else None
            if want_attn and attn_weights is not None:
                logits_proxy = (attn_weights.clamp_min(1e-9)).log()
                gnorm = gradnorm_proxy_from_logits(logits_proxy)
            else:
                gnorm = gradnorm_proxy_from_hidden(attn_output)
            z = torch.nn.functional.adaptive_avg_pool1d(attn_output.transpose(1, 2), output_size=dim_z).transpose(1, 2)
            y, reg, a, g = kvu(attn_output, z, rec, dH, gnorm, lambda_gamma=1e-3, n=4)
            # Approximate per-head K_ONLY by slicing the hidden dimension into H equal segments.
            if konly_ratio and total_heads and attn_output.dim() == 3:
                B, T, Dim = attn_output.shape
                H = total_heads
                hd = Dim // H
                kcnt = max(1, int(H * min(max(konly_ratio, 0.0), 1.0)))
                # derive low-cost component by removing the exact term: y = a*y_exact + (1-a)*y_low => y_low = (y - a*y_exact)/(1-a)
                a_broadcast = a  # [B,T,1]
                y_low = (y - a_broadcast * attn_output) / (1 - a_broadcast + 1e-6)
                Y = attn_output.view(B, T, H, hd)
                Ymix = y.view(B, T, H, hd)
                Ylow = y_low.view(B, T, H, hd)
                mask = torch.zeros(H, dtype=torch.bool, device=attn_output.device)
                mask[:kcnt] = True
                Yout = torch.where(mask.view(1,1,H,1), Ylow, Ymix)
                y = Yout.reshape(B, T, Dim)
            return (y, attn_weights if want_attn else None, present)
        except Exception:
            return out
    for name, module in model.named_modules():
        if isinstance(module, Qwen2SdpaAttention):
            module.forward = types.MethodType(wrapped_forward, module)
    return model, kvu
