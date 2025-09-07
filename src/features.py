import torch


@torch.no_grad()
def recency_map(B: int, T: int, device):
    # newer tokens (right side) have higher recency
    return torch.linspace(0, 1, steps=T, device=device).unsqueeze(0).expand(B, -1)


@torch.no_grad()
def entropy_gap(attn_probs):  # [B,H,Tq,Tk] or None
    if attn_probs is None:
        return None
    p = attn_probs.mean(dim=1)  # [B,Tq,Tk]
    eps = 1e-9
    H = -(p * (p.clamp_min(eps)).log()).sum(-1)  # [B,Tq]
    Hn = (H.max(dim=-1, keepdim=True).values - H)  # gap to max entropy
    Hn = (Hn - Hn.min()) / (Hn.max() - Hn.min() + 1e-6)
    return Hn


@torch.no_grad()
def gradnorm_proxy_from_logits(attn_logits):
    var = attn_logits.var(dim=-1)  # [B,Tq]
    g = (var - var.min()) / (var.max() - var.min() + 1e-6)
    return g


@torch.no_grad()
def gradnorm_proxy_from_hidden(attn_output):
    # Cheap fallback: use variance of attention output as a proxy
    var = attn_output.var(dim=-1)  # [B,T]
    g = (var - var.min()) / (var.max() - var.min() + 1e-6)
    return g
