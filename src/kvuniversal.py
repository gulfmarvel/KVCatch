import torch
import torch.nn as nn


sigmoid = torch.sigmoid


class LinearCorr(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, z):
        return self.lin(z)


class NonlinearCorr(nn.Module):
    def __init__(self, d_in, d_out, h=None):
        super().__init__()
        h = h or 2 * d_out
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, d_out))

    def forward(self, z):
        return self.net(z)


class KVUniversal(nn.Module):
    """
    y = α·y_exact + (1-α)[(1-γ)L(z) + γ N(z)]   (E = mc² law)
    α = σ(w_r*recency + w_e*ΔH + w_g*||∇A||)    (importance)
    γ = σ(θ) with penalty λγ γ^n                 (parsimony)
    """

    def __init__(self, dim_z: int, dim_y: int):
        super().__init__()
        self.L = LinearCorr(dim_z, dim_y)
        self.N = NonlinearCorr(dim_z, dim_y)
        self.theta = nn.Parameter(torch.tensor(0.0))  # γ logit
        self.w = nn.Parameter(torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))  # [wr,we,wg]

    @torch.no_grad()
    def alpha(self, rec, dH, gnorm):  # [B,T] each in [0,1]
        # Pressure-aware, better-shaped features for importance:
        # - log-recency for sharper emphasis on recent tokens
        # - squared entropy gap to accentuate confident attention
        # - normalized gradient proxy to reduce volatility
        eps = 1e-6
        rec_t = torch.log1p(rec.clamp_min(0))
        dH_t = (dH.clamp_min(0) ** 2) if dH is not None else torch.zeros_like(rec)
        mean_g = gnorm.mean(dim=-1, keepdim=True).clamp_min(eps)
        gnorm_t = gnorm / mean_g
        s = self.w[0] * rec_t + self.w[1] * dH_t + self.w[2] * gnorm_t
        return sigmoid(s).unsqueeze(-1)  # [B,T,1]

    def forward(self, y_exact, z, rec, dH, gnorm, lambda_gamma=1e-3, n=4):
        # y_exact: [B,T,Dim] or [B,H,T,Dim] -> flatten as needed by caller
        # z:       [B,T,dim_z]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            a = self.alpha(rec, dH, gnorm)  # [B,T,1]
            g = sigmoid(self.theta)  # scalar
            y_low = (1 - g) * self.L(z) + g * self.N(z)  # [B,T,Dim]
            y = a * y_exact + (1 - a) * y_low
            reg = lambda_gamma * (g ** n)
            return y, reg, a, g
