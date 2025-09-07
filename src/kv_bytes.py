import torch


def gpu_mem_bytes():
    return torch.cuda.memory_allocated() if torch.cuda.is_available() else 0


# naive KV bytes/token estimator (for consistent comparisons)
def estimate_kv_bytes_per_token(num_layers, num_heads_kv, head_dim, dtype_bits=16):
    # K and V cached; bytes = layers * tokens * heads * dim * (bits/8) * 2
    # (adjust per-mode logic in code calling this)
    return lambda tokens: num_layers * tokens * num_heads_kv * head_dim * (dtype_bits / 8) * 2

