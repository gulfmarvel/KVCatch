"""Optional wrapper for LongBench.

Expose a function to run LongBench tasks through a patched HF model.
This is a placeholder to be filled when LongBench deps are available.
"""

def not_implemented(*args, **kwargs):
    raise ImportError("LongBench hook is optional; install deps and implement.")

