"""Optional wrapper for RULER benchmark.

Provide functions that adapt RULER datasets to a common interface.
If optional deps are missing, raise a clear ImportError with guidance.
"""

def not_implemented(*args, **kwargs):
    raise ImportError("RULER hook is optional; install deps and implement.")

