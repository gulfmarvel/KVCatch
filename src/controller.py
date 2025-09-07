def pick_mode(error_dict, bytes_dict, beta: float):
    # error_dict & bytes_dict: dict[str]->float
    return min(error_dict, key=lambda m: error_dict[m] + beta * bytes_dict[m])


def update_beta(beta: float, mem_used: int, cap_B: int, eta: float = 1e-3):
    return max(0.0, beta + eta * (mem_used - cap_B))

