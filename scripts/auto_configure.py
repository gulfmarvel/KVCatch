import json, os, re, subprocess, time, math, yaml


def run(cmd):
    return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT)


def parse_nvidia_smi():
    gpus = []
    try:
        out = run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
        drv = None
        for i, line in enumerate(out.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                name = parts[0]
                mem = parts[1]
                m = re.match(r"(\d+)\s*MiB", mem)
                mem_mib = int(m.group(1)) if m else None
                if drv is None and len(parts) >= 3:
                    drv = parts[2]
                gpus.append({"index": i, "name": name, "memory_mib": mem_mib})
        return {"driver": drv, "gpus": gpus}
    except Exception as e:
        return {"error": str(e), "gpus": []}


def compute_kv_caps_bytes(vram_mib):
    # choose caps: 1,2,4,8,16,32,64 GB (bounded by 0.8*VRAM)
    bound_bytes = int(0.8 * vram_mib * 1024 * 1024)
    candidates_gb = [1, 2, 4, 8, 16, 32, 64]
    caps = []
    for g in candidates_gb:
        b = g * (1024 ** 3)
        if b <= bound_bytes:
            caps.append(b)
    return caps or [134217728, 268435456, 536870912, 1073741824]


def main():
    info = parse_nvidia_smi()
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/hw_{ts}.json", "w") as f:
        json.dump(info, f, indent=2)

    # Contexts tuned conservatively by VRAM
    if info.get("gpus"):
        max_mib = max(g["memory_mib"] for g in info["gpus"] if g.get("memory_mib"))
        caps = compute_kv_caps_bytes(max_mib)
        if max_mib >= 300_000:  # ~300 GiB
            contexts = [8192, 32768, 65536, 131072]
        elif max_mib >= 160_000:  # ~160 GiB
            contexts = [8192, 32768, 65536]
        else:
            contexts = [8192, 32768]
    else:
        caps = [134217728, 268435456, 536870912, 1073741824]
        contexts = [8192, 32768]

    sweeps = {"kv_caps_bytes": caps, "contexts": contexts, "modes": ["EXACT", "K_ONLY", "PROTO", "LANDMARK", "REMAT", "EVICT"]}
    with open("configs/sweeps.auto.yaml", "w") as f:
        yaml.safe_dump(sweeps, f, sort_keys=False)
    print("Wrote configs/sweeps.auto.yaml with caps:", caps)


if __name__ == "__main__":
    main()
