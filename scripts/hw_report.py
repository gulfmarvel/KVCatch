import json, os, platform, shutil, subprocess, time


def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        return e.output


def main():
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    os.makedirs("logs", exist_ok=True)
    report = {
        "timestamp": ts,
        "platform": platform.platform(),
        "python": run("python3 --version").strip(),
        "uname": run("uname -a").strip(),
        "cpus": run("nproc").strip(),
        "mem": run("free -h").strip(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "nvidia_smi_list": run("nvidia-smi -L").strip(),
        "nvidia_smi_query": run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").strip(),
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda_version"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu_count"] = torch.cuda.device_count()
            report["bf16_supported"] = torch.cuda.is_bf16_supported()
            gpus = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append({"index": i, "name": p.name, "memory_gib": round(p.total_memory / 1024**3, 2)})
            report["gpus"] = gpus
    except Exception as e:
        report["torch_probe_error"] = str(e)

    path = f"logs/hw_report_{ts}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()

