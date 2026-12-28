"""Inference latency and peak GPU memory per architecture.

A matched parameter budget does not imply matched runtime, so this measures the
cost of one forward pass for each model, at the input shape used throughout the
paper (sequence length 128, three channels), in evaluation mode, float32, with
no gradient tracking. Weights are randomly initialised: timing and memory do not
depend on their values, so no checkpoint is needed.

Latency is measured with CUDA events around each forward pass, after a warm-up,
and reported as median and 10th/90th percentiles over --iters repetitions.
Memory is the peak allocated by PyTorch during one forward pass (weights
included), and the share of it that is not weights.

Run it on an otherwise idle GPU (no training campaign running), inside the
project container:

  python scripts/benchmark_inference.py
  python scripts/benchmark_inference.py --configs mamba_graph_params_nograph mamba_params \
      --batch-sizes 1 32 --iters 1000
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import yaml

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
from occlusion_all import build  # same model dispatch as train.py  # noqa: E402
from src.utils.paths import OUTPUTS  # noqa: E402

DEFAULT_CONFIGS = [
    "mamba_graph_params_nograph",  # proposed per-channel model
    "mamba_params",                # joint-stream Mamba-2 baseline
    "mamba_joint_params",          # controlled joint stream, matched budget
    "mamba_joint_wide_params",     # controlled joint stream, matched width/readout
]


def pkg(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment():
    env = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mamba_ssm": pkg("mamba_ssm") or pkg("mamba-ssm"),
        "causal_conv1d": pkg("causal_conv1d") or pkg("causal-conv1d"),
        "triton": pkg("triton"),
        "python": platform.python_version(),
    }
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True)
        util, mem = (x.strip() for x in out.stdout.splitlines()[0].split(","))
        env["gpu_utilization_at_start_pct"] = int(util)
        env["gpu_memory_used_at_start_mib"] = int(mem)
    except Exception:  # nvidia-smi missing in the container: not fatal
        pass
    return env


def measure(model, batch, seq_len, n_channels, warmup, iters, device):
    x = torch.randn(batch, seq_len, n_channels, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(x)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))  # milliseconds

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()  # weights (+ the input tensor)
        model(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()

    q = statistics.quantiles(times, n=10)
    med = statistics.median(times)
    return {
        "batch_size": batch,
        "latency_ms_median": round(med, 4),
        "latency_ms_p10": round(q[0], 4),
        "latency_ms_p90": round(q[-1], 4),
        "latency_ms_mean": round(statistics.fmean(times), 4),
        "latency_ms_per_cycle": round(med / batch, 5),
        "cycles_per_second": round(batch / med * 1000, 1),
        "peak_memory_mib": round(peak / 2**20, 2),
        "peak_memory_above_weights_mib": round((peak - base) / 2**20, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="config names under config/ (without .yaml)")
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", type=Path,
                    default=OUTPUTS / "metrics" / "inference_benchmark.json")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is required: the mamba-ssm kernels run on the GPU only.")
    device = torch.device("cuda")
    torch.manual_seed(0)

    env = environment()
    if env.get("gpu_utilization_at_start_pct", 0) > 5:
        print(f"WARNING: GPU utilisation is {env['gpu_utilization_at_start_pct']}% "
              "before the benchmark; latencies will be inflated.", flush=True)

    results = {"environment": env,
               "settings": {"seq_len": args.seq_len, "n_channels": 3,
                            "dtype": "float32", "mode": "eval + inference_mode",
                            "warmup": args.warmup, "iters": args.iters,
                            "timer": "CUDA events around one forward pass"},
               "models": {}}

    for name in args.configs:
        cfg = yaml.safe_load(open(root / "config" / f"{name}.yaml"))["model"]
        model = build(cfg).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        weights_mib = sum(p.numel() * p.element_size()
                          for p in model.parameters()) / 2**20
        rows = [measure(model, b, args.seq_len, cfg["input_size"],
                        args.warmup, args.iters, device)
                for b in args.batch_sizes]
        results["models"][name] = {
            "model": cfg["name"], "parameters": n_params,
            "weights_mib": round(weights_mib, 2), "runs": rows}
        for r in rows:
            print(f"{name:28s} B={r['batch_size']:<4d} "
                  f"{r['latency_ms_median']:8.3f} ms "
                  f"[{r['latency_ms_p10']:.3f}, {r['latency_ms_p90']:.3f}]  "
                  f"peak {r['peak_memory_mib']:8.2f} MiB  "
                  f"({n_params:,} params)", flush=True)
        del model
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
