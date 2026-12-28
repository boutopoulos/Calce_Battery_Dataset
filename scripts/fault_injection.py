"""Synthetic sensor-fault injection at test time.

The resistance excursion of CS2_38 is one natural event. This gives a controlled
curve: degradation vs fault magnitude, per channel, per fault type, per
architecture -- using existing checkpoints, no training.

Faults are applied to the SCALED inputs, where each channel has unit training
std, so a magnitude of k is k sigma. The natural CS2_38 excursion peaks at
7.96-8.91 sigma, depending on the two training cells.

  step         x += k                      constant sensor bias
  drift        x += k * (cycle / n)        slowly growing bias over the cell's life
  noise        x += N(0, k)                degrading sensor precision, one draw
                                           per time step (varies within a cycle)
  stuck        x  = train mean             dead sensor (magnitude-independent)
  noise_cycle  x += N(0, k), ONE draw per cycle, constant within the cycle.
               The resistance channel is a single reading per cycle, so this
               is the physically meaningful noise model for it; the
               per-step "noise" above is kept as a stress test of the stream.
  step_neg     x -= k                      negative constant bias
  drift_neg    x -= k * (cycle / n)        negative growing bias

Every channel is perturbed in turn.

  python scripts/fault_injection.py --cells test_38 --models GRU Mamba_graph
"""
import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch

root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root))
from scripts.occlusion_all import build, test_cell, DATA, TRAINED, DEVICE, PROJECT_ROOT
from src.utils.paths import OUTPUTS

CHANNELS = ["V", "I", "R"]
MAGNITUDES = [1.0, 2.0, 4.0, 6.0, 8.0]
# Faults that are not defined for a model. Mamba_scalar_r reads the
# resistance as one value per cycle, so per-step noise on R reduces to a much
# smaller per-cycle noise (sigma / sqrt(128)) and is not comparable with the
# other models; noise_cycle is the noise test for that input.
UNDEFINED = {("Mamba_scalar_r", "R", "noise")}


def apply_fault(X, ch, kind, k, rng):
    """Return a perturbed copy of X (n_cycles, T, 3); channel index ch."""
    Xf = X.copy()
    if kind == "step":
        Xf[:, :, ch] += k
    elif kind == "step_neg":
        Xf[:, :, ch] -= k
    elif kind == "drift":
        ramp = np.linspace(0.0, k, X.shape[0])[:, None]
        Xf[:, :, ch] += ramp
    elif kind == "drift_neg":
        ramp = np.linspace(0.0, k, X.shape[0])[:, None]
        Xf[:, :, ch] -= ramp
    elif kind == "noise":
        Xf[:, :, ch] += rng.normal(0.0, k, size=X[:, :, ch].shape)
    elif kind == "noise_cycle":
        # one draw per cycle, broadcast over the T steps of that cycle
        Xf[:, :, ch] += rng.normal(0.0, k, size=(X.shape[0], 1))
    elif kind == "stuck":
        Xf[:, :, ch] = 0.0          # scaled space: 0 == training mean
    else:
        raise KeyError(kind)
    return Xf


def rmse(model, X, y, scaler_y):
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    p = scaler_y.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=["test_38"])
    ap.add_argument("--models", nargs="+",
                    default=["LSTM", "GRU", "Transformer", "Mamba", "Mamba_graph"])
    ap.add_argument("--prefix", default="manual_")
    ap.add_argument("--label", default=None, help="display name override")
    ap.add_argument("--kinds", nargs="+",
                    default=["step", "drift", "noise", "stuck",
                             "noise_cycle", "step_neg", "drift_neg"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    # model -> channel -> kind -> magnitude -> [rmse over checkpoints]
    res = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    base = defaultdict(list)

    for stem in args.models:
        name = args.label or stem
        cks = sorted(glob.glob(str(
            TRAINED / f"{args.prefix}batch_*" / "seed_*" / f"{stem}_best.pt")))
        cks = [c for c in cks if test_cell(Path(c).parent.parent.name.replace(args.prefix, ""))
               in args.cells]
        if not cks:
            continue
        print(f"{name}: {len(cks)} checkpoints", flush=True)
        for ckp in cks:
            ckp = Path(ckp)
            split = ckp.parent.parent.name.replace(args.prefix, "")
            cfg = json.loads((ckp.parent / f"{stem}_best.json").read_text())
            m = build(cfg).to(DEVICE)
            sd = torch.load(ckp, map_location=DEVICE)
            m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()})
            m.eval()

            sdir = DATA / split
            sy = joblib.load(sdir / "scalers" / "scaler_cap.pkl")
            X = np.load(sdir / "test" / "X_test_scaled.npy")
            y = sy.inverse_transform(
                np.load(sdir / "test" / "y_test_scaled.npy").reshape(-1, 1)).ravel()

            base[name].append(rmse(m, X, y, sy))
            for c, ch in enumerate(CHANNELS):
                for kind in args.kinds:
                    if (stem, ch, kind) in UNDEFINED:
                        continue
                    mags = [0.0] if kind == "stuck" else MAGNITUDES
                    for k in mags:
                        res[name][ch][kind][k].append(
                            rmse(m, apply_fault(X, c, kind, k, rng), y, sy))
            del m
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    out = {"_magnitudes_sigma": MAGNITUDES, "_cells": args.cells, "models": {}}
    for name in res:
        out["models"][name] = {"base_rmse": round(statistics.mean(base[name]), 6),
                               "n_checkpoints": len(base[name]), "faults": {}}
        for ch in CHANNELS:
            out["models"][name]["faults"][ch] = {
                kind: {str(k): round(statistics.mean(v), 6)
                       for k, v in sorted(res[name][ch][kind].items())}
                for kind in args.kinds}

    p = Path(args.out) if args.out else (
        OUTPUTS / "metrics" /
        f"fault_injection_{'_'.join(args.cells)}.json")
    p.write_text(json.dumps(out, indent=2))

    for ch in CHANNELS:
        print(f"\n=== STEP fault on {ch} — RMSE (Ah) vs magnitude (sigma) ===")
        print(f"{'Model':<22}{'base':>8}" + "".join(f"{k:>8.0f}σ" for k in MAGNITUDES))
        for name in out["models"]:
            f = out["models"][name]["faults"][ch]["step"]
            row = f"{name:<22}{out['models'][name]['base_rmse']:>8.4f}"
            row += "".join(f"{f[str(k)]:>9.4f}" for k in MAGNITUDES)
            print(row)
    print(f"\nWrote {p}")


if __name__ == "__main__":
    main()
