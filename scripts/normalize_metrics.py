"""Normalise the per-test-cell metrics to scale-free / percentage form.

The regression target is raw discharge capacity in Ah (`capacity_Ah`), so RMSE
and MAE as produced by `aggregate_metrics.py` carry units of Ah. Two problems
follow: the numbers are not directly comparable with the SOH literature (which
reports percentages), and averaging them over the four held-out cells averages
quantities defined on slightly different capacity ranges.

This script divides those metrics by a per-test-cell normaliser taken from
`data/cleaned/battery_stats.json`, producing NRMSE / NMAE.

  range    RMSE / (max - min)   classic NRMSE; scale-free, uses the cell's own
                                degradation span
  max      RMSE / max           SOH-style: error as a fraction of that cell's
                                beginning-of-life capacity
  nominal  RMSE / C_nom         error as a fraction of the 1.1 Ah rated capacity
                                (a single constant for all cells)

NOTE ON INTERPRETATION. For a given test cell the normaliser is one constant
shared by every architecture, so it cancels in any within-cell comparison: the
ranking of architectures on a cell is mathematically unchanged by normalising.
What normalisation buys is an interpretable unit and a defensible cross-cell
average -- it is a reporting improvement, not a fairness correction.

MSE is quadratic in the target, so it is divided by the normaliser squared.
R2 is already dimensionless and is passed through untouched.

Reads:  outputs/metrics/summary_per_testcell_seedmean.json
        outputs/metrics/summary_per_testcell_per_seed.json   (optional)
        data/cleaned/battery_stats.json
Writes: outputs/metrics/summary_per_testcell_seedmean_normalized.json

Pure standard library -- runs on the host, no container needed.
"""
import argparse
import sys
import json
import logging
import statistics
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from src.utils.paths import OUTPUTS, DATA_CLEANED  # noqa: E402
NOMINAL_AH = 1.1  # CALCE CS2 rated capacity

LINEAR = ["RMSE", "MAE"]      # divided by the normaliser
QUADRATIC = ["MSE"]           # divided by the normaliser squared
PASSTHROUGH = ["R2"]          # already dimensionless

ARCH_ORDER = [
    "LSTM",
    "GRU",
    "Transformer",
    "Mamba",
    "Mamba with attention",
    "Mamba Dual State",
    "Mamba Dual State Separable",
    "Mamba Latent Graph",
    "Mamba Graph",
    # The per-channel variants live in their own JSONs (they are not part of the
    # 9-architecture aggregate) but belong in the same table -- the proposed
    # model is one of them.
    "Per-channel Mamba (no mixer, 534K)",
    # Controlled comparison (joint stream, same block/N/head)
    "Joint-stream control (550K)",
    "Joint-stream control (wide, 1.12M)",
    # (written by post_process_manual like the baselines)
    "Per-channel GRU",
    "Per-channel LSTM",
    "Per-channel Mamba (R scalar)",
    # (written by eval_variant.py)
    "Per-channel Mamba (V+I)",
    "Separable dual-state Mamba (V+I)",
    "LSTM (V+I)",
    "GRU (V+I)",
    "Mamba-2 (V+I)",
    "Transformer (V+I)",
    "Per-channel Mamba (V only)",
    "GRU (V only)",
    "Per-channel Mamba + mixer (sharp init)",
    "MLP",
    "1D-CNN",
]

# {label: filename under outputs/metrics/} -- each holds {"per_cell": {cell: {metric: {mean,std}}}}
VARIANT_FILES = {
    "Per-channel Mamba (no mixer, 534K)": "graph_nograph_per_testcell.json",
    "Joint-stream control (550K)": "graph_joint_per_testcell.json",
    "Joint-stream control (wide, 1.12M)": "graph_joint_wide_per_testcell.json",
    "Per-channel Mamba (V+I)": "variant_noR_perchannel_per_testcell.json",
    "Separable dual-state Mamba (V+I)": "variant_noR_sep_per_testcell.json",
    "LSTM (V+I)": "variant_noR_lstm_per_testcell.json",
    "GRU (V+I)": "variant_noR_gru_per_testcell.json",
    "Mamba-2 (V+I)": "variant_noR_mamba_per_testcell.json",
    "Transformer (V+I)": "variant_noR_transformer_per_testcell.json",
    "Per-channel Mamba (V only)": "variant_Vonly_perchannel_per_testcell.json",
    "GRU (V only)": "variant_Vonly_gru_per_testcell.json",
    "Per-channel Mamba + mixer (sharp init)": "variant_sharp_per_testcell.json",
    "MLP": "variant_mlp_per_testcell.json",
    "1D-CNN": "variant_cnn1d_per_testcell.json",
}


def merge_variants(seed_mean, metrics_dir):
    """Fold the standalone per-channel variant JSONs into the seed-mean dict.

    They are produced by eval_graph_variants.py rather than aggregate_metrics.py,
    so they are absent from the main summary -- including the model the paper
    proposes. Missing files are skipped silently: the variants are optional.
    """
    for label, fname in VARIANT_FILES.items():
        fp = metrics_dir / fname
        if not fp.exists():
            logging.info(f"  (skipping {label}: no {fname})")
            continue
        per_cell = json.loads(fp.read_text()).get("per_cell", {})
        for cell, mvals in per_cell.items():
            if cell in seed_mean:
                seed_mean[cell][label] = mvals
        logging.info(f"  + {label} from {fname}")
    return seed_mean


def order_archs(present):
    """Canonical order first, then any extras, keeping only what's present."""
    return [a for a in ARCH_ORDER if a in present] + [
        a for a in present if a not in ARCH_ORDER
    ]


def build_normalizers(stats, nominal):
    """battery_stats.json -> {'test_35': {'range': .., 'max': .., 'nominal': ..}}"""
    norm = {}
    for cell, s in stats.items():           # cell = 'CS2_35'
        lo = s["min_capacity_Ah"]
        hi = s["max_capacity_Ah"]
        norm[f"test_{cell.split('_')[1]}"] = {
            "range": hi - lo,
            "max": hi,
            "nominal": nominal,
        }
    return norm


def normalize_block(mvals, denom):
    """Scale one architecture's {metric: {mean, std, n_seeds}} block."""
    out = {}
    for m, v in mvals.items():
        if m in PASSTHROUGH:
            out[m] = dict(v)
            continue
        d = denom ** 2 if m in QUADRATIC else denom
        if isinstance(v, dict):             # seedmean form
            out[m] = {
                "mean": round(v["mean"] / d, 6),
                "std": round(v["std"] / d, 6),
                "n_seeds": v.get("n_seeds"),
            }
        else:                               # per-seed form: bare float
            out[m] = round(v / d, 6)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", default=str(OUTPUTS / "metrics"))
    p.add_argument("--stats", default=str(DATA_CLEANED / "battery_stats.json"))
    p.add_argument("--nominal", type=float, default=NOMINAL_AH,
                   help=f"Rated capacity in Ah (default {NOMINAL_AH})")
    p.add_argument("--report", default="range", choices=["range", "max", "nominal"],
                   help="Which normaliser to print in the console table")
    args = p.parse_args()

    metrics_dir = Path(args.metrics_dir)
    seedmean_path = metrics_dir / "summary_per_testcell_seedmean.json"
    if not seedmean_path.exists():
        raise SystemExit(f"Missing {seedmean_path} -- run aggregate_metrics.py first")

    stats = json.loads(Path(args.stats).read_text())
    seed_mean = json.loads(seedmean_path.read_text())
    logging.info("Merging the per-channel variant metrics:")
    seed_mean = merge_variants(seed_mean, metrics_dir)
    norm = build_normalizers(stats, args.nominal)

    missing = [c for c in seed_mean if c not in norm]
    if missing:
        raise SystemExit(f"No capacity stats for test cells: {missing}")

    logging.info("Normalisers per test cell (Ah):")
    for cell in sorted(norm):
        n = norm[cell]
        logging.info(
            f"  {cell}: range={n['range']:.6f}  max={n['max']:.6f}  "
            f"nominal={n['nominal']:.4f}"
        )

    # ---- normalise the seed-mean summary under every normaliser ----
    out = {"_normalizers": norm, "_nominal_Ah": args.nominal}
    for key in ["range", "max", "nominal"]:
        block = {}
        for cell in sorted(seed_mean):
            block[cell] = {
                arch: normalize_block(seed_mean[cell][arch], norm[cell][key])
                for arch in order_archs(seed_mean[cell])
            }
        out[key] = block

    out_path = metrics_dir / "summary_per_testcell_seedmean_normalized.json"
    out_path.write_text(json.dumps(out, indent=2))
    logging.info(f"Wrote {out_path}")

    # ---- console table: cross-cell average of the chosen normaliser ----
    key = args.report
    cells = sorted(seed_mean)
    archs = order_archs(seed_mean[cells[0]])

    rows = []
    for a in archs:
        per = {c: out[key][c][a]["RMSE"]["mean"] for c in cells}
        raw = {c: seed_mean[c][a]["RMSE"]["mean"] for c in cells}
        avg = statistics.mean(per.values())
        sd = statistics.pstdev(per.values())
        rows.append((avg, sd, a, per, statistics.mean(raw.values())))
    rows.sort()

    label = {"range": "RMSE/(max-min)", "max": "RMSE/max",
             "nominal": f"RMSE/{args.nominal}Ah"}[key]
    print(f"\n=== NRMSE [{label}] — mean over the 4 held-out cells ===")
    print(f"{'#':>2s} {'architecture':28s} {'raw Ah':>9s} {'NRMSE':>9s} {'as %':>8s} "
          f"{'±cell':>8s} | " + " ".join(f"{c:>8s}" for c in cells))
    for i, (avg, sd, a, per, rawavg) in enumerate(rows, 1):
        print(f"{i:2d} {a:28s} {rawavg:9.4f} {avg:9.4f} {avg*100:7.2f}% {sd:8.4f} | "
              + " ".join(f"{per[c]:8.4f}" for c in cells))

    print(f"\nNote: within a test cell the normaliser is a shared constant, so the")
    print(f"architecture ranking is identical to the raw-Ah ranking by construction.")


if __name__ == "__main__":
    main()
