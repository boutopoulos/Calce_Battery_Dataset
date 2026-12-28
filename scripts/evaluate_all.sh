#!/usr/bin/env bash
# Evaluates the trained models and writes the files of outputs/metrics/:
# per-run metrics, averages over rotations and seeds, occlusion, sensor faults
# and the learned mixer matrices.
#
#   bash scripts/evaluate_all.sh
set -eu
cd "$(dirname "$0")/.."
M=outputs/metrics
T38="batch_35_36__val_37__test_38 batch_35_37__val_36__test_38 batch_36_37__val_35__test_38"
MAIN="LSTM GRU Transformer Mamba Mamba_dual_state_separable Mamba_graph PerChannel_GRU PerChannel_LSTM Mamba_scalar_r"

python scripts/post_process_manual.py --seeds 42 43 44
python scripts/post_process_manual.py --splits $T38 --seeds 45 46 47 48 49
python scripts/aggregate_metrics.py
for v in nograph joint joint_wide; do python scripts/eval_graph_variants.py --variant $v; done
python scripts/eval_variant.py --all
python scripts/normalize_metrics.py --report nominal

# One test cell per call: both scripts pool every checkpoint they are given.
for c in 35 36 37 38; do
  python scripts/occlusion_all.py --cells test_$c
  python scripts/fault_injection.py --cells test_$c --models $MAIN --out $M/fault_injection_test_$c.json
  for v in nograph joint joint_wide; do
    python scripts/occlusion_all.py --cells test_$c --prefix manual_${v}_ --models Mamba_graph
  done
  python scripts/fault_injection.py --cells test_$c --prefix manual_nograph_ --models Mamba_graph \
      --label "Per-channel NO mixer" --out $M/fault_injection_test_${c}_nograph.json
  python scripts/fault_injection.py --cells test_$c --prefix manual_joint_ --models Mamba_graph \
      --label "Joint control (d=128)" --out $M/fault_injection_test_${c}_joint.json
  python scripts/fault_injection.py --cells test_$c --prefix manual_joint_wide_ --models Mamba_graph \
      --label "Joint control (d=192)" --out $M/fault_injection_test_${c}_joint_wide.json
done

for v in full nograph sharp; do python scripts/interpret_graph.py --variant $v; done
