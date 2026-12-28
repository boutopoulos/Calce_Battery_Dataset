#!/usr/bin/env bash
# Trains the 26 models of the paper: the 12 leave-one-cell-out combinations with
# seeds 42-44, plus seeds 45-49 on the three combinations that hold out CS2_38,
# which makes 51 runs per model (1326 in total).
#
#   bash scripts/run_campaign.sh              # 4 concurrent runs on the GPU
#   JOBS=1 bash scripts/run_campaign.sh
set -u
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
CONFIGS=(
  mamba_graph_params_nograph              # proposed per-channel Mamba
  mamba_graph_params                      # per-channel Mamba + mixer
  mamba_dual_state_separable_params
  gru_params
  mamba_params                            # joint-stream Mamba-2
  lstm_params
  transformer_params
  mamba_joint_params                      # joint-stream control, width 128 (550K)
  mamba_joint_wide_params                 # joint-stream control, width 192 (1.12M)
  gru_perchannel_params
  lstm_perchannel_params
  mamba_scalar_r_params                   # V and I streams, resistance as a scalar
  mamba_graph_sharp_params                # mixer, adjacency initialised at 5 x identity
  mlp_params
  cnn1d_params
  mamba_attention                         # Appendix D
  mamba_dual_state_params                 # Appendix D
  mamba_latent_graph_params               # Appendix D
  mamba_perchannel_noR_params             # V and I only
  mamba_dual_state_separable_noR_params
  gru_noR_params
  mamba_noR_params
  lstm_noR_params
  transformer_noR_params
  mamba_perchannel_Vonly_params           # V only
  gru_Vonly_params
)

failed=()
start=$(date +%s)
for c in "${CONFIGS[@]}"; do
  echo "===== $(date '+%F %T') $c : seeds 42-44, all 12 combinations ====="
  python scripts/run_all_splits.py --config "config/$c.yaml" --seeds 42 43 44 --jobs "$JOBS" \
    || failed+=("$c:42-44")
  echo "===== $(date '+%F %T') $c : seeds 45-49, CS2_38 combinations ====="
  python scripts/run_all_splits.py --config "config/$c.yaml" --seeds 45 46 47 48 49 \
    --splits test_38 --jobs "$JOBS" || failed+=("$c:45-49")
done
echo "Campaign took $(( ($(date +%s) - start) / 60 )) min"
if [ ${#failed[@]} -gt 0 ]; then echo "FAILED: ${failed[*]}"; else echo "All ${#CONFIGS[@]} models completed."; fi
