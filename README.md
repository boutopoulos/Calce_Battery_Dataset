# A Per-Channel Mamba Model for Cross-Cell State-of-Health Estimation of Lithium-Ion Batteries

This repository contains the code and the results of the paper with the same title (Boutopoulos, Kokkinos and Loukas, *Batteries*, accepted for publication).

## What the paper does

We estimate the state of health (SOH) of a lithium-ion cell from one charge. The model has never seen the cell it is tested on, and it gets no calibration data from it.

- **Data:** four cells of the public CALCE CS2 dataset (CS2_35, CS2_36, CS2_37, CS2_38), 3797 cycles in total.
- **Input:** voltage, current and internal resistance of one cycle, as 128 time steps × 3 channels.
- **Target:** the discharge capacity of the same cycle, in Ah.
- **Test:** two cells for training, one for validation, one for testing. All 12 combinations are run, with several seeds.
- **Proposed model:** each channel has its own Mamba-2 stream. The three streams are joined only at the end, before the output.

## Main results

Error (NRMSE) as % of the rated capacity of 1.1 Ah, from Table 4 of the paper. Lower is better.

| Model | CS2_38 | Average of the 4 cells | File in `config/` |
|---|---|---|---|
| **Per-channel Mamba (proposed)** | 3.74 | 2.59 | `mamba_graph_params_nograph.yaml` |
| Per-channel Mamba + mixer | 3.82 | 2.56 | `mamba_graph_params.yaml` |
| Separable dual-state Mamba | 6.46 | 3.36 | `mamba_dual_state_separable_params.yaml` |
| LSTM | 8.64 | 3.74 | `lstm_params.yaml` |
| Mamba-2 | 9.13 | 3.85 | `mamba_params.yaml` |
| GRU | 8.96 | 3.88 | `gru_params.yaml` |
| Transformer | 10.27 | 4.80 | `transformer_params.yaml` |
| Per-channel GRU | 3.39 | 2.26 | `gru_perchannel_params.yaml` |
| Per-channel LSTM | 3.83 | 2.39 | `lstm_perchannel_params.yaml` |
| Joint-stream control, width 128 | 13.43 | 5.01 | `mamba_joint_params.yaml` |

On three of the four cells all architectures perform similarly. On CS2_38 the resistance exceeds its training range for 90 cycles. There, the LSTM, GRU, Transformer and Mamba-2 models, which mix the channels from the first layer, fail. The per-channel models do not. The per-channel GRU is slightly ahead of the proposed model, so the gain comes from keeping the channels separate, not from the Mamba-2 backbone.

## Where to look

To see the results, open [`notebooks/Results.ipynb`](notebooks/Results.ipynb). It is saved with its outputs, so there is nothing to run. Its first cell shows which section gives each table of the paper.

| Folder | Contents |
|---|---|
| `src/` | data preparation, models and training |
| `config/` | the settings of the 26 models of the paper |
| `scripts/` | the commands used below |
| `notebooks/` | the results notebook |
| `outputs/` | the stored results of all 1326 training runs |
| `paper/` | scripts for the figures and the appendix tables |

The proposed model is in `src/models/Mamba_graph.py` (class `MambaGraph_model`, with `use_graph: false`).

The raw data, the prepared data and the trained weights are not included. The steps below download or create them.

## How to run it

Run all commands from the main folder of the repository. The Mamba-2 models need an NVIDIA GPU.

**1. Set up the environment**

```bash
docker build -t calce-soh .
docker run --gpus all -it --rm --shm-size=8g -v $(pwd):/workspace calce-soh
```

The image has the versions used in the paper: Python 3.10, CUDA 13.0, PyTorch 2.13.0, mamba-ssm 2.3.1 and causal-conv1d 1.7.0.

**2. Download the data**

Download the four cells from the [CALCE battery data page](https://web.calce.umd.edu/batteries/data.htm) and put the Excel files of each cell in its own folder: `data/raw/CS2_35/`, `data/raw/CS2_36/`, `data/raw/CS2_37/` and `data/raw/CS2_38/`.

The data belong to the CALCE Battery Research Group, University of Maryland. If you use them, cite the articles that describe the experiments, as CALCE asks:

- He, W.; Williard, N.; Osterman, M.; Pecht, M. Prognostics of lithium-ion batteries based on Dempster–Shafer theory and the Bayesian Monte Carlo method. *J. Power Sources* 2011, 196, 10314–10321. https://doi.org/10.1016/j.jpowsour.2011.08.040
- Xing, Y.; Ma, E.W.M.; Tsui, K.L.; Pecht, M. An ensemble model for predicting the remaining useful performance of lithium-ion batteries. *Microelectron. Reliab.* 2013, 53, 811–820. https://doi.org/10.1016/j.microrel.2012.12.003

**3. Prepare the data**

```bash
python scripts/preprocess.py    # reads the Excel files and removes the outlier cycles
python scripts/process.py       # creates the 12 train/validation/test combinations
```

This keeps 854, 943, 1007 and 993 cycles, as in Table 1. The removed cycles are listed in `src/data/Preprocessing.py` (`NOISY_CYCLES`).

**4. Train**

```bash
# the proposed model, one combination, one seed
python scripts/run_all_splits.py --config config/mamba_graph_params_nograph.yaml --seeds 42 --splits batch_35_36__val_37__test_38

# the proposed model, all 12 combinations, three seeds
python scripts/run_all_splits.py --config config/mamba_graph_params_nograph.yaml --seeds 42 43 44

# all models of the paper (1326 runs)
bash scripts/run_campaign.sh
```

For another model, change the file after `--config`.

**5. Evaluate**

```bash
bash scripts/evaluate_all.sh    # after training all models
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/Results.ipynb
```

The notebook evaluates the trained models it finds. Without any, it rebuilds the tables from the stored results. In both cases it needs the data of steps 2 and 3.

## Good to know

- **No `.env` file is needed.** By default, the scripts use the folders `data/`, `outputs/` and `config/` of the repository. To use other folders, create a `.env` file in the main folder and set any of `RAW_DATA`, `DATA_CLEANED`, `OUTPUT_DIR` and `CONFIG_PATH`.
- **Retrained models will not match the paper digit by digit.** `process.py` shuffles the training cycles without a fixed seed, so expect differences of about the size of the variation between seeds.
- **Seeds:** 42–44 for all combinations, plus 45–49 for the three that test on CS2_38.
- **Speed and memory (Table A11):** the notebook reads the stored measurements. To measure again on an idle GPU, set `RECOMPUTE_BENCHMARK = True` in Section 25.
- **Figures and appendix tables:** the scripts are in `paper/figures/`; the text at the top of each file says how to run it.
