import warnings
import torch

# import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
import numpy as np
import math
import random
import json
from tqdm import tqdm
from pathlib import Path
import os
import time
import logging
import mlflow
import optuna
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------------------------#
load_dotenv()
from src.utils.paths import PROJECT_ROOT, DATA_CLEANED, OUTPUTS
TRAINED_MODELS = PROJECT_ROOT / "trained_models"

# -----------------------------------------------#
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
# -----------------------------------------------#


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# -----------------------------------------------#


class NumpyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GPUBatches:
    """A whole split held on the GPU, sliced into batches by index.

    The CALCE splits are ~3 MB each, so the entire dataset fits in VRAM many
    times over. Keeping it there removes the per-step collate and the
    host->device copy that a DataLoader does. Only the part of the DataLoader
    interface the Trainer touches is implemented: iteration, ``len()`` (number
    of batches) and ``.dataset`` (used to normalise the epoch loss).

    Batching is a pure regrouping of the same samples, so for evaluation the
    result does not depend on ``batch_size`` at all -- a larger eval batch is
    only fewer, bigger kernel launches.
    """

    def __init__(self, X, y, batch_size, device, shuffle):
        self.X = torch.as_tensor(X, dtype=torch.float32).to(device)
        self.y = torch.as_tensor(y, dtype=torch.float32).to(device)
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        # Trainer divides the accumulated loss by len(loader.dataset).
        self.dataset = self.X

    def __len__(self):
        return math.ceil(len(self.X) / self.batch_size)

    def __iter__(self):
        n = len(self.X)
        bs = self.batch_size
        if not self.shuffle:
            # Contiguous slices are views, so this copies nothing.
            for i in range(0, n, bs):
                yield self.X[i : i + bs], self.y[i : i + bs]
            return
        # Drawn from the CPU generator so the order depends only on the seed.
        order = torch.randperm(n).to(self.X.device)
        for i in range(0, n, bs):
            idx = order[i : i + bs]
            yield self.X[idx], self.y[idx]


# -----------------------------------------------#


class Datahandler:
    def __init__(self, config):
        self.config = config
        self.batch = config["training"]["batch_size"]
        self.split_type = config["split_method"]["approach"]
        self._load_data()

    def _load_data(self):
        split_dir = DATA_CLEANED / self.split_type

        train_x_path = split_dir / "train" / "X_train_scaled.npy"
        train_y_path = split_dir / "train" / "y_train_scaled.npy"
        val_x_path = split_dir / "val" / "X_val_scaled.npy"
        val_y_path = split_dir / "val" / "y_val_scaled.npy"

        try:
            self.X_train = np.load(train_x_path)
            self.y_train = np.load(train_y_path)
            self.X_val = np.load(val_x_path)
            self.y_val = np.load(val_y_path)
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            raise

    def get_dataloaders(self, device=None):
        train_cfg = self.config.get("training", {})

        # A split is a few MB, so on a GPU the whole thing is kept in VRAM and
        # batched by index: no collate, no host->device copy per step. Set
        # training.gpu_resident_data: false to fall back to the DataLoader.
        if (
            device is not None
            and torch.device(device).type == "cuda"
            and train_cfg.get("gpu_resident_data", True)
        ):
            # Evaluation is batch-invariant (the loss is a mean over all val
            # samples either way), so a big eval batch only means fewer kernel
            # launches. Lower it if a model runs out of memory.
            eval_batch = int(train_cfg.get("eval_batch_size", 1024))
            logging.info(
                f"Data resident on {device} "
                f"(train batch {self.batch}, eval batch {eval_batch})"
            )
            return (
                GPUBatches(self.X_train, self.y_train, self.batch, device, True),
                GPUBatches(self.X_val, self.y_val, eval_batch, device, False),
            )

        # The dataset is small and already fully in RAM (NumpyDataset), so
        # worker processes add only IPC overhead and can deadlock when many
        # training jobs run in parallel. Default to 0 (in-process), which is
        # both faster here and safe to run many-at-once. Override via
        # training.num_workers if you ever stream a larger dataset.
        num_workers = int(train_cfg.get("num_workers", 0))
        pin_memory = torch.cuda.is_available()
        # prefetch_factor / persistent_workers are only valid with workers > 0.
        persistent_workers = num_workers > 0
        prefetch_factor = 2 if num_workers > 0 else None

        train_loaders = DataLoader(
            NumpyDataset(self.X_train, self.y_train),
            batch_size=self.batch,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        )
        val_loaders = DataLoader(
            NumpyDataset(self.X_val, self.y_val),
            batch_size=self.batch,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        )
        return train_loaders, val_loaders


class Trainer:
    def __init__(
        self,
        train_loader,
        val_loader,
        model,
        config,
        loss_fn,
        optimizer,
        scheduler,
        device,
        use_amp=False,
        save_model=True,
        monitor=False,
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        # Keep a handle on the uncompiled module: torch.compile returns a
        # wrapper whose state_dict keys are prefixed with "_orig_mod.", which
        # would not load back into a plain model at eval time. Parameters are
        # shared, so checkpointing the raw module is equivalent and portable.
        self._raw_model = model
        self.model = model
        if config.get("training", {}).get("use_compile") and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)
        self.config = config
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.save_model = save_model
        self.scaler = GradScaler(device="cuda") if self.use_amp else None
        # Buffered mlflow logging (see _log_metrics); run()/run_optuna() reset
        # these per run, but initialise here so the trainer is usable stand-alone.
        self._metric_buffer = []
        self._log_every = 10
        if monitor:
            from src.utils.monitor import GradientMonitor

            # Hook the raw module: torch.compile would prefix every parameter
            # name with "_orig_mod.", which pollutes the mlflow metric keys.
            self.monitor = GradientMonitor(self._raw_model)
        else:
            self.monitor = None

    @staticmethod
    def _start_timer():
        """CUDA events time the GPU stream; fall back to wall clock on CPU."""
        if torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            return start, end
        return time.perf_counter(), None

    @staticmethod
    def _stop_timer(timer):
        start, end = timer
        if end is None:
            return time.perf_counter() - start
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0

    def _train_on_epoch(self):

        timer = self._start_timer()

        size = len(self.train_loader.dataset)
        self.model.train()
        # Accumulated on the device: reading the loss with .item() every step
        # forces a GPU->CPU sync per batch, which with these small models costs
        # more than the step itself. float64 keeps the sum exact.
        train_loss = torch.zeros((), device=self.device, dtype=torch.float64)

        epoch_grads = []

        accumulation_steps = self.config["training"]["accumulation_steps"]

        self.optimizer.zero_grad(set_to_none=True)

        for step, (X, y) in enumerate(
            tqdm(self.train_loader, desc="Training", ncols=100)
        ):
            X, y = X.to(self.device, non_blocking=True), y.to(
                self.device, non_blocking=True
            )

            with autocast(device_type="cuda", enabled=self.use_amp):
                pred = self.model(X)
                loss = self.loss_fn(pred, y) / accumulation_steps

            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Monitor Start
            if self.monitor is not None:
                step_grads = self.monitor.get_gradients()
                if step_grads:
                    epoch_grads.append(step_grads.copy())
            # Monitor End

            if (step + 1) % accumulation_steps == 0 or (step + 1) == len(
                self.train_loader
            ):
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config["training"]["max_norm"],
                )

                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            train_loss += loss.detach().double() * accumulation_steps * X.size(0)

        # ========== Mean gradients ========================#
        avg_grads = {}
        if epoch_grads:
            # mean over the epoch, per layer
            keys = epoch_grads[0].keys()
            for k in keys:
                avg_grads[k] = np.mean([g[k] for g in epoch_grads])
        # ==================================================#

        train_time = self._stop_timer(timer)

        return train_loss.item() / size, train_time, avg_grads

    def _eval_on_epoch(self):

        timer = self._start_timer()

        size = len(self.val_loader.dataset)
        self.model.eval()
        val_loss = torch.zeros((), device=self.device, dtype=torch.float64)

        with torch.no_grad():
            for X, y in tqdm(self.val_loader, desc="Validation", ncols=100):
                X, y = X.to(self.device, non_blocking=True), y.to(
                    self.device, non_blocking=True
                )

                with autocast(device_type="cuda", enabled=self.use_amp):
                    pred = self.model(X)
                    loss = self.loss_fn(pred, y)
                val_loss += loss.double() * X.size(0)

        val_time = self._stop_timer(timer)
        return val_loss.item() / size, val_time

    def flatten_config(self, config, parent_key="", sep="_"):
        """
        Flattens a nested dictionary.
        Example: {'training': {'lr': 0.01}} becomes {'training_lr': 0.01}
        """
        items = []
        for k, v in config.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self.flatten_config(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def _log_metrics(self, metrics: dict, step: int):
        self._metric_buffer.append((step, metrics, int(time.time() * 1000)))
        if self._log_every and len(self._metric_buffer) >= self._log_every:
            self._flush_metrics()

    def _flush_metrics(self):
        if not self._metric_buffer:
            return
        active = mlflow.active_run()
        if active is None:
            self._metric_buffer.clear()
            return

        from mlflow.entities import Metric
        from mlflow import MlflowClient

        MAX_BATCH = 1000  # mlflow hard cap
        entries = [
            Metric(key=k, value=float(v), timestamp=ts, step=step)
            for step, metrics, ts in self._metric_buffer
            for k, v in metrics.items()
        ]
        self._metric_buffer.clear()

        client = MlflowClient()
        run_id = active.info.run_id
        for i in range(0, len(entries), MAX_BATCH):
            client.log_batch(run_id, metrics=entries[i : i + MAX_BATCH])

    @staticmethod
    def _save_checkpoint(state, path):
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)          # atomic on POSIX

    @staticmethod
    def _setup_mlflow(base_dir: Path, exp_name: str):
        # One shared database for every run. A per-run database would make
        # mlflow re-run its whole schema migration each time, which on the
        # NTFS project drive costs ~40 s per run (hundreds of fsync-ed
        # transactions); here it happens once. It also means a single
        # `mlflow ui` shows every run instead of one UI per run directory.
        # mlflow rejects a relative "file://" artifact location, so anchor the
        # paths before building the URIs.
        base_dir = Path(base_dir).resolve()
        artifacts = base_dir / "mlartifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        db = base_dir / "mlflow.db"

        # WAL before mlflow touches the file, so the schema creation runs under
        # it too. Readers (mlflow ui) then never lock the writers, and the
        # 20 s busy-timeout mlflow sets by default covers concurrent --jobs
        # runs, which only write once every `_log_every` epochs.
        Trainer._enable_wal(db)
        uri = f"sqlite:///{db}"

        # The very first connection builds mlflow's schema. Processes that
        # start together race on that -- launching one sweep per terminal, or
        # `--jobs`, otherwise loses all but one of them to "table experiments
        # already exists" / "disk I/O error". The losers only have to look
        # again once the winner has finished; afterwards this loop costs one
        # attempt.
        for attempt in range(6):
            try:
                mlflow.set_tracking_uri(uri)
                if mlflow.get_experiment_by_name(exp_name) is None:
                    mlflow.create_experiment(
                        exp_name, artifact_location=artifacts.as_uri()
                    )
                mlflow.set_experiment(exp_name)
                break
            except Exception as e:
                if attempt == 5:
                    raise
                logging.info(
                    f"mlflow store busy ({type(e).__name__}), "
                    f"retry {attempt + 1}/5"
                )
                time.sleep(2 * (attempt + 1))

        logging.info(f"mlflow -> {db}   (cd {base_dir} && mlflow ui)")

    @staticmethod
    def _enable_wal(db_path: Path):
        """Put the tracking database in WAL mode, at most once.

        The mode is stored in the database header, so it survives and only has
        to be set on a fresh file. Setting it needs a brief exclusive lock, and
        several `--jobs` runs starting together used to collide on it -- on the
        NTFS project drive that surfaces as `disk I/O error` and killed the
        run. Check first, and never let this step break training: WAL is a
        performance nicety, not a requirement.
        """
        import sqlite3

        db_path.parent.mkdir(parents=True, exist_ok=True)
        if db_path.exists():
            # Already initialised by an earlier run; don't open a second
            # connection to a database other jobs are writing to.
            return
        try:
            conn = sqlite3.connect(str(db_path), timeout=30)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            finally:
                conn.close()
        except sqlite3.Error as e:
            logging.warning(f"Could not enable WAL on {db_path}: {e}")

    def run(self, experiment_name):
        best_val_loss = float("inf")
        max_patience = self.config["training"]["patience"]
        epochs = self.config["training"]["epochs"]
        patience_counter = 0

        split = self.config["split_method"]["approach"]
        seed = self.config.get("training", {}).get("seed")
        base_dir = OUTPUTS / f"{self.config['paths']['save_dir']}_{split}"
        save_dir = base_dir / f"seed_{seed}" if seed is not None else base_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{experiment_name}_best.pt"

        # Config snapshot
        cfg_snapshot_path = save_dir / f"{experiment_name}_best.json"
        with open(cfg_snapshot_path, "w") as f:
            json.dump(self.config["model"], f, indent=2)

        # ── MLflow setup: one shared SQLite db + WAL ────────────────────────
        # Checkpoints stay in save_dir; only the tracking store is shared, so
        # every run of the sweep shows up in a single `mlflow ui`.
        mlflow_dir = OUTPUTS / self.config["paths"].get(
            "mlflow_dir", "mlflow"
        )
        self._setup_mlflow(mlflow_dir, self.config["experiment"]["name"])

        # All runs now live in one database, so the name has to say which
        # split/seed this is; the same values are also logged as params.
        run_name = f"{experiment_name}__{split}"
        if seed is not None:
            run_name += f"__seed_{seed}"

        # ── Metric buffer ───────────────────────────────────────────────────
        self._metric_buffer = []          # list of (step, dict, ts_ms)
        self._log_every = 10              # flush every 10 epochs

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(self.flatten_config(self.config))

            logging.info("-----Starting Training-----")

            try:
                for epoch in range(epochs):
                    logging.info(f"Epoch: {epoch + 1}/{epochs}")

                    train_loss, train_time, avg_grads = self._train_on_epoch()
                    val_loss, val_time = self._eval_on_epoch()

                    # ── Build one dict for this epoch (no individual log calls) ─
                    epoch_metrics = {}
                    if avg_grads:
                        epoch_metrics.update(
                            {f"grad_{k.replace('.', '_')}": v for k, v in avg_grads.items()}
                        )
                    lr = self.optimizer.param_groups[0]["lr"]
                    epoch_metrics.update(
                        {
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "learning_rate": lr,
                            "train_time": train_time,
                            "val_time": val_time,
                        }
                    )

                    improved = val_loss < best_val_loss
                    if improved:
                        prev_best = best_val_loss
                        best_val_loss = val_loss
                        epoch_metrics["best_val_loss"] = best_val_loss

                    # ── One buffered append, zero IO ────────────────────────────
                    self._log_metrics(epoch_metrics, step=epoch)

                    logging.info(
                        f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}\n"
                        f"Train Time: {train_time:.2f}s | Val Time: {val_time:.2f}s\n"
                        f"LR: {lr:.2e}"
                    )

                    if improved:
                        logging.info(
                            f"Val loss improved: {prev_best:.6f} -> {val_loss:.6f}"
                        )
                        if self.save_model:
                            self._save_checkpoint(
                                self._raw_model.state_dict(), save_path
                            )
                            logging.info(f"Model saved to {save_path}")
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    if patience_counter >= max_patience:
                        logging.info(
                            f"Early stopping after {max_patience} epochs with no improvement."
                        )
                        break

                    if self.scheduler:
                        if isinstance(
                            self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                        ):
                            self.scheduler.step(val_loss)
                        else:
                            self.scheduler.step()

                    logging.info("===================================")

            finally:
                # Final flush: whatever is left in the buffer goes to disk in one
                # shot. In `finally` so a crash or Ctrl-C still lands the last
                # (up to `_log_every`) buffered epochs.
                self._flush_metrics()

        logging.info("===================================")
        logging.info(f"Training finished. Best val loss: {best_val_loss:.6f}")

    def run_optuna(self, trial, experiment_name):
        best_val_loss = float("inf")
        max_patience = self.config["training"]["patience"]
        epochs = self.config["training"]["epochs"]
        patience_counter = 0
        best_model_path = None

        split = self.config["split_method"]["approach"]
        optuna_dir = OUTPUTS / f"{self.config['paths']['save_dir_optim']}_{split}"
        optuna_dir.mkdir(parents=True, exist_ok=True)

        # ── MLflow: SQLite + WAL (not file://) ──────────────────────────────
        self._setup_mlflow(optuna_dir, self.config["experiment"]["name"])

        # ── Metric buffer ───────────────────────────────────────────────────
        self._metric_buffer = []
        self._log_every = 10

        with mlflow.start_run(run_name=f"trial_{trial.number}"):
            mlflow.log_params(self.flatten_config(self.config))
            mlflow.log_param("trial_number", trial.number)

            logging.info(f"----- Starting Training for Optuna Trial {trial.number} -----")

            try:
                for epoch in range(epochs):
                    logging.info(f"Epoch: {epoch + 1}/{epochs}")

                    train_loss, train_time, avg_grads = self._train_on_epoch()
                    val_loss, val_time = self._eval_on_epoch()

                    # ── Build one dict, zero IO ─────────────────────────────
                    epoch_metrics = {}
                    if avg_grads:
                        epoch_metrics.update(
                            {f"grad_{k.replace('.', '_')}": v for k, v in avg_grads.items()}
                        )

                    lr = self.optimizer.param_groups[0]["lr"]
                    epoch_metrics.update(
                        {
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "learning_rate": lr,
                            "train_time": train_time,
                            "val_time": val_time,
                        }
                    )

                    improved = val_loss < best_val_loss
                    if improved:
                        prev_best = best_val_loss
                        best_val_loss = val_loss
                        epoch_metrics["best_val_loss"] = best_val_loss

                    # ── Buffered append (no sqlite write here) ──────────────
                    self._log_metrics(epoch_metrics, step=epoch)

                    if improved:
                        logging.info(f"Val loss improved: {prev_best:.6f} -> {val_loss:.6f}")
                        patience_counter = 0
                        if self.save_model:
                            tmp_path = optuna_dir / f"{experiment_name}_trial_{trial.number}_tmp.pt"
                            self._save_checkpoint(self._raw_model.state_dict(), tmp_path)
                            best_model_path = str(tmp_path)
                    else:
                        patience_counter += 1

                    if patience_counter >= max_patience:
                        logging.info(f"Early stopping after {max_patience} epochs with no improvement")
                        break

                    if self.scheduler is not None:
                        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            self.scheduler.step(val_loss)
                        else:
                            self.scheduler.step()

                    trial.report(val_loss, epoch)
                    if trial.should_prune():
                        logging.info(f"Trial {trial.number} pruned at epoch {epoch}")
                        raise optuna.exceptions.TrialPruned()

            finally:
                # ── Flush whatever is left in the buffer ─────────────────────
                # (critical: a pruned trial still has buffered epochs that
                #  should land in mlflow before the run closes)
                self._flush_metrics()

                if best_model_path and os.path.exists(best_model_path):
                    completed = trial.study.get_trials(
                        deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]
                    )
                    is_new_overall_best = (
                        not completed or best_val_loss < trial.study.best_value
                    )

                    final_model_path = optuna_dir / f"{experiment_name}_best.pt"
                    if is_new_overall_best:
                        # Same directory, so os.replace is atomic on POSIX:
                        # readers never see a half-written .pt, and the weights
                        # do not go through a needless load/save round-trip.
                        os.replace(best_model_path, final_model_path)
                        mlflow.log_artifact(
                            str(final_model_path), artifact_path="models"
                        )
                        logging.info(
                            f"Trial {trial.number} is new overall best "
                            f"(val_loss={best_val_loss:.6f}); saved to {final_model_path}"
                        )
                    else:
                        os.remove(best_model_path)

        return best_val_loss
