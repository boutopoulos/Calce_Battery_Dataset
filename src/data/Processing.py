import warnings
import pandas as pd
import numpy as np
import joblib
import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

load_dotenv()
from src.utils.paths import PROJECT_ROOT, DATA_CLEANED


class Process:
    def __init__(self):
        df_35 = pd.read_pickle(DATA_CLEANED / "CS2_35.pkl")
        df_36 = pd.read_pickle(DATA_CLEANED / "CS2_36.pkl")
        df_37 = pd.read_pickle(DATA_CLEANED / "CS2_37.pkl")
        df_38 = pd.read_pickle(DATA_CLEANED / "CS2_38.pkl")

        self.cs2_35_HI = self.create_3d_tensor(df_35)
        self.cs2_36_HI = self.create_3d_tensor(df_36)
        self.cs2_37_HI = self.create_3d_tensor(df_37)
        self.cs2_38_HI = self.create_3d_tensor(df_38)

        self.cs2_35_capacity = df_35["capacity_Ah"].values
        self.cs2_36_capacity = df_36["capacity_Ah"].values
        self.cs2_37_capacity = df_37["capacity_Ah"].values
        self.cs2_38_capacity = df_38["capacity_Ah"].values

    def create_3d_tensor(self, df, seq_length=128):

        V = np.array(df["voltage_sequence"].tolist(), dtype=np.float32)
        I = np.array(df["current_sequence"].tolist(), dtype=np.float32)

        col = (
            "resistance_sequence"
            if "resistance_sequence" in df.columns
            else "internal_resistance_Ohm"
        )
        R_list = df[col].tolist()

        first_item = R_list[0]

        if isinstance(first_item, (list, np.ndarray)):
            if len(first_item) == seq_length:
                R = np.array(R_list, dtype=np.float32)
            else:
                scalars = np.array([item[0] for item in R_list], dtype=np.float32)
                R = np.repeat(scalars[:, np.newaxis], seq_length, axis=1)
        else:
            scalars = np.array(R_list, dtype=np.float32)
            R = np.repeat(scalars[:, np.newaxis], seq_length, axis=1)

        X = np.stack([V, I, R], axis=-1)

        return X

    def split_by_batches(self, train_ids: list, val_ids: list, test_ids: list):
        """
        train_ids / val_ids / test_ids: lists of battery names, e.g.
            train_ids=["CS2_35","CS2_36"], val_ids=["CS2_37"], test_ids=["CS2_38"]
        All 4 batteries must be assigned; no battery may appear in more than one split.
        """
        all_ids = train_ids + val_ids + test_ids
        assert sorted(all_ids) == ["CS2_35", "CS2_36", "CS2_37", "CS2_38"], \
            "Exactly the 4 batteries must be assigned across train/val/test with no repeats."

        battery_X = {
            "CS2_35": self.cs2_35_HI, "CS2_36": self.cs2_36_HI,
            "CS2_37": self.cs2_37_HI, "CS2_38": self.cs2_38_HI,
        }
        battery_y = {
            "CS2_35": self.cs2_35_capacity, "CS2_36": self.cs2_36_capacity,
            "CS2_37": self.cs2_37_capacity, "CS2_38": self.cs2_38_capacity,
        }

        X_train = np.concatenate([battery_X[b] for b in train_ids], axis=0)
        y_train = np.concatenate([battery_y[b] for b in train_ids], axis=0)

        idx = np.random.permutation(len(X_train))
        X_train, y_train = X_train[idx], y_train[idx]

        X_val = np.concatenate([battery_X[b] for b in val_ids], axis=0)
        y_val = np.concatenate([battery_y[b] for b in val_ids], axis=0)

        X_test = np.concatenate([battery_X[b] for b in test_ids], axis=0)
        y_test = np.concatenate([battery_y[b] for b in test_ids], axis=0)

        train_tag = "_".join(b.replace("CS2_", "") for b in train_ids)
        val_tag   = "_".join(b.replace("CS2_", "") for b in val_ids)
        test_tag  = "_".join(b.replace("CS2_", "") for b in test_ids)
        split_name = f"batch_{train_tag}__val_{val_tag}__test_{test_tag}"

        n_train, seq_len, n_feat = X_train.shape
        n_val = X_val.shape[0]
        n_test = X_test.shape[0]

        logging.info("Scaling the data")
        try:
            scaler_hi = StandardScaler()
            X_train_scaled = scaler_hi.fit_transform(
                X_train.reshape(n_train * seq_len, n_feat)
            )
            X_val_scaled = scaler_hi.transform(X_val.reshape(n_val * seq_len, n_feat))
            X_test_scaled = scaler_hi.transform(X_test.reshape(n_test * seq_len, n_feat))

            scaler_cap = StandardScaler()
            y_train_scaled = scaler_cap.fit_transform(y_train.reshape(-1, 1))
            y_val_scaled = scaler_cap.transform(y_val.reshape(-1, 1))
            y_test_scaled = scaler_cap.transform(y_test.reshape(-1, 1))

            X_train_scaled = X_train_scaled.reshape(n_train, seq_len, n_feat)
            X_val_scaled = X_val_scaled.reshape(n_val, seq_len, n_feat)
            X_test_scaled = X_test_scaled.reshape(n_test, seq_len, n_feat)

            y_train_scaled = y_train_scaled.squeeze(-1)
            y_val_scaled = y_val_scaled.squeeze(-1)
            y_test_scaled = y_test_scaled.squeeze(-1)
            logging.info("Scaling finished")
        except Exception as e:
            logging.error(f"Error scaling the data: {e}")
            raise

        split_dir = DATA_CLEANED / split_name
        for sub in ("train", "val", "test", "scalers"):
            (split_dir / sub).mkdir(parents=True, exist_ok=True)

        logging.info("Saving the data")
        try:
            joblib.dump(scaler_hi, split_dir / "scalers" / "scaler_hi.pkl")
            joblib.dump(scaler_cap, split_dir / "scalers" / "scaler_cap.pkl")

            np.save(split_dir / "train" / "X_train_scaled.npy", X_train_scaled)
            np.save(split_dir / "val" / "X_val_scaled.npy", X_val_scaled)
            np.save(split_dir / "test" / "X_test_scaled.npy", X_test_scaled)

            np.save(split_dir / "train" / "y_train_scaled.npy", y_train_scaled)
            np.save(split_dir / "val" / "y_val_scaled.npy", y_val_scaled)
            np.save(split_dir / "test" / "y_test_scaled.npy", y_test_scaled)
        except Exception as e:
            logging.error(f"Error saving the data: {e}")
            raise
        
    def split_by_percentage(self, train_pct=0.7, val_pct=0.2, test_pct=0.1):
        assert abs(train_pct + val_pct + test_pct - 1.0) < 1e-6, "Percentages must sum to 1.0"

        batteries_X = [self.cs2_35_HI, self.cs2_36_HI, self.cs2_37_HI, self.cs2_38_HI]
        batteries_y = [self.cs2_35_capacity, self.cs2_36_capacity, self.cs2_37_capacity, self.cs2_38_capacity]

        X_trains, X_vals, X_tests = [], [], []
        y_trains, y_vals, y_tests = [], [], []

        for X_cell, y_cell in zip(batteries_X, batteries_y):
            n = len(X_cell)
            i_train = int(n * train_pct)
            i_val = int(n * (train_pct + val_pct))

            X_trains.append(X_cell[:i_train])
            X_vals.append(X_cell[i_train:i_val])
            X_tests.append(X_cell[i_val:])

            y_trains.append(y_cell[:i_train])
            y_vals.append(y_cell[i_train:i_val])
            y_tests.append(y_cell[i_val:])

        X_train = np.concatenate(X_trains, axis=0)
        X_val = np.concatenate(X_vals, axis=0)
        X_test = np.concatenate(X_tests, axis=0)
        y_train = np.concatenate(y_trains, axis=0)
        y_val = np.concatenate(y_vals, axis=0)
        y_test = np.concatenate(y_tests, axis=0)

        idx = np.random.permutation(len(X_train))
        X_train, y_train = X_train[idx], y_train[idx]

        n_train, seq_len, n_feat = X_train.shape
        n_val = X_val.shape[0]
        n_test = X_test.shape[0]

        logging.info("Scaling the data")
        try:
            scaler_hi = StandardScaler()
            X_train_scaled = scaler_hi.fit_transform(X_train.reshape(n_train * seq_len, n_feat))
            X_val_scaled = scaler_hi.transform(X_val.reshape(n_val * seq_len, n_feat))
            X_test_scaled = scaler_hi.transform(X_test.reshape(n_test * seq_len, n_feat))

            scaler_cap = StandardScaler()
            y_train_scaled = scaler_cap.fit_transform(y_train.reshape(-1, 1))
            y_val_scaled = scaler_cap.transform(y_val.reshape(-1, 1))
            y_test_scaled = scaler_cap.transform(y_test.reshape(-1, 1))

            X_train_scaled = X_train_scaled.reshape(n_train, seq_len, n_feat)
            X_val_scaled = X_val_scaled.reshape(n_val, seq_len, n_feat)
            X_test_scaled = X_test_scaled.reshape(n_test, seq_len, n_feat)

            y_train_scaled = y_train_scaled.squeeze(-1)
            y_val_scaled = y_val_scaled.squeeze(-1)
            y_test_scaled = y_test_scaled.squeeze(-1)
            logging.info("Scaling finished")
        except Exception as e:
            logging.error(f"Error scaling the data: {e}")
            raise

        split_name = f"{int(train_pct*100)}_{int(val_pct*100)}_{int(test_pct*100)}"
        split_dir = DATA_CLEANED / split_name
        for sub in ("train", "val", "test", "scalers"):
            (split_dir / sub).mkdir(parents=True, exist_ok=True)

        logging.info(f"Saving the data to {split_dir}")
        try:
            joblib.dump(scaler_hi, split_dir / "scalers" / "scaler_hi.pkl")
            joblib.dump(scaler_cap, split_dir / "scalers" / "scaler_cap.pkl")

            np.save(split_dir / "train" / "X_train_scaled.npy", X_train_scaled)
            np.save(split_dir / "val" / "X_val_scaled.npy", X_val_scaled)
            np.save(split_dir / "test" / "X_test_scaled.npy", X_test_scaled)

            np.save(split_dir / "train" / "y_train_scaled.npy", y_train_scaled)
            np.save(split_dir / "val" / "y_val_scaled.npy", y_val_scaled)
            np.save(split_dir / "test" / "y_test_scaled.npy", y_test_scaled)
            logging.info(f"Split '{split_name}' saved successfully")
        except Exception as e:
            logging.error(f"Error saving the data: {e}")
            raise
