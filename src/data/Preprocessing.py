import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd
import os
import re
import json
from pathlib import Path
import logging
import numpy as np
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from scipy.interpolate import interp1d
from datetime import datetime


load_dotenv()
from src.utils.paths import PROJECT_ROOT, RAW_DATA, DATA_CLEANED, OUTPUTS

DATA_CLEANED.mkdir(parents=True, exist_ok=True)
(OUTPUTS / "figures").mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class OverlappingExportError(RuntimeError):
    """A raw file overlaps in time with a file already read, without being a copy of it."""


# Cycles removed after visual inspection of the capacity trace, keyed by the
# exported file and the cycle's local Cycle_Index in it, so that the list does
# not depend on row positions (the removal rule is checked in
# notebooks/Results.ipynb, section 24). Comment: cycle start (Date_Time) and capacity.
NOISY_CYCLES = {
    "CS2_35": [
        ("CS2_35_9_7_10.xlsx", 6),  # 2010-09-01 06:41, 0.9709 Ah
        ("CS2_35_9_8_10.xlsx", 7),  # 2010-09-08 05:59, 0.9168 Ah
        ("CS2_35_9_21_10.xlsx", 22),  # 2010-09-17 11:43, 0.9022 Ah
        ("CS2_35_9_21_10.xlsx", 41),  # 2010-09-20 01:16, 0.9198 Ah
        ("CS2_35_9_30_10.xlsx", 2),  # 2010-09-21 19:02, 0.8949 Ah
        ("CS2_35_9_30_10.xlsx", 14),  # 2010-09-23 09:17, 0.8813 Ah
        ("CS2_35_9_30_10.xlsx", 23),  # 2010-09-24 13:42, 0.9014 Ah
        ("CS2_35_10_15_10.xlsx", 17),  # 2010-10-10 20:02, 0.9291 Ah
        ("CS2_35_10_15_10.xlsx", 28),  # 2010-10-12 07:42, 0.8869 Ah
        ("CS2_35_10_29_10.xlsx", 27),  # 2010-10-26 00:45, 0.8600 Ah
        ("CS2_35_11_01_10.xlsx", 10),  # 2010-10-30 14:47, 0.9225 Ah
        ("CS2_35_11_23_10.xlsx", 29),  # 2010-11-20 05:31, 0.8612 Ah
        ("CS2_35_12_06_10.xlsx", 42),  # 2010-12-04 17:58, 0.8095 Ah
        ("CS2_35_12_06_10.xlsx", 45),  # 2010-12-05 02:30, 0.8091 Ah
        ("CS2_35_12_13_10.xlsx", 39),  # 2010-12-11 09:47, 0.7750 Ah
        ("CS2_35_12_20_10.xlsx", 30),  # 2010-12-17 04:28, 0.7376 Ah
        ("CS2_35_12_20_10.xlsx", 49),  # 2010-12-19 12:25, 0.7576 Ah
        ("CS2_35_1_10_11.xlsx", 9),  # 2011-01-04 07:57, 0.6713 Ah
        ("CS2_35_1_18_11.xlsx", 3),  # 2011-01-10 17:14, 0.6391 Ah
        ("CS2_35_1_18_11.xlsx", 9),  # 2011-01-11 08:32, 0.6218 Ah
        ("CS2_35_1_18_11.xlsx", 17),  # 2011-01-12 04:52, 0.5965 Ah
        ("CS2_35_1_18_11.xlsx", 27),  # 2011-01-13 06:03, 0.5669 Ah
        ("CS2_35_1_18_11.xlsx", 39),  # 2011-01-14 11:56, 0.5417 Ah
        ("CS2_35_1_24_11.xlsx", 41),  # 2011-01-22 14:10, 0.4228 Ah
        ("CS2_35_2_4_11.xlsx", 21),  # 2011-02-01 22:03, 0.2674 Ah
        ("CS2_35_2_4_11.xlsx", 25),  # 2011-02-02 03:55, 0.2588 Ah
        ("CS2_35_2_4_11.xlsx", 26),  # 2011-02-02 04:37, 0.2462 Ah
        ("CS2_35_2_4_11.xlsx", 31),  # 2011-02-02 12:05, 0.2563 Ah
    ],
    "CS2_36": [
        ("CS2_36_9_7_10.xlsx", 6),  # 2010-09-01 06:57, 0.9900 Ah
        ("CS2_36_9_7_10.xlsx", 29),  # 2010-09-04 13:26, 0.9567 Ah
        ("CS2_36_9_7_10.xlsx", 30),  # 2010-09-04 16:09, 0.9560 Ah
        ("CS2_36_9_7_10.xlsx", 35),  # 2010-09-05 08:29, 0.9513 Ah
        ("CS2_36_9_7_10.xlsx", 44),  # 2010-09-06 14:22, 0.1009 Ah
        ("CS2_36_9_14_10.xlsx", 13),  # 2010-09-09 01:30, 0.9539 Ah
        ("CS2_36_9_14_10.xlsx", 20),  # 2010-09-10 00:27, 0.9494 Ah
        ("CS2_36_9_21_10.xlsx", 26),  # 2010-09-18 01:33, 0.9373 Ah
        ("CS2_36_9_30_10.xlsx", 8),  # 2010-09-22 15:06, 0.9190 Ah
        ("CS2_36_9_30_10.xlsx", 32),  # 2010-09-25 21:50, 0.9376 Ah
        ("CS2_36_10_04_10.xlsx", 8),  # 2010-10-01 14:45, 0.1471 Ah
        ("CS2_36_10_14_10.xlsx", 50),  # 2010-10-13 02:37, 0.8933 Ah
        ("CS2_36_10_21_10.xlsx", 21),  # 2010-10-17 05:37, 0.9036 Ah
        ("CS2_36_10_21_10.xlsx", 25),  # 2010-10-17 18:02, 0.9042 Ah
        ("CS2_36_10_28_10.xlsx", 26),  # 2010-10-24 19:08, 0.8810 Ah
        ("CS2_36_11_24_10.xlsx", 4),  # 2010-11-22 22:26, 0.7746 Ah
        ("CS2_36_11_24_10.xlsx", 17),  # 2010-11-24 12:40, 0.2751 Ah
        ("CS2_36_12_13_10.xlsx", 21),  # 2010-12-08 21:46, 0.6974 Ah
        ("CS2_36_12_13_10.xlsx", 28),  # 2010-12-09 16:44, 0.6673 Ah
        ("CS2_36_12_13_10.xlsx", 32),  # 2010-12-10 03:09, 0.6919 Ah
        ("CS2_36_12_20_10.xlsx", 31),  # 2010-12-16 23:27, 0.6542 Ah
        ("CS2_36_12_20_10.xlsx", 32),  # 2010-12-17 01:18, 0.6520 Ah
        ("CS2_36_12_20_10.xlsx", 33),  # 2010-12-17 03:11, 0.7719 Ah
        ("CS2_36_1_10_11.xlsx", 12),  # 2011-01-04 14:43, 0.5075 Ah
        ("CS2_36_1_10_11.xlsx", 36),  # 2011-01-06 23:40, 0.4333 Ah
        ("CS2_36_1_18_11.xlsx", 28),  # 2011-01-12 23:55, 0.4052 Ah
        ("CS2_36_1_24_11.xlsx", 8),  # 2011-01-19 03:08, 0.3194 Ah
        ("CS2_36_2_3_11.xlsx", 17),  # 2011-02-01 04:15, 0.1448 Ah
        ("CS2_36_2_3_11.xlsx", 34),  # 2011-02-01 21:17, 0.1367 Ah
    ],
    "CS2_37": [
        ("CS2_37_8_30_10.xlsx", 14),  # 2010-08-21 11:58, 0.9992 Ah
        ("CS2_37_9_7_10.xlsx", 8),  # 2010-09-01 13:32, 0.9666 Ah
        ("CS2_37_9_7_10.xlsx", 29),  # 2010-09-04 11:31, 0.9302 Ah
        ("CS2_37_9_7_10.xlsx", 38),  # 2010-09-05 16:44, 0.9222 Ah
        ("CS2_37_9_7_10.xlsx", 41),  # 2010-09-06 01:58, 0.9150 Ah
        ("CS2_37_9_14_10.xlsx", 15),  # 2010-09-09 07:04, 0.9058 Ah
        ("CS2_37_9_14_10.xlsx", 29),  # 2010-09-11 04:08, 0.9154 Ah
        ("CS2_37_9_21_10.xlsx", 42),  # 2010-09-20 03:11, 0.9042 Ah
        ("CS2_37_9_28_10.xlsx", 8),  # 2010-09-22 14:33, 0.8955 Ah
        ("CS2_37_10_05_10.xlsx", 9),  # 2010-10-05 14:11, 0.8435 Ah
        ("CS2_37_10_14_10.xlsx", 3),  # 2010-10-06 16:05, 0.8731 Ah
        ("CS2_37_10_14_10.xlsx", 14),  # 2010-10-08 02:56, 0.8688 Ah
        ("CS2_37_10_14_10.xlsx", 36),  # 2010-10-11 00:50, 0.8878 Ah
        ("CS2_37_10_21_10.xlsx", 12),  # 2010-10-15 22:52, 0.8657 Ah
        ("CS2_37_10_21_10.xlsx", 34),  # 2010-10-18 20:30, 0.8546 Ah
        ("CS2_37_11_15_10.xlsx", 16),  # 2010-11-10 11:25, 0.8162 Ah
        ("CS2_37_11_15_10.xlsx", 23),  # 2010-11-11 08:21, 0.8084 Ah
        ("CS2_37_11_22_10.xlsx", 14),  # 2010-11-17 04:54, 0.7973 Ah
        ("CS2_37_11_22_10.xlsx", 33),  # 2010-11-19 14:07, 0.7500 Ah
        ("CS2_37_12_13_10.xlsx", 14),  # 2010-12-08 02:14, 0.7149 Ah
        ("CS2_37_12_13_10.xlsx", 38),  # 2010-12-10 22:06, 0.6875 Ah
        ("CS2_37_12_20_10.xlsx", 43),  # 2010-12-18 08:54, 0.6605 Ah
        ("CS2_37_12_23_10.xlsx", 23),  # 2010-12-22 23:30, 0.6464 Ah
        ("CS2_37_1_10_11.xlsx", 25),  # 2011-01-06 00:06, 0.5610 Ah
        ("CS2_37_1_18_11.xlsx", 2),  # 2011-01-10 14:13, 0.5441 Ah
        ("CS2_37_1_24_11.xlsx", 9),  # 2011-01-19 05:56, 0.3670 Ah
        ("CS2_37_1_24_11.xlsx", 15),  # 2011-01-19 17:10, 0.3647 Ah
        ("CS2_37_1_28_11.xlsx", 45),  # 2011-01-27 12:33, 0.2159 Ah
    ],
    "CS2_38": [
        ("CS2_38_9_7_10.xlsx", 16),  # 2010-09-02 18:34, 0.8972 Ah
        ("CS2_38_9_7_10.xlsx", 35),  # 2010-09-05 11:40, 0.8894 Ah
        ("CS2_38_9_14_10.xlsx", 25),  # 2010-09-10 18:46, 0.8827 Ah
        ("CS2_38_9_21_10.xlsx", 30),  # 2010-09-18 12:44, 0.9091 Ah
        ("CS2_38_9_28_10.xlsx", 14),  # 2010-09-23 10:08, 0.8895 Ah
        ("CS2_38_9_28_10.xlsx", 24),  # 2010-09-24 17:53, 0.9118 Ah
        ("CS2_38_9_28_10.xlsx", 33),  # 2010-09-25 22:28, 0.9173 Ah
        ("CS2_38_10_05_10.xlsx", 3),  # 2010-10-04 18:48, 0.8870 Ah
        ("CS2_38_10_05_10.xlsx", 9),  # 2010-10-05 13:31, 0.8341 Ah
        ("CS2_38_10_14_10.xlsx", 49),  # 2010-10-12 19:50, 0.8652 Ah
        ("CS2_38_10_28_10.xlsx", 3),  # 2010-10-21 16:28, 0.8288 Ah
        ("CS2_38_10_28_10.xlsx", 12),  # 2010-10-22 20:19, 0.8397 Ah
        ("CS2_38_11_08_10.xlsx", 2),  # 2010-11-01 16:00, 0.8384 Ah
        ("CS2_38_11_08_10.xlsx", 14),  # 2010-11-03 04:52, 0.8323 Ah
        ("CS2_38_11_08_10.xlsx", 25),  # 2010-11-04 14:35, 0.8278 Ah
        ("CS2_38_11_08_10.xlsx", 49),  # 2010-11-07 16:53, 0.8480 Ah
        ("CS2_38_11_22_10.xlsx", 39),  # 2010-11-20 10:12, 0.8086 Ah
        ("CS2_38_11_22_10.xlsx", 49),  # 2010-11-21 16:06, 0.8115 Ah
        ("CS2_38_11_24_10.xlsx", 7),  # 2010-11-23 07:44, 0.7700 Ah
        ("CS2_38_12_06_10.xlsx", 47),  # 2010-12-05 03:15, 0.7663 Ah
        ("CS2_38_12_13_10.xlsx", 21),  # 2010-12-09 00:08, 0.7425 Ah
        ("CS2_38_12_13_10.xlsx", 31),  # 2010-12-10 04:55, 0.7150 Ah
        ("CS2_38_12_20_10.xlsx", 3),  # 2010-12-13 18:33, 0.6974 Ah
        ("CS2_38_12_20_10.xlsx", 46),  # 2010-12-18 22:16, 0.7172 Ah
        ("CS2_38_12_20_10.xlsx", 48),  # 2010-12-19 03:13, 0.7165 Ah
        ("CS2_38_12_23_10.xlsx", 21),  # 2010-12-22 21:15, 0.7075 Ah
        ("CS2_38_1_10_11.xlsx", 15),  # 2011-01-04 23:38, 0.6322 Ah
        ("CS2_38_1_10_11.xlsx", 45),  # 2011-01-08 05:46, 0.5676 Ah
        ("CS2_38_1_24_11.xlsx", 4),  # 2011-01-18 20:30, 0.4751 Ah
        ("CS2_38_1_24_11.xlsx", 13),  # 2011-01-19 16:28, 0.4560 Ah
        ("CS2_38_1_28_11.xlsx", 33),  # 2011-01-27 02:41, 0.2971 Ah
        ("CS2_38_2_4_11.xlsx", 45),  # 2011-02-03 09:59, 0.2058 Ah
    ],
}


class Preprocessing:
    def __init__(self, FIXED_SEQ_LENGTH=128):
        self.filed_seq_length = FIXED_SEQ_LENGTH

    # --- Helper Function ---
    def get_date_from_filename(self, filename):
        """
        Parses a filename like 'CS2_35_10_15_10.xlsx' and returns a
        datetime object (Oct 15, 2010).
        """
        match = re.search(r"_(\d{1,2})_(\d{1,2})_(\d{2})\.(xls|xlsx)$", filename)
        if match:
            month = int(match.group(1))
            day = int(match.group(2))
            year = int(f"20{match.group(3)}")  # Convert '10' to 2010
            return datetime(year, month, day)
        return datetime.now()  # Return current time if no date found

    def read_data(self):
        BASE_DATA_DIR = RAW_DATA
        BATTERY_FOLDERS = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

        all_battery_data_list = []

        # --- Main Processing Loop ---

        # Loop 1: Iterate through each battery's main folder
        for battery_folder_name in BATTERY_FOLDERS:
            folder_path = os.path.join(BASE_DATA_DIR, battery_folder_name)

            logging.info(f"--- Processing Battery Folder: {battery_folder_name} ---")

            if not os.path.isdir(folder_path):
                logging.info(f"Warning: Folder not found, skipping: {folder_path}")
                continue

            try:
                all_excel_files = [
                    f for f in os.listdir(folder_path) if f.endswith((".xls", ".xlsx"))
                ]
            except Exception as e:
                logging.info(f"Error reading directory {folder_path}: {e}")
                continue

            sorted_files = sorted(all_excel_files, key=self.get_date_from_filename)
            logging.info(f"Found {len(sorted_files)} files, sorting chronologically.")

            # --- Counters for this battery ---
            master_cycle_counter = 0
            last_max_cumulative_capacity = 0.0  # Resets for each new battery
            files_read = []  # (first Date_Time, last Date_Time, file) of every file used

            # Loop 2: Iterate through each chronologically sorted Excel file
            for file_name in sorted_files:
                file_path = os.path.join(folder_path, file_name)

                try:
                    xls = pd.ExcelFile(file_path)
                    data_sheet_name = None
                    for name in xls.sheet_names:
                        if name.lower() != "info":
                            data_sheet_name = name
                            break

                    if not data_sheet_name:
                        logging.info(
                            f"Warning: No data sheet found in file {file_name}, skipping."
                        )
                        continue

                    df_chunk = pd.read_excel(xls, sheet_name=data_sheet_name)

                    # Duplicate exports: CS2_35 and CS2_38 each have
                    # two files with the same test session (_2_4_11 and _2_10_11).
                    # A file whose time range lies inside a file already read is
                    # skipped, after checking that its data are the same; a partial
                    # overlap stops the run.
                    t_first = df_chunk["Date_Time"].min()
                    t_last = df_chunk["Date_Time"].max()
                    inside = [f for a, b, f in files_read if a <= t_first and t_last <= b]
                    if inside:
                        earlier = pd.ExcelFile(os.path.join(folder_path, inside[0]))
                        earlier_df = pd.read_excel(
                            earlier,
                            sheet_name=[n for n in earlier.sheet_names if n.lower() != "info"][0],
                        )
                        if not df_chunk.equals(earlier_df):
                            raise OverlappingExportError(
                                f"{file_name} lies inside {inside[0]} but its data differ"
                            )
                        logging.info(
                            f"Skipping {file_name}: same test session as {inside[0]}"
                        )
                        self.skipped_duplicates = getattr(self, "skipped_duplicates", []) + [
                            (battery_folder_name, file_name, inside[0])
                        ]
                        continue
                    if any(a <= t_last and t_first <= b for a, b, _ in files_read):
                        raise OverlappingExportError(
                            f"{file_name} partly overlaps a file already read"
                        )
                    files_read.append((t_first, t_last, file_name))

                    # Discharge_Capacity(Ah) is cumulative within a test and starts
                    # from 0 in every file (checked on all 106 files), so the
                    # reference restarts too. Otherwise the first cycle of every
                    # file would give a negative capacity and be lost.
                    last_max_cumulative_capacity = 0.0

                    grouped_local = df_chunk.groupby("Cycle_Index")

                    # Loop 3: Process this file's local cycles
                    for local_cycle_num in sorted(grouped_local.groups.keys()):

                        cycle_data = grouped_local.get_group(local_cycle_num)

                        # 1. Calculate capacity and check for errors
                        current_max_cumulative_capacity = cycle_data[
                            "Discharge_Capacity(Ah)"
                        ].max()
                        per_cycle_capacity = (
                            current_max_cumulative_capacity
                            - last_max_cumulative_capacity
                        )

                        # 2. Filter out rest/charge cycles (cap_ah ~ 0) and glitches (cap_ah < 0)
                        if per_cycle_capacity < 0.1:
                            # This is a non-discharge cycle or a logger glitch.

                            # If capacity was negative, a logger reset happened.
                            # We must "catch up" our last_max to this new low value.
                            if per_cycle_capacity < 0:
                                last_max_cumulative_capacity = (
                                    current_max_cumulative_capacity
                                )

                            # Do not store, do not increment counter.
                            continue

                        # 3. If we are here, it's a REAL discharge cycle.
                        master_cycle_counter += 1
                        last_max_cumulative_capacity = current_max_cumulative_capacity

                        # --- Feature extraction (sequence generation) ---
                        # Positive current is charge on the Arbin: these rows are
                        # the CC-CV charge step the voltage/current inputs come from.
                        charge_data = cycle_data[cycle_data["Current(A)"] > 0.01]

                        if (
                            len(charge_data) > 10
                        ):  # enough points to interpolate
                            # raw values
                            v_raw = charge_data["Voltage(V)"].values
                            i_raw = charge_data["Current(A)"].values

                            # normalised time of this cycle, from 0 to 1
                            t_norm = np.linspace(0, 1, num=len(v_raw))

                            # the fixed grid (128 points)
                            t_fixed = np.linspace(0, 1, num=self.filed_seq_length)

                            # linear interpolation
                            f_voltage = interp1d(t_norm, v_raw, kind="linear")
                            f_current = interp1d(t_norm, i_raw, kind="linear")

                            voltage_seq = f_voltage(t_fixed)
                            current_seq = f_current(t_fixed)
                        else:
                            # no usable charge data: zeros, dropped later (drop_invalid_input)
                            voltage_seq = np.zeros(self.filed_seq_length)
                            current_seq = np.zeros(self.filed_seq_length)

                        # Internal resistance. The Arbin
                        # takes two pulse readings per cycle: one after the CC-CV
                        # charge, before the discharge (full cell), and one after the
                        # discharge (empty cell). The column holds the latest reading
                        # on every row. We take the value on the first discharge row:
                        # the reading after the charge, i.e. the latest one available
                        # when the estimate is made, before the discharge whose
                        # capacity is the target.
                        ir_col = cycle_data["Internal_Resistance(Ohm)"].values
                        dis_rows = np.flatnonzero(cycle_data["Current(A)"].values < -0.01)
                        if len(dis_rows):
                            internal_res_scalar = float(ir_col[dis_rows[0]])
                            if not np.allclose(ir_col[dis_rows], internal_res_scalar):
                                self.ir_not_constant = getattr(self, "ir_not_constant", 0) + 1
                        else:  # no discharge rows: latest reading of the charge
                            internal_res_scalar = float(
                                charge_data["Internal_Resistance(Ohm)"].values[-1]
                            )
                            self.ir_no_discharge = getattr(self, "ir_no_discharge", 0) + 1
                        # as a constant sequence, the same length as V and I
                        resistance_seq = np.full(
                            self.filed_seq_length, internal_res_scalar
                        )
                        # Store all collected data in our main list
                        all_battery_data_list.append(
                            {
                                "battery": battery_folder_name,
                                "cycle": master_cycle_counter,
                                "capacity_Ah": per_cycle_capacity,
                                "voltage_sequence": voltage_seq,  # array of 128 points
                                "current_sequence": current_seq,  # array of 128 points
                                "internal_resistance_Ohm": resistance_seq,
                                # Provenance: a stable key for the cycle that does
                                # not depend on its row position (remove_noise).
                                "source_file": file_name,
                                "file_cycle": int(local_cycle_num),
                                "cycle_start": cycle_data["Date_Time"].iloc[0],
                                # False when the inputs could not be built: V/I left
                                # as zeros (<= 10 charge rows) or no resistance
                                # reading yet (0). Dropped in remove_noise.
                                "valid_input": bool(
                                    len(charge_data) > 10
                                    and np.isfinite(internal_res_scalar)
                                    and internal_res_scalar > 0
                                ),
                            }
                        )

                except OverlappingExportError:
                    raise
                except Exception as e:
                    logging.info(
                        f"Error reading file {file_path}: {e}. Skipping this file."
                    )

            logging.info(
                f"Extracted {master_cycle_counter} REAL discharge cycles for this battery."
            )

        # --- End of Loop 1 ---

        # --- Final Step: Create the DNN-Ready DataFrame ---
        if not all_battery_data_list:
            logging.info("\n--- SCRIPT FAILED ---")
            logging.info("The 'all_battery_data_list' is empty. No data was processed.")
            raise RuntimeError(
                "No battery data was processed; check RAW_DATA path and folder contents."
            )
        else:
            self.final_df = pd.DataFrame(all_battery_data_list)
            self.final_df = self.final_df.fillna(0)  # Fill any potential NaNs

            logging.info("\n--- Processing Complete! ---")
            logging.info(
                "Resistance sanity: cycles whose reading changes during the "
                f"discharge: {getattr(self, 'ir_not_constant', 0)}; cycles with "
                f"no discharge rows: {getattr(self, 'ir_no_discharge', 0)}"
            )
            logging.info(
                f"Successfully processed {len(self.final_df)} total real cycles across {len(BATTERY_FOLDERS)} batteries."
            )
            logging.info(
                "First and last rows of the extracted data:"
            )

            # Show data for CS2_35
            logging.info("\nData for CS2_35:")
            cs35_df = self.final_df[self.final_df["battery"] == "CS2_35"]
            logging.info(cs35_df.head(10))
            logging.info("...")
            logging.info(cs35_df.tail(10))

        # ==================================#
        self.final_df.to_csv(f"{DATA_CLEANED}/data.csv")
        self.cs2_35 = self.final_df[self.final_df["battery"] == "CS2_35"]
        self.cs2_36 = self.final_df[self.final_df["battery"] == "CS2_36"]
        self.cs2_37 = self.final_df[self.final_df["battery"] == "CS2_37"]
        self.cs2_38 = self.final_df[self.final_df["battery"] == "CS2_38"]

    def plot(self, filename="plot"):

        cell_data = [
            (self.cs2_35, "CS2_35", "#1f77b4"),
            (self.cs2_36, "CS2_36", "#ff7f0e"),
            (self.cs2_37, "CS2_37", "#2ca02c"),
            (self.cs2_38, "CS2_38", "#d62728"),
        ]

        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)

        axes = axes.flatten()

        for ax, (data, title, color) in zip(axes, cell_data):
            ax.plot(data["cycle"], data["capacity_Ah"], color=color, linewidth=2)

            ax.set_title(title, fontsize=14, fontweight="bold")

            ax.grid(True, linestyle="--", alpha=0.7)

        axes[0].set_ylabel("Capacity (Ah)", fontsize=12)
        axes[2].set_ylabel("Capacity (Ah)", fontsize=12)
        axes[2].set_xlabel("Cycle Number", fontsize=12)
        axes[3].set_xlabel("Cycle Number", fontsize=12)

        fig.suptitle(
            "Capacity Degradation of CALCE CS2 Series Cells",
            fontsize=18,
            fontweight="bold",
            y=1.02,
        )

        plt.tight_layout()
        plt.savefig(OUTPUTS / "figures" / f"{filename}.png", bbox_inches="tight")
        plt.show()

    def plot_combined(self, filename="capacity_degradation"):
        """Single-axis version of `plot`, saved as PDF."""
        cell_data = [
            (self.cs2_35, "CS2_35", "#1f77b4"),
            (self.cs2_36, "CS2_36", "#ff7f0e"),
            (self.cs2_37, "CS2_37", "#2ca02c"),
            (self.cs2_38, "CS2_38", "#d62728"),
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        for data, title, color in cell_data:
            ax.plot(
                data["cycle"],
                data["capacity_Ah"],
                label=title,
                color=color,
                linewidth=2,
            )

        ax.set_xlabel("Cycle Number", fontsize=12)
        ax.set_ylabel("Capacity (Ah)", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.legend(loc="best")

        fig.suptitle("CS2 Series Cells", fontsize=16, fontweight="bold", y=1.05)

        plt.tight_layout()
        plt.savefig(
            OUTPUTS / "figures" / f"{filename}.pdf", format="pdf", bbox_inches="tight"
        )
        plt.show()

    def save_stats(self):
        """
        Per-battery capacity range, written *after* the noise removal.
        scripts/normalize_metrics.py reads this file to turn RMSE/MAE into
        NRMSE/NMAE, so it has to be regenerated whenever the drop lists change.
        """
        battery_stats = {
            name: {
                "max_capacity_Ah": float(df["capacity_Ah"].max()),
                "min_capacity_Ah": float(df["capacity_Ah"].min()),
            }
            for name, df in (
                ("CS2_35", self.cs2_35),
                ("CS2_36", self.cs2_36),
                ("CS2_37", self.cs2_37),
                ("CS2_38", self.cs2_38),
            )
        }

        stats_path = DATA_CLEANED / "battery_stats.json"
        with open(stats_path, "w") as f:
            json.dump(battery_stats, f, indent=4)

        logging.info(f"Wrote capacity stats to {stats_path}")
        for name, stats in battery_stats.items():
            logging.info(
                f"{name}: max={stats['max_capacity_Ah']} Ah, "
                f"min={stats['min_capacity_Ah']} Ah"
            )

    PROVENANCE = ["source_file", "file_cycle", "cycle_start"]
    EXTRA_COLUMNS = PROVENANCE + ["valid_input"]  # in data.csv, not in the pickles

    def drop_invalid_input(self, df, battery):
        """Drop the cycles whose inputs could not be built (see valid_input).

        Four first cycles of a file have no usable input: three with <= 10 charge
        rows (the test started with an almost full cell) and one with no
        resistance reading yet.
        """
        bad = ~df["valid_input"].to_numpy(dtype=bool)
        for _, r in df[bad].iterrows():
            logging.info(
                f"{battery}: removed cycle {r['cycle']} ({r['source_file']}, "
                f"Cycle_Index {r['file_cycle']}): no valid input"
            )
        return df[~bad]

    def drop_noisy(self, df, battery):
        """Drop the cycles of NOISY_CYCLES[battery]; each key must match exactly one row."""
        keys = NOISY_CYCLES[battery]
        if len(set(keys)) != len(keys):
            raise RuntimeError(f"{battery}: NOISY_CYCLES has repeated keys")
        row_keys = list(zip(df["source_file"], df["file_cycle"]))
        matches = {k: row_keys.count(k) for k in keys}
        bad = {k: n for k, n in matches.items() if n != 1}
        if bad:
            raise RuntimeError(f"{battery}: noisy-cycle keys not matching exactly one row: {bad}")
        hit = np.array([k in matches for k in row_keys])
        logging.info(f"{battery}: removed {int(hit.sum())} noisy cycles")
        return df[~hit]

    def remove_noise(self, plot=False):
        self.cs2_35 = self.drop_noisy(self.cs2_35, "CS2_35")
        self.cs2_36 = self.drop_noisy(self.cs2_36, "CS2_36")
        self.cs2_37 = self.drop_noisy(self.cs2_37, "CS2_37")
        self.cs2_38 = self.drop_noisy(self.cs2_38, "CS2_38")

        self.cs2_35 = self.drop_invalid_input(self.cs2_35, "CS2_35")
        self.cs2_36 = self.drop_invalid_input(self.cs2_36, "CS2_36")
        self.cs2_37 = self.drop_invalid_input(self.cs2_37, "CS2_37")
        self.cs2_38 = self.drop_invalid_input(self.cs2_38, "CS2_38")

        self.cs2_35 = self.cs2_35.reset_index(drop=True)
        self.cs2_36 = self.cs2_36.reset_index(drop=True)
        self.cs2_37 = self.cs2_37.reset_index(drop=True)
        self.cs2_38 = self.cs2_38.reset_index(drop=True)

        if plot:
            self.plot(filename="after_removal")
            self.plot_combined()

        self.save_stats()

        # The extra columns stay in data.csv; the pickles keep their columns.
        for name in ("cs2_35", "cs2_36", "cs2_37", "cs2_38"):
            getattr(self, name).drop(columns=self.EXTRA_COLUMNS).to_pickle(
                f"{DATA_CLEANED}/{name.upper()}.pkl"
            )
