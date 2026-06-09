import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from seqfit_models import MODEL_LADDER
from seqfit_fitting import fit_one_model


mat_file = "RF_ML_dataset.mat"
out_prefix = "sequential_orientation_guided_fit"

STOP_ERR = 15.0
LAMBDA_ORI = 50.0
N_INIT = 20
MAX_NFEV = 2500


# ============================================================
# Load data
# ============================================================

with h5py.File(mat_file, "r") as f:
    STA = np.array(f["STA_images"])
    cellIDs = np.array(f["fittedCellIDs"]).squeeze().astype(int)
    trueDeg = np.array(f["dataOriDeg"]).squeeze() % 180
    DSI = np.array(f["DSI"]).squeeze()
    OSI = np.array(f["OSI"]).squeeze()
    F1F0 = np.array(f["F1F0"]).squeeze()

if STA.shape[-1] == len(cellIDs):
    STA = np.transpose(STA, (2, 0, 1))

print("STA:", STA.shape)
print("N cells:", len(cellIDs))


# ============================================================
# Sequential fit
# ============================================================

all_rows = []
final_rows = []

for i in tqdm(range(len(cellIDs)), desc="Cells"):

    stopped = False

    for model_idx, spec in enumerate(MODEL_LADDER, start=1):

        result = fit_one_model(
            STA[i],
            trueDeg[i],
            spec,
            lambda_ori=LAMBDA_ORI,
            n_init=N_INIT,
            max_nfev=MAX_NFEV,
        )

        row = {
            "cellID": cellIDs[i],
            "trueDeg": trueDeg[i],
            "DSI": DSI[i],
            "OSI": OSI[i],
            "F1F0": F1F0[i],
            "model_idx": model_idx,
            "model_name": spec["name"],
            "predOri": result["pred_ori"],
            "oriErr": result["ori_err"],
            "R2": result["R2"],
            "img_rss": result["img_rss"],
            "total_loss": result["total_loss"],
            "n_params": len(result["params"]),
            "stopped_here": result["ori_err"] <= STOP_ERR,
        }

        all_rows.append(row)

        if result["ori_err"] <= STOP_ERR:
            final_rows.append(row)
            stopped = True
            break

    if not stopped:
        final_rows.append(row)


all_df = pd.DataFrame(all_rows)
final_df = pd.DataFrame(final_rows)

all_df.to_csv(f"{out_prefix}_all_fits.csv", index=False)
final_df.to_csv(f"{out_prefix}_final_per_cell.csv", index=False)


# ============================================================
# Summary
# ============================================================

summary = (
    final_df.groupby("model_name")
    .agg(
        n=("cellID", "count"),
        meanErr=("oriErr", "mean"),
        medianErr=("oriErr", "median"),
        frac15=("oriErr", lambda x: np.mean(x <= 15)),
        meanR2=("R2", "mean"),
        medianR2=("R2", "median"),
        meanParams=("n_params", "mean"),
    )
    .reset_index()
)

print("\nFinal stopping summary:")
print(summary)

print("\nOverall:")
print("Mean final error:", final_df["oriErr"].mean())
print("Median final error:", final_df["oriErr"].median())
print("Fraction <=15:", np.mean(final_df["oriErr"] <= 15))
print("Mean final R2:", final_df["R2"].mean())

summary.to_csv(f"{out_prefix}_summary.csv", index=False)

print("\nSaved:")
print(f"{out_prefix}_all_fits.csv")
print(f"{out_prefix}_final_per_cell.csv")
print(f"{out_prefix}_summary.csv")