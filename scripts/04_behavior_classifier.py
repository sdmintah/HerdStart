#!/usr/bin/env python3
"""04 - Behavior classifier: train on the one labeled day (07-25), predict all 14 days.

Labels: sensor_data/behavior_labels/individual/Cxx_0725.csv (1 s). Codes as used in the
MmCows paper (0 = unknown and 3 = feeding are confirmed by the repo code; the rest are
from the paper - verify against the annotation-rules doc):
  0 unknown, 1 walking, 2 standing, 3 feeding (head up), 4 feeding (head down),
  5 licking, 6 drinking, 7 lying
Grouped here to: lying, standing (2 + 5), feeding (3 + 4), walking, drinking.

Each labeled minute gets the majority non-unknown label (needs >= 30 labeled seconds).

Evaluation: leave-one-cow-out (10 folds) so no cow is in both train and test.
  Baselines : majority class; ankle-only rule (lying if ankle says lying, else standing)
  Sensor sets: ankle only / neck IMU only / UWB only / IMU+ankle / IMU+UWB / all
               -> this is the "reduced sensor configuration" comparison.
Caveat: all labels come from one day, so this cannot test generalisation across days.
The final 14-day predictions on 07-25 itself are in-sample (models trained on that day).

Outputs:
  results/04_sensor_set_comparison.csv   macro-F1 / accuracy per sensor set (mean +- sd over cows)
  results/04_per_class_report_all.txt    per-class precision/recall/F1 + confusion matrix (all sensors)
  results/04_label_vs_ankle_check.txt    sanity check: label 7 vs ankle lying flag
  results/04_minute_predictions.parquet   predicted behavior + confidence for every minute, 14 days,
                                          with sensor fallback (sensor_mode) + reduced-sensor predictions
  results/04_loco_predictions.parquet     leave-one-cow-out predictions on the labeled day
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

BASE = Path(__file__).resolve().parents[1]
LAB = BASE / "mmcows/sensor_data/behavior_labels/individual"
RES = BASE / "results"
RES.mkdir(exist_ok=True)
COWS = [f"C{i:02d}" for i in range(1, 11)]
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding",
              5: "standing", 6: "drinking", 7: "lying"}
SEED = 1

IMU = ["imu_ax_mean", "imu_ay_mean", "imu_az_mean", "imu_acc_norm_mean", "imu_acc_norm_std",
       "imu_ax_std", "imu_ay_std", "imu_az_std",
       "head_roll_mean", "head_roll_std", "head_pitch_mean", "head_pitch_std"]
UWB = ["uwb_x_cm", "uwb_y_cm", "uwb_z_cm", "uwb_move_cm"]
ANK = ["ankle_lying"]
SENSOR_SETS = {
    "ankle_only": ANK,
    "neck_imu_only": IMU,
    "uwb_only": UWB,
    "imu+ankle": IMU + ANK,
    "imu+uwb": IMU + UWB,
    "all (imu+uwb+ankle)": IMU + UWB + ANK,
}


def minute_labels():
    rows = []
    for cow in COWS:
        lab = pd.read_csv(LAB / f"{cow}_0725.csv", usecols=["timestamp", "behavior"])
        lab = lab[lab.behavior != 0]
        lab["cls"] = lab.behavior.map(CODE2CLASS)
        lab["minute"] = (lab.timestamp // 60 * 60).astype("int64")
        cnt = lab.groupby(["minute", "cls"]).size().unstack(fill_value=0)
        n = cnt.sum(axis=1)
        out = pd.DataFrame({"cow": cow, "minute": cnt.index, "label": cnt.idxmax(axis=1).values,
                            "label_frac": (cnt.max(axis=1) / n).values, "n_sec": n.values})
        rows.append(out[out.n_sec >= 30])
    return pd.concat(rows, ignore_index=True)


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          class_weight="balanced", random_state=SEED)


def loco(data, feats):
    """Leave-one-cow-out predictions."""
    pred = pd.Series(index=data.index, dtype=object)
    for cow in COWS:
        te = data.cow == cow
        if te.sum() == 0:
            continue
        m = model().fit(data.loc[~te, feats], data.loc[~te, "label"])
        pred[te] = m.predict(data.loc[te, feats])
    return pred


def score_by_cow(data, pred):
    rows = []
    for cow, d in data.groupby("cow"):
        p = pred[d.index]
        rows.append({"cow": cow,
                     "macro_f1": f1_score(d.label, p, average="macro", zero_division=0),
                     "accuracy": accuracy_score(d.label, p)})
    return pd.DataFrame(rows)


def main():
    mf = pd.read_parquet(RES / "03_minute_features.parquet")
    labels = minute_labels()
    data = labels.merge(mf, on=["cow", "minute"], how="inner").reset_index(drop=True)
    print(f"Labeled minutes with sensor data: {len(data):,}")
    print(data.label.value_counts().to_string(), "\n")

    # sanity check: label 'lying' vs ankle lying flag
    chk = pd.crosstab(data.label, data.ankle_lying, margins=True)
    (RES / "04_label_vs_ankle_check.txt").write_text(
        "Rows = video label, cols = ankle_lying flag (1 = lying)\n" + chk.to_string() + "\n")
    print(chk, "\n")

    rows = []
    # baselines
    maj = data.label.value_counts().idxmax()
    base_pred = {"baseline: majority class": pd.Series(maj, index=data.index),
                 "baseline: ankle rule": pd.Series(np.where(data.ankle_lying == 1, "lying",
                                                            "standing"), index=data.index)}
    preds = dict(base_pred)
    for name, feats in SENSOR_SETS.items():
        print(f"LOCO: {name} ...", flush=True)
        preds[name] = loco(data, feats)
    for name, p in preds.items():
        s = score_by_cow(data, p)
        rows.append({"model": name, "n_features": len(SENSOR_SETS.get(name, [])),
                     "macro_f1_mean": s.macro_f1.mean(), "macro_f1_sd": s.macro_f1.std(),
                     "accuracy_mean": s.accuracy.mean(), "accuracy_sd": s.accuracy.std()})
    comp = pd.DataFrame(rows).round(3)
    comp.to_csv(RES / "04_sensor_set_comparison.csv", index=False)
    print("\n", comp.to_string(index=False))

    best = "all (imu+uwb+ankle)"
    classes = sorted(data.label.unique())
    rep = classification_report(data.label, preds[best], zero_division=0)
    cm = pd.DataFrame(confusion_matrix(data.label, preds[best], labels=classes),
                      index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    (RES / "04_per_class_report_all.txt").write_text(
        f"Leave-one-cow-out, features = {best}\n\n{rep}\n{cm.to_string()}\n")
    print("\n", rep, "\n", cm)

    # save leave-one-cow-out predictions on the labeled day (used by step 09)
    loco_out = data[["cow", "minute", "label"]].copy()
    for name, p in preds.items():
        key = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
        loco_out["pred_" + key] = p.values
    loco_out.to_parquet(RES / "04_loco_predictions.parquet", index=False)

    # final models on all labeled cows -> predict every minute of the 14 days.
    # Sensor fallback: each minute uses the richest sensor set that is present.
    have = pd.DataFrame({"imu": mf["imu_acc_norm_mean"].notna(),
                         "uwb": mf["uwb_x_cm"].notna(),
                         "ankle": mf["ankle_lying"].notna()})
    FALLBACK = [("all", IMU + UWB + ANK, ["imu", "uwb", "ankle"]),
                ("imu+uwb", IMU + UWB, ["imu", "uwb"]),
                ("imu+ankle", IMU + ANK, ["imu", "ankle"]),
                ("uwb", UWB, ["uwb"]),
                ("imu", IMU, ["imu"])]
    out = mf[["cow", "minute", "datetime_local", "date", "hour"]].copy()
    out["sensor_mode"] = "none"
    out["pred_behavior"] = np.nan
    out["pred_conf"] = np.nan
    out["pred_behavior"] = out["pred_behavior"].astype(object)
    loco_acc = comp.set_index("model")["accuracy_mean"]
    acc_of = {"all": "all (imu+uwb+ankle)", "imu+uwb": "imu+uwb", "imu+ankle": "imu+ankle",
              "uwb": "uwb_only", "imu": "neck_imu_only"}
    fitted = {}
    for mode, feats, need in FALLBACK:
        m = model().fit(data[feats], data.label)
        fitted[mode] = (m, feats)
        sel = have[need].all(axis=1) & (out.sensor_mode == "none")
        if sel.any():
            pr = m.predict_proba(mf.loc[sel, feats])
            out.loc[sel, "pred_behavior"] = m.classes_[pr.argmax(1)]
            out.loc[sel, "pred_conf"] = pr.max(1)
            out.loc[sel, "sensor_mode"] = mode
    # ankle only -> lying vs standing rule
    sel = (out.sensor_mode == "none") & have.ankle
    out.loc[sel, "pred_behavior"] = np.where(mf.loc[sel, "ankle_lying"] == 1, "lying", "standing")
    out.loc[sel, "sensor_mode"] = "ankle_rule"
    out["mode_loco_accuracy"] = out.sensor_mode.map(
        {k: loco_acc.get(v) for k, v in acc_of.items()} |
        {"ankle_rule": loco_acc.get("baseline: ankle rule")})
    # reduced-sensor predictions for EVERY minute (sensor-dropout comparison in step 08)
    for mode in ["imu+ankle", "imu"]:
        m, feats = fitted[mode]
        out[f"pred_{mode.replace('+', '_')}"] = m.predict(mf[feats])
    out.to_parquet(RES / "04_minute_predictions.parquet", index=False)
    print("\nSensor mode used per minute:\n", out.sensor_mode.value_counts().to_string())
    print(out.groupby("cow").pred_behavior.value_counts(normalize=True).unstack().round(3))


if __name__ == "__main__":
    main()
