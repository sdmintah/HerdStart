#!/usr/bin/env python3
"""24 - Can cameras (+ weather + milk records) replace wearables? Uses step 23's output.

1. CHECK THE PIPELINE on 25 Jul (the only labelled camera day)
   a) our camera behaviour per cow-minute vs the video ground truth  -> accuracy / macro F1
      (step 09 got 0.90 / 0.61 with the authors' own pred_labels; similar = pipeline is right)
   b) box by box vs the authors' pred_labels (same camera, nearest frame, IoU >= 0.5)
      -> behaviour agreement and cow-ID agreement; also confirms the video timing
2. CAMERA DAILY MEASURES for every cow-day (22 Jul - 3 Aug, full days only), named like the
   wearable ones so the same watchlist maths applies:
      cam_lying_min    lying minutes (share of minutes she was seen x 1440)   ~ ankle lying_min
      cam_lying_bouts  times she lay down (lying runs >= 2 min)               ~ ankle lying_bouts
      cam_feed_min     feeding minutes (scaled like lying)                    ~ UWB feed_min
      cam_drink_visits drinking visits (drinking minutes >= 5 min apart)      ~ UWB trough_visits
      cam_move         how far her box moved in the picture (image widths)    ~ UWB move_m
      cam_cov          share of the day's minutes she was seen
   Agreement with the wearables: correlation over cow-days, pooled and within cow (day-to-day
   changes of the same cow - what the watchlist actually uses).
3. SAME TEST AS STEP 22, with camera sensor sets added: inject lameness / illness / oestrus /
   milk-drop patterns into real cow-days, hold every set to the same false-alarm workload
   (alerts on 10% of normal cow-days), count how many problem days each set catches.
   Effects are applied to each set's own measures (e.g. lying +90 min to ankle AND camera).
   'Camera + milk + body temp' stands in for a thermal camera at its BEST (bolus accuracy);
   a real thermal camera reads skin/eye temperature and would be noisier.

Needs results/23_camera/MMDD.parquet (step 23), results/21_daily_features.csv (step 21).
Writes results/24_camera_validation.csv, 24_camera_daily.csv, 24_camera_vs_sensor.csv,
       24_injection_camera.csv, 24_camera_only_report.txt
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import watchlist as wl  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
CAM = RES / "23_camera"
ZIP = BASE / "mmcows/pred_labels.zip"
LAB = BASE / "mmcows/sensor_data/behavior_labels/individual"
CODE2CLASS = {1: "walking", 2: "standing", 3: "feeding", 4: "feeding", 5: "standing",
              6: "drinking", 7: "lying"}
WEAR = [f"C{i:02d}" for i in range(1, 11)]
FULL = pd.date_range("2023-07-22", "2023-08-03").strftime("%Y-%m-%d")
REPORT = []


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s, flush=True)
    REPORT.append(s)


def section(t):
    log("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


def load_cam():
    fs = sorted(f for f in CAM.glob("*.parquet") if "_test" not in f.name)
    if not fs:
        sys.exit("no results/23_camera/*.parquet - run step 23 first")
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    # one box per cow per camera per frame (keep the most confident ID)
    d = d.sort_values("id_conf", ascending=False).drop_duplicates(["ts", "cam", "cow"])
    d["minute"] = (d.ts // 60 * 60).astype("int64")
    d["date"] = (pd.to_datetime(d.ts, unit="s", utc=True).dt.tz_convert("America/Chicago")
                 .dt.strftime("%Y-%m-%d"))
    log(f"camera boxes: {len(d):,} from {len(fs)} day files")
    return d


def minute_table(d):
    """Majority behaviour per cow-minute over all cameras and frames in that minute."""
    d = d.assign(cls=d.beh_code.map(CODE2CLASS))
    m = (d.groupby(["cow", "date", "minute"]).cls.agg(lambda x: x.value_counts().idxmax())
         .rename("camera").reset_index())
    return m


# ---------------------------------------------------------------- 1. pipeline check (25 Jul)
def gt_minutes():
    rows = []
    for f in sorted(LAB.glob("C*_0725.csv")):
        lab = pd.read_csv(f, usecols=["timestamp", "behavior"])
        lab = lab[lab.behavior != 0]
        lab["cls"] = lab.behavior.map(CODE2CLASS)
        lab["minute"] = (lab.timestamp // 60 * 60).astype("int64")
        cnt = lab.groupby(["minute", "cls"]).size().unstack(fill_value=0)
        keep = cnt.sum(axis=1) >= 30
        rows.append(pd.DataFrame({"cow": f.stem[:3], "minute": cnt.index[keep],
                                  "label": cnt[keep].idxmax(axis=1).values}))
    return pd.concat(rows, ignore_index=True)


def pred_boxes():
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            cam = int(name.split("/")[-2].split("_")[1])
            ts = int(name.split("/")[-1].split("_")[0])
            for line in z.read(name).decode().splitlines():
                p = line.split()
                if len(p) >= 6:
                    rows.append((ts, cam, f"C{int(float(p[0])):02d}", *map(float, p[1:5]),
                                 int(float(p[-1]))))
    return pd.DataFrame(rows, columns=["ts", "cam", "cow", "x", "y", "w", "h", "code"])


def iou(a, b):
    ax0, ay0, ax1, ay1 = a.x - a.w / 2, a.y - a.h / 2, a.x + a.w / 2, a.y + a.h / 2
    bx0, by0, bx1, by1 = b.x - b.w / 2, b.y - b.h / 2, b.x + b.w / 2, b.y + b.h / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


# The ID models output an index 0-15. If they were trained on folders named 1..16, PyTorch's
# ImageFolder sorts the names as TEXT (1, 10, 11, ..., 16, 2, ..., 9), so index k is NOT cow k+1.
LEX = sorted(str(i) for i in range(1, 17))          # ['1','10',...,'16','2',...,'9']
LEX_MAP = {f"C{k + 1:02d}": f"C{int(LEX[k]):02d}" for k in range(16)}


def match_boxes(d):
    """Our 25 Jul boxes matched to the authors' pred_labels (same camera, nearest frame <=10 s,
    IoU >= 0.5): DataFrame our_cow, pred_cow, our_code, pred_code."""
    pb = pred_boxes()
    ours = d[d.date == "2023-07-25"]
    rows = []
    for cam in range(1, 5):
        p = pb[pb.cam == cam]
        o = ours[ours.cam == cam]
        if p.empty or o.empty:
            continue
        pts = np.sort(p.ts.unique())
        by_ts = {t: q for t, q in p.groupby("ts")}
        for ts, g in o.groupby("ts"):
            k = np.searchsorted(pts, ts)
            cand = [pts[j] for j in (k - 1, k) if 0 <= j < len(pts)]
            near = min(cand, key=lambda t: abs(t - ts))
            if abs(near - ts) > 10:
                continue
            q = by_ts[near]
            for r in g.itertuples():
                ov = iou(r, q)
                if len(ov) and ov.max() >= 0.5:
                    m = q.iloc[int(np.argmax(ov.values))]
                    rows.append((r.cow, m.cow, r.beh_code, m.code))
    return pd.DataFrame(rows, columns=["our_cow", "pred_cow", "our_code", "pred_code"])


def id_diagnosis(d):
    """Which label order makes our cow IDs agree with the authors'? Returns the map to apply
    (LEX_MAP, identity or None = IDs unusable). Only a fixed rule (text sort) is applied
    automatically; the best-possible matching is reported for information, never applied."""
    from scipy.optimize import linear_sum_assignment
    section("0. Cow identity check (25 Jul, box by box vs the authors' labels)")
    mb = match_boxes(d)
    if mb.empty:
        log("no boxes matched pred_labels - cannot check IDs; video timing may be off")
        return None
    res = {}
    for part, g in [("all boxes", mb), ("lying-cow ID model", mb[mb.our_code == 7]),
                    ("standing-cow ID model", mb[mb.our_code != 7])]:
        if g.empty:
            continue
        cm = pd.crosstab(g.our_cow, g.pred_cow)
        r_, c_ = linear_sum_assignment(-cm.to_numpy())
        best = cm.to_numpy()[r_, c_].sum() / len(g)
        same = (g.our_cow == g.pred_cow).mean()
        lex = (g.our_cow.map(LEX_MAP) == g.pred_cow).mean()
        res[part] = (same, lex, best)
        log(f"{part:22s} n={len(g):6,d} · as is {same:.1%} · text-sorted labels {lex:.1%} · "
            f"best possible matching {best:.1%}")
        if part == "all boxes":
            perm = {cm.index[i]: cm.columns[j] for i, j in zip(r_, c_)}
            log("  best matching (our -> authors'): " + ", ".join(f"{a}->{b}" for a, b in
                                                                   sorted(perm.items())))
    same, lex, best = res["all boxes"]
    if lex >= 0.5 and lex >= best - 0.10:
        log(f"-> labels were text-sorted: applying that fixed rule to all days ({lex:.0%} agree)")
        return LEX_MAP
    if same >= 0.5:
        log("-> IDs agree as they are")
        return {}
    log("-> neither as-is nor text-sorted IDs agree with the authors'. Per-cow results "
        "(sections 2-3) are NOT computed - cow IDs would be wrong. Behaviour-only results "
        "stay valid. Check the ID-model preprocessing in step 23.")
    return None


def check_pipeline(d, mins):
    section("1. Does our camera pipeline reproduce the dataset's camera results? (25 Jul)")
    out = []
    gt = gt_minutes()
    x = gt.merge(mins[["cow", "minute", "camera"]], on=["cow", "minute"], how="left")
    seen = x.camera.notna()
    if seen.any():
        acc = accuracy_score(x.label[seen], x.camera[seen])
        f1 = f1_score(x.label[seen], x.camera[seen], average="macro", zero_division=0)
        log(f"vs video ground truth: {seen.sum():,} cow-minutes seen ({seen.mean():.0%} of "
            f"labelled) · accuracy {acc:.3f} · macro F1 {f1:.3f}   (authors' pred_labels: 0.900 / 0.61)")
        out.append(dict(check="ground truth", n=int(seen.sum()), accuracy=acc, macro_f1=f1,
                        coverage=seen.mean()))
    pb = pred_boxes()
    ours = d[d.date == "2023-07-25"]
    agree_b, agree_id, n = 0, 0, 0
    for cam in range(1, 5):
        p = pb[pb.cam == cam].sort_values("ts")
        o = ours[ours.cam == cam].sort_values("ts")
        if p.empty or o.empty:
            continue
        pts = np.sort(p.ts.unique())
        by_ts = {t: q for t, q in p.groupby("ts")}
        for ts, g in o.groupby("ts"):
            k = np.searchsorted(pts, ts)
            cand = [pts[j] for j in (k - 1, k) if 0 <= j < len(pts)]
            near = min(cand, key=lambda t: abs(t - ts))
            if abs(near - ts) > 10:
                continue
            q = by_ts[near]
            for r in g.itertuples():
                ov = iou(r, q)
                if len(ov) and ov.max() >= 0.5:
                    m = q.iloc[int(np.argmax(ov.values))]
                    n += 1
                    agree_b += CODE2CLASS.get(r.beh_code) == CODE2CLASS.get(m.code)
                    agree_id += r.cow == m.cow
    if n:
        log(f"vs authors' pred_labels, box by box: {n:,} matched boxes · same behaviour "
            f"{agree_b / n:.1%} · same cow ID {agree_id / n:.1%}")
        log("  (low agreement on both = timing or preprocessing is off; check before trusting "
            "sections 2-3)")
        out.append(dict(check="pred_labels boxes", n=n, behaviour_agree=agree_b / n,
                        id_agree=agree_id / n))
    else:
        log("no boxes matched pred_labels - video timing may be off; check frame_times() in 23")
    pd.DataFrame(out).to_csv(RES / "24_camera_validation.csv", index=False)


# ---------------------------------------------------------------- 2. camera daily measures
def runs(flags, gap=1):
    """Start indices of runs of True in a boolean sequence (minutes)."""
    f = np.asarray(flags, bool)
    return np.flatnonzero(f & ~np.r_[False, f[:-1]])


def daily_features(d, mins):
    rows = []
    for (cow, date), g in mins.groupby(["cow", "date"]):
        g = g.sort_values("minute")
        n = len(g)
        full = pd.Series(g.camera.values, index=g.minute.values)
        idx = np.arange(full.index.min(), full.index.max() + 60, 60)
        s = full.reindex(idx)                                # missing minutes = not seen
        lying = (s == "lying").to_numpy()
        starts = runs(lying)
        bouts = sum(1 for st in starts if lying[st:st + 2].all())
        drink_m = s.index[(s == "drinking").to_numpy()]
        visits = int((np.diff(drink_m) >= 5 * 60).sum() + 1) if len(drink_m) else 0
        rows.append(dict(cow=cow, date=date, cam_seen_min=n, cam_cov=n / 1440,
                         cam_lying_min=(g.camera == "lying").mean() * 1440,
                         cam_feed_min=(g.camera == "feeding").mean() * 1440,
                         cam_lying_bouts=bouts, cam_drink_visits=visits))
    f = pd.DataFrame(rows)
    # movement: centre displacement between consecutive frames on the same camera
    m = d.sort_values(["cow", "cam", "ts"])
    dx = m.groupby(["cow", "cam"]).x.diff()
    dy = m.groupby(["cow", "cam"]).y.diff()
    dt = m.groupby(["cow", "cam"]).ts.diff()
    step = np.hypot(dx, dy).where((dt <= 90) & (np.hypot(dx, dy) <= 0.25))   # >0.25 = ID swap
    mv = step.groupby([m.cow, m.date]).sum().rename("cam_move").reset_index()
    f = f.merge(mv, on=["cow", "date"], how="left")
    f.to_csv(RES / "24_camera_daily.csv", index=False)
    return f


def compare(daily):
    section("2. Camera measures vs wearables, per cow-day (22 Jul - 3 Aug)")
    pairs = [("cam_lying_min", "lying_min", "lying time (ankle)"),
             ("cam_lying_bouts", "lying_bouts", "lying bouts (ankle)"),
             ("cam_feed_min", "feed_min", "time at feed bunk (location tag)"),
             ("cam_drink_visits", "trough_visits", "water-trough visits (location tag)"),
             ("cam_move", "move_m", "walking distance (location tag)")]
    out = []
    for c, s, lab in pairs:
        x = daily[["cow", c, s, "cam_cov"]].dropna()
        x = x[x.cam_cov >= wl.MIN_COVERAGE]
        if len(x) < 10:
            continue
        r = stats.pearsonr(x[c], x[s])[0]
        w = x.groupby("cow")[[c, s]].transform(lambda v: v - v.mean())
        rw = stats.pearsonr(w[c], w[s])[0] if w[c].std() > 0 else np.nan
        out.append(dict(measure=lab, camera=c, sensor=s, n_cow_days=len(x), r_pooled=r,
                        r_within_cow=rw))
        log(f"{lab:38s} n={len(x):3d}  r = {r:+.2f} (pooled)  {rw:+.2f} (day-to-day, same cow)")
    pd.DataFrame(out).round(3).to_csv(RES / "24_camera_vs_sensor.csv", index=False)
    log("Pooled r = does the camera rank cows like the sensor; within-cow r = does it see the "
        "same day-to-day changes (what the watchlist needs).")


# ---------------------------------------------------------------- 3. injection test
CAM_OF = {"lying_min": "cam_lying_min", "lying_bouts": "cam_lying_bouts", "feed_min": "cam_feed_min",
          "trough_visits": "cam_drink_visits", "move_m": "cam_move"}


def injection(daily):
    section("3. Do camera sets catch problem days as well as wearables? (same false-alarm workload)")
    for s_, c_ in CAM_OF.items():                         # camera twins of the wearable metrics
        m = wl.METRICS[s_]
        floor = m.floor if c_ != "cam_move" else 0.0
        wl.METRICS[c_] = wl.Metric(m.label + " (camera)", m.unit if c_ != "cam_move" else "",
                                   "camera", floor, m.concern, rel_floor=max(m.rel_floor, 0.05))
    wl.SENSOR_COVERAGE["camera"] = "cam_cov"
    camm = list(CAM_OF.values())
    CONFIGS = {
        "Milk meter only": ["milk_kg"],
        "📷 Camera + milk": ["milk_kg"] + camm,
        "Wearables + milk (no body temp)": ["milk_kg", "lying_min", "lying_bouts", "feed_min",
                                            "trough_visits", "move_m"],
        "All wearables + milk": ["milk_kg", "lying_min", "lying_bouts", "feed_min",
                                 "trough_visits", "move_m", "cbt_mean_c", "cbt_min_above_39_5"],
        "📷 Camera + milk + body temp (thermal, best case)": ["milk_kg"] + camm +
                                                            ["cbt_mean_c", "cbt_min_above_39_5"],
    }
    base_sc = {   # same assumed one-day effects as step 22
        "Lameness-like": {"lying_min": ("add", 90), "lying_bouts": ("add", -2),
                          "move_m": ("mult", 0.80), "feed_min": ("mult", 0.90),
                          "milk_kg": ("mult", 0.97)},
        "Illness-like": {"feed_min": ("mult", 0.75), "cbt_mean_c": ("add", 0.4),
                         "cbt_min_above_39_5": ("add", 120), "milk_kg": ("mult", 0.90),
                         "lying_min": ("add", -30)},
        "Oestrus-like": {"move_m": ("mult", 1.6), "lying_min": ("add", -90),
                         "lying_bouts": ("add", 3), "feed_min": ("mult", 0.90),
                         "milk_kg": ("mult", 0.97)},
        "Milk drop only": {"milk_kg": ("mult", 0.88)},
    }
    SC = {k: {**v, **{CAM_OF[m]: e for m, e in v.items() if m in CAM_OF}} for k, v in base_sc.items()}
    ALLM = sorted({m for ms in CONFIGS.values() for m in ms})
    rz = wl.raw_z(daily, ALLM)
    ok = rz.cow.isin(WEAR) & rz[[f"{m}__z" for m in ALLM]].notna().all(axis=1)
    EVAL = rz.index[ok]
    log(f"Test cow-days: {len(EVAL)} (wearable cows C01-C10, days where every measure scores)")
    if len(EVAL) < 20:
        log("too few cow-days with both camera and sensor data - stopping")
        return
    clean = {c: wl.score(rz, m).loc[EVAL] for c, m in CONFIGS.items()}
    thr = {c: float(np.quantile(clean[c]["score"], 0.90)) for c in CONFIGS}

    def perturb(rows, j, eff, f):
        for m, (kind, v) in eff.items():
            if f"{m}__value" not in rows:
                continue
            old = rows.at[j, f"{m}__value"]
            new = old + f * v if kind == "add" else old * (1 - f * (1 - v))
            if m in ("cbt_min_above_39_5", "lying_bouts", "cam_lying_bouts"):
                new = max(new, 0)
            rows.at[j, f"{m}__value"] = new
            rows.at[j, f"{m}__z"] = np.clip((new - rows.at[j, f"{m}__base"]) /
                                            rows.at[j, f"{m}__spread"], -8, 8)

    res = []
    for sname, eff in SC.items():
        for sev, f in {"mild": 0.5, "moderate": 1.0}.items():
            hits = dict.fromkeys(CONFIGS, 0)
            for i in EVAL:
                rows = rz[rz.date == rz.at[i, "date"]].copy()
                perturb(rows, i, eff, f)
                for c, ms in CONFIGS.items():
                    hits[c] += wl.score(rows, ms).at[i, "score"] >= thr[c]
            for c in CONFIGS:
                lo, hi = stats.binomtest(int(hits[c]), len(EVAL)).proportion_ci(method="wilson")
                res.append(dict(config=c, scenario=sname, severity=sev,
                                detected=hits[c] / len(EVAL), ci_low=lo, ci_high=hi, n=len(EVAL)))
    R = pd.DataFrame(res)
    R.to_csv(RES / "24_injection_camera.csv", index=False)
    log("\nShare of injected problem days caught (%), moderate / mild:")
    for sev in ["moderate", "mild"]:
        log(f"\n[{sev}]")
        log((R[R.severity == sev].pivot(index="config", columns="scenario", values="detected")
             .reindex(list(CONFIGS)) * 100).round(0).to_string())
    log("\nNotes: simulated problems, not real cases; 95% CIs in 24_injection_camera.csv. The "
        "thermal row uses bolus body temperature as a best case - a real thermal camera would be "
        "less precise. Camera ID comes from a model trained on these 16 cows; on a new farm, "
        "RFID readers at the parlour exit could supply the ID instead.")


def main():
    d = load_cam()
    id_map = id_diagnosis(d) if (d.date == "2023-07-25").any() else {}
    if id_map:
        d["cow"] = d.cow.map(id_map)
        d = d.sort_values("id_conf", ascending=False).drop_duplicates(["ts", "cam", "cow"])
    mins = minute_table(d)
    if (d.date == "2023-07-25").any():
        check_pipeline(d, mins)
    if id_map is None:
        (RES / "24_camera_only_report.txt").write_text("\n".join(REPORT) + "\n")
        print(f"\nreport: {RES / '24_camera_only_report.txt'} (stopped after the ID check)")
        return
    f = daily_features(d, mins)
    sens = pd.read_csv(RES / "21_daily_features.csv")
    daily = sens.merge(f, on=["cow", "date"], how="left")
    daily = daily[daily.date.isin(FULL)].reset_index(drop=True)
    compare(daily)
    injection(daily)
    (RES / "24_camera_only_report.txt").write_text("\n".join(REPORT) + "\n")
    print(f"\nreport: {RES / '24_camera_only_report.txt'}")


if __name__ == "__main__":
    main()
