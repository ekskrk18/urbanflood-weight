
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# Weighted FPI optimization for urban flood index
# ---------------------------------------------------------
# This script extends the previous equal-weight FPI framework
# to optimize factor weights for:
#   1) short-term rainfall intensity
#   2) antecedent rainfall
#   3) root-zone soil moisture
#   4) dynamic imperviousness
#
# It generates:
#   - sensitivity bar plots
#   - Pareto scatter plots
#   - bootstrap weight distribution plots
# and exports optimization tables.
# =========================================================

# =========================================================
# 0) USER SETTINGS
# =========================================================
BASE_DIR = Path(r"E:\20260411\00 KONKUK\02 Papers\01 SCIE\31th Urban Flood (Weight factor)\python")
RAIN_DIR = BASE_DIR / "kma_rainfall_rn_60m"
SMAP_DIR = BASE_DIR / "smap_L4_surface_rootzone"
SMAP_ALL = SMAP_DIR / "smap_L4_sm_all_events.csv"

OUT_DIR = BASE_DIR / "weight_optimization_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Fixed time-window combination for weight optimization
# -----------------------------------------------------
# Recommended balanced default from the previous study:
#   short_h = 1, ant_d = 3, n_lag_h = 9
#
# If needed, you can also run the optimization separately
# for other combinations such as (6, 3, 6).
SHORT_H = 1
ANT_D = 3
N_LAG_H = 9

# Analysis window
DAYS_BEFORE = 14
DAYS_AFTER = 1

# Metric window
PRE_HOURS = 72
DUR_THR_Q = 0.95
LEAD_MAX_H = 72.0

# Random sampling and bootstrap
N_WEIGHT_SAMPLES = 8000
N_BOOTSTRAP = 400
RANDOM_SEED = 42

# Optional filtering of unreasonable solutions
MIN_MEAN_PIR = None      # e.g., 1.0
MIN_MEAN_LEAD = None     # e.g., 0.5
MIN_MEAN_DURATION = None # e.g., 1.0

# =========================================================
# 1) UTILITIES
# =========================================================
def parse_kst_strip_tz(s: pd.Series) -> pd.Series:
    x = s.astype(str)
    x = x.str.replace(r"\+\d{2}:\d{2}$", "", regex=True)
    x = x.str.replace(r"\+\d{4}$", "", regex=True)
    return pd.to_datetime(x, errors="coerce")

def zscore(x: pd.Series) -> pd.Series:
    mu = x.mean(skipna=True)
    sd = x.std(skipna=True)
    if sd == 0 or np.isnan(sd):
        return x * 0.0
    return (x - mu) / sd

def max_consecutive_true(mask: np.ndarray) -> int:
    if mask.size == 0:
        return 0
    best = 0
    run = 0
    for v in mask:
        if v:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best

def safe_corr(x: pd.Series, y: pd.Series) -> float:
    xy = pd.concat([x, y], axis=1).dropna()
    if len(xy) < 3:
        return np.nan
    if xy.iloc[:, 0].std() == 0 or xy.iloc[:, 1].std() == 0:
        return np.nan
    return float(xy.iloc[:, 0].corr(xy.iloc[:, 1]))

def rank_normalize(series: pd.Series, larger_is_better: bool = True) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(np.nan, index=series.index)
    s_min = s.min(skipna=True)
    s_max = s.max(skipna=True)
    if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
        out = pd.Series(0.5, index=series.index)
    else:
        out = (s - s_min) / (s_max - s_min)
    if not larger_is_better:
        out = 1.0 - out
    return out

# =========================================================
# 2) LOAD DATA
# =========================================================
rain_files = sorted(RAIN_DIR.glob("rain_rn_60m_event_*.csv"))
if not rain_files:
    raise FileNotFoundError(f"Rain files not found: {RAIN_DIR}")

rain_list = []
for fp in rain_files:
    df = pd.read_csv(fp)
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df["tm_kst"] = pd.to_datetime(df["tm_kst"], errors="coerce")
    df["event_time_kst"] = pd.to_datetime(df["event_time_kst"], errors="coerce")
    df["rn_60m_mm"] = pd.to_numeric(df["rn_60m_mm"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["id", "tm_kst", "event_time_kst"])
    df["id"] = df["id"].astype(int)
    rain_list.append(df)

rain = pd.concat(rain_list, ignore_index=True)

if not SMAP_ALL.exists():
    raise FileNotFoundError(f"SMAP file not found: {SMAP_ALL}")

smap = pd.read_csv(SMAP_ALL)
smap["id"] = pd.to_numeric(smap["id"], errors="coerce")
smap["time_kst_dt"] = parse_kst_strip_tz(smap["time_kst"])
smap["event_time_kst_dt"] = parse_kst_strip_tz(smap["event_time_kst"])
smap["sm_surface"] = pd.to_numeric(smap["sm_surface"], errors="coerce")
smap["sm_rootzone"] = pd.to_numeric(smap["sm_rootzone"], errors="coerce")
smap = smap.dropna(subset=["id", "time_kst_dt"])
smap["id"] = smap["id"].astype(int)

event_ids = sorted(set(rain["id"]).union(set(smap["id"])))

# =========================================================
# 3) BUILD EVENT TIMESERIES (1-hour grid + SMAP interpolation)
# =========================================================
def build_event_timeseries(eid: int) -> pd.DataFrame:
    r = rain[rain["id"] == eid].copy()
    s = smap[smap["id"] == eid].copy()

    if not r.empty and r["event_time_kst"].notna().any():
        event_time = r["event_time_kst"].dropna().iloc[0]
    elif not s.empty and s["event_time_kst_dt"].notna().any():
        event_time = s["event_time_kst_dt"].dropna().iloc[0]
    else:
        raise ValueError(f"[Event {eid}] event_time not found.")

    t_start = event_time - pd.Timedelta(days=DAYS_BEFORE)
    t_end = event_time + pd.Timedelta(days=DAYS_AFTER)

    tgrid = pd.date_range(t_start.floor("h"), t_end.ceil("h"), freq="1h")
    base = pd.DataFrame({"time": tgrid})
    base["id"] = eid
    base["event_time"] = event_time

    rr = r[(r["tm_kst"] >= t_start) & (r["tm_kst"] <= t_end)].copy()
    rr = rr.groupby("tm_kst", as_index=False)["rn_60m_mm"].sum().rename(columns={"tm_kst": "time"})
    base = base.merge(rr, on="time", how="left")
    base["rn_60m_mm"] = pd.to_numeric(base["rn_60m_mm"], errors="coerce").fillna(0.0)

    ss = s[(s["time_kst_dt"] >= t_start) & (s["time_kst_dt"] <= t_end)].copy()
    ss = ss.sort_values("time_kst_dt").dropna(subset=["sm_surface", "sm_rootzone"])

    if ss.empty:
        base["sm_surface"] = np.nan
        base["sm_rootzone"] = np.nan
        return base

    idx = pd.DatetimeIndex(tgrid)
    surf = ss.set_index("time_kst_dt")["sm_surface"].sort_index()
    root = ss.set_index("time_kst_dt")["sm_rootzone"].sort_index()

    surf_h = surf.reindex(surf.index.union(idx)).sort_index().interpolate(method="time").reindex(idx)
    root_h = root.reindex(root.index.union(idx)).sort_index().interpolate(method="time").reindex(idx)

    base["sm_surface"] = surf_h.ffill().bfill().values
    base["sm_rootzone"] = root_h.ffill().bfill().values
    return base

event_ts = {eid: build_event_timeseries(eid) for eid in event_ids}

# =========================================================
# 4) COMPONENT SERIES
# =========================================================
def compute_short_rain(df: pd.DataFrame, short_h: int) -> pd.Series:
    rain1h = df["rn_60m_mm"].fillna(0.0)
    return rain1h.rolling(window=short_h, min_periods=1).sum()

def compute_antecedent_rain(df: pd.DataFrame, ant_d: int) -> pd.Series:
    rain1h = df["rn_60m_mm"].fillna(0.0)
    return rain1h.rolling(window=ant_d * 24, min_periods=1).sum()

def compute_rootzone_sm(df: pd.DataFrame) -> pd.Series:
    return df["sm_rootzone"]

def compute_dynamic_imperviousness(df: pd.DataFrame, n_lag_h: int) -> pd.Series:
    surf_lag = df["sm_surface"].shift(n_lag_h)
    rz = df["sm_rootzone"]
    eps = 1e-6
    return n_lag_h * (surf_lag / (rz + eps))

def compute_standardized_components(df: pd.DataFrame, short_h: int, ant_d: int, n_lag_h: int) -> pd.DataFrame:
    comp = pd.DataFrame({
        "time": df["time"],
        "id": df["id"],
        "event_time": df["event_time"],
        "Z_SR": zscore(compute_short_rain(df, short_h)),
        "Z_AR": zscore(compute_antecedent_rain(df, ant_d)),
        "Z_RZSM": zscore(compute_rootzone_sm(df)),
        "Z_DI": zscore(compute_dynamic_imperviousness(df, n_lag_h)),
    })
    return comp

event_comp = {
    eid: compute_standardized_components(df, SHORT_H, ANT_D, N_LAG_H)
    for eid, df in event_ts.items()
}

# =========================================================
# 5) WEIGHTED FPI + METRICS
# =========================================================
def compute_weighted_fpi(comp_df: pd.DataFrame, weights) -> pd.Series:
    w_sr, w_ar, w_rz, w_di = weights
    return (
        w_sr * comp_df["Z_SR"] +
        w_ar * comp_df["Z_AR"] +
        w_rz * comp_df["Z_RZSM"] +
        w_di * comp_df["Z_DI"]
    )

def metrics_pre72(df: pd.DataFrame, fpi: pd.Series) -> dict:
    work = df.copy()
    work["WFPI"] = fpi.values

    event_time = work["event_time"].iloc[0]
    pre_start = event_time - pd.Timedelta(hours=PRE_HOURS)
    pre = work[(work["time"] >= pre_start) & (work["time"] <= event_time)].copy()
    pre = pre.dropna(subset=["WFPI"])

    if pre.empty or pre["WFPI"].notna().sum() < 5:
        return {"peak_ratio": np.nan, "lead_h": np.nan, "duration_h": np.nan}

    f_max = float(pre["WFPI"].max())
    f_mean = float(pre["WFPI"].mean())
    peak_ratio = f_max / (f_mean + 1e-9)

    idx_peak = pre["WFPI"].idxmax()
    t_peak = pre.loc[idx_peak, "time"]
    lead_h = float((event_time - t_peak).total_seconds() / 3600.0)
    lead_h = float(np.clip(lead_h, 0.0, LEAD_MAX_H))

    thr = float(np.nanquantile(pre["WFPI"].values, DUR_THR_Q))
    duration_h = float(max_consecutive_true(pre["WFPI"].values >= thr))

    return {"peak_ratio": peak_ratio, "lead_h": lead_h, "duration_h": duration_h}

def evaluate_weights(weights, event_subset=None) -> dict:
    if event_subset is None:
        event_subset = event_ids

    per_event = []
    for eid in event_subset:
        comp = event_comp[eid]
        wfpi = compute_weighted_fpi(comp, weights)
        m = metrics_pre72(comp, wfpi)
        m["id"] = eid
        per_event.append(m)

    met = pd.DataFrame(per_event)

    return {
        "w_sr": weights[0],
        "w_ar": weights[1],
        "w_rzsm": weights[2],
        "w_di": weights[3],
        "mean_pir": met["peak_ratio"].mean(skipna=True),
        "mean_lead_h": met["lead_h"].mean(skipna=True),
        "mean_duration_h": met["duration_h"].mean(skipna=True),
        "std_pir": met["peak_ratio"].std(skipna=True),
        "std_lead_h": met["lead_h"].std(skipna=True),
        "std_duration_h": met["duration_h"].std(skipna=True),
    }

# =========================================================
# 6) WEIGHT SAMPLING
# =========================================================
rng = np.random.default_rng(RANDOM_SEED)
weight_samples = rng.dirichlet(alpha=np.ones(4), size=N_WEIGHT_SAMPLES)

results = []
for w in weight_samples:
    row = evaluate_weights(w)
    results.append(row)

res = pd.DataFrame(results)

# Optional filtering
if MIN_MEAN_PIR is not None:
    res = res[res["mean_pir"] >= MIN_MEAN_PIR].copy()
if MIN_MEAN_LEAD is not None:
    res = res[res["mean_lead_h"] >= MIN_MEAN_LEAD].copy()
if MIN_MEAN_DURATION is not None:
    res = res[res["mean_duration_h"] >= MIN_MEAN_DURATION].copy()

# Composite score for reference (not the main analysis)
res["score_pir"] = rank_normalize(res["mean_pir"], larger_is_better=True)
res["score_lead"] = rank_normalize(res["mean_lead_h"], larger_is_better=True)
res["score_duration"] = rank_normalize(res["mean_duration_h"], larger_is_better=True)
res["balanced_score"] = (
    0.40 * res["score_pir"] +
    0.30 * res["score_lead"] +
    0.30 * res["score_duration"]
)

res = res.sort_values("balanced_score", ascending=False).reset_index(drop=True)

# =========================================================
# 7) PARETO FRONT
# =========================================================
def is_dominated(i, values):
    current = values[i]
    others = np.delete(values, i, axis=0)

    better_or_equal = np.all(others >= current, axis=1)
    strictly_better = np.any(others > current, axis=1)
    return bool(np.any(better_or_equal & strictly_better))

obj = res[["mean_pir", "mean_lead_h", "mean_duration_h"]].to_numpy(dtype=float)
pareto_mask = np.array([not is_dominated(i, obj) for i in range(len(res))])
res["is_pareto"] = pareto_mask

# =========================================================
# 8) SENSITIVITY ANALYSIS
# ---------------------------------------------------------
# Here sensitivity is estimated as correlation between
# sampled weights and performance metrics.
# This is simple, interpretable, and suitable for the paper.
# =========================================================
factors = ["w_sr", "w_ar", "w_rzsm", "w_di"]
metrics = ["mean_pir", "mean_lead_h", "mean_duration_h"]

sens_rows = []
for metric in metrics:
    for fac in factors:
        sens_rows.append({
            "metric": metric,
            "factor": fac,
            "pearson_r": safe_corr(res[fac], res[metric]),
            "abs_pearson_r": abs(safe_corr(res[fac], res[metric])) if pd.notna(safe_corr(res[fac], res[metric])) else np.nan
        })
sens_df = pd.DataFrame(sens_rows)

# =========================================================
# 9) BOOTSTRAP ROBUST OPTIMIZATION
# ---------------------------------------------------------
# For each bootstrap replicate:
#   - resample events with replacement
#   - choose best weight by balanced_score
#   - store optimal weights
# This is used for the weight stability figure.
# =========================================================
boot_rows = []
for b in range(N_BOOTSTRAP):
    boot_events = rng.choice(event_ids, size=len(event_ids), replace=True)
    boot_eval = []
    for w in weight_samples:
        row = evaluate_weights(w, event_subset=boot_events)
        boot_eval.append(row)
    boot_df = pd.DataFrame(boot_eval)

    boot_df["score_pir"] = rank_normalize(boot_df["mean_pir"], larger_is_better=True)
    boot_df["score_lead"] = rank_normalize(boot_df["mean_lead_h"], larger_is_better=True)
    boot_df["score_duration"] = rank_normalize(boot_df["mean_duration_h"], larger_is_better=True)
    boot_df["balanced_score"] = (
        0.40 * boot_df["score_pir"] +
        0.30 * boot_df["score_lead"] +
        0.30 * boot_df["score_duration"]
    )
    best = boot_df.sort_values("balanced_score", ascending=False).iloc[0]
    boot_rows.append({
        "bootstrap_id": b + 1,
        "w_sr": best["w_sr"],
        "w_ar": best["w_ar"],
        "w_rzsm": best["w_rzsm"],
        "w_di": best["w_di"],
        "mean_pir": best["mean_pir"],
        "mean_lead_h": best["mean_lead_h"],
        "mean_duration_h": best["mean_duration_h"],
        "balanced_score": best["balanced_score"]
    })

boot_df = pd.DataFrame(boot_rows)

# =========================================================
# 10) EXPORT TABLES
# =========================================================
res.to_csv(OUT_DIR / "weight_search_results.csv", index=False, encoding="utf-8-sig")
sens_df.to_csv(OUT_DIR / "sensitivity_summary.csv", index=False, encoding="utf-8-sig")
boot_df.to_csv(OUT_DIR / "bootstrap_best_weights.csv", index=False, encoding="utf-8-sig")

with pd.ExcelWriter(OUT_DIR / "weight_optimization_summary.xlsx", engine="openpyxl") as writer:
    res.to_excel(writer, sheet_name="weight_search", index=False)
    sens_df.to_excel(writer, sheet_name="sensitivity", index=False)
    boot_df.to_excel(writer, sheet_name="bootstrap_best", index=False)

# =========================================================
# 11) FIGURE 1: SENSITIVITY BAR PLOTS
# =========================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)

metric_titles = {
    "mean_pir": "Sensitivity for Peak Intensity Ratio",
    "mean_lead_h": "Sensitivity for Lead Time",
    "mean_duration_h": "Sensitivity for Duration"
}
factor_labels = {
    "w_sr": "Short rainfall",
    "w_ar": "Antecedent rainfall",
    "w_rzsm": "Root-zone SM",
    "w_di": "Dynamic imperviousness"
}

for ax, metric in zip(axes, metrics):
    sub = sens_df[sens_df["metric"] == metric].copy()
    sub = sub.set_index("factor").loc[factors].reset_index()
    ax.bar(
        [factor_labels[f] for f in sub["factor"]],
        sub["abs_pearson_r"].values
    )
    ax.set_title(metric_titles[metric])
    ax.set_ylabel("|Correlation|")
    ax.tick_params(axis="x", rotation=25)

plt.savefig(OUT_DIR / "figure_sensitivity_barplots.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 12) FIGURE 2: PARETO SCATTER
# ---------------------------------------------------------
# x = mean lead time
# y = mean PIR
# color = mean duration
# highlight Pareto and top balanced solution
# =========================================================
top1 = res.iloc[0]

plt.figure(figsize=(8, 6))
plt.scatter(
    res["mean_lead_h"],
    res["mean_pir"],
    c=res["mean_duration_h"],
    s=20,
    alpha=0.5
)
plt.scatter(
    res.loc[res["is_pareto"], "mean_lead_h"],
    res.loc[res["is_pareto"], "mean_pir"],
    s=40,
    alpha=0.9,
    label="Pareto-optimal"
)
plt.scatter(
    [top1["mean_lead_h"]],
    [top1["mean_pir"]],
    s=120,
    marker="*",
    label="Top balanced score"
)
plt.xlabel("Mean lead time (h)")
plt.ylabel("Mean peak intensity ratio")
plt.title("Pareto front of weighted FPI solutions")
cbar = plt.colorbar()
cbar.set_label("Mean duration (h)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "figure_pareto_scatter.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 13) FIGURE 3: BOOTSTRAP WEIGHT DISTRIBUTION
# =========================================================
plt.figure(figsize=(8, 5))
box_data = [
    boot_df["w_sr"].dropna().values,
    boot_df["w_ar"].dropna().values,
    boot_df["w_rzsm"].dropna().values,
    boot_df["w_di"].dropna().values,
]
plt.boxplot(box_data, showfliers=False)
plt.xticks([1, 2, 3, 4], ["Short rainfall", "Antecedent rainfall", "Root-zone SM", "Dynamic imperviousness"])
plt.ylabel("Optimized weight")
plt.title("Bootstrap distribution of optimal weights")
plt.tight_layout()
plt.savefig(OUT_DIR / "figure_bootstrap_weight_boxplot.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================================================
# 14) OPTIONAL: TOP SOLUTION SUMMARY
# =========================================================
top_cols = [
    "w_sr", "w_ar", "w_rzsm", "w_di",
    "mean_pir", "mean_lead_h", "mean_duration_h",
    "balanced_score", "is_pareto"
]
res[top_cols].head(30).to_csv(
    OUT_DIR / "top30_weight_solutions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 70)
print("Done.")
print(f"Time-window fixed for optimization: {SHORT_H}h - {ANT_D}d - {N_LAG_H}h")
print(f"Events: {event_ids}")
print(f"Weight samples: {N_WEIGHT_SAMPLES}")
print(f"Bootstrap replicates: {N_BOOTSTRAP}")
print(f"Output folder: {OUT_DIR}")
print("-" * 70)
print("Top balanced solution:")
print(res[top_cols].head(1).to_string(index=False))
print("=" * 70)
