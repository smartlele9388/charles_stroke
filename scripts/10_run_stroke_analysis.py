from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import build_design_matrices, dmatrix
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.imputation.mice import MICEData
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
OUT_TABLES = ROOT / "output" / "tables"
OUT_LOGS = ROOT / "output" / "logs"

CHARLS_ID_KEYS = ["ID", "householdID", "communityID"]


def read_stata(path: str, columns: list[str], categoricals: bool = True) -> pd.DataFrame:
    return pd.read_stata(ROOT / path, columns=columns, convert_categoricals=categoricals)


def harmonize_charls_id(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.replace(".0", "", regex=False).str.strip()
    out = s.copy()
    mask11 = s.str.len() == 11
    out[mask11] = s[mask11].str[:-2] + s[mask11].str[-2:].str.zfill(3)
    return out


def yes_no_to_binary(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    yes_mask = s.str.startswith("1 Yes") | s.str.startswith("Yes") | s.str.startswith("Mentioned")
    no_mask = (
        s.str.startswith("2 No")
        | s.str.startswith("No")
        | s.str.startswith("Not mentioned")
        | s.str.startswith("Never Had")
    )
    out[yes_mask] = 1.0
    out[no_mask] = 0.0
    return out


def item_na_to_binary(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(0.0, index=series.index, dtype="float64")
    out[series.isna()] = np.nan
    valid = ~s.str.contains("Item not applicable|Not applicable", case=False, na=False)
    out[valid] = 1.0
    return out


def positive_only(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    s[s <= 0] = np.nan
    return s


def clean_sbp(series: pd.Series, lower: float = 70, upper: float = 250) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    # CHARLS and ELSA use large sentinel codes such as 993/-1 for missing or invalid values.
    s[(s < lower) | (s > upper)] = np.nan
    return s


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return s
    lo = valid.quantile(lower)
    hi = valid.quantile(upper)
    return s.clip(lower=lo, upper=hi)


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    mean = s.mean()
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    return (s - mean) / sd


def parse_code_prefix(series: pd.Series) -> pd.Series:
    extracted = series.astype(str).str.extract(r"^\s*(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def harmonize_binary_female(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    code = parse_code_prefix(series)
    out[code == 2] = 1.0
    out[code == 1] = 0.0
    female_mask = s.str.contains(r"\bfemale\b", case=False, na=False)
    male_mask = s.str.contains(r"\bmale\b", case=False, na=False) & ~female_mask
    out[female_mask] = 1.0
    out[male_mask] = 0.0
    return out


def charls_married(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[s.str.contains("Married", case=False, na=False)] = 1.0
    out[~s.isin(["nan"]) & out.isna()] = 0.0
    return out


def elsa_partnered(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    partnered = s.str.contains("Married|Civil Partnership|Living with", case=False, na=False)
    out[partnered] = 1.0
    out[~s.isin(["nan"]) & out.isna()] = 0.0
    return out


def charls_education_3level(series: pd.Series) -> pd.Series:
    code = parse_code_prefix(series)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[code.between(1, 4, inclusive="both")] = 0.0
    out[code.between(5, 7, inclusive="both")] = 1.0
    out[code >= 8] = 2.0
    return out


def elsa_education_3level(fqend: pd.Series, fqaqua: pd.Series) -> pd.Series:
    end = fqend.astype(str)
    qua = fqaqua.astype(str)
    out = pd.Series(np.nan, index=fqend.index, dtype="float64")
    out[end.str.contains("19 or over|19|20|21", case=False, na=False)] = 2.0
    out[end.str.contains("At 17|At 18|17|18", case=False, na=False)] = 1.0
    out[end.str.contains("At 16|At 15|14 or under|Never went", case=False, na=False)] = 0.0
    out[qua.str.startswith("No")] = out[qua.str.startswith("No")].fillna(0.0)
    return out


def charls_smoking_3level(current_series: pd.Series, quit_series: pd.Series) -> pd.Series:
    current = yes_no_to_binary(current_series)
    q = quit_series.astype(str)
    out = pd.Series(np.nan, index=current_series.index, dtype="float64")
    out[current == 1] = 2.0
    out[(current != 1) & q.str.contains("Quit", case=False, na=False)] = 1.0
    out[(current == 0) & out.isna()] = 0.0
    return out


def elsa_smoking_3level(ever_series: pd.Series, current_series: pd.Series, quit_series: pd.Series) -> pd.Series:
    ever = ever_series.astype(str)
    current = current_series.astype(str)
    quitv = quit_series.astype(str)
    out = pd.Series(np.nan, index=ever_series.index, dtype="float64")
    out[current.str.startswith("Yes")] = 2.0
    former = (ever.str.startswith("Yes") & current.str.startswith("No")) | quitv.str.startswith("Yes")
    out[former] = 1.0
    out[ever.str.startswith("No")] = 0.0
    return out


def charls_current_alcohol(da067: pd.Series, da069: pd.Series) -> pd.Series:
    s1 = da067.astype(str)
    s2 = da069.astype(str)
    out = pd.Series(np.nan, index=da067.index, dtype="float64")
    out[s1.str.contains("Drink More|Drink But", na=False)] = 1.0
    out[s1.str.contains("None of These", na=False)] = 0.0
    out[s2.str.contains("I Never Had A Drink", na=False)] = 0.0
    return out


def elsa_current_alcohol(series: pd.Series) -> pd.Series:
    s = series.astype(str)
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[s.str.contains("Not at all", na=False)] = 0.0
    non_zero = s.str.contains(
        "Almost every day|Five or six days|Three or four days|Once or twice a week|Once or twice a month|Once every couple",
        na=False,
    )
    out[non_zero] = 1.0
    return out


def charls_stroke_any(*series_list: pd.Series) -> pd.Series:
    stacked = [yes_no_to_binary(s) for s in series_list]
    combo = pd.concat(stacked, axis=1)
    return np.where((combo == 1).any(axis=1), 1.0, np.where((combo == 0).any(axis=1), 0.0, np.nan))


def convert_hba1c_elsa_wave6(series: pd.Series) -> pd.Series:
    s = positive_only(series)
    return s / 10.929 + 2.15


def mgdl_to_mmol_chol(series: pd.Series) -> pd.Series:
    return positive_only(series) / 38.67


def mgdl_to_mmol_tg(series: pd.Series) -> pd.Series:
    return positive_only(series) / 88.57


def make_quartile(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() < 4:
        return pd.Series(np.nan, index=series.index, dtype="object")
    try:
        return pd.qcut(s, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except ValueError:
        ranked = s.rank(method="first")
        try:
            return pd.qcut(ranked, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        except ValueError:
            return pd.Series(np.nan, index=series.index, dtype="object")


def make_pattern(a: pd.Series, b: pd.Series) -> pd.Series:
    med_a = a.median()
    med_b = b.median()
    high_a = a > med_a
    high_b = b > med_b
    out = pd.Series(np.nan, index=a.index, dtype="object")
    valid = a.notna() & b.notna()
    out[(~high_a) & (~high_b)] = "stable_low"
    out[(~high_a) & high_b] = "increasing"
    out[high_a & (~high_b)] = "decreasing"
    out[high_a & high_b] = "stable_high"
    out[~valid] = np.nan
    return out


def make_binary_indicator(series: pd.Series, label: str) -> pd.Series:
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    valid = series.notna()
    out[valid] = (series[valid] == label).astype(float)
    return out


def average_if_complete(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = df[cols].mean(axis=1)
    out[df[cols].notna().sum(axis=1) < len(cols)] = np.nan
    return out


def build_sequential_flow(
    df: pd.DataFrame,
    cohort: str,
    initial_label: str,
    prevalent_mask: pd.Series,
    biomarker_mask: pd.Series,
    covariate_mask: pd.Series,
    followup_mask: pd.Series,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    keep = pd.Series(True, index=df.index)
    rows = [{"cohort": cohort, "step": initial_label, "excluded_n": 0, "remaining_n": int(keep.sum())}]
    steps = [
        ("Exclude prevalent stroke before landmark", prevalent_mask),
        ("Exclude insufficient core biomarkers", biomarker_mask),
        ("Exclude missing key covariates", covariate_mask),
        ("Exclude no post-landmark follow-up", followup_mask),
    ]
    summary = {"initial_n": int(len(df))}
    for idx, (label, mask) in enumerate(steps, start=1):
        excluded = keep & mask.fillna(False)
        keep = keep & ~mask.fillna(False)
        rows.append({"cohort": cohort, "step": label, "excluded_n": int(excluded.sum()), "remaining_n": int(keep.sum())})
        summary[f"step_{idx}_remaining_n"] = int(keep.sum())
    summary["final_landmark_n"] = int(keep.sum())
    return rows, summary


def compute_performance(y: pd.Series, p_base: np.ndarray, p_full: np.ndarray) -> dict[str, float]:
    yv = y.astype(int).to_numpy()
    if np.unique(yv).size < 2:
        return {
            "auc_base": np.nan,
            "auc_full": np.nan,
            "auc_gain": np.nan,
            "brier_base": brier_score_loss(yv, p_base),
            "brier_full": brier_score_loss(yv, p_full),
            "brier_gain": brier_score_loss(yv, p_full) - brier_score_loss(yv, p_base),
            "idi": np.nan,
            "nri": np.nan,
        }
    auc_base = roc_auc_score(yv, p_base)
    auc_full = roc_auc_score(yv, p_full)
    brier_base = brier_score_loss(yv, p_base)
    brier_full = brier_score_loss(yv, p_full)
    events = yv == 1
    nonevents = yv == 0
    idi = (p_full[events].mean() - p_base[events].mean()) - (p_full[nonevents].mean() - p_base[nonevents].mean())
    nri_events = (p_full[events] > p_base[events]).mean() - (p_full[events] < p_base[events]).mean()
    nri_nonevents = (p_full[nonevents] < p_base[nonevents]).mean() - (p_full[nonevents] > p_base[nonevents]).mean()
    return {
        "auc_base": auc_base,
        "auc_full": auc_full,
        "auc_gain": auc_full - auc_base,
        "brier_base": brier_base,
        "brier_full": brier_full,
        "brier_gain": brier_full - brier_base,
        "idi": idi,
        "nri": nri_events + nri_nonevents,
    }


def calibration_slope_intercept(y: pd.Series, p: np.ndarray) -> tuple[float, float]:
    if y.astype(int).nunique() < 2:
        return np.nan, np.nan
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope_model = sm.GLM(y.astype(int), sm.add_constant(lp), family=sm.families.Binomial()).fit()
    intercept_model = sm.GLM(y.astype(int), np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    slope = float(slope_model.params.iloc[1]) if len(slope_model.params) > 1 else np.nan
    intercept = float(intercept_model.params.iloc[0])
    return slope, intercept


def cross_validated_predictions(df: pd.DataFrame, predictors: list[str], outcome: str = "stroke_final", n_splits: int = 10) -> np.ndarray:
    y = df[outcome].astype(int)
    x = df[predictors].astype(float).reset_index(drop=True)
    yv = y.reset_index(drop=True)
    preds = np.full(len(df), np.nan, dtype="float64")
    if yv.nunique() < 2:
        return preds
    class_counts = yv.value_counts()
    min_class_n = int(class_counts.min())
    splits = max(2, min(n_splits, min_class_n))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=20260415)
    for train_idx, test_idx in cv.split(x, yv):
        x_train = sm.add_constant(x.iloc[train_idx], has_constant="add")
        x_test = sm.add_constant(x.iloc[test_idx], has_constant="add")
        fit = sm.GLM(yv.iloc[train_idx], x_train, family=sm.families.Binomial()).fit()
        preds[test_idx] = fit.predict(x_test)
    return preds


def discrete_time_fit(df: pd.DataFrame, predictors: list[str]):
    x = sm.add_constant(df[predictors].astype(float), has_constant="add")
    y = df["event"].astype(int)
    family = sm.families.Binomial(link=sm.families.links.CLogLog())
    return sm.GLM(y, x, family=family).fit()


def summarize_table1(df: pd.DataFrame, quartile_var: str, cohort: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    continuous = ["age", "sbp", "stroke_final"]
    categorical = ["female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz"]
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        subset = df[df[quartile_var] == q].copy()
        n = len(subset)
        rows.append({"cohort": cohort, "quartile": q, "variable": "N", "stat": f"{n}"})
        for var in continuous:
            rows.append({"cohort": cohort, "quartile": q, "variable": var, "stat": f"{subset[var].mean():.2f} ({subset[var].std(ddof=0):.2f})"})
        for var in categorical:
            for level in sorted(subset[var].dropna().unique()):
                count = int((subset[var] == level).sum())
                pct = 100.0 * count / n if n else np.nan
                rows.append({"cohort": cohort, "quartile": q, "variable": f"{var}={level}", "stat": f"{count} ({pct:.1f}%)"})
    return pd.DataFrame(rows)


def summarize_included_vs_excluded(df: pd.DataFrame, include_flag: str, cohort: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group_label, subset in [("included", df[df[include_flag] == 1]), ("excluded", df[df[include_flag] == 0])]:
        n = len(subset)
        rows.append({"cohort": cohort, "group": group_label, "variable": "N", "stat": f"{n}"})
        for var in ["age", "sbp"]:
            rows.append({"cohort": cohort, "group": group_label, "variable": var, "stat": f"{subset[var].mean():.2f} ({subset[var].std(ddof=0):.2f})"})
        for var in ["female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz"]:
            for level in sorted(subset[var].dropna().unique()):
                count = int((subset[var] == level).sum())
                pct = 100.0 * count / n if n else np.nan
                rows.append({"cohort": cohort, "group": group_label, "variable": f"{var}={level}", "stat": f"{count} ({pct:.1f}%)"})
    return pd.DataFrame(rows)


def build_charls() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    b11 = read_stata("raw_data/2011/Blood_20140429/Blood_20140429.dta", ["ID", "newcrp", "newhba1c", "newcho", "newhdl", "newtg"], False)
    bio11 = read_stata("raw_data/2011/biomarkers/biomarkers.dta", ["ID", "householdID", "communityID", "qi002", "qm002", "qa003", "qa007", "qa011"], False)
    h11 = read_stata("raw_data/2011/health_status_and_functioning/health_status_and_functioning.dta", ["ID", "householdID", "communityID", "da007_8_"], True)
    d11 = read_stata("raw_data/2011/demographic_background/demographic_background.dta", ["ID", "bd001"], True)
    h13 = read_stata("raw_data/2013/CHARLS2013_Dataset/Health_Status_and_Functioning.dta", ["ID", "householdID", "communityID", "zda007_8_", "da007_8_"], True)
    b15 = read_stata("raw_data/2015/Blood/Blood.dta", ["ID", "bl_crp", "bl_hbalc", "bl_cho", "bl_hdl", "bl_tg"], False)
    bio15 = read_stata("raw_data/2015/Biomarker/Biomarker.dta", ["ID", "householdID", "communityID", "qi002", "qm002", "ql002", "qa003", "qa007", "qa011"], False)
    h15 = read_stata(
        "raw_data/2015/Health_Status_and_Functioning/Health_Status_and_Functioning.dta",
        ["ID", "householdID", "communityID", "zda007_1_", "zda007_3_", "zda007_7_", "zda007_8_", "da007_1_", "da007_3_", "da007_7_", "da007_8_", "zda059", "da059", "da061", "da067", "da069"],
        True,
    )
    d15 = read_stata("raw_data/2015/Demographic_Background/Demographic_Background.dta", ["ID", "householdID", "communityID", "ba002_1", "ba004_w3_1", "ba000_w2_3", "be001"], True)
    h18 = read_stata("raw_data/2018/CHARLS2018r/Health_Status_and_Functioning.dta", ["ID", "householdID", "communityID", "da007_8_"], True)
    h20 = read_stata("raw_data/2020/CHARLS2020r/Health_Status_and_Functioning.dta", ["ID", "householdID", "communityID", "da003_8_"], True)

    for frame in [b11, bio11, h11, d11, h13, b15, bio15, h15, d15, h18, h20]:
        frame["ID"] = harmonize_charls_id(frame["ID"])

    c = d15.merge(h15, on=CHARLS_ID_KEYS, how="left")
    c = c.merge(bio15, on=CHARLS_ID_KEYS, how="left", suffixes=("", "_bio15"))
    c = c.merge(b15, on="ID", how="left")
    c = c.merge(
        bio11.rename(columns={"qi002": "height_2011", "qm002": "waist_2011", "qa003": "sbp1_2011", "qa007": "sbp2_2011", "qa011": "sbp3_2011"})[
            ["ID", "householdID", "communityID", "height_2011", "waist_2011", "sbp1_2011", "sbp2_2011", "sbp3_2011"]
        ],
        on=CHARLS_ID_KEYS,
        how="left",
    )
    c = c.merge(b11, on="ID", how="left")
    c = c.merge(d11, on="ID", how="left")
    c = c.merge(h11[["ID", "da007_8_"]].rename(columns={"da007_8_": "stroke_2011"}), on="ID", how="left")
    c = c.merge(h13[["ID", "zda007_8_", "da007_8_"]].rename(columns={"zda007_8_": "stroke_2013_z", "da007_8_": "stroke_2013_d"}), on="ID", how="left")
    c = c.merge(h18[["ID", "da007_8_"]].rename(columns={"da007_8_": "stroke_2018"}), on="ID", how="left")
    c = c.merge(h20[["ID", "da003_8_"]].rename(columns={"da003_8_": "stroke_2020"}), on="ID", how="left")

    birth_year = pd.to_numeric(c["ba002_1"], errors="coerce").fillna(pd.to_numeric(c["ba004_w3_1"], errors="coerce"))
    c["age"] = 2015 - birth_year
    c["female"] = harmonize_binary_female(c["ba000_w2_3"])
    c["partnered"] = charls_married(c["be001"])
    c["edu_level"] = charls_education_3level(c["bd001"])
    c["smoke3"] = charls_smoking_3level(c["zda059"].fillna(c["da059"]), c["da061"])
    c["drink_current"] = charls_current_alcohol(c["da067"], c["da069"])
    c["htn"] = np.where((yes_no_to_binary(c["zda007_1_"]) == 1) | (yes_no_to_binary(c["da007_1_"]) == 1), 1.0, 0.0)
    c["diabetes"] = np.where((yes_no_to_binary(c["zda007_3_"]) == 1) | (yes_no_to_binary(c["da007_3_"]) == 1), 1.0, 0.0)
    c["heart_dz"] = np.where((yes_no_to_binary(c["zda007_7_"]) == 1) | (yes_no_to_binary(c["da007_7_"]) == 1), 1.0, 0.0)
    c["stroke_2011_yes"] = yes_no_to_binary(c["stroke_2011"])
    c["stroke_2013_yes"] = charls_stroke_any(c["stroke_2013_z"], c["stroke_2013_d"])
    c["stroke_2015_yes"] = charls_stroke_any(c["zda007_8_"], c["da007_8_"])
    c["stroke_2018_yes"] = yes_no_to_binary(c["stroke_2018"])
    c["stroke_2020_yes"] = yes_no_to_binary(c["stroke_2020"])

    c["height_2015"] = pd.to_numeric(c["qi002"], errors="coerce")
    c["waist_2015"] = pd.to_numeric(c["qm002"], errors="coerce")
    sbp_cols = c[["qa003", "qa007", "qa011"]].apply(clean_sbp)
    c["sbp"] = sbp_cols.mean(axis=1)

    c["crp_2011"] = winsorize(positive_only(c["newcrp"]))
    c["hba1c_2011"] = winsorize(positive_only(c["newhba1c"]))
    c["totc_2011"] = winsorize(mgdl_to_mmol_chol(c["newcho"]))
    c["hdl_2011"] = winsorize(mgdl_to_mmol_chol(c["newhdl"]))
    c["tg_2011"] = winsorize(mgdl_to_mmol_tg(c["newtg"]))
    c["whtr_2011"] = winsorize(pd.to_numeric(c["waist_2011"], errors="coerce") / pd.to_numeric(c["height_2011"], errors="coerce"))

    c["crp_2015"] = winsorize(positive_only(c["bl_crp"]))
    c["hba1c_2015"] = winsorize(positive_only(c["bl_hbalc"]))
    c["totc_2015"] = winsorize(mgdl_to_mmol_chol(c["bl_cho"]))
    c["hdl_2015"] = winsorize(mgdl_to_mmol_chol(c["bl_hdl"]))
    c["tg_2015"] = winsorize(mgdl_to_mmol_tg(c["bl_tg"]))
    c["whtr_2015"] = winsorize(pd.to_numeric(c["waist_2015"], errors="coerce") / pd.to_numeric(c["height_2015"], errors="coerce"))

    for wave in ["2011", "2015"]:
        c[f"logcrp_{wave}"] = np.log(c[f"crp_{wave}"] + 0.1)
        c[f"rhdl_{wave}"] = -c[f"hdl_{wave}"]
        c[f"logtg_{wave}"] = np.log(c[f"tg_{wave}"])
        for var in ["logcrp", "hba1c", "totc", "rhdl", "logtg", "whtr"]:
            c[f"z_{var}_{wave}"] = zscore(c[f"{var}_{wave}"])

        rimb_parts = [f"z_logcrp_{wave}", f"z_hba1c_{wave}", f"z_totc_{wave}", f"z_rhdl_{wave}"]
        imabs_parts = rimb_parts + [f"z_logtg_{wave}", f"z_whtr_{wave}"]
        c[f"rimb_wave_{wave}"] = c[rimb_parts].mean(axis=1)
        c[f"rimb_n_{wave}"] = c[rimb_parts].notna().sum(axis=1)
        c[f"imabs_wave_{wave}"] = c[imabs_parts].mean(axis=1)
        c[f"imabs_n_{wave}"] = c[imabs_parts].notna().sum(axis=1)
        c.loc[c[f"rimb_n_{wave}"] < 4, f"rimb_wave_{wave}"] = np.nan
        c.loc[c[f"imabs_n_{wave}"] < 6, f"imabs_wave_{wave}"] = np.nan

    c["rimb_cum"] = average_if_complete(c, ["rimb_wave_2011", "rimb_wave_2015"])
    c["imabs_cum"] = average_if_complete(c, ["imabs_wave_2011", "imabs_wave_2015"])
    c["logcrp_cum"] = average_if_complete(c, ["logcrp_2011", "logcrp_2015"])
    c["hba1c_cum"] = average_if_complete(c, ["hba1c_2011", "hba1c_2015"])
    c["whtr_cum"] = average_if_complete(c, ["whtr_2011", "whtr_2015"])
    c["rimb_q"] = make_quartile(c["rimb_cum"])
    c["rimb_pattern"] = make_pattern(c["rimb_wave_2011"], c["rimb_wave_2015"])
    c["imabs_q"] = make_quartile(c["imabs_cum"])
    c["imabs_pattern"] = make_pattern(c["imabs_wave_2011"], c["imabs_wave_2015"])

    c["has_followup_2018"] = c["stroke_2018_yes"].notna().astype(int)
    c["has_followup_2020"] = c["stroke_2020_yes"].notna().astype(int)
    c["has_any_followup"] = ((c["has_followup_2018"] == 1) | (c["has_followup_2020"] == 1)).astype(int)
    c["prevalent_pre2015"] = np.where((c["stroke_2011_yes"] == 1) | (c["stroke_2013_yes"] == 1) | (c["stroke_2015_yes"] == 1), 1, 0)

    needed_covs = ["age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]
    prevalent_mask = c["prevalent_pre2015"] == 1
    biomarker_mask = c["rimb_wave_2011"].isna() | c["rimb_wave_2015"].isna()
    covariate_mask = c[needed_covs].isna().any(axis=1)
    followup_mask = c["has_any_followup"] == 0
    flow_rows, flow = build_sequential_flow(
        c,
        cohort="CHARLS",
        initial_label="Initial linked unique participants",
        prevalent_mask=prevalent_mask,
        biomarker_mask=biomarker_mask,
        covariate_mask=covariate_mask,
        followup_mask=followup_mask,
    )
    c["include_flag"] = (~(prevalent_mask | biomarker_mask | covariate_mask | followup_mask)).astype(int)

    base = c[c["include_flag"] == 1].copy()
    rows = []
    for _, row in base.iterrows():
        if pd.notna(row["stroke_2018_yes"]):
            e1 = int(row["stroke_2018_yes"] == 1)
            rows.append({"ID": row["ID"], "interval": 1, "event": e1})
            if e1 == 0 and pd.notna(row["stroke_2020_yes"]):
                rows.append({"ID": row["ID"], "interval": 2, "event": int(row["stroke_2020_yes"] == 1)})

    long = pd.DataFrame(rows)
    base_cols = ["ID", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp", "rimb_wave_2011", "rimb_wave_2015", "rimb_cum", "rimb_q", "rimb_pattern", "imabs_wave_2011", "imabs_wave_2015", "imabs_cum", "imabs_q", "imabs_pattern", "logcrp_cum", "hba1c_cum", "whtr_cum"]
    long = long.merge(base[base_cols], on="ID", how="left")
    long["interval2"] = (long["interval"] == 2).astype(float)
    long["rimb_cum_sd"] = zscore(long["rimb_cum"])
    long["imabs_cum_sd"] = zscore(long["imabs_cum"])
    quartile_map = {"Q1": 1.0, "Q2": 2.0, "Q3": 3.0, "Q4": 4.0}
    long["rimb_q_ord"] = long["rimb_q"].map(quartile_map)
    long["imabs_q_ord"] = long["imabs_q"].map(quartile_map)

    final = base.copy()
    final["stroke_final"] = np.where((final["stroke_2018_yes"] == 1) | (final["stroke_2020_yes"] == 1), 1, 0)
    long_model_n = int(long["ID"].nunique()) if not long.empty else 0
    flow_rows.extend(
        [
            {"cohort": "CHARLS", "step": "Final landmark cohort", "excluded_n": 0, "remaining_n": int(len(final))},
            {
                "cohort": "CHARLS",
                "step": "Exclude incomplete post-landmark person-interval outcome data",
                "excluded_n": int(len(final) - long_model_n),
                "remaining_n": long_model_n,
            },
            {"cohort": "CHARLS", "step": "Primary analytic sample", "excluded_n": 0, "remaining_n": long_model_n},
        ]
    )
    flow["incomplete_person_interval_n"] = int(len(final) - long_model_n)
    flow["long_model_n"] = long_model_n
    return long, final, c, flow_rows, flow


def build_elsa() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    n4 = read_stata("2. ELSA 英国/Raw_data/wave4/wave_4_nurse_data.dta", ["idauniq", "hscrp", "hba1c", "chol", "hdl", "trig", "htval", "wstval", "sysval"], False)
    n6 = read_stata("2. ELSA 英国/Raw_data/wave6/wave_6_elsa_nurse_data_v2.dta", ["idauniq", "hscrp", "hba1c", "chol", "hdl", "trig", "HTVAL", "WSTVAL", "SYSVAL"], False)
    w6 = read_stata(
        "2. ELSA 英国/Raw_data/wave6/wave_6_elsa_data_v2.dta",
        ["idauniq", "DiSex", "indager", "DiMar", "fffqqual", "fffqend", "HeSmk", "HESka", "HeSkf", "scako", "hedawbp", "hedawdi", "hedawan", "hedawmi", "hedawhf", "hedawhm", "hedawar", "hedawot", "hedawst", "hedacst"],
        True,
    )
    w7 = read_stata("2. ELSA 英国/Raw_data/wave7/wave_7_elsa_data.dta", ["idauniq", "hedimst"], True)
    w8 = read_stata("2. ELSA 英国/Raw_data/wave8/wave_8_elsa_data_eul_v2.dta", ["idauniq", "hedimst"], True)
    w9 = read_stata("2. ELSA 英国/Raw_data/wave9/wave_9_elsa_data_eul_v1.dta", ["idauniq", "hedimst"], True)
    w10 = read_stata("2. ELSA 英国/Raw_data/wave10/wave_10_elsa_data_eul_v1.dta", ["idauniq", "HEEverST"], True)

    n4 = n4.rename(columns={"htval": "HTVAL_w4", "wstval": "WSTVAL_w4", "sysval": "SYSVAL_w4", "hscrp": "hscrp_w4", "hba1c": "hba1c_w4", "chol": "chol_w4", "hdl": "hdl_w4", "trig": "trig_w4"})
    n6 = n6.rename(columns={"HTVAL": "HTVAL_w6", "WSTVAL": "WSTVAL_w6", "SYSVAL": "SYSVAL_w6", "hscrp": "hscrp_w6", "hba1c": "hba1c_w6", "chol": "chol_w6", "hdl": "hdl_w6", "trig": "trig_w6"})

    e = w6.merge(n4, on="idauniq", how="left").merge(n6, on="idauniq", how="left")
    e = e.merge(w7.rename(columns={"hedimst": "stroke_w7"}), on="idauniq", how="left")
    e = e.merge(w8.rename(columns={"hedimst": "stroke_w8"}), on="idauniq", how="left")
    e = e.merge(w9.rename(columns={"hedimst": "stroke_w9"}), on="idauniq", how="left")
    e = e.merge(w10.rename(columns={"HEEverST": "stroke_w10"}), on="idauniq", how="left")

    e["female"] = np.where(e["DiSex"].astype(str).str.contains("Female", na=False), 1.0, np.where(e["DiSex"].astype(str).str.contains("Male", na=False), 0.0, np.nan))
    e["age"] = pd.to_numeric(e["indager"], errors="coerce")
    e["partnered"] = elsa_partnered(e["DiMar"])
    e["edu_level"] = elsa_education_3level(e["fffqend"], e["fffqqual"])
    e["smoke3"] = elsa_smoking_3level(e["HeSmk"], e["HESka"], e["HeSkf"])
    e["drink_current"] = elsa_current_alcohol(e["scako"])
    e["htn"] = item_na_to_binary(e["hedawbp"])
    e["diabetes"] = item_na_to_binary(e["hedawdi"])
    heart_components = ["hedawan", "hedawmi", "hedawhf", "hedawhm", "hedawar", "hedawot"]
    e["heart_dz"] = np.where(sum(item_na_to_binary(e[c]).fillna(0) for c in heart_components) > 0, 1.0, 0.0)
    e["stroke_prevalent_w6"] = np.where(item_na_to_binary(e["hedawst"]) == 1, 1.0, 0.0)
    e.loc[e["hedacst"].astype(str).str.startswith("No"), "stroke_prevalent_w6"] = 0.0
    e["stroke_w7_yes"] = np.where(e["stroke_w7"].astype(str).str.startswith("Mentioned"), 1.0, np.where(e["stroke_w7"].notna(), 0.0, np.nan))
    e["stroke_w8_yes"] = np.where(e["stroke_w8"].astype(str).str.startswith("Mentioned"), 1.0, np.where(e["stroke_w8"].notna(), 0.0, np.nan))
    e["stroke_w9_yes"] = np.where(e["stroke_w9"].astype(str).str.startswith("Mentioned"), 1.0, np.where(e["stroke_w9"].notna(), 0.0, np.nan))
    e["stroke_w10_yes"] = np.where(e["stroke_w10"].astype(str).str.startswith("Yes"), 1.0, np.where(e["stroke_w10"].notna(), 0.0, np.nan))

    e["crp_w4"] = winsorize(positive_only(e["hscrp_w4"]))
    e["hba1c_w4"] = winsorize(positive_only(e["hba1c_w4"]))
    e["totc_w4"] = winsorize(positive_only(e["chol_w4"]))
    e["hdl_w4"] = winsorize(positive_only(e["hdl_w4"]))
    e["tg_w4"] = winsorize(positive_only(e["trig_w4"]))
    e["whtr_w4"] = winsorize(positive_only(e["WSTVAL_w4"]) / positive_only(e["HTVAL_w4"]))
    e["crp_w6"] = winsorize(positive_only(e["hscrp_w6"]))
    e["hba1c_w6"] = winsorize(convert_hba1c_elsa_wave6(e["hba1c_w6"]))
    e["totc_w6"] = winsorize(positive_only(e["chol_w6"]))
    e["hdl_w6"] = winsorize(positive_only(e["hdl_w6"]))
    e["tg_w6"] = winsorize(positive_only(e["trig_w6"]))
    e["whtr_w6"] = winsorize(positive_only(e["WSTVAL_w6"]) / positive_only(e["HTVAL_w6"]))

    for wave in ["w4", "w6"]:
        e[f"logcrp_{wave}"] = np.log(e[f"crp_{wave}"] + 0.1)
        e[f"rhdl_{wave}"] = -e[f"hdl_{wave}"]
        e[f"logtg_{wave}"] = np.log(e[f"tg_{wave}"])
        for var in ["logcrp", "hba1c", "totc", "rhdl", "logtg", "whtr"]:
            e[f"z_{var}_{wave}"] = zscore(e[f"{var}_{wave}"])

        rimb_parts = [f"z_logcrp_{wave}", f"z_hba1c_{wave}", f"z_totc_{wave}", f"z_rhdl_{wave}"]
        imabs_parts = rimb_parts + [f"z_logtg_{wave}", f"z_whtr_{wave}"]
        e[f"rimb_wave_{wave}"] = e[rimb_parts].mean(axis=1)
        e[f"rimb_n_{wave}"] = e[rimb_parts].notna().sum(axis=1)
        e[f"imabs_wave_{wave}"] = e[imabs_parts].mean(axis=1)
        e[f"imabs_n_{wave}"] = e[imabs_parts].notna().sum(axis=1)
        e.loc[e[f"rimb_n_{wave}"] < 4, f"rimb_wave_{wave}"] = np.nan
        e.loc[e[f"imabs_n_{wave}"] < 6, f"imabs_wave_{wave}"] = np.nan

    e["rimb_cum"] = average_if_complete(e, ["rimb_wave_w4", "rimb_wave_w6"])
    e["imabs_cum"] = average_if_complete(e, ["imabs_wave_w4", "imabs_wave_w6"])
    e["logcrp_cum"] = average_if_complete(e, ["logcrp_w4", "logcrp_w6"])
    e["hba1c_cum"] = average_if_complete(e, ["hba1c_w4", "hba1c_w6"])
    e["whtr_cum"] = average_if_complete(e, ["whtr_w4", "whtr_w6"])
    e["rimb_q"] = make_quartile(e["rimb_cum"])
    e["rimb_pattern"] = make_pattern(e["rimb_wave_w4"], e["rimb_wave_w6"])
    e["imabs_q"] = make_quartile(e["imabs_cum"])
    e["imabs_pattern"] = make_pattern(e["imabs_wave_w4"], e["imabs_wave_w6"])
    e["sbp"] = clean_sbp(e["SYSVAL_w6"])
    e["has_any_followup"] = e[["stroke_w7_yes", "stroke_w8_yes", "stroke_w9_yes", "stroke_w10_yes"]].notna().any(axis=1).astype(int)

    needed_covs = ["age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]
    prevalent_mask = e["stroke_prevalent_w6"] == 1
    biomarker_mask = e["rimb_wave_w4"].isna() | e["rimb_wave_w6"].isna()
    covariate_mask = e[needed_covs].isna().any(axis=1)
    followup_mask = e["has_any_followup"] == 0
    flow_rows, flow = build_sequential_flow(
        e,
        cohort="ELSA",
        initial_label="Initial linked unique participants",
        prevalent_mask=prevalent_mask,
        biomarker_mask=biomarker_mask,
        covariate_mask=covariate_mask,
        followup_mask=followup_mask,
    )
    e["include_flag"] = (~(prevalent_mask | biomarker_mask | covariate_mask | followup_mask)).astype(int)

    base = e[e["include_flag"] == 1].copy()
    rows = []
    for _, row in base.iterrows():
        for interval, field in [(1, "stroke_w7_yes"), (2, "stroke_w8_yes"), (3, "stroke_w9_yes"), (4, "stroke_w10_yes")]:
            if pd.isna(row[field]):
                break
            rows.append({"idauniq": row["idauniq"], "interval": interval, "event": int(row[field] == 1)})
            if row[field] == 1:
                break

    long = pd.DataFrame(rows)
    base_cols = ["idauniq", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp", "rimb_wave_w4", "rimb_wave_w6", "rimb_cum", "rimb_q", "rimb_pattern", "imabs_wave_w4", "imabs_wave_w6", "imabs_cum", "imabs_q", "imabs_pattern", "logcrp_cum", "hba1c_cum", "whtr_cum"]
    long = long.merge(base[base_cols], on="idauniq", how="left")
    long["interval2"] = (long["interval"] == 2).astype(float)
    long["interval3"] = (long["interval"] == 3).astype(float)
    long["interval4"] = (long["interval"] == 4).astype(float)
    long["rimb_cum_sd"] = zscore(long["rimb_cum"])
    long["imabs_cum_sd"] = zscore(long["imabs_cum"])
    quartile_map = {"Q1": 1.0, "Q2": 2.0, "Q3": 3.0, "Q4": 4.0}
    long["rimb_q_ord"] = long["rimb_q"].map(quartile_map)
    long["imabs_q_ord"] = long["imabs_q"].map(quartile_map)

    final = base.copy()
    final["stroke_final"] = np.where((final["stroke_w7_yes"] == 1) | (final["stroke_w8_yes"] == 1) | (final["stroke_w9_yes"] == 1) | (final["stroke_w10_yes"] == 1), 1, 0)
    long_model_n = int(long["idauniq"].nunique()) if not long.empty else 0
    flow_rows.extend(
        [
            {"cohort": "ELSA", "step": "Final landmark cohort", "excluded_n": 0, "remaining_n": int(len(final))},
            {
                "cohort": "ELSA",
                "step": "Exclude incomplete post-landmark person-interval outcome data",
                "excluded_n": int(len(final) - long_model_n),
                "remaining_n": long_model_n,
            },
            {"cohort": "ELSA", "step": "Primary analytic sample", "excluded_n": 0, "remaining_n": long_model_n},
        ]
    )
    flow["incomplete_person_interval_n"] = int(len(final) - long_model_n)
    flow["long_model_n"] = long_model_n
    return long, final, e, flow_rows, flow


def extract_result_row(fit, term: str, cohort: str, score_family: str, exposure_form: str, model_name: str, n: int, events: int) -> dict[str, object]:
    ci = fit.conf_int().loc[term]
    safe_exp = lambda value: float(np.exp(np.clip(value, -20, 20)))
    return {
        "cohort": cohort,
        "score_family": score_family,
        "exposure_form": exposure_form,
        "model": model_name,
        "term": term,
        "estimate": safe_exp(fit.params[term]),
        "lcl": safe_exp(ci[0]),
        "ucl": safe_exp(ci[1]),
        "pvalue": float(fit.pvalues[term]),
        "n": int(n),
        "events": int(events),
    }


def run_discrete_models(cohort: str, long_df: pd.DataFrame) -> pd.DataFrame:
    results: list[dict[str, object]] = []
    cov_m1 = ["age", "female"]
    cov_m2 = cov_m1 + ["edu_level", "partnered", "smoke3", "drink_current"]
    cov_m3 = cov_m2 + ["htn", "diabetes", "heart_dz", "sbp"]
    interval_covs = [col for col in ["interval2", "interval3", "interval4"] if col in long_df.columns]

    work = long_df.copy()
    for prefix in ["rimb", "imabs"]:
        work[f"{prefix}_Q2"] = make_binary_indicator(work[f"{prefix}_q"], "Q2")
        work[f"{prefix}_Q3"] = make_binary_indicator(work[f"{prefix}_q"], "Q3")
        work[f"{prefix}_Q4"] = make_binary_indicator(work[f"{prefix}_q"], "Q4")
        work[f"{prefix}_decreasing"] = make_binary_indicator(work[f"{prefix}_pattern"], "decreasing")
        work[f"{prefix}_increasing"] = make_binary_indicator(work[f"{prefix}_pattern"], "increasing")
        work[f"{prefix}_stable_high"] = make_binary_indicator(work[f"{prefix}_pattern"], "stable_high")

    exposure_specs = [
        ("rimb", "primary", "per_sd", ["rimb_cum_sd"], "rimb_cum_sd"),
        ("rimb", "primary", "quartile", ["rimb_Q2", "rimb_Q3", "rimb_Q4"], "rimb_Q4"),
        ("rimb", "primary", "quartile_trend", ["rimb_q_ord"], "rimb_q_ord"),
        ("rimb", "primary", "pattern", ["rimb_decreasing", "rimb_increasing", "rimb_stable_high"], "rimb_stable_high"),
        ("imabs", "extension", "per_sd", ["imabs_cum_sd"], "imabs_cum_sd"),
        ("imabs", "extension", "quartile", ["imabs_Q2", "imabs_Q3", "imabs_Q4"], "imabs_Q4"),
        ("imabs", "extension", "quartile_trend", ["imabs_q_ord"], "imabs_q_ord"),
        ("imabs", "extension", "pattern", ["imabs_decreasing", "imabs_increasing", "imabs_stable_high"], "imabs_stable_high"),
    ]

    for _, score_family, exposure_form, exp_terms, term in exposure_specs:
        for model_name, covars in [("Model1", cov_m1), ("Model2", cov_m2), ("Model3", cov_m3)]:
            cols = ["event"] + exp_terms + covars + interval_covs
            dfm = work.dropna(subset=cols).copy()
            if dfm.empty:
                continue
            fit = discrete_time_fit(dfm, exp_terms + covars + interval_covs)
            n_ids = dfm["ID"].nunique() if "ID" in dfm.columns else dfm["idauniq"].nunique()
            results.append(extract_result_row(fit, term, cohort, score_family, exposure_form, model_name, n_ids, int(dfm["event"].sum())))
    return pd.DataFrame(results)


def run_prediction_benchmarks(cohort: str, final_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_cols = ["age", "female", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]
    primary_specs = [("logCRP", ["logcrp_cum"]), ("HbA1c", ["hba1c_cum"]), ("WHtR", ["whtr_cum"]), ("RIMB", ["rimb_cum"])]
    extension_specs = [("IMABS", ["imabs_cum"])]
    perf_rows: list[dict[str, object]] = []
    calib_rows: list[dict[str, object]] = []
    dca_rows: list[dict[str, object]] = []
    available_primary_specs = [spec for spec in primary_specs if final_df[spec[1]].notna().all(axis=1).any()]
    analysis_sets: list[tuple[str, list[tuple[str, list[str]]], pd.DataFrame]] = []
    if available_primary_specs:
        primary_cols = sorted({col for _, cols in available_primary_specs for col in cols})
        primary_df = final_df.dropna(subset=base_cols + primary_cols + ["stroke_final"]).copy()
        analysis_sets.append(("common_complete_case_primary", available_primary_specs, primary_df))
    if final_df[["imabs_cum"]].notna().all(axis=1).any():
        extension_df = final_df.dropna(subset=base_cols + ["imabs_cum", "stroke_final"]).copy()
        analysis_sets.append(("extension_complete_case", extension_specs, extension_df))

    for sample_strategy, benchmark_specs, tmp in analysis_sets:
        if tmp.empty:
            continue
        y = tmp["stroke_final"].astype(int)
        pb = cross_validated_predictions(tmp, base_cols)
        thresholds = np.arange(0.01, 0.21, 0.01)
        prevalence = float(y.mean())

        for comparator, extra_cols in benchmark_specs:
            pf = cross_validated_predictions(tmp, base_cols + extra_cols)
            perf = compute_performance(y, pb, pf)
            slope, intercept = calibration_slope_intercept(y, pf)
            perf_rows.append(
                {
                    "cohort": cohort,
                    "comparator": comparator,
                    "sample_strategy": sample_strategy,
                    "n": int(len(tmp)),
                    "events": int(y.sum()),
                    **perf,
                    "calibration_slope_cv": slope,
                    "calibration_intercept_cv": intercept,
                }
            )

            bins = pd.qcut(pd.Series(pf), q=min(10, len(np.unique(pf))), duplicates="drop")
            grouped = tmp.assign(pred=pf, bin=bins).groupby("bin", observed=False)
            for idx, g in enumerate(grouped, start=1):
                _, frame = g
                calib_rows.append(
                    {
                        "cohort": cohort,
                        "comparator": comparator,
                        "sample_strategy": sample_strategy,
                        "bin": idx,
                        "n": int(len(frame)),
                        "mean_pred": float(frame["pred"].mean()),
                        "obs_rate": float(frame["stroke_final"].mean()),
                    }
                )

            for threshold in thresholds:
                treat = pf >= threshold
                tp = ((treat) & (y == 1)).sum()
                fp = ((treat) & (y == 0)).sum()
                n = len(y)
                net_benefit = tp / n - fp / n * (threshold / (1 - threshold))
                treat_all = prevalence - (1 - prevalence) * (threshold / (1 - threshold))
                dca_rows.append(
                    {
                        "cohort": cohort,
                        "comparator": comparator,
                        "sample_strategy": sample_strategy,
                        "threshold": round(float(threshold), 4),
                        "net_benefit_model": float(net_benefit),
                        "net_benefit_all": float(treat_all),
                        "net_benefit_none": 0.0,
                    }
                )

    return pd.DataFrame(perf_rows), pd.DataFrame(calib_rows), pd.DataFrame(dca_rows)


def build_spline_data(cohort: str, long_df: pd.DataFrame) -> pd.DataFrame:
    interval_covs = [col for col in ["interval2", "interval3", "interval4"] if col in long_df.columns]
    model_cols = ["rimb_cum", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs
    dfm = long_df.dropna(subset=["event"] + model_cols).copy()
    if dfm.empty:
        return pd.DataFrame()

    knots = dfm["rimb_cum"].quantile([0.05, 0.35, 0.65, 0.95]).to_list()
    basis = dmatrix("cr(rimb_cum, knots=knots[1:-1])", {"rimb_cum": dfm["rimb_cum"], "knots": knots}, return_type="dataframe")
    design_info = basis.design_info
    x_other = dfm[["age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs].astype(float)
    x = sm.add_constant(pd.concat([basis.reset_index(drop=True), x_other.reset_index(drop=True)], axis=1), has_constant="add")
    fit = sm.GLM(dfm["event"].astype(int), x, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()

    grid = np.linspace(dfm["rimb_cum"].quantile(0.01), dfm["rimb_cum"].quantile(0.99), 100)
    ref = float(dfm["rimb_cum"].median())
    mean_vals = {col: float(dfm[col].mean()) for col in ["age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs}
    pred_basis = pd.DataFrame(build_design_matrices([design_info], {"rimb_cum": grid})[0], columns=design_info.column_names)
    ref_basis = pd.DataFrame(build_design_matrices([design_info], {"rimb_cum": [ref]})[0], columns=design_info.column_names)
    pred_x = sm.add_constant(pd.concat([pred_basis.reset_index(drop=True), pd.DataFrame([{**mean_vals} for _ in grid]).reset_index(drop=True)], axis=1), has_constant="add")
    ref_x = sm.add_constant(pd.concat([ref_basis.reset_index(drop=True), pd.DataFrame([{**mean_vals}]).reset_index(drop=True)], axis=1), has_constant="add")
    lp = fit.predict(pred_x, linear=True)
    lp_ref = float(fit.predict(ref_x, linear=True)[0])
    return pd.DataFrame({"cohort": cohort, "rimb_cum": grid, "relative_hazard": np.exp(lp - lp_ref)})


def build_summary(results: pd.DataFrame, performance: pd.DataFrame, flow_charls: dict[str, int], flow_elsa: dict[str, int]) -> str:
    def grab(cohort: str, score_family: str, exposure_form: str) -> pd.Series:
        mask = (results["cohort"] == cohort) & (results["score_family"] == score_family) & (results["exposure_form"] == exposure_form) & (results["model"] == "Model3")
        return results[mask].iloc[0]

    charls = grab("CHARLS", "primary", "per_sd")
    elsa = grab("ELSA", "primary", "per_sd")
    charls_perf = performance[(performance["cohort"] == "CHARLS") & (performance["comparator"] == "RIMB")].iloc[0]
    elsa_perf = performance[(performance["cohort"] == "ELSA") & (performance["comparator"] == "RIMB")].iloc[0]
    lines = [
        "# Stroke Analysis Summary",
        "",
        "## Main Question",
        "",
        f"- CHARLS primary repeated burden result: {charls['estimate']:.2f} ({charls['lcl']:.2f}-{charls['ucl']:.2f}), p={charls['pvalue']:.4g}",
        f"- ELSA external validation result: {elsa['estimate']:.2f} ({elsa['lcl']:.2f}-{elsa['ucl']:.2f}), p={elsa['pvalue']:.4g}",
        f"- CHARLS RIMB AUC gain: {charls_perf['auc_gain']:.3f}",
        f"- ELSA RIMB AUC gain: {elsa_perf['auc_gain']:.3f}",
        "",
        "## Sample Flow",
        "",
        f"- CHARLS initial linked sample: {flow_charls['initial_n']}",
        f"- CHARLS final landmark sample: {flow_charls['final_landmark_n']}",
        f"- CHARLS participant count entering discrete-time models: {flow_charls['long_model_n']}",
        f"- ELSA initial linked sample: {flow_elsa['initial_n']}",
        f"- ELSA final landmark sample: {flow_elsa['final_landmark_n']}",
        f"- ELSA participant count entering discrete-time models: {flow_elsa['long_model_n']}",
        "",
        "## Notes",
        "",
        "- Primary exposure is RIMB_cum using CRP, HbA1c, total cholesterol, and reversed HDL.",
        "- IMABS_cum is treated as the extension analysis using added TG and WHtR.",
        "- ELSA wave 11 interviewer data were not available locally, so the current validation follow-up ends at wave 10.",
    ]
    return "\n".join(lines) + "\n"


def build_survival_dataset(cohort: str, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if cohort == "CHARLS":
        out["time"] = np.where(out["stroke_2018_yes"] == 1, 3.0, np.where(out["stroke_2020_yes"] == 1, 5.0, np.where(out["stroke_2020_yes"].notna(), 5.0, 3.0)))
        out["event"] = np.where((out["stroke_2018_yes"] == 1) | (out["stroke_2020_yes"] == 1), 1, 0)
    else:
        out["time"] = np.select(
            [
                out["stroke_w7_yes"] == 1,
                out["stroke_w8_yes"] == 1,
                out["stroke_w9_yes"] == 1,
                out["stroke_w10_yes"] == 1,
                out["stroke_w10_yes"].notna(),
                out["stroke_w9_yes"].notna(),
                out["stroke_w8_yes"].notna(),
            ],
            [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0],
            default=1.0,
        )
        out["event"] = np.where((out["stroke_w7_yes"] == 1) | (out["stroke_w8_yes"] == 1) | (out["stroke_w9_yes"] == 1) | (out["stroke_w10_yes"] == 1), 1, 0)
    return out


def extract_hr_from_fit(fit, term: str) -> tuple[float, float, float, float]:
    ci = fit.conf_int().loc[term]
    return (
        float(np.exp(np.clip(fit.params[term], -20, 20))),
        float(np.exp(np.clip(ci[0], -20, 20))),
        float(np.exp(np.clip(ci[1], -20, 20))),
        float(fit.pvalues[term]),
    )


def run_cox_sensitivity(cohort: str, final_df: pd.DataFrame) -> dict[str, object] | None:
    covars = ["rimb_cum", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]
    surv = build_survival_dataset(cohort, final_df).dropna(subset=covars + ["time", "event"]).copy()
    if surv.empty or surv["event"].sum() == 0:
        return None
    surv["rimb_cum_sd"] = zscore(surv["rimb_cum"])
    fit = PHReg(surv["time"], surv[["rimb_cum_sd", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]].astype(float), status=surv["event"].astype(int)).fit(disp=0)
    est = float(np.exp(np.clip(fit.params[0], -20, 20)))
    ci = fit.conf_int()[0]
    return {
        "cohort": cohort,
        "analysis": "cox_sensitivity",
        "term": "rimb_cum_sd",
        "estimate": est,
        "lcl": float(np.exp(np.clip(ci[0], -20, 20))),
        "ucl": float(np.exp(np.clip(ci[1], -20, 20))),
        "pvalue": float(fit.pvalues[0]),
        "n": int(len(surv)),
        "events": int(surv["event"].sum()),
    }


def run_crp_exclusion_sensitivity(cohort: str, long_df: pd.DataFrame, final_df: pd.DataFrame) -> dict[str, object] | None:
    id_col = "ID" if "ID" in final_df.columns else "idauniq"
    if cohort == "CHARLS":
        keep_ids = final_df[(final_df["crp_2011"] <= 10) & (final_df["crp_2015"] <= 10)][id_col]
    else:
        keep_ids = final_df[(final_df["crp_w4"] <= 10) & (final_df["crp_w6"] <= 10)][id_col]
    dfm = long_df[long_df[id_col].isin(set(keep_ids))].dropna(subset=["event", "rimb_cum_sd", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"]).copy()
    interval_covs = [col for col in ["interval2", "interval3", "interval4"] if col in dfm.columns]
    if dfm.empty:
        return None
    fit = discrete_time_fit(dfm, ["rimb_cum_sd", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs)
    est, lcl, ucl, pvalue = extract_hr_from_fit(fit, "rimb_cum_sd")
    return {
        "cohort": cohort,
        "analysis": "exclude_crp_gt_10",
        "term": "rimb_cum_sd",
        "estimate": est,
        "lcl": lcl,
        "ucl": ucl,
        "pvalue": pvalue,
        "n": int(dfm[id_col].nunique()),
        "events": int(dfm["event"].sum()),
    }


def run_interaction_sensitivity(cohort: str, long_df: pd.DataFrame, modifier: str) -> dict[str, object] | None:
    interval_covs = [col for col in ["interval2", "interval3", "interval4"] if col in long_df.columns]
    term = f"rimb_x_{modifier}"
    dfm = long_df.copy()
    dfm[term] = dfm["rimb_cum_sd"] * dfm[modifier]
    cols = ["event", "rimb_cum_sd", modifier, term, "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs
    dfm = dfm.dropna(subset=cols).copy()
    if dfm.empty:
        return None
    fit = discrete_time_fit(dfm, ["rimb_cum_sd", modifier, term, "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs)
    est, lcl, ucl, pvalue = extract_hr_from_fit(fit, term)
    id_col = "ID" if "ID" in dfm.columns else "idauniq"
    return {
        "cohort": cohort,
        "analysis": f"{modifier}_interaction",
        "term": term,
        "estimate": est,
        "lcl": lcl,
        "ucl": ucl,
        "pvalue": pvalue,
        "n": int(dfm[id_col].nunique()),
        "events": int(dfm["event"].sum()),
    }


def pool_mi_results(estimates: list[float], ses: list[float]) -> tuple[float, float, float, float]:
    m = len(estimates)
    q_bar = float(np.mean(estimates))
    u_bar = float(np.mean(np.square(ses)))
    b = float(np.var(estimates, ddof=1)) if m > 1 else 0.0
    total_var = u_bar + (1 + 1 / m) * b
    se_total = float(np.sqrt(total_var))
    lcl = q_bar - 1.96 * se_total
    ucl = q_bar + 1.96 * se_total
    pvalue = float(2 * (1 - norm.cdf(abs(q_bar / se_total)))) if se_total > 0 else np.nan
    return q_bar, lcl, ucl, pvalue


def build_long_from_person_level(cohort: str, df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    id_col = "ID" if cohort == "CHARLS" else "idauniq"
    if cohort == "CHARLS":
        for _, row in df.iterrows():
            if pd.notna(row["stroke_2018_yes"]):
                e1 = int(row["stroke_2018_yes"] == 1)
                rows.append({id_col: row[id_col], "interval": 1, "event": e1})
                if e1 == 0 and pd.notna(row["stroke_2020_yes"]):
                    rows.append({id_col: row[id_col], "interval": 2, "event": int(row["stroke_2020_yes"] == 1)})
    else:
        for _, row in df.iterrows():
            for interval, field in [(1, "stroke_w7_yes"), (2, "stroke_w8_yes"), (3, "stroke_w9_yes"), (4, "stroke_w10_yes")]:
                if pd.isna(row[field]):
                    break
                rows.append({id_col: row[id_col], "interval": interval, "event": int(row[field] == 1)})
                if row[field] == 1:
                    break
    long = pd.DataFrame(rows)
    if long.empty:
        return long
    merge_cols = [id_col, "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp", "rimb_cum"]
    long = long.merge(df[merge_cols], on=id_col, how="left")
    long["rimb_cum_sd"] = zscore(long["rimb_cum"])
    long["interval2"] = (long["interval"] == 2).astype(float)
    if cohort == "ELSA":
        long["interval3"] = (long["interval"] == 3).astype(float)
        long["interval4"] = (long["interval"] == 4).astype(float)
    return long


def run_mi_sensitivity(cohort: str, all_df: pd.DataFrame) -> dict[str, object] | None:
    if cohort == "CHARLS":
        eligible = all_df[(all_df["prevalent_pre2015"] == 0) & (all_df["has_any_followup"] == 1)].copy()
        id_col = "ID"
    else:
        eligible = all_df[(all_df["stroke_prevalent_w6"] == 0) & (all_df["has_any_followup"] == 1)].copy()
        id_col = "idauniq"
    vars_for_mi = [id_col, "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp", "rimb_cum"]
    outcome_cols = ["stroke_2018_yes", "stroke_2020_yes"] if cohort == "CHARLS" else ["stroke_w7_yes", "stroke_w8_yes", "stroke_w9_yes", "stroke_w10_yes"]
    df = eligible[vars_for_mi + outcome_cols].copy()
    if df.empty:
        return None
    work = df.dropna(subset=[id_col]).copy()
    mice_cols = ["age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp", "rimb_cum"]
    mi_frame = MICEData(work[mice_cols].copy())
    estimates: list[float] = []
    ses: list[float] = []
    for _ in range(5):
        mi_frame.update_all(5)
        completed = mi_frame.data.copy()
        rebuilt = work[[id_col] + outcome_cols].reset_index(drop=True).join(completed.reset_index(drop=True))
        long = build_long_from_person_level(cohort, rebuilt)
        interval_covs = [col for col in ["interval2", "interval3", "interval4"] if col in long.columns]
        cols = ["event", "rimb_cum_sd", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs
        long = long.dropna(subset=cols).copy()
        if long.empty:
            continue
        fit = discrete_time_fit(long, ["rimb_cum_sd", "age", "female", "edu_level", "partnered", "smoke3", "drink_current", "htn", "diabetes", "heart_dz", "sbp"] + interval_covs)
        estimates.append(float(fit.params["rimb_cum_sd"]))
        ses.append(float(fit.bse["rimb_cum_sd"]))
    if not estimates:
        return None
    q_bar, lcl_log, ucl_log, pvalue = pool_mi_results(estimates, ses)
    return {
        "cohort": cohort,
        "analysis": "multiple_imputation",
        "term": "rimb_cum_sd",
        "estimate": float(np.exp(np.clip(q_bar, -20, 20))),
        "lcl": float(np.exp(np.clip(lcl_log, -20, 20))),
        "ucl": float(np.exp(np.clip(ucl_log, -20, 20))),
        "pvalue": pvalue,
        "n": int(df[id_col].nunique()),
        "events": int(build_long_from_person_level(cohort, df)["event"].sum()) if not build_long_from_person_level(cohort, df).empty else 0,
    }


def run_sensitivity_analyses(charls_long: pd.DataFrame, charls_final: pd.DataFrame, charls_all: pd.DataFrame, elsa_long: pd.DataFrame, elsa_final: pd.DataFrame, elsa_all: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cohort, long_df, final_df, all_df in [
        ("CHARLS", charls_long, charls_final, charls_all),
        ("ELSA", elsa_long, elsa_final, elsa_all),
    ]:
        for fn, args in [
            (run_crp_exclusion_sensitivity, (cohort, long_df, final_df)),
            (run_cox_sensitivity, (cohort, final_df)),
            (run_mi_sensitivity, (cohort, all_df)),
            (run_interaction_sensitivity, (cohort, long_df, "female")),
            (run_interaction_sensitivity, (cohort, long_df, "diabetes")),
            (run_interaction_sensitivity, (cohort, long_df, "htn")),
        ]:
            try:
                row = fn(*args)
            except Exception:
                row = None
            if row is not None:
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_LOGS.mkdir(parents=True, exist_ok=True)

    charls_long, charls_final, charls_all, flow_charls_rows, flow_charls = build_charls()
    elsa_long, elsa_final, elsa_all, flow_elsa_rows, flow_elsa = build_elsa()

    results = pd.concat([run_discrete_models("CHARLS", charls_long), run_discrete_models("ELSA", elsa_long)], ignore_index=True)
    perf_charls, calib_charls, dca_charls = run_prediction_benchmarks("CHARLS", charls_final)
    perf_elsa, calib_elsa, dca_elsa = run_prediction_benchmarks("ELSA", elsa_final)
    performance = pd.concat([perf_charls, perf_elsa], ignore_index=True)
    calibration = pd.concat([calib_charls, calib_elsa], ignore_index=True)
    dca = pd.concat([dca_charls, dca_elsa], ignore_index=True)
    spline = pd.concat([build_spline_data("CHARLS", charls_long), build_spline_data("ELSA", elsa_long)], ignore_index=True)
    sensitivity = run_sensitivity_analyses(charls_long, charls_final, charls_all, elsa_long, elsa_final, elsa_all)

    table1 = pd.concat([summarize_table1(charls_final, "rimb_q", "CHARLS"), summarize_table1(elsa_final, "rimb_q", "ELSA")], ignore_index=True)
    included_vs_excluded = pd.concat([summarize_included_vs_excluded(charls_all, "include_flag", "CHARLS"), summarize_included_vs_excluded(elsa_all, "include_flag", "ELSA")], ignore_index=True)
    sample_flow = pd.DataFrame(flow_charls_rows + flow_elsa_rows)
    benchmark_samples = performance[["cohort", "comparator", "sample_strategy", "n", "events"]].drop_duplicates().reset_index(drop=True)

    charls_long.to_csv(OUT_TABLES / "stroke_charls_longitudinal_dataset.csv", index=False)
    charls_final.to_csv(OUT_TABLES / "stroke_charls_landmark_dataset.csv", index=False)
    elsa_long.to_csv(OUT_TABLES / "stroke_elsa_longitudinal_dataset.csv", index=False)
    elsa_final.to_csv(OUT_TABLES / "stroke_elsa_landmark_dataset.csv", index=False)
    results.to_csv(OUT_TABLES / "stroke_main_model_results.csv", index=False)
    performance.to_csv(OUT_TABLES / "stroke_prediction_performance.csv", index=False)
    calibration.to_csv(OUT_TABLES / "stroke_prediction_calibration_bins.csv", index=False)
    dca.to_csv(OUT_TABLES / "stroke_decision_curve_data.csv", index=False)
    spline.to_csv(OUT_TABLES / "stroke_rimb_spline_data.csv", index=False)
    sensitivity.to_csv(OUT_TABLES / "stroke_sensitivity_results.csv", index=False)
    table1.to_csv(OUT_TABLES / "stroke_table1_by_rimb_quartile.csv", index=False)
    included_vs_excluded.to_csv(OUT_TABLES / "stroke_included_vs_excluded.csv", index=False)
    sample_flow.to_csv(OUT_TABLES / "stroke_sample_flow.csv", index=False)
    benchmark_samples.to_csv(OUT_TABLES / "stroke_benchmark_sample_table.csv", index=False)

    summary_json = {
        "charls_n": int(len(charls_final)),
        "charls_events": int(charls_final["stroke_final"].sum()),
        "elsa_n": int(len(elsa_final)),
        "elsa_events": int(elsa_final["stroke_final"].sum()),
        "elsa_followup_limit": "through wave 10",
    }
    (OUT_LOGS / "stroke_analysis_run_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    (OUT_TABLES / "stroke_analysis_summary.md").write_text(build_summary(results, performance, flow_charls, flow_elsa), encoding="utf-8")


if __name__ == "__main__":
    main()
