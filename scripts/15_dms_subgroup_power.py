from __future__ import annotations

import importlib.util
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OUT_TABLES = ROOT / "output" / "tables"
OUT_FIGURES = ROOT / "output" / "figures"
OUT_LOGS = ROOT / "output" / "logs"

CHARLS_SUBGROUP_OUT = OUT_TABLES / "dms_charls_subgroup_consistency.csv"
ELSA_POWER_OUT = OUT_TABLES / "dms_elsa_precision_power.csv"
ELSA_FOLLOWUP_OUT = OUT_TABLES / "dms_elsa_followup_sensitivity.csv"
FOREST_PNG_OUT = OUT_FIGURES / "dms_charls_subgroup_forest.png"
FOREST_PDF_OUT = OUT_FIGURES / "dms_charls_subgroup_forest.pdf"

FULL_COVARS = [
    "age",
    "female",
    "edu_level",
    "partnered",
    "smoke3",
    "drink_current",
    "htn",
    "diabetes",
    "heart_dz",
    "sbp",
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PRIMARY = load_module(SCRIPTS / "10_run_stroke_analysis.py", "stroke_primary")


def warn_once(messages: list[str], message: str) -> None:
    messages.append(message)
    print(f"WARNING: {message}")


def ensure_output_dirs() -> None:
    for path in [OUT_TABLES, OUT_FIGURES, OUT_LOGS]:
        path.mkdir(parents=True, exist_ok=True)


def id_col(df: pd.DataFrame) -> str:
    if "ID" in df.columns:
        return "ID"
    if "idauniq" in df.columns:
        return "idauniq"
    raise KeyError("No participant ID column found; expected ID or idauniq.")


def interval_covariates(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        match = re.fullmatch(r"interval(\d+)", str(col))
        if match:
            cols.append((int(match.group(1)), col))
    return [col for _, col in sorted(cols)]


def available_covariates(df: pd.DataFrame, covars: list[str], messages: list[str], context: str) -> list[str]:
    missing = [col for col in covars if col not in df.columns]
    if missing:
        warn_once(messages, f"{context}: missing covariates omitted: {', '.join(missing)}")
    return [col for col in covars if col in df.columns]


def unique_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def participant_counts(df: pd.DataFrame) -> tuple[int, int]:
    pid = id_col(df)
    if df.empty:
        return 0, 0
    by_id = df.groupby(pid, dropna=False)["event"].max()
    return int(by_id.shape[0]), int(by_id.sum())


def format_ci(hr: float, lcl: float, ucl: float) -> str:
    if not np.isfinite(hr) or not np.isfinite(lcl) or not np.isfinite(ucl):
        return ""
    return f"{hr:.2f} ({lcl:.2f}-{ucl:.2f})"


def fit_hr(
    df: pd.DataFrame,
    predictors: list[str],
    term: str,
    messages: list[str],
    context: str,
) -> dict[str, Any]:
    needed = ["event", term] + predictors
    needed = unique_preserve_order(needed)
    missing = [col for col in needed if col not in df.columns]
    if missing:
        warn_once(messages, f"{context}: model not run; missing columns: {', '.join(missing)}")
        return failed_estimate(df, predictors, f"missing columns: {', '.join(missing)}")

    dfm = df.dropna(subset=needed).copy()
    n, events = participant_counts(dfm) if not dfm.empty else (0, 0)
    if dfm.empty:
        warn_once(messages, f"{context}: model not run; no complete-case person-period rows.")
        return failed_estimate(dfm, predictors, "no complete-case rows")
    if events == 0:
        warn_once(messages, f"{context}: model not run; zero incident stroke events.")
        return failed_estimate(dfm, predictors, "zero events")

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = PRIMARY.discrete_time_fit(dfm, predictors)
        for caught_warning in caught:
            warn_once(messages, f"{context}: {caught_warning.message}")
        if hasattr(fit, "converged") and not bool(fit.converged):
            warn_once(messages, f"{context}: GLM did not report convergence.")
        hr, lcl, ucl, pvalue = PRIMARY.extract_hr_from_fit(fit, term)
        if not all(np.isfinite([hr, lcl, ucl, pvalue])):
            warn_once(messages, f"{context}: non-finite model estimate.")
    except Exception as exc:
        warn_once(messages, f"{context}: model failed ({type(exc).__name__}: {exc}).")
        return failed_estimate(dfm, predictors, str(exc))

    return {
        "n_participants": n,
        "events": events,
        "hr_per_1sd_higher_cumulative_rimb": hr,
        "lower_95_ci": lcl,
        "upper_95_ci": ucl,
        "hr_95_ci": format_ci(hr, lcl, ucl),
        "p_value": pvalue,
        "covariates_used": "; ".join(predictors),
        "model_status": "ok",
    }


def call_with_captured_warnings(func, messages: list[str], context: str, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    for caught_warning in caught:
        warn_once(messages, f"{context}: {caught_warning.message}")
    return result


def failed_estimate(df: pd.DataFrame, predictors: list[str], status: str) -> dict[str, Any]:
    try:
        n, events = participant_counts(df)
    except Exception:
        n, events = 0, 0
    return {
        "n_participants": n,
        "events": events,
        "hr_per_1sd_higher_cumulative_rimb": np.nan,
        "lower_95_ci": np.nan,
        "upper_95_ci": np.nan,
        "hr_95_ci": "",
        "p_value": np.nan,
        "covariates_used": "; ".join(predictors),
        "model_status": status,
    }


def p_interaction(charls_long: pd.DataFrame, modifier: str, messages: list[str]) -> float:
    context = f"CHARLS P-interaction for {modifier}"
    if modifier not in charls_long.columns:
        warn_once(messages, f"{context}: modifier column missing.")
        return np.nan
    work = charls_long.copy()
    if modifier == "age65":
        work["age65"] = (pd.to_numeric(work["age"], errors="coerce") >= 65).astype(float)
    term = f"rimb_x_{modifier}"
    work[term] = pd.to_numeric(work["rimb_cum_sd"], errors="coerce") * pd.to_numeric(work[modifier], errors="coerce")
    covars = available_covariates(work, FULL_COVARS, messages, context)
    predictors = unique_preserve_order(["rimb_cum_sd", modifier, term] + covars + interval_covariates(work))
    needed = unique_preserve_order(["event"] + predictors)
    dfm = work.dropna(subset=[col for col in needed if col in work.columns]).copy()
    if dfm.empty:
        warn_once(messages, f"{context}: no complete-case rows.")
        return np.nan
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = PRIMARY.discrete_time_fit(dfm, predictors)
        for caught_warning in caught:
            warn_once(messages, f"{context}: {caught_warning.message}")
        return float(fit.pvalues[term])
    except Exception as exc:
        warn_once(messages, f"{context}: model failed ({type(exc).__name__}: {exc}).")
        return np.nan


def run_charls_subgroups(charls_long: pd.DataFrame, messages: list[str]) -> pd.DataFrame:
    work = charls_long.copy()
    if "age" in work.columns:
        work["age65"] = (pd.to_numeric(work["age"], errors="coerce") >= 65).astype(float)
    else:
        warn_once(messages, "CHARLS age subgroup: age column missing.")

    interactions = {
        "Baseline diabetes": p_interaction(work, "diabetes", messages),
        "Sex": p_interaction(work, "female", messages),
        "Age group": p_interaction(work, "age65", messages),
    }

    specs = [
        ("Baseline diabetes", "No diabetes", "diabetes", 0.0, ["diabetes"]),
        ("Baseline diabetes", "Diabetes", "diabetes", 1.0, ["diabetes"]),
        ("Sex", "Male", "female", 0.0, ["female"]),
        ("Sex", "Female", "female", 1.0, ["female"]),
        ("Age group", "<65 years", "age65", 0.0, []),
        ("Age group", ">=65 years", "age65", 1.0, []),
    ]

    rows = []
    for family, label, stratifier, value, omit in specs:
        context = f"CHARLS subgroup {family}: {label}"
        if stratifier not in work.columns:
            warn_once(messages, f"{context}: stratifier column missing.")
            estimate = failed_estimate(pd.DataFrame(), ["rimb_cum_sd"], "missing stratifier")
        else:
            sub = work[pd.to_numeric(work[stratifier], errors="coerce") == value].copy()
            covars = [col for col in FULL_COVARS if col not in omit]
            covars = available_covariates(sub, covars, messages, context)
            predictors = unique_preserve_order(["rimb_cum_sd"] + covars + interval_covariates(sub))
            estimate = fit_hr(sub, predictors, "rimb_cum_sd", messages, context)
        rows.append(
            {
                "cohort": "CHARLS",
                "subgroup_family": family,
                "subgroup_label": label,
                **estimate,
                "p_interaction": interactions.get(family, np.nan),
            }
        )
    return pd.DataFrame(rows)


def make_forest_plot(subgroups: pd.DataFrame) -> None:
    plot_df = subgroups.copy()
    plot_df["label"] = plot_df.apply(
        lambda row: f"{row['subgroup_label']} ({int(row['events'])}/{int(row['n_participants'])})",
        axis=1,
    )
    y = np.arange(len(plot_df))[::-1]
    hr = plot_df["hr_per_1sd_higher_cumulative_rimb"].astype(float).to_numpy()
    lcl = plot_df["lower_95_ci"].astype(float).to_numpy()
    ucl = plot_df["upper_95_ci"].astype(float).to_numpy()
    finite = np.isfinite(hr) & np.isfinite(lcl) & np.isfinite(ucl) & (lcl > 0) & (ucl > 0)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    if finite.any():
        ax.errorbar(
            hr[finite],
            y[finite],
            xerr=np.vstack([hr[finite] - lcl[finite], ucl[finite] - hr[finite]]),
            fmt="o",
            color="#1f4e79",
            ecolor="#1f4e79",
            elinewidth=1.5,
            capsize=3,
        )
        xmin = max(0.2, float(np.nanmin(lcl[finite]) * 0.8))
        xmax = float(np.nanmax(ucl[finite]) * 1.2)
    else:
        xmin, xmax = 0.5, 2.0
    ax.axvline(1.0, color="#666666", linewidth=1.0, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("HR per 1-SD higher cumulative RIMB")
    ax.set_ylabel("Subgroup (events/n)")
    ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FOREST_PNG_OUT, dpi=300)
    fig.savefig(FOREST_PDF_OUT)
    plt.close(fig)


def wald_power(target_hr: float, se_log_hr: float, alpha: float) -> float:
    z_alpha = norm.ppf(1 - alpha / 2)
    mean = np.log(target_hr) / se_log_hr
    return float(norm.sf(z_alpha - mean) + norm.cdf(-z_alpha - mean))


def elsa_precision_power() -> pd.DataFrame:
    target_hr = 1.19
    alpha = 0.05
    lower_ci = 0.90
    upper_ci = 1.61
    events = 53
    n = 767
    se_ci = (np.log(upper_ci) - np.log(lower_ci)) / (2 * 1.96)
    se_events = 1 / np.sqrt(events)
    rows = [
        {
            "analysis": "CI-based approximation",
            "n": n,
            "events": events,
            "target_hr": target_hr,
            "se_log_hr": se_ci,
            "alpha_two_sided": alpha,
            "approx_power": wald_power(target_hr, se_ci, alpha),
        },
        {
            "analysis": "Events-only approximation",
            "n": n,
            "events": events,
            "target_hr": target_hr,
            "se_log_hr": se_events,
            "alpha_two_sided": alpha,
            "approx_power": wald_power(target_hr, se_events, alpha),
        },
    ]
    out = pd.DataFrame(rows)
    out["approx_power_percent"] = out["approx_power"] * 100
    return out


def build_elsa_w11_long(elsa_final: pd.DataFrame, messages: list[str]) -> pd.DataFrame | None:
    try:
        w11mod = load_module(SCRIPTS / "elsa_w11_run_validation_model.py", "elsa_w11_helpers")
    except Exception as exc:
        warn_once(messages, f"ELSA Wave 6-11: could not import Wave 11 helpers ({exc}).")
        return None

    w11_dta = Path(w11mod.W11_DTA)
    if not w11_dta.exists():
        warn_once(messages, f"ELSA Wave 6-11: Wave 11 raw file not found at {w11_dta}.")
        return None

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w11_raw = pd.read_stata(w11_dta, columns=w11mod.W11_COLS, convert_categoricals=False)
            w11 = w11mod.build_w11_outcomes(w11_raw)
            strict_landmark = w11mod.merge_landmark(elsa_final, w11, "strict_primary")
            long = w11mod.build_person_period(strict_landmark, "strict_primary")
        for caught_warning in caught:
            warn_once(messages, f"ELSA Wave 6-11: {caught_warning.message}")
        return long
    except Exception as exc:
        warn_once(messages, f"ELSA Wave 6-11: failed to build in-memory person-period data ({type(exc).__name__}: {exc}).")
        return None


def elsa_followup_sensitivity(elsa_long: pd.DataFrame, elsa_final: pd.DataFrame, messages: list[str]) -> pd.DataFrame:
    rows = []
    if "interval" in elsa_long.columns:
        long_w10 = elsa_long[pd.to_numeric(elsa_long["interval"], errors="coerce") <= 4].copy()
    else:
        warn_once(messages, "ELSA Wave 6-10: raw interval column missing; running all available intervals.")
        long_w10 = elsa_long.copy()

    long_w11 = build_elsa_w11_long(elsa_final, messages)
    windows = [("Wave 6-10", long_w10)]
    if long_w11 is not None:
        windows.append(("Wave 6-11", long_w11))
    else:
        warn_once(messages, "ELSA Wave 6-11: skipped because Wave 11 person-period data could not be built.")

    for window, long_df in windows:
        context = f"ELSA {window}"
        covars = available_covariates(long_df, FULL_COVARS, messages, context)
        predictors = unique_preserve_order(["rimb_cum_sd"] + covars + interval_covariates(long_df))
        estimate = fit_hr(long_df, predictors, "rimb_cum_sd", messages, context)
        rows.append(
            {
                "cohort": "ELSA",
                "follow_up_window": window,
                **estimate,
            }
        )
    return pd.DataFrame(rows)


def print_preview(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    if df.empty:
        print("(empty)")
    else:
        print(df.head().to_string(index=False))


def main() -> None:
    ensure_output_dirs()
    messages: list[str] = []

    charls_long, charls_final, _, _, _ = call_with_captured_warnings(
        PRIMARY.build_charls,
        messages,
        "CHARLS cohort build",
    )
    elsa_long, elsa_final, _, _, _ = call_with_captured_warnings(
        PRIMARY.build_elsa,
        messages,
        "ELSA cohort build",
    )

    charls_n, charls_events = participant_counts(charls_long)
    elsa_n, elsa_events = participant_counts(elsa_long)

    charls_subgroups = run_charls_subgroups(charls_long, messages)
    charls_subgroups.to_csv(CHARLS_SUBGROUP_OUT, index=False)
    make_forest_plot(charls_subgroups)

    power = elsa_precision_power()
    power.to_csv(ELSA_POWER_OUT, index=False)

    elsa_sensitivity = elsa_followup_sensitivity(elsa_long, elsa_final, messages)
    elsa_sensitivity.to_csv(ELSA_FOLLOWUP_OUT, index=False)

    print("\nDMS subgroup / power analyses completed.")
    print(f"CHARLS analytic person-level n/events: {charls_n}/{charls_events}")
    print(f"ELSA Wave 6-10 analytic person-level n/events: {elsa_n}/{elsa_events}")
    print_preview("CHARLS subgroup HR table preview:", charls_subgroups)
    print_preview("ELSA precision / power table preview:", power)
    print_preview("ELSA follow-up sensitivity table preview:", elsa_sensitivity)

    saved = [CHARLS_SUBGROUP_OUT, ELSA_POWER_OUT, ELSA_FOLLOWUP_OUT, FOREST_PNG_OUT, FOREST_PDF_OUT]
    print("\nSaved files:")
    for path in saved:
        print(path)

    if messages:
        print("\nWarnings / model notes:")
        for message in messages:
            print(f"- {message}")
    else:
        print("\nWarnings / model notes: none")


if __name__ == "__main__":
    main()
