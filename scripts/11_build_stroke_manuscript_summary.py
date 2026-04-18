from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "output" / "tables"
LOGS_DIR = ROOT / "output" / "logs"

MAIN_RESULTS_PATH = TABLES_DIR / "stroke_main_model_results.csv"
PERF_PATH = TABLES_DIR / "stroke_prediction_performance.csv"
RUN_SUMMARY_PATH = LOGS_DIR / "stroke_analysis_run_summary.json"

KEY_RESULTS_PATH = TABLES_DIR / "stroke_manuscript_key_results.csv"
BACKGROUND_PATH = TABLES_DIR / "stroke_gbd_background_summary.csv"
SUMMARY_MD_PATH = TABLES_DIR / "stroke_manuscript_summary.md"
GBD_LOG_PATH = LOGS_DIR / "stroke_gbd_data_check.txt"


def format_hr_ci(row: pd.Series) -> str:
    return f"{row['estimate']:.2f} ({row['lcl']:.2f}-{row['ucl']:.2f})"


def build_key_results(main_results: pd.DataFrame) -> pd.DataFrame:
    targets = [
        ("CHARLS", "per_sd", "Model3", "Primary association per 1-SD higher repeated RIMB"),
        ("CHARLS", "quartile", "Model3", "Highest versus lowest cumulative RIMB quartile"),
        ("CHARLS", "pattern", "Model3", "Stable-high versus stable-low RIMB trajectory"),
        ("ELSA", "per_sd", "Model3", "External validation per 1-SD higher repeated RIMB"),
        ("ELSA", "quartile", "Model3", "External validation highest versus lowest RIMB quartile"),
        ("ELSA", "pattern", "Model3", "External validation stable-high versus stable-low RIMB trajectory"),
    ]
    rows: list[dict[str, object]] = []
    for cohort, exposure_form, model, label in targets:
        hit = main_results[
            (main_results["cohort"] == cohort)
            & (main_results["exposure_form"] == exposure_form)
            & (main_results["model"] == model)
        ]
        if hit.empty:
            continue
        row = hit.iloc[0]
        direction = "positive" if row["estimate"] > 1 else "negative"
        statistically_supported = "yes" if row["pvalue"] < 0.05 else "no"
        rows.append(
            {
                "section_label": label,
                "cohort": cohort,
                "exposure_form": exposure_form,
                "model": model,
                "contrast": row["term"],
                "hr_95ci": format_hr_ci(row),
                "pvalue": row["pvalue"],
                "direction": direction,
                "statistically_supported": statistically_supported,
                "n": int(row["n"]),
                "events": int(row["events"]),
            }
        )
    return pd.DataFrame(rows)


def build_background_summary() -> tuple[pd.DataFrame, list[str]]:
    candidate_dirs = [
        ROOT / "GBD",
        ROOT / "downloads_inbox" / "GBD",
        ROOT / "downloads_inbox" / "gbd",
        ROOT / "output" / "gbd",
    ]
    existing_dirs = [path for path in candidate_dirs if path.exists()]
    if not existing_dirs:
        log_lines = [
            "GBD stroke background check",
            "status=missing_data_directory",
            "expected_any_of=downloads_inbox/GBD | downloads_inbox/gbd | output/gbd",
            "needed_scope=China, United Kingdom, Global; age 60+; stroke; DALYs and HALE",
        ]
        return pd.DataFrame(), log_lines

    csv_files: list[Path] = []
    for directory in existing_dirs:
        csv_files.extend(sorted(directory.rglob("*.csv")))

    log_lines = [
        "GBD stroke background check",
        f"status=found_directories:{'; '.join(path.as_posix() for path in existing_dirs)}",
        f"csv_file_count={len(csv_files)}",
    ]

    if not csv_files:
        log_lines.append("status_detail=no_csv_files_found")
        return pd.DataFrame(), log_lines
    target_locations = {"China", "United Kingdom", "Global"}
    hale_age_bands = {"60-64 years", "65-69 years", "70-74 years", "75-79 years", "80-84 years", "85-89 years", "90-94 years", "95+ years"}
    background_frames: list[pd.DataFrame] = []
    found_measures: set[str] = set()
    parsed_files = 0

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            log_lines.append(f"parse_error={csv_path.name}:{exc}")
            continue

        cols = set(df.columns)
        if {"measure_name", "location_name", "age_name", "sex_name", "year", "val"}.issubset(cols):
            parsed_files += 1
            found_measures.update(set(df["measure_name"].dropna().astype(str).unique()))
            subset = df[
                df["location_name"].isin(target_locations)
                & (df["sex_name"].astype(str) == "Both")
            ].copy()
            if "cause_name" in subset.columns:
                stroke_mask = subset["cause_name"].astype(str).eq("Stroke")
            else:
                stroke_mask = pd.Series(False, index=subset.index)
            hale_mask = subset["measure_name"].astype(str).str.contains("HALE", case=False, na=False)
            daly_mask = subset["measure_name"].astype(str).str.contains("DALYs", case=False, na=False) & stroke_mask & subset["age_name"].astype(str).eq("60+ years")
            hale_age_mask = hale_mask & subset["age_name"].astype(str).isin(hale_age_bands)
            subset = subset[daly_mask | hale_age_mask].copy()
            subset["source_file"] = csv_path.name
            background_frames.append(subset)

    if not background_frames:
        log_lines.append("status_detail=no_parsable_gbd_rows")
        log_lines.append(f"measures_seen={'; '.join(sorted(found_measures)) if found_measures else 'none'}")
        return pd.DataFrame(), log_lines

    background = pd.concat(background_frames, ignore_index=True)
    background["metric_name"] = background.get("metric_name", pd.Series("", index=background.index)).fillna("")
    background["cause_name"] = background.get("cause_name", pd.Series("", index=background.index)).fillna("")
    background["measure_short"] = background["measure_name"].astype(str).str.replace(r"\s*\(.*\)", "", regex=True)
    background = background.rename(
        columns={
            "location_name": "location",
            "age_name": "age",
            "sex_name": "sex",
            "measure_name": "measure",
            "metric_name": "metric",
            "cause_name": "cause",
            "val": "value",
        }
    )
    background = background[["location", "year", "age", "sex", "measure", "metric", "cause", "value", "upper", "lower", "source_file"]].copy()
    background = background.sort_values(["measure", "location", "metric"]).reset_index(drop=True)

    has_dalys = background["measure"].astype(str).str.contains("DALYs", case=False, na=False).any()
    has_hale = background["measure"].astype(str).str.contains("HALE", case=False, na=False).any()
    log_lines.append(f"parsed_file_count={parsed_files}")
    log_lines.append(f"measures_seen={'; '.join(sorted(found_measures)) if found_measures else 'none'}")
    if has_dalys and has_hale:
        log_lines.append("status_detail=dalys_ready_hale_age_bands_ready")
    elif has_dalys:
        log_lines.append("status_detail=dalys_ready_hale_missing")
    elif has_hale:
        log_lines.append("status_detail=hale_ready_dalys_missing")
    else:
        log_lines.append("status_detail=required_measures_missing")
    return background, log_lines


def build_summary_markdown(
    key_results: pd.DataFrame,
    perf: pd.DataFrame,
    run_summary: dict[str, object],
    background: pd.DataFrame,
    gbd_log_lines: list[str],
) -> str:
    def pick_perf(cohort: str, comparator: str) -> pd.Series:
        hit = perf[(perf["cohort"] == cohort) & (perf["comparator"] == comparator)]
        if hit.empty:
            return pd.Series({"auc_gain": float("nan"), "nri": float("nan")})
        return hit.iloc[0]

    elsa_note = run_summary.get("elsa_note", f"Validation follow-up currently runs {run_summary.get('elsa_followup_limit', 'through locally available waves')}.")
    charls_sd = key_results[
        (key_results["cohort"] == "CHARLS")
        & (key_results["exposure_form"] == "per_sd")
    ].iloc[0]
    charls_q = key_results[
        (key_results["cohort"] == "CHARLS")
        & (key_results["exposure_form"] == "quartile")
    ].iloc[0]
    charls_pattern = key_results[
        (key_results["cohort"] == "CHARLS")
        & (key_results["exposure_form"] == "pattern")
    ].iloc[0]
    elsa_sd = key_results[
        (key_results["cohort"] == "ELSA")
        & (key_results["exposure_form"] == "per_sd")
    ].iloc[0]
    elsa_q = key_results[
        (key_results["cohort"] == "ELSA")
        & (key_results["exposure_form"] == "quartile")
    ].iloc[0]
    elsa_pattern = key_results[
        (key_results["cohort"] == "ELSA")
        & (key_results["exposure_form"] == "pattern")
    ].iloc[0]
    charls_perf = pick_perf("CHARLS", "RIMB")
    elsa_perf = pick_perf("ELSA", "RIMB")

    lines = [
        "# Repeated inflammatory-metabolic burden and incident stroke",
        "",
        "## CHARLS main analysis",
        "",
        (
            f"In CHARLS, repeated inflammatory-metabolic burden predicted incident stroke after 2015. "
            f"For the primary fully adjusted model, each 1-SD higher cumulative RIMB was associated with "
            f"HR {charls_sd['hr_95ci']} from the discrete-time survival model with complementary log-log link "
            f"(p={charls_sd['pvalue']:.4g}; "
            f"N={int(charls_sd['n'])}, events={int(charls_sd['events'])})."
        ),
        (
            f"The highest cumulative quartile versus the lowest was associated with {charls_q['hr_95ci']} "
            f"(p={charls_q['pvalue']:.4g}), and the stable-high trajectory versus stable-low was associated "
            f"with {charls_pattern['hr_95ci']} (p={charls_pattern['pvalue']:.4g})."
        ),
        (
            f"Adding RIMB to the baseline prediction model improved discrimination modestly in CHARLS "
            f"(AUC gain {charls_perf['auc_gain']:.3f}; NRI {charls_perf['nri']:.3f})."
        ),
        "",
        "## ELSA external validation",
        "",
        (
            f"In ELSA, effect directions were broadly consistent but precision was limited. The fully adjusted "
            f"per-1-SD estimate was HR {elsa_sd['hr_95ci']} (p={elsa_sd['pvalue']:.4g}; "
            f"N={int(elsa_sd['n'])}, events={int(elsa_sd['events'])})."
        ),
        (
            f"The highest versus lowest quartile estimate was {elsa_q['hr_95ci']} (p={elsa_q['pvalue']:.4g}), "
            f"and the stable-high versus stable-low pattern estimate was {elsa_pattern['hr_95ci']} "
            f"(p={elsa_pattern['pvalue']:.4g})."
        ),
        (
            f"Interpretation should stay cautious because the local ELSA validation sample included only "
            f"{int(run_summary['elsa_events'])} incident stroke events, and wave 11 follow-up was not available locally. "
            f"Association direction was supported, but prediction gain evidence in ELSA was limited "
            f"(RIMB AUC gain {elsa_perf['auc_gain']:.3f})."
        ),
        "",
        "## GBD background context",
        "",
    ]

    if background.empty:
        lines.extend(
            [
                "Local GBD export files were not found in the project workspace, so the China/United Kingdom/global 60+ stroke burden section remains pending.",
                "Required metrics for the background figure/table are: DALYs and HALE for age 60+ in China, the United Kingdom, and globally.",
            ]
        )
    else:
        dalys_rows = background[background["measure"].astype(str).str.contains("DALYs", case=False, na=False)].copy()
        hale_rows = background[background["measure"].astype(str).str.contains("HALE", case=False, na=False)].copy()
        if not dalys_rows.empty:
            dalys_number = dalys_rows[dalys_rows["metric"].astype(str).eq("Number")].copy()
            if dalys_number.empty:
                dalys_number = dalys_rows
            bullet = "; ".join(
                f"{row['location']} {int(row['year'])}: {row['value']:.2f}"
                for _, row in dalys_number.head(3).iterrows()
            )
            lines.append(f"GBD background summary file was generated successfully for stroke DALYs among adults aged 60+ years: {bullet}.")
        if hale_rows.empty:
            lines.append("A usable HALE export was not found yet, so the GBD background section remains partially complete.")
        else:
            hale_6064 = hale_rows[hale_rows["age"].astype(str).eq("60-64 years")].copy()
            if hale_6064.empty:
                hale_6064 = hale_rows
            hale_bullet = "; ".join(
                f"{row['location']} {row['age']} {int(row['year'])}: {row['value']:.2f} years"
                for _, row in hale_6064.head(3).iterrows()
            )
            lines.append(f"HALE was available as older-age bands rather than a combined 60+ row; the earliest older-age band was: {hale_bullet}.")

    lines.extend(
        [
            "",
            "## Data status",
            "",
            f"- CHARLS landmark cohort: {run_summary['charls_n']}",
            f"- CHARLS incident stroke events: {run_summary['charls_events']}",
            f"- ELSA landmark cohort: {run_summary['elsa_n']}",
            f"- ELSA incident stroke events: {run_summary['elsa_events']}",
            f"- ELSA note: {elsa_note}",
            f"- GBD check: {gbd_log_lines[1] if len(gbd_log_lines) > 1 else 'not_run'}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    main_results = pd.read_csv(MAIN_RESULTS_PATH)
    perf = pd.read_csv(PERF_PATH)
    run_summary = json.loads(RUN_SUMMARY_PATH.read_text(encoding="utf-8"))

    key_results = build_key_results(main_results)
    background, gbd_log_lines = build_background_summary()
    summary_md = build_summary_markdown(key_results, perf, run_summary, background, gbd_log_lines)

    key_results.to_csv(KEY_RESULTS_PATH, index=False)
    background.to_csv(BACKGROUND_PATH, index=False)
    SUMMARY_MD_PATH.write_text(summary_md, encoding="utf-8")
    GBD_LOG_PATH.write_text("\n".join(gbd_log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
