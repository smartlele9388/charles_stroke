from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "raw_data" / "2011"
OUTPUT_DIR = PROJECT_ROOT / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"

ANALYSIS_PATH = OUTPUT_DIR / "analysis_2011.parquet"
VARIABLE_DICT_PATH = OUTPUT_DIR / "variable_dictionary_2011.csv"
MERGE_LOG_PATH = LOGS_DIR / "merge_2011_log.txt"
MISSINGNESS_PATH = TABLES_DIR / "missingness_2011.csv"
DUPLICATE_KEYS_PATH = TABLES_DIR / "duplicate_keys_2011.csv"

INDIVIDUAL_KEYS = ["ID", "householdID", "communityID"]
HOUSEHOLD_KEYS = ["householdID", "communityID"]
COMMUNITY_KEYS = ["communityID"]


SOURCE_CONFIGS = [
    {
        "name": "base_demographic_background",
        "path": RAW_DATA_DIR / "demographic_background" / "demographic_background.dta",
        "join_keys": INDIVIDUAL_KEYS,
        "module": "household/community questionnaire",
        "merge": False,
        "variable_group": "covariate_candidate",
    },
    {
        "name": "health_status_and_functioning",
        "path": RAW_DATA_DIR / "health_status_and_functioning" / "health_status_and_functioning.dta",
        "join_keys": INDIVIDUAL_KEYS,
        "module": "physical exam / health status",
        "merge": True,
        "variable_group": "physical_exam_candidate",
    },
    {
        "name": "biomarkers",
        "path": RAW_DATA_DIR / "biomarkers" / "biomarkers.dta",
        "join_keys": INDIVIDUAL_KEYS,
        "module": "blood",
        "merge": True,
        "variable_group": "biomarker_candidate",
    },
    {
        "name": "blood_20140429",
        "path": RAW_DATA_DIR / "Blood_20140429" / "Blood_20140429.dta",
        "join_keys": ["ID"],
        "module": "blood",
        "merge": True,
        "variable_group": "biomarker_candidate",
    },
    {
        "name": "weight",
        "path": RAW_DATA_DIR / "weight" / "weight.dta",
        "join_keys": INDIVIDUAL_KEYS,
        "module": "weight",
        "merge": True,
        "variable_group": "weight_candidate",
    },
    {
        "name": "household_income",
        "path": RAW_DATA_DIR / "household_and_community_questionnaire_data" / "household_income.dta",
        "join_keys": HOUSEHOLD_KEYS,
        "module": "household/community questionnaire",
        "merge": True,
        "variable_group": "covariate_candidate",
    },
    {
        "name": "psu",
        "path": RAW_DATA_DIR / "PSU" / "PSU.dta",
        "join_keys": COMMUNITY_KEYS,
        "module": "PSU",
        "merge": True,
        "variable_group": "psu_candidate",
    },
    {
        "name": "community",
        "path": RAW_DATA_DIR / "community" / "community.dta",
        "join_keys": COMMUNITY_KEYS,
        "module": "household/community questionnaire",
        "merge": False,
        "variable_group": "covariate_candidate",
    },
]


def load_stata_with_labels(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    reader = StataReader(str(path))
    labels = reader.variable_labels()
    df = pd.read_stata(path, convert_categoricals=False)
    return df, labels


def slugify(text: str) -> str:
    lowered = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", lowered)
    return cleaned.strip("_")


def find_duplicate_rows(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    duplicate_mask = df.duplicated(keys, keep=False)
    if not duplicate_mask.any():
        return pd.DataFrame(columns=keys + ["duplicate_count"])
    dup = df.loc[duplicate_mask, keys].copy()
    grouped = dup.groupby(keys, dropna=False).size().reset_index(name="duplicate_count")
    return grouped[grouped["duplicate_count"] > 1].sort_values("duplicate_count", ascending=False)


def categorize_variable(
    source_name: str,
    module: str,
    variable_name: str,
    variable_label: str,
    join_keys: list[str],
) -> tuple[str, str]:
    if variable_name in INDIVIDUAL_KEYS:
        key_map = {"ID": "individual_id", "householdID": "household_id", "communityID": "community_id"}
        return "uncertain_mapping", key_map[variable_name]

    text = f"{source_name} {module} {variable_name} {variable_label}".lower()
    if source_name == "weight":
        return "weight_candidate", ""
    if source_name == "psu":
        return "psu_candidate", ""
    if source_name == "blood_20140429":
        if variable_name == "bloodweight":
            return "physical_exam_candidate", ""
        return "biomarker_candidate", ""
    if source_name == "biomarkers":
        return "biomarker_candidate", ""
    if source_name == "health_status_and_functioning":
        return "physical_exam_candidate", ""
    if source_name in {"base_demographic_background", "household_income", "community"}:
        return "covariate_candidate", ""
    if any(token in text for token in ["weight", "psu", "province", "city"]):
        if "weight" in text:
            return "weight_candidate", ""
        return "psu_candidate", ""
    return "uncertain_mapping", ""


def build_variable_dictionary_entry(
    source_name: str,
    source_path: Path,
    module: str,
    variable_name: str,
    variable_label: str,
    join_keys: list[str],
    included_in_analysis: str,
    note: str,
) -> dict[str, str]:
    category, key_role = categorize_variable(source_name, module, variable_name, variable_label, join_keys)
    standardized_label = slugify(variable_label) if variable_label else slugify(variable_name)
    return {
        "wave": "2011",
        "source_name": source_name,
        "source_path": source_path.relative_to(PROJECT_ROOT).as_posix(),
        "module": module,
        "variable_name": variable_name,
        "standardized_label": standardized_label or variable_name.lower(),
        "variable_label": variable_label,
        "variable_category": category,
        "key_role": key_role,
        "join_keys": "; ".join(join_keys),
        "included_in_analysis": included_in_analysis,
        "note": note,
    }


def merge_with_logging(
    base_df: pd.DataFrame,
    source_df: pd.DataFrame,
    source_name: str,
    source_path: Path,
    join_keys: list[str],
    log_lines: list[str],
) -> pd.DataFrame:
    pre_rows = len(base_df)
    source_non_key = [col for col in source_df.columns if col not in join_keys]
    source_subset = source_df[join_keys + source_non_key].copy()
    source_subset["_matched_from_source"] = 1

    merged = base_df.merge(source_subset, how="left", on=join_keys, indicator="_merge_indicator")
    matched = int((merged["_merge_indicator"] == "both").sum())
    unmatched = int((merged["_merge_indicator"] == "left_only").sum())
    post_rows = len(merged)

    log_lines.append(
        f"input_file={source_path.relative_to(PROJECT_ROOT).as_posix()} | join_keys={'; '.join(join_keys)} | pre_rows={pre_rows} | post_rows={post_rows} | matched={matched} | unmatched={unmatched}"
    )

    merged = merged.drop(columns=["_merge_indicator", "_matched_from_source"], errors="ignore")
    return merged


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    variable_dictionary_rows: list[dict[str, str]] = []
    duplicate_rows: list[dict[str, str]] = []
    log_lines: list[str] = []

    base_cfg = SOURCE_CONFIGS[0]
    base_df, base_labels = load_stata_with_labels(base_cfg["path"])
    for column in base_df.columns:
        variable_dictionary_rows.append(
            build_variable_dictionary_entry(
                base_cfg["name"],
                base_cfg["path"],
                base_cfg["module"],
                column,
                base_labels.get(column, ""),
                base_cfg["join_keys"],
                "yes",
                "base_table",
            )
        )

    base_dups = find_duplicate_rows(base_df, base_cfg["join_keys"])
    for _, row in base_dups.iterrows():
        duplicate_rows.append(
            {
                "source_name": base_cfg["name"],
                "source_path": base_cfg["path"].relative_to(PROJECT_ROOT).as_posix(),
                "join_keys": "; ".join(base_cfg["join_keys"]),
                "key_values": "; ".join(f"{key}={row[key]}" for key in base_cfg["join_keys"]),
                "duplicate_count": str(int(row["duplicate_count"])),
                "status": "base_duplicate_keys",
            }
        )

    analysis_df = base_df.copy()

    for cfg in SOURCE_CONFIGS[1:]:
        source_df, source_labels = load_stata_with_labels(cfg["path"])
        dup_df = find_duplicate_rows(source_df, cfg["join_keys"])
        has_duplicates = not dup_df.empty

        include_flag = "yes" if cfg["merge"] and not has_duplicates else "no"
        note = ""
        if has_duplicates:
            note = "duplicate join keys detected"
        elif not cfg["merge"]:
            note = "not merged by design"

        for column in source_df.columns:
            variable_dictionary_rows.append(
                build_variable_dictionary_entry(
                    cfg["name"],
                    cfg["path"],
                    cfg["module"],
                    column,
                    source_labels.get(column, ""),
                    cfg["join_keys"],
                    include_flag,
                    note,
                )
            )

        for _, row in dup_df.iterrows():
            duplicate_rows.append(
                {
                    "source_name": cfg["name"],
                    "source_path": cfg["path"].relative_to(PROJECT_ROOT).as_posix(),
                    "join_keys": "; ".join(cfg["join_keys"]),
                    "key_values": "; ".join(f"{key}={row[key]}" for key in cfg["join_keys"]),
                    "duplicate_count": str(int(row["duplicate_count"])),
                    "status": "duplicate_join_keys",
                }
            )

        if has_duplicates:
            log_lines.append(
                f"input_file={cfg['path'].relative_to(PROJECT_ROOT).as_posix()} | join_keys={'; '.join(cfg['join_keys'])} | pre_rows={len(analysis_df)} | post_rows={len(analysis_df)} | matched=0 | unmatched={len(analysis_df)} | note=merge_skipped_due_to_duplicate_keys"
            )
            continue

        if not cfg["merge"]:
            log_lines.append(
                f"input_file={cfg['path'].relative_to(PROJECT_ROOT).as_posix()} | join_keys={'; '.join(cfg['join_keys'])} | pre_rows={len(analysis_df)} | post_rows={len(analysis_df)} | matched=0 | unmatched={len(analysis_df)} | note=merge_not_attempted"
            )
            continue

        analysis_df = merge_with_logging(
            analysis_df,
            source_df,
            cfg["name"],
            cfg["path"],
            cfg["join_keys"],
            log_lines,
        )

    analysis_df.to_parquet(ANALYSIS_PATH, index=False)

    variable_dictionary_df = pd.DataFrame(variable_dictionary_rows).sort_values(
        ["source_name", "variable_name"]
    )
    variable_dictionary_df.to_csv(VARIABLE_DICT_PATH, index=False, encoding="utf-8")

    missingness_df = pd.DataFrame(
        [
            {
                "variable_name": column,
                "n_rows": len(analysis_df),
                "n_missing": int(analysis_df[column].isna().sum()),
                "pct_missing": float(analysis_df[column].isna().mean()),
            }
            for column in analysis_df.columns
        ]
    ).sort_values(["pct_missing", "variable_name"], ascending=[False, True])
    missingness_df.to_csv(MISSINGNESS_PATH, index=False, encoding="utf-8")

    duplicate_keys_df = pd.DataFrame(duplicate_rows)
    if duplicate_keys_df.empty:
        duplicate_keys_df = pd.DataFrame(
            columns=["source_name", "source_path", "join_keys", "key_values", "duplicate_count", "status"]
        )
    duplicate_keys_df.to_csv(DUPLICATE_KEYS_PATH, index=False, encoding="utf-8")

    with MERGE_LOG_PATH.open("w", encoding="utf-8") as handle:
        handle.write("2011 merge log\n")
        handle.write("base_table=raw_data/2011/demographic_background/demographic_background.dta\n")
        handle.write("primary_keys=ID; householdID; communityID\n")
        handle.write("household_keys=householdID; communityID\n")
        handle.write("community_keys=communityID\n")
        handle.write("\n")
        for line in log_lines:
            handle.write(f"{line}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
