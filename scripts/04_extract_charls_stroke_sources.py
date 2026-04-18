from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"

WIDE_PATH = TABLES_DIR / "stroke_charls_source_wide.csv"
DICT_PATH = TABLES_DIR / "stroke_charls_source_dictionary.csv"
LOG_PATH = LOGS_DIR / "stroke_charls_source_extract_log.txt"

INDIVIDUAL_KEYS = ("ID", "householdID", "communityID")
COMMUNITY_KEYS = ("communityID",)


@dataclass(frozen=True)
class CharlsSource:
    wave: str
    source_name: str
    relative_path: str
    join_keys: tuple[str, ...]
    role_group: str
    role_detail: str
    required: bool = True


SOURCES = [
    CharlsSource("2011", "blood_2011", "raw_data/2011/Blood_20140429/Blood_20140429.dta", ("ID",), "exposure", "blood_lab"),
    CharlsSource("2011", "biomarker_2011", "raw_data/2011/biomarkers/biomarkers.dta", INDIVIDUAL_KEYS, "exposure", "biomarker_or_physical"),
    CharlsSource("2011", "health_2011", "raw_data/2011/health_status_and_functioning/health_status_and_functioning.dta", INDIVIDUAL_KEYS, "reference", "health_interview"),
    CharlsSource("2011", "healthcare_2011", "raw_data/2011/health_care_and_insurance/health_care_and_insurance.dta", INDIVIDUAL_KEYS, "reference", "healthcare"),
    CharlsSource("2011", "demographic_2011", "raw_data/2011/demographic_background/demographic_background.dta", INDIVIDUAL_KEYS, "reference", "demographic"),
    CharlsSource("2011", "weights_2011", "raw_data/2011/weight/weight.dta", INDIVIDUAL_KEYS, "design", "weights"),
    CharlsSource("2011", "psu_2011", "raw_data/2011/PSU/PSU.dta", COMMUNITY_KEYS, "design", "psu", required=False),
    CharlsSource("2015", "blood_2015", "raw_data/2015/Blood/Blood.dta", ("ID",), "landmark", "blood_lab"),
    CharlsSource("2015", "biomarker_2015", "raw_data/2015/Biomarker/Biomarker.dta", INDIVIDUAL_KEYS, "landmark", "biomarker_or_physical"),
    CharlsSource("2015", "health_2015", "raw_data/2015/Health_Status_and_Functioning/Health_Status_and_Functioning.dta", INDIVIDUAL_KEYS, "landmark", "health_interview"),
    CharlsSource("2015", "healthcare_2015", "raw_data/2015/Health_Care_and_Insurance/Health_Care_and_Insurance.dta", INDIVIDUAL_KEYS, "landmark", "healthcare"),
    CharlsSource("2015", "demographic_2015", "raw_data/2015/Demographic_Background/Demographic_Background.dta", INDIVIDUAL_KEYS, "landmark", "demographic"),
    CharlsSource("2015", "sample_2015", "raw_data/2015/Sample_Infor/Sample_Infor.dta", INDIVIDUAL_KEYS, "landmark", "sample_info"),
    CharlsSource("2015", "weights_2015", "raw_data/2015/Weights/Weights.dta", INDIVIDUAL_KEYS, "design", "weights"),
    CharlsSource("2020", "health_2020", "raw_data/2020/CHARLS2020r/Health_Status_and_Functioning.dta", INDIVIDUAL_KEYS, "follow_up", "health_interview"),
    CharlsSource("2020", "exit_2020", "raw_data/2020/CHARLS2020r/Exit_Module.dta", INDIVIDUAL_KEYS, "follow_up", "exit_module", required=False),
    CharlsSource("2020", "demographic_2020", "raw_data/2020/CHARLS2020r/Demographic_Background.dta", INDIVIDUAL_KEYS, "follow_up", "demographic", required=False),
    CharlsSource("2020", "sample_2020", "raw_data/2020/CHARLS2020r/Sample_Infor.dta", INDIVIDUAL_KEYS, "follow_up", "sample_info", required=False),
    CharlsSource("2020", "weights_2020", "raw_data/2020/CHARLS2020r/Weights.dta", INDIVIDUAL_KEYS, "design", "weights", required=False),
]


def load_stata_columns(path: Path) -> tuple[list[str], dict[str, str]]:
    reader = StataReader(str(path))
    labels = reader.variable_labels()
    columns = list(labels.keys())
    return columns, labels


def load_source_frame(spec: CharlsSource) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    path = PROJECT_ROOT / Path(spec.relative_path)
    columns, labels = load_stata_columns(path)
    available_keys = [column for column in spec.join_keys if column in columns]
    if not available_keys:
        raise KeyError(f"Expected join keys not present in {spec.relative_path}")

    frame = pd.read_stata(path, convert_categoricals=False)
    rename_map = {}
    dictionary_rows: list[dict[str, str]] = []

    for column in frame.columns:
        label = labels.get(column, "")
        if column in available_keys:
            out_name = column
        else:
            out_name = f"{spec.source_name}__{column}"
            rename_map[column] = out_name
        dictionary_rows.append(
            {
                "wave": spec.wave,
                "source_name": spec.source_name,
                "role_group": spec.role_group,
                "role_detail": spec.role_detail,
                "relative_path": spec.relative_path,
                "original_name": column,
                "output_name": out_name,
                "variable_label": label,
                "is_join_key": "yes" if column in available_keys else "no",
            }
        )

    frame = frame.rename(columns=rename_map)
    frame = frame.drop_duplicates().copy()
    frame[f"{spec.source_name}__present"] = 1
    ordered_keys = available_keys
    non_key_columns = [col for col in frame.columns if col not in ordered_keys]
    frame = frame[ordered_keys + non_key_columns]
    return frame, dictionary_rows


def merge_frames(base: pd.DataFrame, incoming: pd.DataFrame, join_keys: list[str], source_name: str, log_lines: list[str]) -> pd.DataFrame:
    pre_rows = len(base)
    incoming_keys = [key for key in join_keys if key in incoming.columns and key in base.columns]
    if not incoming_keys:
        raise KeyError(f"No shared join keys available for merge from {source_name}")

    merged = base.merge(incoming, how="left", on=incoming_keys, indicator="_merge_flag")
    matched = int((merged["_merge_flag"] == "both").sum())
    left_only = int((merged["_merge_flag"] == "left_only").sum())
    merged = merged.drop(columns=["_merge_flag"])
    log_lines.append(
        f"source={source_name} | join_keys={'; '.join(incoming_keys)} | pre_rows={pre_rows} | post_rows={len(merged)} | matched={matched} | left_only={left_only}"
    )
    return merged


def build_base_frame() -> pd.DataFrame:
    base_specs = [spec for spec in SOURCES if spec.source_name in {"health_2015", "demographic_2015", "sample_2015"}]
    frames = []
    for spec in base_specs:
        path = PROJECT_ROOT / Path(spec.relative_path)
        if not path.exists():
            continue
        frame, _ = load_source_frame(spec)
        key_cols = [column for column in INDIVIDUAL_KEYS if column in frame.columns]
        frames.append(frame[key_cols].drop_duplicates())
    if not frames:
        raise FileNotFoundError("Unable to create CHARLS base frame from 2015 sources")
    base = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates().copy()
    return base


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    base = build_base_frame()
    output = base.copy()
    dictionary_rows: list[dict[str, str]] = []
    log_lines = [f"base_rows={len(base)}", "base_definition=union_of_2015_health_demographic_sample_ids"]

    for spec in SOURCES:
        path = PROJECT_ROOT / Path(spec.relative_path)
        if not path.exists():
            log_lines.append(f"source={spec.source_name} | status=missing_path | required={'yes' if spec.required else 'recommended'}")
            continue
        try:
            frame, source_dictionary = load_source_frame(spec)
            dictionary_rows.extend(source_dictionary)
            output = merge_frames(output, frame, list(spec.join_keys), spec.source_name, log_lines)
        except Exception as exc:
            log_lines.append(f"source={spec.source_name} | status=read_error | detail={exc}")

    output.to_csv(WIDE_PATH, index=False, encoding="utf-8")

    with DICT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "wave",
                "source_name",
                "role_group",
                "role_detail",
                "relative_path",
                "original_name",
                "output_name",
                "variable_label",
                "is_join_key",
            ],
        )
        writer.writeheader()
        writer.writerows(dictionary_rows)

    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
