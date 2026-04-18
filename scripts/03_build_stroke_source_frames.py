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

CHARLS_LINKAGE_PATH = TABLES_DIR / "stroke_charls_participant_linkage.csv"
ELSA_LINKAGE_PATH = TABLES_DIR / "stroke_elsa_participant_linkage.csv"
FILE_REPORT_PATH = TABLES_DIR / "stroke_source_file_report.csv"
RUN_LOG_PATH = LOGS_DIR / "stroke_source_frame_log.txt"


@dataclass(frozen=True)
class SourceSpec:
    dataset: str
    wave: str
    source_name: str
    relative_path: str
    id_columns: tuple[str, ...]
    role_group: str
    role_detail: str
    required: bool = True


CHARLS_SOURCES = [
    SourceSpec("CHARLS", "2011", "blood_2011", "raw_data/2011/Blood_20140429/Blood_20140429.dta", ("ID",), "exposure", "blood_lab"),
    SourceSpec("CHARLS", "2011", "biomarker_2011", "raw_data/2011/biomarkers/biomarkers.dta", ("ID", "householdID", "communityID"), "exposure", "biomarker_or_physical"),
    SourceSpec("CHARLS", "2011", "health_2011", "raw_data/2011/health_status_and_functioning/health_status_and_functioning.dta", ("ID", "householdID", "communityID"), "reference", "health_interview"),
    SourceSpec("CHARLS", "2011", "demographic_2011", "raw_data/2011/demographic_background/demographic_background.dta", ("ID", "householdID", "communityID"), "reference", "demographic"),
    SourceSpec("CHARLS", "2011", "weight_2011", "raw_data/2011/weight/weight.dta", ("ID", "householdID", "communityID"), "design", "weights"),
    SourceSpec("CHARLS", "2011", "psu_2011", "raw_data/2011/PSU/PSU.dta", ("communityID",), "design", "psu"),
    SourceSpec("CHARLS", "2015", "blood_2015", "raw_data/2015/Blood/Blood.dta", ("ID",), "landmark", "blood_lab"),
    SourceSpec("CHARLS", "2015", "biomarker_2015", "raw_data/2015/Biomarker/Biomarker.dta", ("ID", "householdID", "communityID"), "landmark", "biomarker_or_physical"),
    SourceSpec("CHARLS", "2015", "health_2015", "raw_data/2015/Health_Status_and_Functioning/Health_Status_and_Functioning.dta", ("ID", "householdID", "communityID"), "landmark", "health_interview"),
    SourceSpec("CHARLS", "2015", "healthcare_2015", "raw_data/2015/Health_Care_and_Insurance/Health_Care_and_Insurance.dta", ("ID", "householdID", "communityID"), "landmark", "healthcare"),
    SourceSpec("CHARLS", "2015", "demographic_2015", "raw_data/2015/Demographic_Background/Demographic_Background.dta", ("ID", "householdID", "communityID"), "landmark", "demographic"),
    SourceSpec("CHARLS", "2015", "sample_2015", "raw_data/2015/Sample_Infor/Sample_Infor.dta", ("ID", "householdID", "communityID"), "landmark", "sample_info"),
    SourceSpec("CHARLS", "2015", "weights_2015", "raw_data/2015/Weights/Weights.dta", ("ID", "householdID", "communityID"), "design", "weights"),
    SourceSpec("CHARLS", "2020", "health_2020", "raw_data/2020/CHARLS2020r/Health_Status_and_Functioning.dta", ("ID", "householdID", "communityID"), "follow_up", "health_interview"),
    SourceSpec("CHARLS", "2020", "exit_2020", "raw_data/2020/CHARLS2020r/Exit_Module.dta", ("ID", "householdID", "communityID"), "follow_up", "exit_module", required=False),
    SourceSpec("CHARLS", "2020", "sample_2020", "raw_data/2020/CHARLS2020r/Sample_Infor.dta", ("ID", "householdID", "communityID"), "follow_up", "sample_info", required=False),
    SourceSpec("CHARLS", "2020", "weights_2020", "raw_data/2020/CHARLS2020r/Weights.dta", ("ID", "householdID", "communityID"), "design", "weights", required=False),
]

ELSA_SOURCES = [
    SourceSpec("ELSA", "wave4", "interviewer_wave4", "2. ELSA 英国/Raw_data/wave4/wave_4_elsa_data_v3.dta", ("idauniq",), "exposure", "interviewer_main"),
    SourceSpec("ELSA", "wave4", "nurse_wave4", "2. ELSA 英国/Raw_data/wave4/wave_4_nurse_data.dta", ("idauniq",), "exposure", "nurse"),
    SourceSpec("ELSA", "wave6", "interviewer_wave6", "2. ELSA 英国/Raw_data/wave6/wave_6_elsa_data_v2.dta", ("idauniq",), "landmark", "interviewer_main"),
    SourceSpec("ELSA", "wave6", "nurse_wave6", "2. ELSA 英国/Raw_data/wave6/wave_6_elsa_nurse_data_v2.dta", ("idauniq",), "landmark", "nurse"),
    SourceSpec("ELSA", "wave8", "interviewer_wave8", "2. ELSA 英国/Raw_data/wave8/wave_8_elsa_data_eul_v2.dta", ("idauniq",), "follow_up", "interviewer_main"),
    SourceSpec("ELSA", "wave9", "interviewer_wave9", "2. ELSA 英国/Raw_data/wave9/wave_9_elsa_data_eul_v1.dta", ("idauniq",), "follow_up", "interviewer_main"),
    SourceSpec("ELSA", "wave10", "interviewer_wave10", "2. ELSA 英国/Raw_data/wave10/wave_10_elsa_data_eul_v1.dta", ("idauniq",), "follow_up", "interviewer_main"),
    SourceSpec("ELSA", "wave11", "interviewer_wave11", "2. ELSA 英国/Raw_data/wave11/wave_11_elsa_data_eul_v1.dta", ("idauniq",), "follow_up", "interviewer_main"),
]


def load_stata_columns(path: Path) -> tuple[list[str], dict[str, str]]:
    reader = StataReader(str(path))
    labels = reader.variable_labels()
    columns = list(labels.keys())
    return columns, labels


def read_id_frame(path: Path, id_columns: tuple[str, ...]) -> pd.DataFrame:
    columns, _ = load_stata_columns(path)
    available = [column for column in id_columns if column in columns]
    if not available:
        raise KeyError(f"No expected id columns found in {path}")
    frame = pd.read_stata(path, columns=available, convert_categoricals=False)
    frame = frame.drop_duplicates().copy()
    return frame


def describe_source(spec: SourceSpec) -> dict[str, str]:
    path = PROJECT_ROOT / Path(spec.relative_path)
    exists = path.exists()
    row: dict[str, str] = {
        "dataset": spec.dataset,
        "wave": spec.wave,
        "source_name": spec.source_name,
        "role_group": spec.role_group,
        "role_detail": spec.role_detail,
        "required": "yes" if spec.required else "recommended",
        "relative_path": spec.relative_path,
        "exists": "yes" if exists else "no",
        "detected_id_columns": "",
        "row_count": "",
        "duplicate_key_rows": "",
        "status_note": "",
    }
    if not exists:
        row["status_note"] = "missing_path"
        return row

    try:
        columns, _ = load_stata_columns(path)
        available = [column for column in spec.id_columns if column in columns]
        row["detected_id_columns"] = "; ".join(available) if available else "none"
        if not available:
            row["status_note"] = "missing_expected_ids"
            return row
        frame = read_id_frame(path, spec.id_columns)
        row["row_count"] = str(len(frame))
        row["duplicate_key_rows"] = str(int(frame.duplicated(available, keep=False).sum()))
        row["status_note"] = "ok"
        return row
    except Exception as exc:
        row["status_note"] = f"read_error: {exc}"
        return row


def build_linkage_frame(specs: list[SourceSpec], dataset: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for spec in specs:
        path = PROJECT_ROOT / Path(spec.relative_path)
        if not path.exists():
            continue
        try:
            id_frame = read_id_frame(path, spec.id_columns)
        except Exception:
            continue
        id_frame = id_frame.copy()
        id_cols = list(id_frame.columns)
        id_frame[f"{spec.source_name}_present"] = 1
        id_frame["dataset"] = dataset
        id_frame["wave"] = spec.wave
        id_frame["source_name"] = spec.source_name
        id_frame["role_group"] = spec.role_group
        id_frame["role_detail"] = spec.role_detail
        ordered = ["dataset", "wave", "source_name", "role_group", "role_detail"] + id_cols + [f"{spec.source_name}_present"]
        frames.append(id_frame[ordered])

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    report_rows = [describe_source(spec) for spec in CHARLS_SOURCES + ELSA_SOURCES]
    write_csv(FILE_REPORT_PATH, report_rows)

    charls_linkage = build_linkage_frame(CHARLS_SOURCES, "CHARLS")
    elsa_linkage = build_linkage_frame(ELSA_SOURCES, "ELSA")

    charls_linkage.to_csv(CHARLS_LINKAGE_PATH, index=False, encoding="utf-8")
    elsa_linkage.to_csv(ELSA_LINKAGE_PATH, index=False, encoding="utf-8")

    required_missing = sum(1 for row in report_rows if row["required"] == "yes" and row["exists"] == "no")
    log_lines = [
        "stroke_source_frames_run=completed",
        f"charls_rows={len(charls_linkage)}",
        f"elsa_rows={len(elsa_linkage)}",
        f"required_missing_sources={required_missing}",
        f"file_report={FILE_REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}",
        f"charls_linkage={CHARLS_LINKAGE_PATH.relative_to(PROJECT_ROOT).as_posix()}",
        f"elsa_linkage={ELSA_LINKAGE_PATH.relative_to(PROJECT_ROOT).as_posix()}",
    ]
    RUN_LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
