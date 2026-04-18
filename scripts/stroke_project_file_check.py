from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output" / "inventory"
OUTPUT_FILE = OUTPUT_DIR / "stroke_project_file_availability.csv"


@dataclass(frozen=True)
class ExpectedFile:
    dataset: str
    role_group: str
    wave: str
    role: str
    relative_path: str
    required: str


EXPECTED_FILES = [
    ExpectedFile("CHARLS", "exposure", "2011", "blood_lab", "raw_data/2011/Blood_20140429/Blood_20140429.dta", "yes"),
    ExpectedFile("CHARLS", "exposure", "2011", "biomarker_or_physical", "raw_data/2011/biomarkers/biomarkers.dta", "yes"),
    ExpectedFile("CHARLS", "landmark", "2015", "blood_lab", "raw_data/2015/Blood/Blood.dta", "yes"),
    ExpectedFile("CHARLS", "landmark", "2015", "biomarker_or_physical", "raw_data/2015/Biomarker/Biomarker.dta", "yes"),
    ExpectedFile("CHARLS", "landmark", "2015", "main_health", "raw_data/2015/Health_Status_and_Functioning/Health_Status_and_Functioning.dta", "yes"),
    ExpectedFile("CHARLS", "landmark", "2015", "healthcare_disease", "raw_data/2015/Health_Care_and_Insurance/Health_Care_and_Insurance.dta", "yes"),
    ExpectedFile("CHARLS", "landmark", "2015", "demographic", "raw_data/2015/Demographic_Background/Demographic_Background.dta", "yes"),
    ExpectedFile("CHARLS", "design", "2015", "weights", "raw_data/2015/Weights/Weights.dta", "yes"),
    ExpectedFile("CHARLS", "follow_up", "2020", "main_health", "raw_data/2020/CHARLS2020r/Health_Status_and_Functioning.dta", "yes"),
    ExpectedFile("CHARLS", "follow_up", "2020", "exit", "raw_data/2020/CHARLS2020r/Exit_Module.dta", "recommended"),
    ExpectedFile("CHARLS", "follow_up", "2020", "weights", "raw_data/2020/CHARLS2020r/Weights.dta", "recommended"),
    ExpectedFile("CHARLS", "docs", "2011", "blood_user_guide", "docs/user_guides/2011/blood_user_guide_en_20140429.pdf", "yes"),
    ExpectedFile("CHARLS", "docs", "2015", "blood_release_note", "docs/user_guides/2015/CHARLS_2015_Blood_Data_Release_Note.pdf", "yes"),
    ExpectedFile("CHARLS", "docs", "2015", "codebook", "docs/codebooks/2015/CHARLS_2015_Codebook.pdf", "yes"),
    ExpectedFile("CHARLS", "docs", "2020", "codebook", "docs/codebooks/2020/CHARLS_2020_Codebook.pdf", "yes"),
    ExpectedFile("ELSA", "exposure", "wave4", "interviewer_main", "2. ELSA 英国/Raw_data/wave4/wave_4_elsa_data_v3.dta", "yes"),
    ExpectedFile("ELSA", "exposure", "wave4", "nurse", "2. ELSA 英国/Raw_data/wave4/wave_4_nurse_data.dta", "yes"),
    ExpectedFile("ELSA", "landmark", "wave6", "interviewer_main", "2. ELSA 英国/Raw_data/wave6/wave_6_elsa_data_v2.dta", "yes"),
    ExpectedFile("ELSA", "landmark", "wave6", "nurse", "2. ELSA 英国/Raw_data/wave6/wave_6_elsa_nurse_data_v2.dta", "yes"),
    ExpectedFile("ELSA", "follow_up", "wave8", "interviewer_main", "2. ELSA 英国/Raw_data/wave8/wave_8_elsa_data_eul_v2.dta", "yes"),
    ExpectedFile("ELSA", "follow_up", "wave9", "interviewer_main", "2. ELSA 英国/Raw_data/wave9/wave_9_elsa_data_eul_v1.dta", "yes"),
    ExpectedFile("ELSA", "follow_up", "wave10", "interviewer_main", "2. ELSA 英国/Raw_data/wave10/wave_10_elsa_data_eul_v1.dta", "yes"),
    ExpectedFile("ELSA", "follow_up", "wave11", "interviewer_main", "2. ELSA 英国/Raw_data/wave11/wave_11_elsa_data_eul_v1.dta", "yes"),
    ExpectedFile("ELSA", "docs", "waves1_9", "interviewer_guide", "2. ELSA 英国/Raw_data/问卷/Waves 1-9 Interviewer Data User Guide.pdf", "yes"),
    ExpectedFile("ELSA", "docs", "waves2_4_6_8_9", "nurse_guide", "2. ELSA 英国/Raw_data/问卷/5050_elsa_waves_2-4-6-8-9_nurse_data_user_guide.pdf", "yes"),
    ExpectedFile("GBD", "background", "1990_2021", "stroke_burden_exports", "downloads_inbox/GBD", "yes"),
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in EXPECTED_FILES:
        path = ROOT / Path(item.relative_path)
        exists = path.exists()
        rows.append(
            {
                "dataset": item.dataset,
                "role_group": item.role_group,
                "wave": item.wave,
                "role": item.role,
                "required": item.required,
                "relative_path": item.relative_path,
                "exists": "yes" if exists else "no",
                "path_type": "directory" if path.is_dir() else "file",
            }
        )

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "role_group",
                "wave",
                "role",
                "required",
                "relative_path",
                "exists",
                "path_type",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    missing_required = sum(1 for row in rows if row["required"] == "yes" and row["exists"] == "no")
    present_required = sum(1 for row in rows if row["required"] == "yes" and row["exists"] == "yes")
    print(f"Wrote {OUTPUT_FILE}")
    print(f"Required present: {present_required}")
    print(f"Required missing: {missing_required}")


if __name__ == "__main__":
    main()
