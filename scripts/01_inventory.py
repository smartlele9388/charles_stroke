from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "raw_data"
DOCS_DIR = PROJECT_ROOT / "docs"
INVENTORY_DIR = PROJECT_ROOT / "output" / "inventory"

DATA_SUFFIXES = {".dta", ".csv", ".xlsx"}
KEY_CANDIDATES = [
    "id",
    "pid",
    "householdid",
    "hhid",
    "hhidpn",
    "communityid",
    "villageid",
    "countyid",
    "psuid",
]
MODULE_RULES = [
    ("blood", ["blood", "biomarker", "biomarkers"]),
    ("physical exam", ["physical", "exam", "anthrop", "grip", "waist", "height"]),
    ("health/status", ["health_status", "health_care", "insurance", "functioning", "health_history"]),
    ("weight", ["weight", "weights"]),
    ("PSU", ["psu"]),
    ("HCAP", ["hcap", "cognition"]),
    ("life history", ["life_history", "residence", "wealth_history", "work_history", "education_history"]),
]


def infer_wave(path: Path) -> str:
    text = path.as_posix().lower()
    explicit_patterns = [
        ("2008_pilot", "2008"),
        ("charls2020", "2020"),
        ("charls_2020", "2020"),
        ("charls2020r", "2020"),
        ("charls2018", "2018"),
        ("charls_2018", "2018"),
        ("charls2018r", "2018"),
        ("charls2015", "2015"),
        ("charls_2015", "2015"),
        ("charls2015r", "2015"),
        ("charls2013", "2013"),
        ("charls_2013", "2013"),
        ("wave2", "2013"),
        ("life_history", "2014_life_history"),
        ("h_charls_lh", "unknown"),
        ("h_charls_eol", "unknown"),
    ]
    for pattern, wave in explicit_patterns:
        if pattern in text:
            return wave
    for part in path.parts:
        if part in {"2008", "2011", "2013", "2015", "2018", "2020", "unknown"}:
            return part
        if part == "2014_life_history":
            return "2014_life_history"
    return "unknown"


def collect_data_files() -> list[Path]:
    return sorted(
        path for path in RAW_DATA_DIR.rglob("*") if path.is_file() and path.suffix.lower() in DATA_SUFFIXES
    )


def collect_docs() -> list[Path]:
    return sorted(path for path in DOCS_DIR.rglob("*") if path.is_file())


def read_dta_metadata(path: Path) -> tuple[int | None, int | None, list[str], dict[str, str], str]:
    try:
        reader = StataReader(str(path))
        labels = reader.variable_labels()
        columns = list(labels.keys())
        ncols = len(columns)
        nrows = 0
        chunk_iter = pd.read_stata(path, chunksize=50000, convert_categoricals=False)
        for chunk in chunk_iter:
            nrows += len(chunk)
        return nrows, ncols, columns, labels, ""
    except Exception as exc:
        return None, None, [], {}, f"stata_read_error: {exc}"


def read_tabular_metadata(path: Path) -> tuple[int | None, int | None, list[str], dict[str, str], str]:
    suffix = path.suffix.lower()
    if suffix == ".dta":
        return read_dta_metadata(path)
    try:
        if suffix == ".csv":
            df = pd.read_csv(path, nrows=1000)
            full_rows = sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore")) - 1
        else:
            df = pd.read_excel(path, nrows=1000)
            full_rows = None
        columns = [str(col) for col in df.columns]
        return full_rows, len(columns), columns, {col: "" for col in columns}, ""
    except Exception as exc:
        return None, None, [], {}, f"tabular_read_error: {exc}"


def classify_module(path: Path, columns: list[str], docs_lookup: set[str]) -> str:
    path_text = path.as_posix().lower()
    stem_text = path.stem.lower()
    text = f"{path_text} {stem_text} {' '.join(col.lower() for col in columns[:50])}"
    matches: list[str] = []
    for module, patterns in MODULE_RULES:
        if any(pattern in text for pattern in patterns):
            matches.append(module)

    if "cognition" in path.name.lower() and any("hcap" in doc.lower() for doc in docs_lookup):
        if "HCAP" not in matches:
            matches.append("HCAP")

    if not matches:
        return "uncertain"
    return "; ".join(dict.fromkeys(matches))


def identify_candidate_keys(columns: list[str], labels: dict[str, str]) -> str:
    normalized = {col.lower(): col for col in columns}
    candidates: list[str] = []
    for needle in KEY_CANDIDATES:
        for col_lower, original in normalized.items():
            label_text = labels.get(original, "").lower()
            clean = col_lower.replace("_", "")
            if clean == needle:
                candidates.append(original)
            elif label_text in {"individual id", "household id", "community id", "village id", "county id", "psu id"}:
                candidates.append(original)

    # Common CHARLS combinations when explicit IDs are present.
    combo_parts = [name for name in ["communityID", "householdID", "ID"] if name in columns]
    if combo_parts:
        combo = "+".join(combo_parts)
        if combo not in candidates:
            candidates.insert(0, combo)

    if not candidates:
        return "uncertain"
    ordered = []
    seen = set()
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)
    return "; ".join(ordered)


def summarize_wave(records: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = defaultdict(lambda: {"datasets": 0, "modules": Counter(), "paths": []})
    for record in records:
        wave = record["wave"]
        summary[wave]["datasets"] += 1
        for module in record["module_labels"].split("; "):
            summary[wave]["modules"][module] += 1
        summary[wave]["paths"].append(record["relative_path"])
    return summary


def build_markdown(records: list[dict[str, str]], docs: list[Path]) -> str:
    wave_summary = summarize_wave(records)
    lines: list[str] = []
    lines.append("# Dataset Manifest")
    lines.append("")
    lines.append("This inventory is read-only and is intended for project organization only.")
    lines.append("")
    lines.append("## Wave Summary")
    lines.append("")
    for wave in sorted(wave_summary):
        info = wave_summary[wave]
        module_text = ", ".join(
            f"{name} ({count})" for name, count in info["modules"].most_common()
        ) or "none"
        lines.append(f"### {wave}")
        lines.append(f"- datasets: {info['datasets']}")
        lines.append(f"- modules: {module_text}")
        lines.append("")

    lines.append("## Dataset Detail")
    lines.append("")
    for wave in sorted(wave_summary):
        lines.append(f"### {wave}")
        for record in sorted((r for r in records if r["wave"] == wave), key=lambda item: item["relative_path"]):
            lines.append(
                f"- `{record['relative_path']}` | rows={record['row_count']} | cols={record['column_count']} | keys={record['candidate_keys']} | modules={record['module_labels']}"
            )
        lines.append("")

    lines.append("## Documentation")
    lines.append("")
    for doc in docs:
        rel = doc.relative_to(PROJECT_ROOT).as_posix()
        lines.append(f"- `{rel}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    INVENTORY_DIR.mkdir(parents=True, exist_ok=True)

    docs = collect_docs()
    docs_lookup = {doc.name.lower() for doc in docs}
    records: list[dict[str, str]] = []

    for path in collect_data_files():
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        wave = infer_wave(path.relative_to(PROJECT_ROOT))
        nrows, ncols, columns, labels, read_error = read_tabular_metadata(path)
        candidate_keys = identify_candidate_keys(columns, labels)
        module_labels = classify_module(path, columns, docs_lookup)
        uncertainty_notes: list[str] = []
        if read_error:
            uncertainty_notes.append(read_error)
        if candidate_keys == "uncertain":
            uncertainty_notes.append("candidate_keys_uncertain")
        if module_labels == "uncertain":
            uncertainty_notes.append("module_uncertain")
        if wave == "unknown":
            uncertainty_notes.append("wave_uncertain")

        records.append(
            {
                "relative_path": rel,
                "wave": wave,
                "row_count": str(nrows) if nrows is not None else "uncertain",
                "column_count": str(ncols) if ncols is not None else "uncertain",
                "candidate_keys": candidate_keys,
                "module_labels": module_labels,
                "uncertainty_notes": "; ".join(uncertainty_notes) if uncertainty_notes else "",
            }
        )

    with (INVENTORY_DIR / "candidate_keys.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "relative_path",
                "wave",
                "row_count",
                "column_count",
                "candidate_keys",
                "module_labels",
                "uncertainty_notes",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    markdown = build_markdown(records, docs)
    (INVENTORY_DIR / "dataset_manifest.md").write_text(markdown, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
