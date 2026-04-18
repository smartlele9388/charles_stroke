from __future__ import annotations

import csv
import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
INVENTORY_DIR = OUTPUT_DIR / "inventory"
LOGS_DIR = OUTPUT_DIR / "logs"
ARCHIVE_SUFFIXES = {".zip", ".rar"}
SKIP_TOP_LEVEL = {"output", "scripts"}
HASH_CHUNK_SIZE = 1024 * 1024


@dataclass
class FileRecord:
    relative_path: str
    category: str
    extension: str
    size_bytes: int
    sha256: str
    wave: str
    top_level: str


def normalized_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"\s+\(\d+\)$", "", stem)
    stem = stem.replace("-", "_")
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem.lower()


def infer_wave(path: Path) -> str:
    for part in path.parts:
        if re.fullmatch(r"20\d{2}", part):
            return part
    text = path.as_posix().lower()
    if "life_history" in text or "charls_lh" in text or "h_charls_lh" in text:
        return "2014_or_harmonized"
    if "eol" in text or "end_of_life" in text or "h_charls_eol" in text:
        return "2014_or_harmonized"
    return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_project_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts and rel.parts[0] in SKIP_TOP_LEVEL:
            continue
        yield path


def list_archive_members(path: Path) -> tuple[bool, str]:
    command = ["tar", "-tf", str(path)]
    try:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return False, f"tar invocation failed: {exc}"

    if result.returncode != 0:
        error_text = (result.stderr or result.stdout).strip().replace("\r", " ").replace("\n", " ")
        return False, error_text[:400]

    first_member = ""
    for line in result.stdout.splitlines():
        candidate = line.strip()
        if candidate:
            first_member = candidate
            break
    return True, first_member


def extracted_match_status(path: Path, first_member: str) -> tuple[str, str]:
    stem = normalized_stem(path.name)
    parent = path.parent
    sibling_dirs = [child for child in parent.iterdir() if child.is_dir()]
    direct_matches = []
    for child in sibling_dirs:
        child_norm = normalized_stem(child.name)
        if child_norm == stem or stem in child_norm or child_norm in stem:
            direct_matches.append(child.name)

    if direct_matches:
        return "yes", "; ".join(sorted(direct_matches))

    if first_member:
        member_name = Path(first_member).name
        member_stem = normalized_stem(member_name)
        if member_stem:
            for child in sibling_dirs:
                child_norm = normalized_stem(child.name)
                if child_norm == member_stem or member_stem in child_norm or child_norm in member_stem:
                    return "likely", child.name
                if (child / member_name).exists():
                    return "likely", f"{child.name}/{member_name}"
            candidate_file = parent / member_name
            if candidate_file.exists():
                return "likely", member_name

    return "no", ""


def build_records() -> tuple[list[FileRecord], list[dict[str, str]], list[str]]:
    file_records: list[FileRecord] = []
    archive_rows: list[dict[str, str]] = []
    log_lines: list[str] = []

    for path in sorted(iter_project_files(PROJECT_ROOT)):
        rel = path.relative_to(PROJECT_ROOT)
        rel_str = rel.as_posix()
        wave = infer_wave(rel)
        extension = path.suffix.lower()
        category = "archive" if extension in ARCHIVE_SUFFIXES else "file"
        file_records.append(
            FileRecord(
                relative_path=rel_str,
                category=category,
                extension=extension,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                wave=wave,
                top_level=rel.parts[0] if rel.parts else "",
            )
        )

        if extension in ARCHIVE_SUFFIXES:
            can_list, first_member_or_error = list_archive_members(path)
            extracted_status = "unverified"
            extracted_hint = ""
            if can_list:
                extracted_status, extracted_hint = extracted_match_status(path, first_member_or_error)
                log_lines.append(
                    f"[OK] inspected archive {rel_str} | extracted_status={extracted_status} | hint={extracted_hint or 'none'}"
                )
            else:
                log_lines.append(f"[WARN] could not inspect archive {rel_str} | error={first_member_or_error}")

            archive_rows.append(
                {
                    "relative_path": rel_str,
                    "archive_name": path.name,
                    "extension": extension,
                    "size_bytes": str(path.stat().st_size),
                    "wave": wave,
                    "top_level": rel.parts[0] if rel.parts else "",
                    "can_list_with_local_tools": "yes" if can_list else "no",
                    "first_member": first_member_or_error if can_list else "",
                    "inspection_error": "" if can_list else first_member_or_error,
                    "extracted_match_status": extracted_status,
                    "extracted_match_hint": extracted_hint,
                }
            )

    return file_records, archive_rows, log_lines


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    file_records, archive_rows, log_lines = build_records()

    file_rows = [
        {
            "relative_path": record.relative_path,
            "category": record.category,
            "extension": record.extension,
            "size_bytes": str(record.size_bytes),
            "sha256": record.sha256,
            "wave": record.wave,
            "top_level": record.top_level,
        }
        for record in file_records
    ]
    write_csv(
        INVENTORY_DIR / "file_manifest.csv",
        file_rows,
        ["relative_path", "category", "extension", "size_bytes", "sha256", "wave", "top_level"],
    )

    write_csv(
        INVENTORY_DIR / "archive_manifest.csv",
        archive_rows,
        [
            "relative_path",
            "archive_name",
            "extension",
            "size_bytes",
            "wave",
            "top_level",
            "can_list_with_local_tools",
            "first_member",
            "inspection_error",
            "extracted_match_status",
            "extracted_match_hint",
        ],
    )

    duplicates: list[dict[str, str]] = []
    by_hash: dict[tuple[int, str], list[FileRecord]] = {}
    for record in file_records:
        by_hash.setdefault((record.size_bytes, record.sha256), []).append(record)
    for (size_bytes, sha256), group in sorted(by_hash.items(), key=lambda item: (-len(item[1]), item[0][0])):
        if len(group) < 2:
            continue
        canonical = min(item.relative_path for item in group)
        for item in sorted(group, key=lambda record: record.relative_path):
            duplicates.append(
                {
                    "duplicate_group_size": str(len(group)),
                    "size_bytes": str(size_bytes),
                    "sha256": sha256,
                    "canonical_path": canonical,
                    "candidate_path": item.relative_path,
                    "wave": item.wave,
                    "action": "review_before_delete",
                }
            )
    write_csv(
        INVENTORY_DIR / "duplicate_candidates.csv",
        duplicates,
        ["duplicate_group_size", "size_bytes", "sha256", "canonical_path", "candidate_path", "wave", "action"],
    )

    wave_rows = []
    seen_paths = set()
    for record in file_records:
        if record.relative_path in seen_paths:
            continue
        seen_paths.add(record.relative_path)
        wave_rows.append(
            {
                "relative_path": record.relative_path,
                "wave": record.wave,
                "basis": "year_folder" if record.wave != "unknown" and record.wave.isdigit() else "filename_or_unknown",
                "category": record.category,
            }
        )
    write_csv(
        INVENTORY_DIR / "wave_assignment.csv",
        wave_rows,
        ["relative_path", "wave", "basis", "category"],
    )

    log_path = LOGS_DIR / "unpack_log.txt"
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("CHARLS organization phase log\n")
        handle.write(f"project_root={PROJECT_ROOT}\n")
        handle.write("policy=no deletes, no archive overwrite, no raw-data modifications\n")
        handle.write("action=no extraction performed in this pass; archives were inspected read-only with local tar.exe\n")
        handle.write("\n")
        for line in log_lines:
            handle.write(f"{line}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
