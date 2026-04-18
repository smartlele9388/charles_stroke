from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS_DIR = PROJECT_ROOT / "downloads_inbox"
RAW_DATA_DIR = PROJECT_ROOT / "raw_data"
DOCS_DIR = PROJECT_ROOT / "docs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
OUTPUT_DIR = PROJECT_ROOT / "output"
INVENTORY_DIR = OUTPUT_DIR / "inventory"
LOGS_DIR = OUTPUT_DIR / "logs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

ARCHIVE_SUFFIXES = {".zip", ".rar", ".7z"}
DATA_SUFFIXES = {".dta", ".csv", ".xlsx"}
DOC_SUFFIXES = {".pdf"}
HASH_CHUNK_SIZE = 1024 * 1024
STANDARD_WAVES = {
    "2008",
    "2011",
    "2013",
    "2014_life_history",
    "2015",
    "2018",
    "2020",
    "unknown",
}
SKIP_FOR_SOURCE_SCAN = {"downloads_inbox", "docs", "output"}


@dataclass
class FileRecord:
    relative_path: str
    extension: str
    size_bytes: int
    sha256: str
    wave: str
    file_role: str


def ensure_directories() -> None:
    required_dirs = [
        DOWNLOADS_DIR,
        RAW_DATA_DIR / "2008",
        RAW_DATA_DIR / "2011",
        RAW_DATA_DIR / "2013",
        RAW_DATA_DIR / "2014_life_history",
        RAW_DATA_DIR / "2015",
        RAW_DATA_DIR / "2018",
        RAW_DATA_DIR / "2020",
        RAW_DATA_DIR / "unknown",
        DOCS_DIR / "codebooks",
        DOCS_DIR / "user_guides",
        DOCS_DIR / "hcap_guides",
        SCRIPTS_DIR,
        INVENTORY_DIR,
        LOGS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
    ]
    for directory in required_dirs:
        directory.mkdir(parents=True, exist_ok=True)


def normalized_stem(name: str) -> str:
    stem = Path(name).stem.lower()
    for token in [" (1)", " (2)", " (3)"]:
        stem = stem.replace(token, "")
    return stem.replace("-", "_").replace(" ", "_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def infer_wave_and_basis(path: Path) -> tuple[str, str]:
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
    ]
    for pattern, wave in explicit_patterns:
        if pattern in text:
            return wave, "explicit_name_pattern"

    for part in path.parts:
        if part in {"2008", "2011", "2013", "2015", "2018", "2020"}:
            return part, "year_folder"
        if part == "2014":
            return "2014_life_history", "year_folder"

    return "unknown", "unknown"


def infer_wave(path: Path) -> str:
    wave, _ = infer_wave_and_basis(path)
    return wave


def classify_file_role(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in ARCHIVE_SUFFIXES:
        return "archive"
    if suffix in DATA_SUFFIXES:
        return "data"
    if suffix == ".pdf":
        text = path.name.lower()
        if "hcap" in text:
            return "hcap_guide"
        if "codebook" in text:
            return "codebook"
        return "user_guide"
    if path.name == "AGENTS.md":
        return "project_rule"
    if suffix == ".py":
        return "script"
    if suffix == ".txt":
        return "log_or_text"
    return "other"


def iter_source_files() -> Iterable[Path]:
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PROJECT_ROOT)
        if rel.parts and rel.parts[0] in SKIP_FOR_SOURCE_SCAN:
            continue
        if rel.parts and rel.parts[0] == "raw_data":
            continue
        if rel.parts and rel.parts[0] == "scripts" and path.name == "00_organize_and_unpack.py":
            continue
        yield path


def path_for_archive(path: Path) -> Path:
    rel = path.relative_to(PROJECT_ROOT)
    wave = infer_wave(path)
    top = rel.parts[0] if rel.parts else "unknown"
    if len(rel.parts) == 1:
        top_bucket = "root"
    else:
        top_bucket = top if top not in {"raw_data", "scripts"} else "unknown"
    return DOWNLOADS_DIR / wave / top_bucket / path.name


def path_for_doc(path: Path) -> Path:
    role = classify_file_role(path)
    if role == "codebook":
        doc_root = DOCS_DIR / "codebooks"
    elif role == "hcap_guide":
        doc_root = DOCS_DIR / "hcap_guides"
    else:
        doc_root = DOCS_DIR / "user_guides"
    wave = infer_wave(path)
    return doc_root / wave / path.name


def move_without_overwrite(source: Path, target: Path, log_lines: list[str]) -> tuple[str, str]:
    if source.resolve() == target.resolve():
        return "already_in_place", ""

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(source) == sha256_file(target):
            log_lines.append(
                f"[SKIP] duplicate file already present at target | source={source.relative_to(PROJECT_ROOT).as_posix()} | target={target.relative_to(PROJECT_ROOT).as_posix()}"
            )
            return "duplicate_target_exists", "identical target already exists"
        log_lines.append(
            f"[SKIP] target exists with different content | source={source.relative_to(PROJECT_ROOT).as_posix()} | target={target.relative_to(PROJECT_ROOT).as_posix()}"
        )
        return "target_exists_different", "target exists with different content"

    shutil.move(str(source), str(target))
    log_lines.append(
        f"[MOVE] moved {source.relative_to(PROJECT_ROOT).as_posix()} -> {target.relative_to(PROJECT_ROOT).as_posix()}"
    )
    return "moved", ""


def list_archive_members(path: Path) -> tuple[bool, str]:
    command = ["tar", "-tf", str(path)]
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    except OSError as exc:
        return False, f"tar invocation failed: {exc}"
    if result.returncode != 0:
        error_text = (result.stderr or result.stdout).strip().replace("\r", " ").replace("\n", " ")
        return False, error_text[:400]
    first_member = ""
    for line in result.stdout.splitlines():
        member = line.strip()
        if member:
            first_member = member
            break
    return True, first_member


def target_for_unpack(archive_path: Path) -> Path:
    rel = archive_path.relative_to(DOWNLOADS_DIR)
    wave = rel.parts[0] if rel.parts else "unknown"
    wave = wave if wave in STANDARD_WAVES else "unknown"
    return RAW_DATA_DIR / wave / Path(archive_path.name).stem


def directory_has_content(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def unpack_archive(archive_path: Path, target_dir: Path) -> tuple[str, str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    command = ["tar", "-xf", str(archive_path), "-C", str(target_dir)]
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    except OSError as exc:
        return "failed", f"tar extraction failed to start: {exc}"
    if result.returncode != 0:
        error_text = (result.stderr or result.stdout).strip().replace("\r", " ").replace("\n", " ")
        return "failed", error_text[:400]
    if not directory_has_content(target_dir):
        return "failed", "archive extraction completed but target directory is empty"
    return "extracted", ""


def organize_sources(log_lines: list[str]) -> list[dict[str, str]]:
    archive_tracking: list[dict[str, str]] = []
    for source in iter_source_files():
        role = classify_file_role(source)
        if role == "archive":
            target = path_for_archive(source)
            move_status, move_error = move_without_overwrite(source, target, log_lines)
            archive_tracking.append(
                {
                    "source_path": source.relative_to(PROJECT_ROOT).as_posix(),
                    "organized_path": target.relative_to(PROJECT_ROOT).as_posix(),
                    "move_status": move_status,
                    "move_error": move_error,
                }
            )
        elif role in {"codebook", "hcap_guide", "user_guide"}:
            target = path_for_doc(source)
            move_without_overwrite(source, target, log_lines)
    return archive_tracking


def normalize_downloads_layout(log_lines: list[str]) -> None:
    for archive_path in sorted(DOWNLOADS_DIR.rglob("*")):
        if not archive_path.is_file() or archive_path.suffix.lower() not in ARCHIVE_SUFFIXES:
            continue
        parent = archive_path.parent
        if parent.name != archive_path.name:
            continue
        fixed_target = parent.parent / "root" / archive_path.name
        fixed_target.parent.mkdir(parents=True, exist_ok=True)
        if fixed_target.exists():
            log_lines.append(
                f"[SKIP] normalized target already exists | source={archive_path.relative_to(PROJECT_ROOT).as_posix()} | target={fixed_target.relative_to(PROJECT_ROOT).as_posix()}"
            )
            continue
        shutil.move(str(archive_path), str(fixed_target))
        try:
            parent.rmdir()
        except OSError:
            pass
        log_lines.append(
            f"[MOVE] normalized downloads layout {archive_path.relative_to(PROJECT_ROOT).as_posix()} -> {fixed_target.relative_to(PROJECT_ROOT).as_posix()}"
        )


def unpack_downloaded_archives(log_lines: list[str]) -> list[dict[str, str]]:
    archive_rows: list[dict[str, str]] = []
    for archive_path in sorted(DOWNLOADS_DIR.rglob("*")):
        if not archive_path.is_file() or archive_path.suffix.lower() not in ARCHIVE_SUFFIXES:
            continue
        rel = archive_path.relative_to(PROJECT_ROOT)
        rel_str = rel.as_posix()
        wave, wave_basis = infer_wave_and_basis(rel)
        can_list, first_member_or_error = list_archive_members(archive_path)
        target_dir = target_for_unpack(archive_path)
        unpack_target = target_dir.relative_to(PROJECT_ROOT).as_posix()
        unpack_status = "not_attempted"
        unpack_error = ""

        if not can_list:
            unpack_status = "failed_unsupported_or_unreadable"
            unpack_error = first_member_or_error
            log_lines.append(f"[FAIL] could not inspect archive {rel_str} | error={unpack_error}")
        elif directory_has_content(target_dir):
            unpack_status = "skipped_target_exists"
            log_lines.append(f"[SKIP] target already populated for {rel_str} | target={unpack_target}")
        else:
            unpack_status, unpack_error = unpack_archive(archive_path, target_dir)
            if unpack_status != "extracted" and target_dir.exists() and not directory_has_content(target_dir):
                try:
                    target_dir.rmdir()
                except OSError:
                    pass
            if unpack_status == "extracted":
                log_lines.append(f"[OK] unpacked {rel_str} -> {unpack_target}")
            else:
                log_lines.append(f"[FAIL] could not unpack {rel_str} | error={unpack_error}")

        archive_rows.append(
            {
                "relative_path": rel_str,
                "archive_name": archive_path.name,
                "extension": archive_path.suffix.lower(),
                "size_bytes": str(archive_path.stat().st_size),
                "wave": wave,
                "wave_basis": wave_basis,
                "can_list_with_local_tools": "yes" if can_list else "no",
                "first_member": first_member_or_error if can_list else "",
                "inspection_error": "" if can_list else first_member_or_error,
                "unpack_target": unpack_target,
                "unpack_status": unpack_status,
                "unpack_error": unpack_error,
            }
        )
    return archive_rows


def iter_inventory_files() -> Iterable[Path]:
    for path in sorted(PROJECT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PROJECT_ROOT)
        if rel.parts and rel.parts[0] == "output":
            continue
        yield path


def build_file_records() -> list[FileRecord]:
    records: list[FileRecord] = []
    for path in iter_inventory_files():
        rel = path.relative_to(PROJECT_ROOT)
        wave, _ = infer_wave_and_basis(rel)
        records.append(
            FileRecord(
                relative_path=rel.as_posix(),
                extension=path.suffix.lower(),
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                wave=wave,
                file_role=classify_file_role(path),
            )
        )
    return records


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_duplicate_rows(file_records: list[FileRecord]) -> list[dict[str, str]]:
    duplicates: list[dict[str, str]] = []
    groups: dict[tuple[int, str], list[FileRecord]] = {}
    for record in file_records:
        groups.setdefault((record.size_bytes, record.sha256), []).append(record)
    for (size_bytes, sha256), group in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0][0])):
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
                    "file_role": item.file_role,
                    "action": "review_before_delete",
                }
            )
    return duplicates


def build_wave_rows(file_records: list[FileRecord]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for record in file_records:
        _, basis = infer_wave_and_basis(Path(record.relative_path))
        rows.append(
            {
                "relative_path": record.relative_path,
                "wave": record.wave,
                "basis": basis,
                "file_role": record.file_role,
            }
        )
    return rows


def build_tree_summary(root: Path, max_depth: int = 3) -> list[str]:
    lines = [root.name]
    entries_by_parent: dict[Path, list[Path]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if len(rel.parts) > max_depth:
            continue
        parent = path.parent
        entries_by_parent.setdefault(parent, []).append(path)

    def walk(parent: Path, prefix: str, depth: int) -> None:
        children = entries_by_parent.get(parent, [])
        for index, child in enumerate(children):
            connector = "`-- " if index == len(children) - 1 else "|-- "
            label = child.name + ("/" if child.is_dir() else "")
            lines.append(f"{prefix}{connector}{label}")
            if child.is_dir() and depth < max_depth:
                extension = "    " if index == len(children) - 1 else "|   "
                walk(child, prefix + extension, depth + 1)

    walk(root, "", 1)
    return lines


def main() -> int:
    ensure_directories()
    log_lines: list[str] = []

    organize_sources(log_lines)
    normalize_downloads_layout(log_lines)
    archive_rows = unpack_downloaded_archives(log_lines)
    file_records = build_file_records()

    file_rows = [
        {
            "relative_path": record.relative_path,
            "extension": record.extension,
            "size_bytes": str(record.size_bytes),
            "sha256": record.sha256,
            "wave": record.wave,
            "file_role": record.file_role,
        }
        for record in file_records
    ]
    duplicate_rows = build_duplicate_rows(file_records)
    wave_rows = build_wave_rows(file_records)

    write_csv(
        INVENTORY_DIR / "archive_manifest.csv",
        archive_rows,
        [
            "relative_path",
            "archive_name",
            "extension",
            "size_bytes",
            "wave",
            "wave_basis",
            "can_list_with_local_tools",
            "first_member",
            "inspection_error",
            "unpack_target",
            "unpack_status",
            "unpack_error",
        ],
    )
    write_csv(
        INVENTORY_DIR / "file_manifest.csv",
        file_rows,
        ["relative_path", "extension", "size_bytes", "sha256", "wave", "file_role"],
    )
    write_csv(
        INVENTORY_DIR / "duplicate_candidates.csv",
        duplicate_rows,
        ["duplicate_group_size", "size_bytes", "sha256", "canonical_path", "candidate_path", "wave", "file_role", "action"],
    )
    write_csv(
        INVENTORY_DIR / "wave_assignment.csv",
        wave_rows,
        ["relative_path", "wave", "basis", "file_role"],
    )

    with (LOGS_DIR / "unpack_log.txt").open("w", encoding="utf-8") as handle:
        handle.write("CHARLS organize and unpack log\n")
        handle.write(f"project_root={PROJECT_ROOT}\n")
        handle.write("policy=no archive deletion, no archive overwrite, no modification of existing raw_data file contents\n")
        handle.write("\n")
        for line in log_lines:
            handle.write(f"{line}\n")

    with (LOGS_DIR / "directory_tree_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(build_tree_summary(PROJECT_ROOT, max_depth=3)))
        handle.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
