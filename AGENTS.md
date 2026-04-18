# CHARLS Project Rules

## Scope
- Organize, extract, inventory, and prepare CHARLS project files.
- Statistical analysis is allowed when explicitly requested by the user for manuscript development.
- Exposure, outcome, and modeling variables may be defined when needed for the user's stated research question and analysis plan.

## Safety Rules
- Never delete any original archive.
- Never overwrite any original archive.
- Never modify contents of files already present under `raw_data/`.
- When an archive cannot be unpacked with local tools, record the failure and continue.
- When a file's wave cannot be determined confidently, mark it as `unknown`.

## Required Locations
- Put all project scripts in `scripts/`.
- Put all logs in `output/logs/`.
- Put all inventories in `output/inventory/`.
- Put raw archives in `downloads_inbox/`.
- Put unpacked wave data in:
  - `raw_data/2008`
  - `raw_data/2011`
  - `raw_data/2013`
  - `raw_data/2014_life_history`
  - `raw_data/2015`
  - `raw_data/2018`
  - `raw_data/2020`
- Put documentation in:
  - `docs/codebooks`
  - `docs/user_guides`
  - `docs/hcap_guides`

## Execution Rules
- Preserve original filenames whenever possible.
- Avoid collisions by using subdirectories inside target folders instead of renaming originals.
- Keep the workflow idempotent: reruns must skip existing non-empty targets rather than overwrite them.
- Generate these outputs during organization:
  - `output/inventory/archive_manifest.csv`
  - `output/inventory/file_manifest.csv`
  - `output/inventory/duplicate_candidates.csv`
  - `output/inventory/wave_assignment.csv`
  - `output/logs/unpack_log.txt`
