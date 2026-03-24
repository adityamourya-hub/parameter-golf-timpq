"""Analyze submission status for the TIMPQ + BitNet record template.

Run from the record folder:
    python analyze_status.py

Exits with code 0 when the submission is ready, 1 when placeholders remain.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

RECORD_DIR = Path(__file__).parent

# Files that must exist for a valid submission.
REQUIRED_FILES = [
    "README.md",
    "submission.json",
    "train_gpt.py",
    "timpq/__init__.py",
    "timpq/quantizer.py",
    "timpq/sensitivity.py",
]

# Placeholder strings used in both the JSON and README template.
_PLACEHOLDER_AUTHOR = "Your Name"
_PLACEHOLDER_GITHUB = "your_github"

# Patterns that indicate an unfilled placeholder.
PLACEHOLDER_RE = re.compile(
    r"""
    X\.XXXX                 # numeric metric placeholder
    | your_github           # github_id placeholder
    | Your\ Name            # author placeholder
    | \bX\b(?=\ layers)     # layer-count placeholder
    """,
    re.VERBOSE,
)


def check_files() -> list[str]:
    missing = []
    for rel in REQUIRED_FILES:
        if not (RECORD_DIR / rel).exists():
            missing.append(rel)
    return missing


def check_submission_json() -> list[str]:
    issues = []
    path = RECORD_DIR / "submission.json"
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return [f"submission.json parse error: {exc}"]

    for field in ("author", "github_id", "name", "blurb", "date"):
        val = str(data.get(field, ""))
        if not val or val in (_PLACEHOLDER_AUTHOR, _PLACEHOLDER_GITHUB):
            issues.append(f"submission.json: '{field}' is a placeholder or empty")

    for field in ("val_loss", "val_bpb", "bytes_total"):
        val = data.get(field, 0)
        if val == 0:
            issues.append(f"submission.json: '{field}' is still 0 (not yet measured)")

    return issues


def check_readme() -> list[str]:
    issues = []
    text = (RECORD_DIR / "README.md").read_text()
    for match in PLACEHOLDER_RE.finditer(text):
        issues.append(f"README.md: unfilled placeholder '{match.group()}' at char {match.start()}")
    return issues


def _section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def main() -> int:
    print("TIMPQ + BitNet submission status analyzer")
    print(f"Record directory: {RECORD_DIR}")

    all_issues: list[str] = []

    _section("1 / 4  Required files")
    missing = check_files()
    if missing:
        for f in missing:
            print(f"  [MISSING]  {f}")
        all_issues.extend(f"Missing file: {f}" for f in missing)
    else:
        print("  All required files present.")

    _section("2 / 4  submission.json")
    json_issues = check_submission_json()
    if json_issues:
        for issue in json_issues:
            print(f"  [TODO]  {issue}")
        all_issues.extend(json_issues)
    else:
        print("  submission.json looks complete.")

    _section("3 / 4  README.md placeholders")
    readme_issues = check_readme()
    if readme_issues:
        # Deduplicate by placeholder text to avoid flooding output.
        seen: set[str] = set()
        for issue in readme_issues:
            token = issue.split("'")[1] if "'" in issue else issue
            if token not in seen:
                print(f"  [TODO]  {issue}")
                seen.add(token)
        all_issues.extend(readme_issues)
    else:
        print("  No placeholders found in README.md.")

    _section("4 / 4  Competitive landscape  (can I win?)")
    competitive_script = RECORD_DIR / "competitive_analysis.py"
    if competitive_script.exists():
        result = subprocess.run(
            [sys.executable, str(competitive_script)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        # Print the competitive analysis output indented under this section.
        for line in result.stdout.splitlines():
            print(f"  {line}")
        if result.returncode != 0 and result.stderr:
            print(f"  [WARNING] competitive_analysis.py exited {result.returncode}")
            for line in result.stderr.splitlines():
                print(f"  {line}")
    else:
        print(f"  [INFO] competitive_analysis.py not found – skipping.")

    print()
    if all_issues:
        print(f"Status: INCOMPLETE — {len(all_issues)} item(s) need attention before submission.")
        return 1

    print("Status: READY — submission appears complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
