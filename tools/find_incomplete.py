#!/usr/bin/env python3
"""
Find incomplete implementations in the codebase.
Scans for TODO, FIXME, pass statements, NotImplementedError, and other incomplete patterns.
"""

import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def scan_file(file_path: Path) -> List[Tuple[int, str, str]]:
    """Scan a file for incomplete patterns."""
    patterns = [
        (r"\bTODO\b", "TODO"),
        (r"\bFIXME\b", "FIXME"),
        (r"\bHACK\b", "HACK"),
        (r"\bXXX\b", "XXX"),
        (r"^\s*pass\s*$", "PASS"),
        (r"^\s*\.\.\.\s*$", "ELLIPSIS"),
        (r"\bNotImplementedError\b", "NOT_IMPLEMENTED"),
        (r"raise NotImplementedError", "RAISE_NOT_IMPLEMENTED"),
        (r"def\s+\w+\([^)]*\):\s*$", "EMPTY_FUNCTION"),
        (r"class\s+\w+[^:]*:\s*$", "EMPTY_CLASS"),
    ]

    results = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line_num, line in enumerate(lines, 1):
            for pattern, pattern_type in patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    results.append((line_num, pattern_type, line.strip()))

    except Exception as e:
        print(f"Error reading {file_path}: {e}")

    return results


def scan_directory(
    root_dir: Path, exclude_patterns: List[str] = None
) -> Dict[str, List[Tuple[int, str, str]]]:
    """Scan directory for incomplete implementations."""
    if exclude_patterns is None:
        exclude_patterns = [
            "__pycache__",
            ".git",
            ".pytest_cache",
            "htmlcov",
            "node_modules",
            ".venv",
            "venv",
            ".env",
            ".conda",  # Exclude conda files
            "tools/find_incomplete.py",  # Don't scan this file itself
        ]

    results = {}

    for file_path in root_dir.rglob("*.py"):
        # Skip excluded patterns
        if any(pattern in str(file_path) for pattern in exclude_patterns):
            continue

        # Only scan our source code (src/ and tests/)
        rel_path = file_path.relative_to(root_dir)
        if not (str(rel_path).startswith("src/") or str(rel_path).startswith("tests/")):
            continue

        file_results = scan_file(file_path)
        if file_results:
            results[str(rel_path)] = file_results

    return results


def main():
    """Main entry point."""
    root_dir = Path(__file__).parent.parent
    results = scan_directory(root_dir)

    if not results:
        print("✅ No incomplete implementations found!")
        return 0

    print("🔍 INCOMPLETE IMPLEMENTATIONS FOUND:")
    print("=" * 60)

    total_issues = 0
    for file_path, issues in results.items():
        print(f"\n📁 {file_path}")
        print("-" * 40)

        for line_num, issue_type, line_content in issues:
            print(f"  Line {line_num:4d}: [{issue_type}] {line_content}")
            total_issues += 1

    print(f"\n📊 SUMMARY: {total_issues} issues found in {len(results)} files")

    # Write report to file
    report_path = root_dir / "reports" / "scan_todo.txt"
    report_path.parent.mkdir(exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("INCOMPLETE IMPLEMENTATIONS SCAN REPORT\n")
        f.write("=" * 50 + "\n\n")

        if not results:
            f.write("✅ No incomplete implementations found!\n")
        else:
            f.write(f"Total issues: {total_issues} in {len(results)} files\n\n")

            for file_path, issues in results.items():
                f.write(f"File: {file_path}\n")
                f.write("-" * 40 + "\n")

                for line_num, issue_type, line_content in issues:
                    f.write(f"  Line {line_num:4d}: [{issue_type}] {line_content}\n")
                f.write("\n")

    print(f"\n📝 Report saved to: {report_path}")
    return 1 if total_issues > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
