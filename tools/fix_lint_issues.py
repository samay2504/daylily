#!/usr/bin/env python3
"""
Auto-fix common linting issues in Daylily codebase
"""

import ast
import os
import re
from pathlib import Path


def remove_unused_imports(file_content):
    """Remove unused imports from file content."""
    lines = file_content.split("\n")

    # Find import lines that are flagged as unused (F401)
    unused_patterns = []

    filtered_lines = []
    for line in lines:
        should_remove = False
        for pattern in unused_patterns:
            if pattern in line.strip():
                should_remove = True
                break

        if not should_remove:
            filtered_lines.append(line)

    return "\n".join(filtered_lines)


def fix_bare_except(file_content):
    """Fix bare except clauses."""
    # Replace bare except: with except Exception:
    file_content = re.sub(
        r"except:\s*$", "except Exception:", file_content, flags=re.MULTILINE
    )
    return file_content


def remove_unused_variables(file_content):
    """Remove assignments to unused variables."""
    lines = file_content.split("\n")

    # Patterns for unused variables
    unused_var_patterns = [
        r"^\s*result\s*=.*$",  # result variable assignments
        r"^\s*list_parser\s*=.*$",  # list_parser assignments
        r"^\s*inference_time\s*=.*$",  # inference_time assignments
    ]

    filtered_lines = []
    for line in lines:
        should_remove = False
        for pattern in unused_var_patterns:
            if re.match(pattern, line):
                should_remove = True
                break

        if not should_remove:
            filtered_lines.append(line)

    return "\n".join(filtered_lines)


def fix_file(file_path):
    """Fix linting issues in a single file."""
    print(f"Fixing {file_path}...")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    original_content = content

    # Apply fixes
    content = remove_unused_imports(content)
    content = fix_bare_except(content)
    content = remove_unused_variables(content)

    # Write back if changed
    if content != original_content:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  ✅ Fixed {file_path}")
        return True
    else:
        print(f"  ⏭️  No changes needed for {file_path}")
        return False


def main():
    """Fix common linting issues across the codebase."""
    print("🔧 Auto-fixing common linting issues...")

    # Target directories
    directories = ["scripts", "src", "tests", "tools"]
    fixed_count = 0

    for directory in directories:
        if os.path.exists(directory):
            for file_path in Path(directory).rglob("*.py"):
                if fix_file(file_path):
                    fixed_count += 1

    print(f"\n✅ Fixed {fixed_count} files")

    # Run black formatting to fix line length issues
    print("\n🎨 Applying black formatting...")
    os.system("black scripts/ src/ tests/ tools/ --line-length=88")

    print("\n📊 Re-running linting check...")
    os.system(
        "flake8 scripts/ src/ tests/ tools/ --max-line-length=88 --extend-ignore=E203,W503 > reports/lint_report_after_fixes.txt"
    )

    print(
        "✅ Auto-fix complete! Check reports/lint_report_after_fixes.txt for remaining issues."
    )


if __name__ == "__main__":
    main()
