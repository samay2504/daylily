#!/usr/bin/env python3
"""Fix missing typing imports in Python files."""

import ast
import re
from pathlib import Path

def analyze_typing_usage(file_path):
    """Analyze what typing imports are needed in a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Find typing constructs used in the file
        typing_usage = set()
        
        # Common typing patterns
        patterns = {
            'Optional': r'\bOptional\[',
            'List': r'\bList\[',
            'Dict': r'\bDict\[',
            'Union': r'\bUnion\[',
            'Any': r'\bAny\b',
            'Generator': r'\bGenerator\[',
            'AsyncGenerator': r'\bAsyncGenerator\[',
        }
        
        for typing_name, pattern in patterns.items():
            if re.search(pattern, content):
                typing_usage.add(typing_name)
        
        return typing_usage
    except Exception as e:
        print(f"Error analyzing {file_path}: {e}")
        return set()

def has_typing_import(content, typing_name):
    """Check if a typing import already exists."""
    patterns = [
        rf'from typing import.*\b{typing_name}\b',
        rf'import typing.*{typing_name}',
    ]
    
    for pattern in patterns:
        if re.search(pattern, content, re.MULTILINE):
            return True
    return False

def add_typing_imports(file_path, needed_imports):
    """Add missing typing imports to a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check which imports are already present
        existing_imports = set()
        for imp in needed_imports:
            if has_typing_import(content, imp):
                existing_imports.add(imp)
        
        missing_imports = needed_imports - existing_imports
        if not missing_imports:
            return False  # No changes needed
        
        # Find existing typing import line
        typing_import_pattern = r'^from typing import (.+)$'
        typing_match = re.search(typing_import_pattern, content, re.MULTILINE)
        
        if typing_match:
            # Add to existing import
            existing_imports_str = typing_match.group(1)
            existing_list = [imp.strip() for imp in existing_imports_str.split(',')]
            all_imports = sorted(set(existing_list) | missing_imports)
            new_import_line = f"from typing import {', '.join(all_imports)}"
            content = re.sub(typing_import_pattern, new_import_line, content, count=1)
        else:
            # Add new typing import after other imports
            import_section_end = 0
            lines = content.split('\n')
            
            # Find the end of import section
            for i, line in enumerate(lines):
                if line.strip().startswith(('import ', 'from ')) and not line.strip().startswith('#'):
                    import_section_end = i + 1
                elif line.strip() and not line.strip().startswith('#') and import_section_end > 0:
                    break
            
            # Insert typing import
            new_import = f"from typing import {', '.join(sorted(missing_imports))}"
            if import_section_end > 0:
                lines.insert(import_section_end, new_import)
            else:
                # No imports found, add at the beginning after docstring/comments
                insert_pos = 0
                for i, line in enumerate(lines):
                    if line.strip() and not line.strip().startswith('#') and not line.strip().startswith('"""') and not line.strip().startswith("'''"):
                        insert_pos = i
                        break
                lines.insert(insert_pos, new_import)
                lines.insert(insert_pos + 1, "")  # Add blank line
            
            content = '\n'.join(lines)
        
        # Write back
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Added typing imports to {file_path}: {', '.join(sorted(missing_imports))}")
        return True
        
    except Exception as e:
        print(f"Error fixing {file_path}: {e}")
        return False

def main():
    """Fix typing imports in all Python files."""
    src_dir = Path("src")
    if not src_dir.exists():
        print("src directory not found")
        return
    
    files_fixed = 0
    
    for py_file in src_dir.rglob("*.py"):
        needed_imports = analyze_typing_usage(py_file)
        if needed_imports:
            if add_typing_imports(py_file, needed_imports):
                files_fixed += 1
    
    print(f"\nFixed typing imports in {files_fixed} files")

if __name__ == "__main__":
    main()
