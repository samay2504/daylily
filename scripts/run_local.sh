#!/bin/bash
# Wrapper script for run_local.py on Unix systems

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/run_local.py" "$@"
