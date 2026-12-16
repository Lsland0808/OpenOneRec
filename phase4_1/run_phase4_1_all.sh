#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REV:?use wait_tiger_then_run.sh}"
python -B -m unittest discover -s phase4_1/tests
python -u phase4_1/evaluate.py
