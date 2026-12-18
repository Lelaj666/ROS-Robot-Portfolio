#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_PYTHON="${SUPERMIMIC_PYTHON:-$TASK_ROOT/.runtime/isaaclab3/bin/python}"
cd "$TASK_ROOT"
exec "$TASK_PYTHON" tools/launch_dashboard.py "$@"
