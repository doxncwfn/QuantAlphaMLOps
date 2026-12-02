#!/bin/sh
# Run the frozen qam (as of 94f5d74) test suite against legacy/v2/src.
cd "$(dirname "$0")" && PYTHONPATH=src exec "${PY:-../../../.venv/bin/python}" -m pytest -q "$@"
