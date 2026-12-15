#!/usr/bin/env python
"""Prints the log directory for the shell runner (same config arguments as the steps)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftmed.common import Paths, config_from_args, parser  # noqa: E402

print(Paths(config_from_args(parser("").parse_args())).ensure().logs)
