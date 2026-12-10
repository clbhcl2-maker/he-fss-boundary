"""Thin Python 3.10 entry point; no installation or model modification."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from workloads.yolo_boundary import main

if __name__ == "__main__":
    main()
