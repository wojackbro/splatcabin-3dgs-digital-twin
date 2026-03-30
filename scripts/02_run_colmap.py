#!/usr/bin/env python3
"""Run COLMAP on rendered or captured images.

Usage:
    # From Blender renders with known cameras (fast, no SfM):
    python scripts/02_run_colmap.py --image-dir data/raw/renders/rgb \
        --cameras-json data/raw/renders/cameras.json --output-dir data/colmap

    # From real captures (full SfM pipeline):
    python scripts/02_run_colmap.py --image-dir data/raw/frames --output-dir data/colmap
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splatcabin.data.colmap_runner import main

if __name__ == "__main__":
    main()
