#!/usr/bin/env python3
"""Script to render multi-view car interior images via Blender.

Usage (run inside Blender):
    blender car_interior.blend --background --python scripts/01_render_blender.py -- --config configs/default.yaml

Or without a .blend file (uses empty scene for testing):
    blender --background --python scripts/01_render_blender.py -- --config configs/default.yaml
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splatcabin.data.blender_renderer import main

if __name__ == "__main__":
    main()
