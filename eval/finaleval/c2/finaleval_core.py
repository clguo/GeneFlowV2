#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rectified import geneflowv4_evaluate_image_quality as image_quality  # noqa: E402
