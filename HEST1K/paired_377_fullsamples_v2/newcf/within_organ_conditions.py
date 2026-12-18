"""Condition registry for the within-organ disease-state CF pilot."""

from __future__ import annotations

from typing import Any, Mapping

from protocol import CONDITIONS as BASE_CONDITIONS


CONDITIONS: Mapping[str, Mapping[str, Any]] = {
    **BASE_CONDITIONS,
    "geneflowv4_cfg3": {
        "method": "full_v4",
        "cfg": 3.0,
        "display_name": "GeneFlowV4 (CFG=3)",
        "role": "guidance_sweep",
    },
    "geneflowv4_cfg4": {
        "method": "full_v4",
        "cfg": 4.0,
        "display_name": "GeneFlowV4 (CFG=4)",
        "role": "guidance_sweep",
    },
}
