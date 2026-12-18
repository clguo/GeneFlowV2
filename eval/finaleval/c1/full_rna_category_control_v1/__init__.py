"""Paired full-profile RNA-control comparison for GeneFlowV4.

The frozen panel predates the comparative extension and keeps its original
GeneFlowV2/full_v4 protocol identity. Comparative artifacts explicitly identify
the target and baseline implementation keys below.
"""

SUITE_NAME = "c1_full_rna_category_control_v1"
SUITE_VERSION = 1

# Legacy frozen-panel identity. Do not change without rebuilding the panel.
PAPER_METHOD_NAME = "GeneFlowV2"
IMPLEMENTATION_METHOD_KEY = "full_v4"

BASELINE_METHOD_KEY = "official_arch_v4_hparams"
TARGET_METHOD_KEY = IMPLEMENTATION_METHOD_KEY
COMPARISON_METHOD_KEYS = (BASELINE_METHOD_KEY, TARGET_METHOD_KEY)
METHOD_DISPLAY_NAMES = {
    BASELINE_METHOD_KEY: "GeneFlow (V4 training setup)",
    TARGET_METHOD_KEY: "GeneFlowV4",
}
COMPARISON_NAME = "geneflowv4_vs_geneflow_v4_training_setup"
