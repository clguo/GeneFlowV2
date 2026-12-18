#!/usr/bin/env python3
"""Write a standalone combined LaTeX report from completed full-patch CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow/eval/finaleval/paper_report")


def main() -> None:
    source = HERE / "C1_C2_P1_FULL_PATCH_NEWCONTROL_NEWCF_COMPLETE.csv"
    frame = pd.read_csv(source)
    table = frame.to_latex(index=False, longtable=True, float_format="%.6f")
    document = "\n".join((
        r"\documentclass[10pt]{article}",
        r"\usepackage[margin=0.55in,landscape]{geometry}",
        r"\usepackage{booktabs,longtable}",
        r"\begin{document}",
        r"\section*{C1, C2, and P1 full-patch newcontrol/newcf reassessment}",
        "All image-to-RNA metrics and foundation UNI2-h FID/KID use complete RGB patches. "
        "Counterfactual results use the generated raw-target patch. Existing generation panels, "
        "condition identities, category balancing, and cross-method pairing remain frozen.",
        table,
        r"\end{document}",
        "",
    ))
    (HERE / "C1_C2_NEWRNACONTROL_NEWCF_COMPLETE.tex").write_text(document)


if __name__ == "__main__":
    main()

