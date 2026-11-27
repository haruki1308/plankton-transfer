#!/usr/bin/env bash
# One command: prepare data -> train/evaluate everything -> analysis -> figures -> fill documents.
# Usage: bash scripts/run_all.sh [configs/fast.yaml]
set -e
CFG=${1:-configs/fast.yaml}
echo "== 1/6 Preparing data indexes";   python scripts/prepare_data.py --config "$CFG"
echo "== 2/6 Training and evaluating";   python scripts/run_experiments.py --config "$CFG"
echo "== 3/6 Domain-shift analysis";     python scripts/analyse_domain_shift.py --config "$CFG" --backbone convnext_tiny
if ls data/pace/*.nc >/dev/null 2>&1; then
  echo "== 4/6 PACE summary";            python scripts/pace_context.py summarise --config "$CFG"
else
  echo "== 4/6 PACE skipped (no granules in data/pace/)"
fi
echo "== 5/6 Figures and summary";       python scripts/make_figures.py --config "$CFG"
echo "== 6/6 Filling documents"
python scripts/fill_documents.py Plankton_Report.docx Plankton_Poster.pptx Plankton_Final_Presentation.pptx
if command -v soffice >/dev/null 2>&1; then
  python scripts/update_toc.py Plankton_Report_filled.docx
else
  echo "LibreOffice not installed: skipped page-number update (see guide step 9)."
fi
echo "Done. Filled files: Plankton_Report_filled.docx, Plankton_Poster_filled.pptx, Plankton_Final_Presentation_filled.pptx"
