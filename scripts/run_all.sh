#!/usr/bin/env bash
# pokrece ceo pipeline redom (iz korena projekta, sa aktivnim .venv)
# upotreba:  bash scripts/run_all.sh
set -e
PY="${PYTHON:-.venv/bin/python}"

echo "==> [0] sekundarni skup (sablon + ilustrativni uzorak)"
$PY scripts/00_make_secondary_template.py

echo "==> [1] priprema podataka (SerbMR-3C, binarizacija, 80/20 split)"
$PY scripts/01_prepare_data.py

echo "==> [2] baseline (24 rec-konfiguracije + char/union, 5-fold CV)"
$PY scripts/02_train_baseline.py

echo "==> [3] tuning + finalna evaluacija + interpretacija"
$PY scripts/03_tune.py

echo "==> [4] domain transfer (filmovi -> proizvodi)"
$PY scripts/04_domain_transfer.py

echo "==> [5] LLM zero-shot + poredjenje"
if ls results/llm/raw_groq_*.json >/dev/null 2>&1; then
  echo "    (realni groq rezultati vec postoje u results/llm/ - preskacem da ih mock ne pregazi;"
  echo "     za mock demo pokreni rucno: python scripts/05_llm_classify.py pa scripts/06_compare_classic_vs_llm.py)"
else
  $PY scripts/05_llm_classify.py
  $PY scripts/06_compare_classic_vs_llm.py
fi

echo "==> [6] stabilnost oznacavanja (test-retest)"
$PY scripts/07_relabel_stability.py

echo "==> [7] kontrolni eksperiment SerbMR-2C (pos vs neg)"
$PY scripts/08_serbmr_2c.py

echo "==> gotovo. rezultati su u results/ (tables, figures, models, llm)."
echo "    demo:  streamlit run app/streamlit_app.py"
