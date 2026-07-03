# pokretanje pipeline-a jednom komandom
# primeri:  make all  |  make tune  |  make test
# python iz venv-a; moze i: make PYTHON=python3 ...
PYTHON ?= .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help all data baseline tune transfer llm relabel serbmr2c test demo clean

help:
	@echo "make all        - ceo pipeline (scripts/run_all.sh)"
	@echo "make data       - priprema podataka (01)"
	@echo "make baseline   - baseline modeli (02)"
	@echo "make tune       - tuning + finalna evaluacija (03)"
	@echo "make transfer   - domain transfer (04)"
	@echo "make llm        - LLM zero-shot + poredjenje (05, 06)"
	@echo "make relabel    - stabilnost oznacavanja (07)"
	@echo "make serbmr2c   - kontrola pos-vs-neg na SerbMR-2C (08)"
	@echo "make test       - pytest"
	@echo "make demo       - streamlit demo"
	@echo "make clean      - obrisi kesiran split i __pycache__"

all:
	bash scripts/run_all.sh

data:
	$(PYTHON) scripts/01_prepare_data.py

baseline:
	$(PYTHON) scripts/02_train_baseline.py

tune:
	$(PYTHON) scripts/03_tune.py

transfer:
	$(PYTHON) scripts/04_domain_transfer.py

llm:
	$(PYTHON) scripts/05_llm_classify.py
	$(PYTHON) scripts/06_compare_classic_vs_llm.py

relabel:
	$(PYTHON) scripts/07_relabel_stability.py

serbmr2c:
	$(PYTHON) scripts/08_serbmr_2c.py

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) -m streamlit run app/streamlit_app.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -f data/processed/train.csv data/processed/test.csv
