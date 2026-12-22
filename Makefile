PYTHON ?= python
STAGES := eda prepare models tuning mlp evaluate

.PHONY: install install-dev all test lint clean $(STAGES)

install:            ## środowisko + PyTorch w wersji CPU
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install -e .

install-dev: install
	$(PYTHON) -m pip install -e ".[dev]"

all:                ## wszystkie etapy po kolei (~35 min na 8 rdzeniach)
	$(PYTHON) -m hotel_cancellation

$(STAGES):          ## pojedynczy etap, np. make eda
	$(PYTHON) -m hotel_cancellation $@

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

clean:              ## usuwa wygenerowane wyniki (wykresy, tabele, model, dane przetworzone)
	rm -f reports/figures/*.png reports/tables/*.csv reports/tables/*.json models/*.joblib models/*.json
	rm -f data/processed/*.csv
