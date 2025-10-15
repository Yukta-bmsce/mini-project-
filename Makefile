PYTHON := python3
PIP := $(PYTHON) -m pip

.PHONY: all install data analysis clean

all: install data analysis

install:
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) src/generate_data.py

analysis:
	$(PYTHON) src/analyze.py

clean:
	rm -f data/workers.csv
	rm -rf figures/* reports/*
