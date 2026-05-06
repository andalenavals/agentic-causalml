PYTHON ?= python3

run-all:
	$(PYTHON) examples/run_all.py

smoke:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -p "test_*.py"
