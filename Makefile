BOOTSTRAP_PYTHON ?= python
PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: setup test demo benchmark benchmark-full inference-benchmark figures all clean

setup:
	$(BOOTSTRAP_PYTHON) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps --no-build-isolation

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) examples/quick_demo.py

benchmark:
	$(PYTHON) benchmarks/benchmark_qmle.py

inference-benchmark:
	$(PYTHON) benchmarks/benchmark_inference.py --repeats 100
	$(PYTHON) benchmarks/plot_inference_results.py

benchmark-full:
	$(PYTHON) benchmarks/benchmark_qmle.py \
		--exact-sizes 100,200,400,800 \
		--fast-sizes 1000,5000,10000,20000,50000

figures:
	$(PYTHON) benchmarks/plot_results.py

all: test demo benchmark figures

clean:
	rm -rf .pytest_cache
	rm -rf results/demo/* results/benchmark/* results/figures/*
	touch results/demo/.gitkeep results/benchmark/.gitkeep results/figures/.gitkeep
