BOOTSTRAP_PYTHON ?= python
PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: setup test demo benchmark benchmark-full inference-benchmark \
	sensitivity-benchmark figures report-results all clean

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
	$(PYTHON) benchmarks/benchmark_qmle.py \
		--exact-sizes 100,200,400,800 \
		--fast-sizes 1000,5000,10000,20000 \
		--repeats 60 \
		--blocks 20 \
		--rho 0.2 \
		--trace-order 6 \
		--neumann-terms 25 \
		--seed 2027 \
		--output results/benchmark/benchmark.csv

inference-benchmark:
	$(PYTHON) benchmarks/benchmark_inference.py \
		--sizes 100,200,400,800 \
		--repeats 500 \
		--blocks 20 \
		--rho 0.2 \
		--output results/benchmark/inference_benchmark.csv
	$(PYTHON) benchmarks/plot_inference_results.py

sensitivity-benchmark:
	$(PYTHON) benchmarks/benchmark_trace_order.py \
		--sizes 200,400,800 \
		--orders 2,4,6 \
		--rhos 0.2,0.5 \
		--repeats 100

benchmark-full:
	$(PYTHON) benchmarks/benchmark_qmle.py \
		--exact-sizes 100,200,400,800 \
		--fast-sizes 1000,5000,10000,20000,50000

figures:
	$(PYTHON) benchmarks/plot_results.py
	$(PYTHON) benchmarks/plot_speedup.py

report-results: benchmark figures inference-benchmark sensitivity-benchmark

all: test demo benchmark figures

clean:
	rm -rf .pytest_cache
	rm -rf results/demo/* results/benchmark/* results/figures/*
	touch results/demo/.gitkeep results/benchmark/.gitkeep results/figures/.gitkeep