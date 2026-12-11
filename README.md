# Fast Sparse QMLE for Large Spatial Autoregressive Models

This project reformulates Gaussian SAR QMLE so that its main computations use
sparse matrices, quadratic sufficient statistics, and deterministic polynomial
approximations rather than dense `n x n` inverses and repeated full-data scans.

The model is

\[
y = \rho W y + X\beta + \varepsilon,
\qquad
\varepsilon \sim (0, \sigma^2 I).
\]

## Main computational ideas

1. **Sparse graph construction**: the block network is generated directly in
   CSR format without allocating a dense adjacency matrix.
2. **Matrix-free SAR simulation**: the response is approximated with a fixed
   Neumann series instead of explicitly solving with a dense inverse.
3. **Quadratic sufficient statistics**: residual calculations are compressed
   into small matrices `G`, `h`, and `yy`, so each objective evaluation no
   longer scans all observations.
4. **Deterministic sparse trace moments**: traces through order six are obtained
   from sparse powers through order three.
5. **Polynomial log-determinant approximation**: the SAR Jacobian is evaluated
   from the precomputed moments.
6. **Scalable polynomial inference**: exact dense sandwich inference is used
   for small validation problems, while a cubic Chebyshev approximation and
   blocked sparse computation provide the fast inference path.

## Repository structure

```text
src/fastsar/        reusable package
examples/           under-30-minute demonstration
benchmarks/         runtime, accuracy, and sparse-fill benchmarks
tests/              regression and numerical validation tests
docs/               algorithm and project documentation
report/              final project report
```

## Setup

Python 3.10–3.12 is recommended; the pinned environment was tested with Python 3.11.

```bash
make setup
```

This creates `.venv` and installs the package in editable mode.


## Inference

The project includes exact dense sandwich inference for small validation problems and a scalable polynomial approximation for large sparse problems.

The inference benchmark compares Bias, RMSE, standard errors, 95% coverage, and end-to-end runtime under identical simulated data.

Run:

```bash
make inference-benchmark
```

## Run the tests

```bash
make test
```

The tests validate graph structure, Neumann error control, sparse trace
moments, quadratic sufficient statistics, dense-vs-fast QMLE agreement,
and exact-vs-fast inference agreement.


## Quick demo

Run:

```bash
make demo
```
The demo illustrates the main improvement of the project in two steps:
- on a small problem (n=300), it compares dense exact QMLE with the fast QMLE in parameter estimates and fitting time;
- on a larger sparse problem (n=10,000), it runs the fast method to demonstrate scalability. The demo prints parameter differences, fitting times, and speedup, and saves:
 `results/demo/demo_summary.csv`
 `results/demo/demo.png`
 
The default demo finishes comfortably within 30 minutes on a laptop.

## Benchmark

```bash
make benchmark
make figures
```

The benchmark reports:

- dense exact versus fast QMLE runtime on small problems;
- parameter and objective differences;
- fast-method scaling at larger `n`;
- sparse-power fill-in for `W`, `H^2`, and `H^3`.

A larger optional benchmark is available with:

```bash
make benchmark-full
```

### Reproduce the estimation results in the final report

```bash
.venv/bin/python benchmarks/benchmark_qmle.py \
  --exact-sizes 100,200,400,800 \
  --fast-sizes 1000,5000,10000,20000 \
  --repeats 60 \
  --blocks 20 \
  --rho 0.2 \
  --trace-order 6 \
  --neumann-terms 25 \
  --seed 2027 \
  --output results/benchmark/benchmark.csv
```
```bash
make figures
```

To reproduce the 500-repetition inference results reported in the final report:

```bash
.venv/bin/python benchmarks/benchmark_inference.py \
  --sizes 100,200,400,800 \
  --repeats 500 \
  --blocks 20 \
  --rho 0.2 \
  --output results/benchmark/inference_benchmark.csv

.venv/bin/python benchmarks/plot_inference_results.py
```



## Approximation-order sensitivity

The log-determinant approximation uses low-order trace moments.
A sensitivity experiment compares approximation orders 2, 4, and 6
under both moderate and stronger spatial dependence.

Run:

```bash
.venv/bin/python benchmarks/benchmark_trace_order.py \
  --sizes 200,400,800 \
  --orders 2,4,6 \
  --rhos 0.2,0.5 \
  --repeats 100
```


The results show that increasing the order sharply reduces
log-determinant and parameter approximation errors, while runtime
changes very little. Order 6 is therefore used as the default.

## Minimal API

```python
from fastsar import FastSARQMLE, simulate_sar

sample = simulate_sar(
    n=10000,
    beta=[0.6, 0.6],
    rho=0.2,
    seed=123,
)

fit = FastSARQMLE(trace_order=6).fit(
    sample.X,
    sample.y,
    sample.W,
)

print(fit.beta)
print(fit.rho)
print(fit.sigma2)
print(fit.diagnostics)
```

## Scope and limitations

- The six-moment formulas currently assume that `W` is the row normalization
  of an undirected, unweighted graph.
- The fast estimator uses a truncated log-determinant series and reports a
  conservative remainder bound.
- Sparse powers can fill in. The benchmark records `nnz(H^2)` and `nnz(H^3)`
  because this is the main memory limitation at very large scale.
- `DenseSARQMLE` is for small validation problems only.


## Quick project workflow

```bash
make all
```
This runs tests, the quick demo, the default benchmark, and benchmark figures.

To reproduce all results reported in the final report, run:

```bash
make report-results
```

## Key results

- On small problems, fast QMLE closely matches dense exact QMLE.
- In a 500-replicate inference experiment, Bias, RMSE, standard errors,
  and 95% coverage are nearly identical between exact and fast methods.
- At n=800, end-to-end estimation plus inference is about 8.6x faster.
- Approximation order 6 substantially improves accuracy over orders 2 and 4,
  especially when rho=0.5, with almost no additional fitting time.
- The research implementation using the same computational ideas has been
  used for network experiments with sample sizes up to 500,000.