# Literature context

This project is an implementation and benchmarking contribution rather than a
claim of new QMLE asymptotic theory.

## QMLE foundation

- Lee, L.-F. (2004), *Asymptotic Distributions of Quasi-Maximum Likelihood
  Estimators for Spatial Autoregressive Models*, **Econometrica** 72(6),
  1899–1925. DOI: `10.1111/j.1468-0262.2004.00558.x`.

## Sparse and large-scale SAR computation

- Pace, R. K. and Barry, R. (1997), *Quick Computation of Spatial
  Autoregressive Estimators*, **Geographical Analysis** 29(3), 232–247.
  DOI: `10.1111/j.1538-4632.1997.tb00959.x`.
- Pace, R. K. and Barry, R. (1997), *Sparse Spatial Autoregressions*,
  **Statistics & Probability Letters** 33(3), 291–297.
  DOI: `10.1016/S0167-7152(96)00140-X`.
- Barry, R. and Pace, R. K. (1999), *Monte Carlo Estimates of the Log
  Determinant of Large Sparse Matrices*, **Linear Algebra and its
  Applications** 289, 41–54. DOI: `10.1016/S0024-3795(97)10009-X`.
- Pace, R. K. and LeSage, J. P. (2004), *Chebyshev Approximation of
  Log-Determinants of Spatial Weight Matrices*, **Computational Statistics &
  Data Analysis** 45(2), 179–196.

## Position of this project

The code follows the same broad computational principle as this literature:
avoid dense matrix operations by exploiting sparse spatial weights and
approximating matrix functions from reusable summaries. Its specific workflow
combines:

- sparse graph construction;
- matrix-free Neumann response simulation;
- quadratic sufficient statistics for the concentrated likelihood;
- deterministic trace moments through order six;
- a truncated log-determinant series;
- optional polynomial actions for scalable inference.

The final report should distinguish clearly between established ideas from the
literature and the project's contribution: a clean Python integration,
validation against exact dense QMLE, error diagnostics, and reproducible
runtime/memory benchmarks.
