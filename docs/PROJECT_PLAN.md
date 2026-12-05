# Final Project Plan

## Question

Can sparse trace moments and quadratic sufficient statistics make standard SAR
QMLE feasible for networks with tens or hundreds of thousands of nodes without
constructing dense `n x n` matrices?

## Required deliverables

- reusable source package;
- dense reference implementation for validation;
- under-30-minute demo;
- runtime and approximation benchmark;
- tests;
- one-to-three-page report;
- five-minute presentation.

## Core benchmark

1. Small `n`: compare dense exact and fast QMLE runtime and estimates.
2. Larger `n`: report graph, response, moment, and optimization runtime.
3. Record sparse-power fill-in and storage.
4. Report Neumann and log-determinant error bounds.

## Stretch goal

Integrate blocked Chebyshev-based sandwich inference after the estimation,
validation, and benchmark workflow is stable.
