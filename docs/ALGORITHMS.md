# Algorithms

## 1. Sparse network representation

The graph is generated blockwise and stored in CSR form. With bounded expected
degree, storage is proportional to the number of edges instead of `n^2`.

## 2. Neumann response approximation

For `|rho| < 1` and row-substochastic `W`,

$$
(I-\rho W)^{-1}b
= \sum_{j=0}^{\infty}(\rho W)^j b.
$$

The implementation fixes the number of terms and returns a max-norm error
certificate.

## 3. Quadratic sufficient statistics

Let

$$
Z=[X, Wy], \qquad \theta=(\beta^\top,\rho)^\top.
$$

Then

$$
\|y-Z\theta\|^2
= y^\top y - 2\theta^\top Z^\top y + \theta^\top Z^\top Z\theta.
$$

The data are scanned once to compute

$$
G=Z^\top Z,\quad h=Z^\top y,\quad yy=y^\top y.
$$

All subsequent objective evaluations use only these small quantities.

## 4. Sparse trace moments

For an undirected adjacency `A`, the row-normalized matrix `W=D^{-1}A` is
similar to the symmetric normalized adjacency

$$
H=D^{-1/2}AD^{-1/2}.
$$

Hence `W` and `H` have the same trace moments. The implementation computes
moments through order six while materializing only `H`, `H^2`, and `H^3`:

$$
\operatorname{tr}(H^4)=\|H^2\|_F^2,
\quad
\operatorname{tr}(H^5)=\langle H^2,H^3\rangle_F,
\quad
\operatorname{tr}(H^6)=\|H^3\|_F^2.
$$

## 5. Log-determinant approximation

$$
\log\det(I-\rho W)
= -\sum_{k=1}^{\infty}\frac{\rho^k}{k}\operatorname{tr}(W^k).
$$

The fast QMLE uses the first six terms and reports a conservative remainder
bound.

## 6. Concentrated QMLE

For fixed `rho`, beta is obtained from the small normal equation

$$
\widehat\beta(\rho)
=(X^\top X)^{-1}
\left[X^\top y-\rho X^\top Wy\right].
$$

The optimization is therefore one-dimensional in `rho`.
