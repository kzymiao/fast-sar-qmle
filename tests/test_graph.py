import numpy as np

from fastsar.graph import generate_sparse_sbm, validate_weight_matrix


def test_sparse_sbm_properties_and_reproducibility():
    W1, metadata1 = generate_sparse_sbm(120, blocks=6, seed=123)
    W2, metadata2 = generate_sparse_sbm(120, blocks=6, seed=123)
    assert (W1 != W2).nnz == 0
    assert metadata1.nnz == metadata2.nnz
    checks = validate_weight_matrix(W1)
    assert checks["valid"]
    assert np.allclose(W1.diagonal(), 0.0)
