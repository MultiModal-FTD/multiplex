import numpy as np
from multiplex_pipeline.multiplex import supra_adjacency
from multiplex_pipeline.embedding import supra_spectral_embedding


def test_supra_shape_and_coupling():
    A = np.array([[0., 1.], [1., 0.]])
    B = np.array([[0., .5], [.5, 0.]])
    S = supra_adjacency([A, B], omega=.25)
    assert S.shape == (4, 4)
    assert np.allclose(S[:2, 2:], np.eye(2) * .25)
    assert np.allclose(S[2:, :2], np.eye(2) * .25)


def test_embedding_shape():
    A = np.array([[0., 1., .2], [1., 0., .4], [.2, .4, 0.]])
    B = np.array([[0., .3, .8], [.3, 0., .1], [.8, .1, 0.]])
    S = supra_adjacency([A, B], omega=.5)
    E = supra_spectral_embedding(S, n_nodes=3, n_layers=2, dim=2)
    assert E.shape == (3, 2)
    assert np.isfinite(E).all()
