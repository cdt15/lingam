"""
Python implementation of the LiNGAM algorithms.
The LiNGAM Project: https://sites.google.com/view/sshimizu06/lingam
"""

import os
from itertools import product
from types import SimpleNamespace

import numpy as np
import sys
sys.path.append('D:/Codes/Git/lingam')
import lingam

DATA_DIR_PATH = os.path.dirname(__file__)


def test_fit_lim_evaluates_orientations_as_they_are_generated(monkeypatch):
    X = np.array([[-2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]])
    initial_graph = np.array([[0.0, 0.5], [0.0, 0.0]])
    reversed_graph = np.array([[0.0, 0.0], [1.0, 0.0]])
    weights = np.concatenate([initial_graph.ravel(), np.zeros(initial_graph.size)])
    monkeypatch.setattr(
        lingam.lim.sopt, "minimize", lambda *args, **kwargs: SimpleNamespace(x=weights)
    )

    scored_graphs = []
    digraph = lingam.lim.nx.DiGraph

    def record_graph(adjacency):
        scored_graphs.append(adjacency)
        return digraph(adjacency)

    monkeypatch.setattr(lingam.lim, "nx", SimpleNamespace(DiGraph=record_graph))

    def check_orientations(*args, **kwargs):
        yield from product(*args, **kwargs)
        assert len(scored_graphs) == 2

    monkeypatch.setattr(lingam.lim, "product", check_orientations)

    result = lingam.LiM(max_iter=1).fit(X, np.ones((1, X.shape[1])))

    # The two directions score identically, so the initial graph stays selected.
    np.testing.assert_array_equal(result, initial_graph)
    np.testing.assert_array_equal(scored_graphs, [initial_graph, reversed_graph])


def test_fit_lim():
    X = np.loadtxt(f"{DATA_DIR_PATH}/test_lim_data.csv", delimiter=",")
    dis_con = np.array([[0.0, 0.0, 0.0, 1.0, 1.0]])
    W_true = np.array(
        [
            [0.0, 1.09482609, -1.29270764, 0.0, -0.84424137],
            [0.0, 0.0, 0.80393307, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.70346053, 0.0, 1.90912441, 0.0, 1.94441713],
            [0.0, 0.0, -0.63152585, 0.0, 0.0],
        ]
    )
    model = lingam.LiM()
    model.fit(X, dis_con, only_global=False, is_poisson=True)

    print("The estimated adjacency matrix is:\n", model.adjacency_matrix_)
    print("The true adjacency matrix is:\n", W_true)
    print("Done.")

    model = lingam.LiM()
    model.fit(X, dis_con, only_global=False, is_poisson=False)
    # model.fit(X, dis_con, only_global=False)

    print("The estimated adjacency matrix is:\n", model.adjacency_matrix_)
    print("The true adjacency matrix is:\n", W_true)
    print("Done.")
