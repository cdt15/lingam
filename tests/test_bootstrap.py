import copy
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import lingam
from lingam.bootstrap import BootstrapMixin, BootstrapResult
from lingam.experimental.abic_lingam import ABICLiNGAM


class DummyBoostrapMixin(BootstrapMixin):
    def __init__(self, random_state=None):
        self._random_state = random_state
        self._causal_order = [0, 1, 2, 3]
        self._adjacency_matrix = [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
        ]
        self._adjacency_matrices = [
            # causal direction: x0 --> x1 --> x2 --> x3
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            # causal direction: x1 --> x2 --> x3
            # However, a small causal effect is included
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.1, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            # causal direction: x2 --> x3
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            # causal direction: None
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            # causal direction: x0 --> x1 --> x2 --> x3
            # However, a negative causal effect is included
            [
                [0.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, -0.5, 0.0],
            ],
        ]

    def fit(self, X):
        self._adjacency_matrix = np.array(self._adjacency_matrices.pop(0))
        return self

    def estimate_total_effect(self, X, from_index, to_index):
        table = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 1.0, 0.0, 0.0],
            [3.0, 2.0, 1.0, 0.0],
        ])
        return table[to_index, from_index]

    @property
    def causal_order_(self):
        return self._causal_order

    @property
    def adjacency_matrix_(self):
        return self._adjacency_matrix


class DummyBoostrapMixinNonCausal(BootstrapMixin):
    def __init__(self, random_state=None):
        self._random_state = random_state
        self._causal_order = [0, 1]
        self._adjacency_matrix = [
                [0.0, 0.0],
                [0.0, 0.0],
        ]
        self._adjacency_matrices = [
            # causal direction: None
            [
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            # causal direction: None
            [
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            # causal direction: None
            [
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            # causal direction: None
            [
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            # causal direction: None
            [
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        ]

    def estimate_total_effect(self, X, from_index, to_index):
        table = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
        ])
        return table[to_index, from_index]

    def fit(self, X):
        self._adjacency_matrix = np.array(self._adjacency_matrices.pop(0))
        return self

    @property
    def causal_order_(self):
        return self._causal_order

    @property
    def adjacency_matrix_(self):
        return self._adjacency_matrix


def test_bootstrap_success():
    x0 = np.random.uniform(size=1000)
    x1 = np.random.uniform(size=1000)
    x2 = np.random.uniform(size=1000)
    x3 = np.random.uniform(size=1000)
    X = pd.DataFrame(np.array([x0, x1, x2, x3]).T,
                     columns=['x0', 'x1', 'x2', 'x3'])

    model = DummyBoostrapMixin()
    result = model.bootstrap(X, n_sampling=5)
    am = result.adjacency_matrices_
    assert len(am) == 5
    te = result.total_effects_
    assert len(te) == 5

    # No argument
    cdc = result.get_causal_direction_counts()
    assert cdc['from'] == [2, 1, 0]
    assert cdc['to'] == [3, 2, 1]
    assert cdc['count'] == [4, 3, 2]

    # n_directions=2
    cdc = result.get_causal_direction_counts(n_directions=2)
    assert cdc['from'] == [2, 1]
    assert cdc['to'] == [3, 2]
    assert cdc['count'] == [4, 3]

    # min_causal_effect=0.2
    cdc = result.get_causal_direction_counts(min_causal_effect=0.2)
    assert cdc['from'] == [2, 0, 1]
    assert cdc['to'] == [3, 1, 2]
    assert cdc['count'] == [4, 2, 2]

    # min_causal_effect=0.6
    cdc = result.get_causal_direction_counts(min_causal_effect=0.6)
    assert cdc['from'] == [2, 0, 1]
    assert cdc['to'] == [3, 1, 2]
    assert cdc['count'] == [3, 2, 2]

    # split_by_causal_effect_sign=True
    cdc = result.get_causal_direction_counts(split_by_causal_effect_sign=True)
    assert cdc['from'] == [1, 2, 0, 2]
    assert cdc['to'] == [2, 3, 1, 3]
    assert cdc['count'] == [3, 3, 2, 1]
    assert cdc['sign'] == [1, 1, 1, -1]

    # No argument
    dagc = result.get_directed_acyclic_graph_counts()
    assert len(dagc['dag']) == 4
    assert dagc['dag'][0]['from'] == [0, 1, 2]
    assert dagc['dag'][0]['to'] == [1, 2, 3]
    assert dagc['count'][0] == 2
    assert not dagc['dag'][1]['from']
    assert not dagc['dag'][1]['to']
    assert dagc['count'][1] == 1
    assert dagc['dag'][2]['from'] == [2]
    assert dagc['dag'][2]['to'] == [3]
    assert dagc['count'][2] == 1
    assert dagc['dag'][3]['from'] == [1, 2]
    assert dagc['dag'][3]['to'] == [2, 3]
    assert dagc['count'][3] == 1

    # n_dags=2
    dagc = result.get_directed_acyclic_graph_counts(n_dags=2)
    assert len(dagc['dag']) == 2
    assert dagc['dag'][0]['from'] == [0, 1, 2]
    assert dagc['dag'][0]['to'] == [1, 2, 3]
    assert dagc['count'][0] == 2
    assert not dagc['dag'][1]['from']
    assert not dagc['dag'][1]['to']
    assert dagc['count'][1] == 1

    # min_causal_effect=0.2
    dagc = result.get_directed_acyclic_graph_counts(min_causal_effect=0.2)
    assert len(dagc['dag']) == 3
    assert dagc['dag'][0]['from'] == [2]
    assert dagc['dag'][0]['to'] == [3]
    assert dagc['count'][0] == 2
    assert dagc['dag'][1]['from'] == [0, 1, 2]
    assert dagc['dag'][1]['to'] == [1, 2, 3]
    assert dagc['count'][1] == 2
    assert not dagc['dag'][2]['from']
    assert not dagc['dag'][2]['to']
    assert dagc['count'][2] == 1

    # min_causal_effect=0.6
    dagc = result.get_directed_acyclic_graph_counts(min_causal_effect=0.6)
    assert len(dagc['dag']) == 4
    assert dagc['dag'][0]['from'] == [2]
    assert dagc['dag'][0]['to'] == [3]
    assert dagc['count'][0] == 2
    assert not dagc['dag'][1]['from']
    assert not dagc['dag'][1]['to']
    assert dagc['count'][1] == 1
    assert dagc['dag'][2]['from'] == [0, 1]
    assert dagc['dag'][2]['to'] == [1, 2]
    assert dagc['count'][2] == 1
    assert dagc['dag'][3]['from'] == [0, 1, 2]
    assert dagc['dag'][3]['to'] == [1, 2, 3]
    assert dagc['count'][3] == 1

    # split_by_causal_effect_sign=True
    dagc = result.get_directed_acyclic_graph_counts(split_by_causal_effect_sign=True)
    assert len(dagc['dag']) == 5
    print(dagc)
    assert not dagc['dag'][0]['from']
    assert not dagc['dag'][0]['to']
    assert not dagc['dag'][0]['sign']
    assert dagc['count'][0] == 1

    assert dagc['dag'][1]['from'] == [2]
    assert dagc['dag'][1]['to'] == [3]
    assert dagc['dag'][1]['sign'] == [1]
    assert dagc['count'][1] == 1

    assert dagc['dag'][2]['from'] == [1, 2]
    assert dagc['dag'][2]['to'] == [2, 3]
    assert dagc['dag'][2]['sign'] == [1, 1]
    assert dagc['count'][2] == 1

    assert dagc['dag'][3]['from'] == [0, 1, 2]
    assert dagc['dag'][3]['to'] == [1, 2, 3]
    assert dagc['dag'][3]['sign'] == [1, 1, -1]
    assert dagc['count'][3] == 1

    assert dagc['dag'][4]['from'] == [0, 1, 2]
    assert dagc['dag'][4]['to'] == [1, 2, 3]
    assert dagc['dag'][4]['sign'] == [1, 1, 1]
    assert dagc['count'][4] == 1

    # get_probabilities
    probs = result.get_probabilities()
    assert probs.shape[0]==4 and probs.shape[1]==4

    # get_probabilities
    probs = result.get_probabilities(min_causal_effect=0.6)
    assert probs.shape[0]==4 and probs.shape[1]==4

    # get_total_causal_effects
    ce = result.get_total_causal_effects()

    # get_total_causal_effects
    ce = result.get_total_causal_effects(min_causal_effect=0.6)

    # get_path
    paths = result.get_paths(0, 1)

    # get_path
    paths = result.get_paths(0, 1, min_causal_effect=0.6)


def test_bootstrap_invalid_data():
    # Not array data
    X = 1
    try:
        model = DummyBoostrapMixin()
        result = model.bootstrap(X, n_sampling=5)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Include non-numeric data
    x0 = np.random.uniform(size=5)
    x1 = np.array(['X', 'Y', 'X', 'Y', 'X'])
    X = pd.DataFrame(np.array([x0, x1]).T, columns=['x0', 'x1'])
    try:
        model = DummyBoostrapMixin()
        result = model.bootstrap(X, n_sampling=5)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Include NaN values
    x0 = np.random.uniform(size=1000)
    x1 = 2.0*x0 + np.random.uniform(size=1000)
    X = pd.DataFrame(np.array([x0, x1]).T, columns=['x0', 'x1'])
    X.iloc[100, 0] = np.nan
    try:
        model = DummyBoostrapMixin()
        result = model.bootstrap(X, n_sampling=5)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Include infinite values
    x0 = np.random.uniform(size=1000)
    x1 = 2.0*x0 + np.random.uniform(size=1000)
    X = pd.DataFrame(np.array([x0, x1]).T, columns=['x0', 'x1'])
    X.iloc[100, 0] = np.inf
    try:
        model = DummyBoostrapMixin()
        result = model.bootstrap(X, n_sampling=5)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Non-causal data
    x0 = np.random.uniform(size=1)
    x1 = np.random.uniform(size=1)
    X = pd.DataFrame(np.array([x0, x1]).T, columns=['x0', 'x1'])
    model = DummyBoostrapMixinNonCausal()
    result = model.bootstrap(X, n_sampling=5)

    cdc = result.get_causal_direction_counts()
    assert not cdc['from'] and not cdc['to'] and not cdc['count']

    cdc = result.get_causal_direction_counts(split_by_causal_effect_sign=True)
    assert not cdc['from'] and not cdc['to'] and not cdc['count'] and not cdc['sign']

    dagc = result.get_directed_acyclic_graph_counts()
    assert not dagc['dag'][0]['from'] and not dagc['dag'][0]['to'] and dagc['count'][0] == 5

    x0 = np.random.uniform(size=1000)
    x1 = np.random.uniform(size=1000)
    x2 = np.random.uniform(size=1000)
    x3 = np.random.uniform(size=1000)
    X_success = pd.DataFrame(np.array([x0, x1, x2, x3]).T,
                             columns=['x0', 'x1', 'x2', 'x3'])

    # Invalid argument: bootstrap(n_sampling=-1)
    model = DummyBoostrapMixin()
    try:
        result = model.bootstrap(X_success, n_sampling=-1)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: bootstrap(n_sampling='3')
    model = DummyBoostrapMixin()
    try:
        result = model.bootstrap(X_success, n_sampling='3')
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_causal_direction_counts(n_directions=-1)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_causal_direction_counts(n_directions=-1)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_causal_direction_counts(n_directions='3')
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_causal_direction_counts(n_directions='3')
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_causal_direction_counts(min_causal_effect=-1.0)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_causal_direction_counts(min_causal_effect=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_directed_acyclic_graph_counts(n_dags=-1)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_directed_acyclic_graph_counts(n_dags=-1)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_directed_acyclic_graph_counts(n_dags='3')
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_directed_acyclic_graph_counts(n_dags='3')
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_directed_acyclic_graph_counts(min_causal_effect=-1.0)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_directed_acyclic_graph_counts(min_causal_effect=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_probabilities(min_causal_effect=-1.0)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_probabilities(min_causal_effect=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_total_causal_effects(min_causal_effect=-1.0)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_total_causal_effects(min_causal_effect=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError

    # Invalid argument: get_paths(min_causal_effect=-1.0)
    model = DummyBoostrapMixin()
    result = model.bootstrap(X_success, n_sampling=5)
    try:
        result.get_paths(0, 1, min_causal_effect=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b, equal_nan=True)
    if type(a) is not type(b):
        return False
    if isinstance(a, np.random.Generator):
        return _same(a.bit_generator.state, b.bit_generator.state)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__"):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return a == b or (a != a and b != b)


def _data(n_samples=100, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(size=n_samples)
    x1 = 0.8 * x0 + rng.uniform(size=n_samples)
    x2 = 0.7 * x1 + rng.uniform(size=n_samples)
    return np.array([x0, x1, x2]).T


# (model, arguments of fit, arguments of bootstrap without n_sampling)
_BOOTSTRAP_MODELS = {
    "DirectLiNGAM": (lambda: lingam.DirectLiNGAM(), lambda: (_data(),), lambda: (_data(),)),
    "ICALiNGAM": (lambda: lingam.ICALiNGAM(random_state=0), lambda: (_data(),), lambda: (_data(),)),
    "RESIT": (
        lambda: lingam.RESIT(regressor=LinearRegression()),
        lambda: (_data(),),
        lambda: (_data(),),
    ),
    "BottomUpParceLiNGAM": (
        lambda: lingam.BottomUpParceLiNGAM(),
        lambda: (_data(),),
        lambda: (_data(),),
    ),
    # RCD finds no edge in 100 samples, so a resample often equals the original fit
    "RCD": (lambda: lingam.RCD(), lambda: (_data(300),), lambda: (_data(300),)),
    "HighDimDirectLiNGAM": (lambda: lingam.HighDimDirectLiNGAM(), lambda: (_data(),), lambda: (_data(),)),
    "mLiNGAM": (lambda: lingam.mLiNGAM(), lambda: (_data(),), lambda: (_data(),)),
    "ABICLiNGAM": (lambda: ABICLiNGAM(max_outer=3), lambda: (_data(),), lambda: (_data(),)),
    "GroupLiNGAM": (lambda: lingam.GroupLiNGAM(), lambda: (_data(),), lambda: (_data(),)),
    "GroupDirectLiNGAM": (
        lambda: lingam.GroupDirectLiNGAM(),
        lambda: (_data(), [[0], [1, 2]]),
        lambda: (_data(), [[0], [1, 2]]),
    ),
    "MultiGroupDirectLiNGAM": (
        lambda: lingam.MultiGroupDirectLiNGAM(),
        lambda: ([_data(seed=0), _data(seed=1)],),
        lambda: ([_data(seed=0), _data(seed=1)],),
    ),
    "MultiGroupRCD": (
        lambda: lingam.MultiGroupRCD(),
        lambda: ([_data(300, seed=0), _data(300, seed=1)],),
        lambda: ([_data(300, seed=0), _data(300, seed=1)],),
    ),
    "MultiGroupRESIT": (
        lambda: lingam.MultiGroupRESIT(regressor=LinearRegression()),
        lambda: ([_data(seed=0), _data(seed=1)],),
        lambda: ([_data(seed=0), _data(seed=1)],),
    ),
    "LongitudinalLiNGAM": (
        lambda: lingam.LongitudinalLiNGAM(),
        lambda: ([_data(seed=s) for s in range(3)],),
        lambda: ([_data(seed=s) for s in range(3)],),
    ),
    "LongitudinalRESIT": (
        lambda: lingam.LongitudinalRESIT(regressor=LinearRegression()),
        lambda: ([_data(seed=s) for s in range(3)],),
        lambda: ([_data(seed=s) for s in range(3)],),
    ),
}


@pytest.mark.parametrize("name", list(_BOOTSTRAP_MODELS))
@pytest.mark.parametrize("fitted", [True, False])
def test_bootstrap_keeps_model_state(name, fitted):
    new_model, fit_args, bootstrap_args = _BOOTSTRAP_MODELS[name]
    model = new_model()
    if fitted:
        model.fit(*fit_args())
    before = copy.deepcopy(vars(model))

    model.bootstrap(*bootstrap_args(), n_sampling=2)

    # a fitted model describes the original data, a new model stays unfitted
    assert _same(vars(model), before)
