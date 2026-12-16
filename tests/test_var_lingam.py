import os

import numpy as np
import pandas as pd

from lingam.direct_lingam import DirectLiNGAM
from lingam.var_lingam import VARLiNGAM


def generate_data(n=5, T=1000, random_state=None, initial_data=None):
    """
    Parameter
    ---------
    n : int
        number of variables
    T : int
        number of samples
    random_state : int
        seed for np.random.seed
    initial_data : list of np.ndarray
        dictionary of initial datas
    """

    T_spurious = 20
    expon = 1.5
    
    if initial_data is None:
        permutation = np.random.permutation(n)
        
        value = np.random.uniform(low=0.05, high=0.5, size=(n, n))
        sign = np.random.choice([-1, 1], size=(n, n))
        B0 = np.multiply(value, sign)
        
        B0 = np.multiply(B0, np.random.binomial(1, 0.4, size=(n, n)))
        B0 = np.tril(B0, k=-1)
        B0 = B0[permutation][:, permutation]

        value = np.random.uniform(low=0.05, high=0.5, size=(n, n))
        sign = np.random.choice([-1, 1], size=(n, n))
        B1 = np.multiply(value, sign)
        B1 = np.multiply(B1, np.random.binomial(1, 0.4, size=(n, n)))
        
        causal_order = np.empty(len(permutation))
        causal_order[permutation] = np.arange(len(permutation))
        causal_order = causal_order.astype(int)
    else:
        B0 = initial_data['B0']
        B1 = initial_data['B1']
        causal_order =initial_data['causal_order'] 
        
    M1 = np.dot(np.linalg.inv(np.eye(n) - B0), B1);

    ee = np.empty((n, T + T_spurious))
    for i in range(n):
        ee[i, :] = np.random.normal(size=(1, T + T_spurious));
        ee[i, :] = np.multiply(np.sign(ee[i, :]), abs(ee[i, :]) ** expon);
        ee[i, :] = ee[i, :] - np.mean(ee[i, :]);
        ee[i, :] = ee[i, :] / np.std(ee[i, :]);

    std_e = np.random.uniform(size=(n,)) + 0.5
    nn = np.dot(np.dot(np.linalg.inv(np.eye(n) - B0), np.diag(std_e)), ee);

    xx = np.zeros((n, T + T_spurious))
    xx[:, 0] = np.random.normal(size=(n, ));

    for t in range(1, T + T_spurious):
        xx[:, t] = np.dot(M1, xx[:, t - 1]) + nn[:, t];

    data = xx[:, T_spurious + 1 : T_spurious + T];
    
    return data.T, B0, B1, causal_order

def test_fit_success():
    X, B0, B1, causal_order = generate_data(n=3, T=100)

    # default
    model = VARLiNGAM()
    model.fit(X)
    co = model.causal_order_
    am = model.adjacency_matrices_
    resid = model.residuals_
    p_values = model.get_error_independence_p_values()

    # lags=2
    model = VARLiNGAM(lags=2)
    model.fit(X)

    # criterion='aic'
    model = VARLiNGAM(criterion='aic')
    model.fit(X)

    # prune=True
    model = VARLiNGAM(prune=True)
    model.fit(X)

    # ar_coefs
    model = VARLiNGAM(ar_coefs=[[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]])
    model.fit(X)

    # lingam_model
    m = DirectLiNGAM()
    model = VARLiNGAM(lingam_model=m)
    model.fit(X)

def test_fit_invalid():
    X, B0, B1, causal_order = generate_data(n=3, T=100)

    # invalid lingam_model
    try:
        model = VARLiNGAM(lingam_model=1)
        model.fit(X)
    except ValueError:
        pass
    else:
        raise AssertionError

def test_bootstrap_success():
    X, B0, B1, causal_order = generate_data(n=3, T=100)

    model = VARLiNGAM()
    result = model.bootstrap(X, n_sampling=3)

    result.adjacency_matrices_
    result.total_effects_

    # No argument
    cdc = result.get_causal_direction_counts()

    # n_directions=2
    cdc = result.get_causal_direction_counts(n_directions=2)

    # min_causal_effect=0.2
    cdc = result.get_causal_direction_counts(min_causal_effect=0.2)

    # split_by_causal_effect_sign=True
    cdc = result.get_causal_direction_counts(split_by_causal_effect_sign=True)

    # No argument
    dagc = result.get_directed_acyclic_graph_counts()

    # n_dags=2
    dagc = result.get_directed_acyclic_graph_counts(n_dags=2)

    # min_causal_effect=0.6
    dagc = result.get_directed_acyclic_graph_counts(min_causal_effect=0.6)

    # split_by_causal_effect_sign=True
    dagc = result.get_directed_acyclic_graph_counts(split_by_causal_effect_sign=True)

    # get_probabilities
    probs = result.get_probabilities()

    # get_probabilities
    probs = result.get_probabilities(min_causal_effect=0.6)

    # get_total_causal_effects
    ce = result.get_total_causal_effects()

    # get_total_causal_effects
    ce = result.get_total_causal_effects(min_causal_effect=0.6)

    # get_paths
    result.get_paths(1, 0, 1, 0)

def test_bootstrap_invalid():
    X, B0, B1, causal_order = generate_data(n=3, T=100)

    model = VARLiNGAM()
    result = model.bootstrap(X, n_sampling=3)

    result.adjacency_matrices_
    result.total_effects_

    # min_causal_effect
    try:
        result.get_paths(1, 0, 0, 1, -1)
    except ValueError:
        pass
    else:
        raise AssertionError

    # to_lag > from_lag
    try:
        result.get_paths(1, 0, 0, 1)
    except ValueError:
        pass
    else:
        raise AssertionError

    # same variable
    try:
        result.get_paths(0, 0, 1, 1)
    except ValueError:
        pass
    else:
        raise AssertionError

def _simulate_var(coefs, n_samples, seed):
    rng = np.random.default_rng(seed)
    n_features = coefs[0].shape[0]
    e = rng.uniform(-1, 1, (n_samples, n_features))
    x = np.zeros((n_samples, n_features))
    for t in range(len(coefs), n_samples):
        x[t] = e[t]
        for tau, coef in enumerate(coefs):
            x[t] += coef @ x[t - tau - 1]
    return x


def _assert_same_fit(a, b):
    assert a.causal_order_ == b.causal_order_
    assert np.array_equal(a.adjacency_matrices_, b.adjacency_matrices_)
    assert np.array_equal(a.residuals_, b.residuals_)


def test_fit_twice():
    ar1 = [0.8 * np.eye(2)]
    ar1_negative = [-0.8 * np.eye(2)]
    ar3 = [0.3 * np.eye(2), 0.0 * np.eye(2), 0.4 * np.eye(2)]
    white = [0.0 * np.eye(2)]
    X1 = _simulate_var(ar1, 400, 0)
    X2 = _simulate_var(ar1_negative, 400, 1)
    X_white = _simulate_var(white, 400, 2)
    X_ar3 = _simulate_var(ar3, 400, 3)

    # estimated coefficients
    model = VARLiNGAM(lags=1, prune=False).fit(X1)
    model.fit(X2)
    _assert_same_fit(model, VARLiNGAM(lags=1, prune=False).fit(X2))

    # selected lags
    model = VARLiNGAM(lags=3, criterion="bic").fit(X_white)
    assert len(model.adjacency_matrices_) == 2
    model.fit(X_ar3)
    fresh = VARLiNGAM(lags=3, criterion="bic").fit(X_ar3)
    assert len(fresh.adjacency_matrices_) == 4
    _assert_same_fit(model, fresh)

    # given coefficients
    model = VARLiNGAM(ar_coefs=ar1).fit(X1)
    model.fit(X2)
    _assert_same_fit(model, VARLiNGAM(ar_coefs=ar1).fit(X2))


def test_fit_keeps_constructor_values():
    ar_coefs = np.array([0.5 * np.eye(2)])
    X = _simulate_var([0.8 * np.eye(2)], 400, 0)

    model = VARLiNGAM(lags=3, criterion="bic").fit(X)
    assert model._lags == 3
    assert model._ar_coefs is None

    model = VARLiNGAM(lags=3, ar_coefs=ar_coefs).fit(X)
    assert model._lags == 3
    assert np.array_equal(model._ar_coefs, ar_coefs)


def test_bootstrap_after_fit():
    X = _simulate_var([0.8 * np.eye(2)], 300, 0)

    def bootstrap(model):
        np.random.seed(0)
        return model.bootstrap(X, n_sampling=5)

    fresh = bootstrap(VARLiNGAM(lags=2, criterion=None))
    model = VARLiNGAM(lags=2, criterion=None).fit(X)
    fitted = model.adjacency_matrices_.copy()
    residuals = model.residuals_.copy()
    result = bootstrap(model)

    # the AR coefficients and the lags are estimated again for each resample
    assert np.array_equal(result.adjacency_matrices_, fresh.adjacency_matrices_)
    assert np.array_equal(result.total_effects_, fresh.total_effects_)
    assert np.std(np.array(result.adjacency_matrices_)[:, :, 2:4], axis=0).max() > 0

    # the fitted model is the fit of the original data
    assert np.array_equal(model.adjacency_matrices_, fitted)
    assert np.array_equal(model.residuals_, residuals)
    _assert_same_fit(model, VARLiNGAM(lags=2, criterion=None).fit(X))


def test_bootstrap_after_fit_keeps_selected_lags():
    X = _simulate_var([0.8 * np.eye(2)], 300, 0)

    model = VARLiNGAM(lags=4, criterion="bic").fit(X)
    assert len(model.adjacency_matrices_) == 2

    np.random.seed(0)
    result = model.bootstrap(X, n_sampling=3)
    assert np.array(result.adjacency_matrices_).shape == (3, 2, 4)

    # a new object has no selected lags and uses the constructor value
    result = VARLiNGAM(lags=4, criterion="bic").bootstrap(X, n_sampling=3)
    assert np.array(result.adjacency_matrices_).shape == (3, 2, 10)


def test_load_state_without_fitted_attributes():
    X = _simulate_var([0.8 * np.eye(2)], 300, 0)
    model = VARLiNGAM(lags=2, criterion=None).fit(X)

    # a model pickled before the estimates had their own attributes
    state = {k: v for k, v in model.__dict__.items() if not k.startswith("_fitted_")}
    state["_lags"] = model._fitted_lags
    state["_ar_coefs"] = model._fitted_ar_coefs
    restored = VARLiNGAM.__new__(VARLiNGAM)
    restored.__setstate__(state)

    assert restored._fitted_lags == 2
    assert np.array_equal(restored._fitted_ar_coefs, model._fitted_ar_coefs)
    restored.estimate_total_effect(X, 0, 1)
    result = restored.bootstrap(X, n_sampling=2)
    assert np.array(result.adjacency_matrices_).shape == (2, 2, 6)


def test_estimate_total_effect_invalid():
    X, B0, B1, causal_order = generate_data(n=3, T=100)

    model = VARLiNGAM()
    model.fit(X)
    model._causal_order = [0, 1, 2]

    # warning
    model.estimate_total_effect(X, 2, 1)
