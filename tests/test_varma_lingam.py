import os

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from lingam.direct_lingam import DirectLiNGAM
from lingam.varma_lingam import VARMALiNGAM


@pytest.fixture(autouse=True, scope="module")
def _single_thread_blas():
    # VARMAX repeats many tiny matrix operations; multi-threaded BLAS makes
    # them orders of magnitude slower on many-core machines.
    with threadpool_limits(limits=1, user_api="blas"):
        yield

def randnetbalanced(dims, samples, indegree, parminmax, errminmax):
    """
    この関数は以前頂いたmatlabのスクリプトを移植したものですのでご確認不要です。
    create a more balanced random network

    Parameter
    ---------
    dims : int
        number of variables
    samples : int
        number of samples
    indegree : int or float('inf')
        number of parents of each node (float('inf') = fully connected)
    parminmax : dictionary
        standard deviation owing to parents 
    errminmax : dictionary
        standard deviation owing to error variable

    Return
    ------
    B : array, shape (dims, dims)
        the strictly lower triangular network matrix
    errstd : array, shape (dims, 1)
        the vector of error (disturbance) standard deviations
    """

    # First, generate errstd
    errstd = np.random.uniform(low=errminmax['min'], high=errminmax['max'], size=(dims, 1))

    # Initializations
    X = np.empty(shape=[dims, samples])
    B = np.zeros([dims, dims])

    # Go trough each node in turn
    for i in range(dims):

        # If indegree is finite, randomly pick that many parents,
        # else, all previous variables are parents
        if indegree == float('inf'):
            if i <= indegree:
                par = np.arange(i)
            else:
                par = np.random.permutation(i)[:indegree]
        else:
            par = np.arange(i)

        if len(par) == 0:
            # if node has no parents
            # Increase errstd to get it to roughly same variance
            parent_std = np.random.uniform(low=parminmax['min'], high=parminmax['max'])
            errstd[i] = np.sqrt(errstd[i]**2 + parent_std**2)

            # Set data matrix to empty
            X[i] = np.zeros(samples)
        else:
            # If node has parents, do the following
            w = np.random.normal(size=[1, len(par)])

            # Randomly pick weights
            wfull = np.zeros([1, i])
            wfull[0, par] = w

            # Calculate contribution of parents
            X[i] = np.dot(wfull, X[:i, :])

            # Randomly select a 'parents std' 
            parstd = np.random.uniform(low=parminmax['min'], high=parminmax['max'])

            # Scale w so that the combination of parents has 'parstd' std
            scaling = parstd / np.sqrt(np.mean(X[i] ** 2))
            w = w * scaling

            # Recalculate contribution of parents
            wfull = np.zeros([1, i])
            wfull[0, par] = w
            X[i] = np.dot(wfull, X[:i, :])

            # Fill in B
            B[i, par] = w

        # Update data matrix
        X[i] = X[i] + np.random.normal(size=samples) * errstd[i]

    return B, errstd

def generate_data(n=5, T=800, initial_data=None):
    head = 100
    T = T + head
    
    if initial_data is None:
        # psi0
        indegree = float('inf')
        psi0, _ = randnetbalanced(n, n, indegree, {'min':0.05, 'max':0.5}, {'min':0.05, 'max':0.5})
        permutation = np.random.permutation(n)
        psi0 = psi0[permutation][:, permutation]

        # causal order
        causal_order = np.empty(len(permutation))
        causal_order[permutation] = np.arange(len(permutation))
        causal_order = causal_order.astype(int)

        # phi1
        value = np.random.uniform(low=0.01, high=0.5, size=(n, n))
        sign = np.random.choice([-1, 1], size=(n, n))
        phi1 = np.multiply(value, sign)

        # theta1
        value = np.random.uniform(low=0.01, high=0.5, size=(n, n))
        sign = np.random.choice([-1, 1], size=(n, n))
        theta1 = np.multiply(value, sign)
    else:
        psi0 = initial_data['psi0']
        phi1 = initial_data['phi1']
        theta1 = initial_data['theta1']
        causal_order = initial_data['causal_order']

    # psi1, omega1
    psi1 = np.dot(np.eye(n) - psi0, phi1)
    omega1 = np.dot(np.eye(n) - psi0, theta1, np.linalg.inv(np.eye(n) - psi0))
                    
    # external influence
    expon = 0.1
    ext = np.empty((n, T))
    for i in range(n):
        ext[i, :] = np.random.normal(size=(1, T))
        ext[i, :] = np.multiply(np.sign(ext[i, :]), abs(ext[i, :]) ** expon)
        ext[i, :] = ext[i, :] - np.mean(ext[i, :])
        ext[i, :] = ext[i, :] / np.std(ext[i, :])

    # observed signals y
    y = np.zeros((n, T))
    y[:, 0] = np.random.normal(loc=0.1, scale=1, size=(n, )) * np.random.choice([-1, 1], size=(n, ))
    for t in range(1, T):
        for i in causal_order:
            y[i, t] = np.dot(psi0[i, :], y[:, t]) + np.dot(psi1[i, :], y[:, t - 1]) + ext[i, t] + np.dot(omega1[i, :], ext[:, t - 1])


    return y[:, head:].T, psi0, psi1, omega1, causal_order

def test_fit_success():
    X, psi0, phi1, omega1, causal_order = generate_data(n=3, T=30)

    # default
    model = VARMALiNGAM()
    model.fit(X)
    co = model.causal_order_
    am = model.adjacency_matrices_
    resid = model.residuals_
    p_values = model.get_error_independence_p_values()

    print('_ma_coefs:\n', model._ma_coefs)

    # order=(2, 1)
    model = VARMALiNGAM(order=(2, 2))
    model.fit(X)

    # criterion='aic'
    model = VARMALiNGAM(criterion='aic')
    model.fit(X)

    # prune=True
    model = VARMALiNGAM(prune=True)
    model.fit(X)

    model = VARMALiNGAM(prune=True, criterion=None, order=(2, 2))
    model.fit(X)

    # ar_coefs
    model = VARMALiNGAM(ar_coefs=[[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]])
    model.fit(X)

    # ma_coefs
    model = VARMALiNGAM(ma_coefs=[[[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]])
    model.fit(X)

    # lingam_model
    m = DirectLiNGAM()
    model = VARMALiNGAM(lingam_model=m)
    model.fit(X)

def test_fit_invalid():
    X, psi0, phi1, omega1, causal_order = generate_data(n=3, T=30)

    # invalid lingam_model
    try:
        model = VARMALiNGAM(lingam_model=1)
        model.fit(X)
    except ValueError:
        pass
    else:
        raise AssertionError

def test_bootstrap_success():
    X, psi0, phi1, omega1, causal_order = generate_data(n=3, T=30)

    model = VARMALiNGAM()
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
    X, psi0, phi1, omega1, causal_order = generate_data(n=3, T=100)

    model = VARMALiNGAM()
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

def test_bootstrap_resamples_residuals_of_original_fit(monkeypatch):
    import lingam.varma_lingam as varma_lingam

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (150, 2))
    phi = np.array([[[0.5, 0.0], [0.0, 0.3]]])
    theta = np.array([[[0.4, 0.0], [0.0, 0.2]]])

    fitted_residuals = []
    resampled = []
    original_fit = VARMALiNGAM.fit
    original_resample = varma_lingam.resample

    def fit_spy(self, X):
        result = original_fit(self, X)
        fitted_residuals.append(np.array(self._residuals))
        return result

    def resample_spy(array, *args, **kwargs):
        resampled.append(np.array(array))
        return original_resample(array, *args, **kwargs)

    monkeypatch.setattr(VARMALiNGAM, "fit", fit_spy)
    monkeypatch.setattr(varma_lingam, "resample", resample_spy)

    model = VARMALiNGAM(
        order=(1, 1), criterion=None, prune=False, ar_coefs=phi, ma_coefs=theta
    )
    model.bootstrap(X, n_sampling=4)

    # the first fit is the one on the original data
    assert len(resampled) == 4
    for residuals in resampled:
        assert np.array_equal(residuals, fitted_residuals[0])


def _simulate_varma(phi, theta, n_samples, seed):
    rng = np.random.default_rng(seed)
    e = rng.uniform(-1, 1, (n_samples, 2))
    x = np.zeros((n_samples, 2))
    for t in range(1, n_samples):
        x[t] = phi @ x[t - 1] + e[t] + theta @ e[t - 1]
    return x


def _assert_same_fit(a, b):
    assert a.causal_order_ == b.causal_order_
    assert np.array_equal(a.adjacency_matrices_[0], b.adjacency_matrices_[0])
    assert np.array_equal(a.adjacency_matrices_[1], b.adjacency_matrices_[1])
    assert np.array_equal(a.residuals_, b.residuals_)


def test_fit_twice():
    theta = 0.3 * np.eye(2)
    X1 = _simulate_varma(0.7 * np.eye(2), theta, 300, 0)
    X2 = _simulate_varma(-0.7 * np.eye(2), theta, 300, 1)

    def new_model(**kwargs):
        return VARMALiNGAM(order=(1, 1), criterion=None, max_iter=20, **kwargs)

    # estimated coefficients
    model = new_model().fit(X1)
    model.fit(X2)
    _assert_same_fit(model, new_model().fit(X2))

    # given coefficients (the first residuals are random numbers)
    phi = np.array([0.5 * np.eye(2)])
    ma = np.array([0.2 * np.eye(2)])
    np.random.seed(0)
    model = new_model(ar_coefs=phi, ma_coefs=ma, prune=False).fit(X1)
    np.random.seed(1)
    model.fit(X2)
    np.random.seed(1)
    fresh = new_model(ar_coefs=phi, ma_coefs=ma, prune=False).fit(X2)
    _assert_same_fit(model, fresh)


def test_fit_keeps_constructor_values():
    X = _simulate_varma(0.7 * np.eye(2), 0.3 * np.eye(2), 300, 0)

    model = VARMALiNGAM(order=(2, 1), criterion="bic", max_iter=20).fit(X)
    assert model._order == (2, 1)
    assert model._ar_coefs is None
    assert model._ma_coefs is None

    phi = np.array([0.5 * np.eye(2)])
    ma = np.array([0.2 * np.eye(2)])
    model = VARMALiNGAM(ar_coefs=phi, ma_coefs=ma, prune=False).fit(X)
    assert model._order == (1, 1)
    assert np.array_equal(model._ar_coefs, phi)
    assert np.array_equal(model._ma_coefs, ma)


def test_bootstrap_after_fit():
    X = _simulate_varma(0.7 * np.eye(2), 0.3 * np.eye(2), 300, 0)

    def new_model():
        return VARMALiNGAM(order=(1, 1), criterion=None, max_iter=20)

    def bootstrap(model):
        np.random.seed(0)
        return model.bootstrap(X, n_sampling=3)

    fresh = bootstrap(new_model())
    model = new_model().fit(X)
    result = bootstrap(model)

    # the coefficients are estimated again for each resample
    assert np.array_equal(result.adjacency_matrices_, fresh.adjacency_matrices_)
    assert np.array_equal(result.total_effects_, fresh.total_effects_)
    assert np.std(np.array(result.adjacency_matrices_)[:, :, 2:4], axis=0).max() > 0

    # the fitted model is the fit of the original data
    _assert_same_fit(model, new_model().fit(X))


def test_bootstrap_after_fit_keeps_selected_order():
    X = _simulate_varma(0.5 * np.eye(2), 0.6 * np.eye(2), 300, 0)

    model = VARMALiNGAM(order=(2, 2), criterion="bic", max_iter=20).fit(X)
    p, q = model._fitted_order
    assert (p, q) == (1, 1)

    np.random.seed(0)
    result = model.bootstrap(X, n_sampling=2)
    assert np.array(result.adjacency_matrices_).shape == (2, 2, 2 * (1 + p + q))
    assert model._order == (2, 2)


def test_load_state_without_fitted_attributes():
    X = _simulate_varma(0.7 * np.eye(2), 0.3 * np.eye(2), 300, 0)
    model = VARMALiNGAM(order=(1, 1), criterion=None, max_iter=20, prune=False).fit(X)

    # a model pickled before the estimates had their own attributes
    state = {k: v for k, v in model.__dict__.items() if not k.startswith("_fitted_")}
    state["_order"] = model._fitted_order
    state["_ar_coefs"] = model._fitted_ar_coefs
    state["_ma_coefs"] = model._fitted_ma_coefs
    restored = VARMALiNGAM.__new__(VARMALiNGAM)
    restored.__setstate__(state)

    assert restored._fitted_order == (1, 1)
    assert np.array_equal(restored._fitted_ar_coefs, model._fitted_ar_coefs)
    assert np.array_equal(restored._fitted_ma_coefs, model._fitted_ma_coefs)
    restored.estimate_total_effect(X, restored.residuals_, 0, 1)
    result = restored.bootstrap(X, n_sampling=2)
    assert np.array(result.adjacency_matrices_).shape == (2, 2, 6)


def test_bootstrap_after_fit_with_zero_in_selected_order():
    # AR(1) data: the default criterion selects an order with q = 0
    X = _simulate_varma(0.7 * np.eye(2), np.zeros((2, 2)), 300, 0)

    model = VARMALiNGAM(max_iter=20).fit(X)
    p, q = model._fitted_order
    assert 0 in (p, q)

    np.random.seed(0)
    result = model.bootstrap(X, n_sampling=2)
    assert np.array(result.adjacency_matrices_).shape == (2, 2, 2 * (1 + p + q))


def test_estimate_total_effect_invalid():
    X, psi0, phi1, omega1, causal_order = generate_data(n=3, T=30)

    model = VARMALiNGAM()
    model.fit(X)
    model._causal_order = [0, 1, 2]

    # warning
    model.estimate_total_effect(X, model.residuals_, 2, 1)
