"""Verification of the correlated_values feasibility fix."""
import numpy as np
import pytest

from uncertainties import correlated_values, correlated_values_norm, covariance_matrix

rng = np.random.default_rng(42)


def rebuilt_cov(nom, cov):
    vals = correlated_values(nom, np.asarray(cov, dtype=float))
    return np.array(covariance_matrix(vals)), vals


# 1. Obviously impossible correlation matrices are explicitly rejected
def test_reject_indefinite_correlation():
    bad = [[1.0, 0.9, 0.9], [0.9, 1.0, 0.0], [0.9, 0.0, 1.0]]
    assert np.linalg.eigvalsh(np.array(bad)).min() < 0
    with pytest.raises(ValueError, match="positive semidefinite"):
        correlated_values_norm([(1, 1), (2, 1), (3, 1)], bad)


def test_reject_indefinite_covariance():
    # Covariance with a negative eigenvalue far beyond round-off:
    bad = [[1.0, 0.99], [0.99, 1.0]]
    bad[0][0] = 0.5  # eigenvals ~ -0.2, 1.7
    with pytest.raises(ValueError):
        correlated_values([0, 0], bad)


def test_reject_nonsymmetric():
    bad = [[1.0, 0.5, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]]
    with pytest.raises(ValueError, match="symmetric"):
        correlated_values_norm([(1, 1), (2, 1), (3, 1)], bad)


def test_reject_bad_diagonal():
    bad = [[1.0, 0.5], [0.5, 0.8]]
    with pytest.raises(ValueError, match="diagonal"):
        correlated_values_norm([(1, 1), (2, 1)], bad)


def test_reject_out_of_range_entries():
    bad = [[1.0, 1.2], [1.2, 1.0]]
    with pytest.raises(ValueError):
        correlated_values_norm([(1, 1), (2, 1)], bad)


def test_reject_wrong_shape():
    with pytest.raises(ValueError, match="square"):
        correlated_values_norm([(1, 1), (2, 1)], np.eye(3))
    with pytest.raises(ValueError):
        correlated_values([1, 2], np.eye(3))


def test_reject_nan_inf():
    bad = np.eye(3)
    bad[0, 1] = bad[1, 0] = np.nan
    with pytest.raises(ValueError):
        correlated_values_norm([(1, 1)] * 3, bad)
    bad2 = np.eye(3)
    bad2[2, 2] = np.inf
    with pytest.raises(ValueError):
        correlated_values_norm([(1, 1)] * 3, bad2)


def test_reject_negative_std_dev():
    with pytest.raises(ValueError):
        correlated_values_norm([(1, -1.0), (2, 1.0)], np.eye(2))


# 2. Rounding on legitimate degenerate correlations must NOT be rejected
def test_accept_roundoff_singular_random():
    for n, rank in [(3, 2), (5, 3), (10, 4), (50, 5)]:
        A = rng.standard_normal((n, rank))
        C = A @ A.T
        d = np.sqrt(np.diag(C))
        corr = C / d / d[:, None]  # singular, with float round-off
        eig_min = np.linalg.eigvalsh(corr).min()
        # The zero eigenvalues are only recovered at round-off precision:
        assert abs(eig_min) < 1e-12
        vals = correlated_values_norm([(0.0, 1.0)] * n, corr)
        rebuilt = np.array(covariance_matrix(vals))
        assert np.allclose(rebuilt, corr, atol=1e-10)


def test_accept_perfectly_singular():
    # All variables perfectly correlated: eigenvalues are exactly 0
    corr = np.ones((4, 4))
    vals = correlated_values_norm([(float(i), 1.0) for i in range(4)], corr)
    rebuilt = np.array(covariance_matrix(vals))
    assert np.allclose(rebuilt, corr)


def test_accept_diag_roundoff_and_mild_asymmetry():
    corr = np.eye(3, dtype=float)
    corr[0, 0] = 1.0 + 1e-16
    vals = correlated_values_norm([(0, 1)] * 3, corr)
    assert np.allclose(np.array(covariance_matrix(vals)), np.eye(3))

    corr2 = np.eye(3)
    corr2[0, 1] = 1e-16  # asymmetry at round-off level
    vals2 = correlated_values_norm([(0, 1)] * 3, corr2)
    assert np.allclose(np.array(covariance_matrix(vals2)), np.eye(3), atol=1e-14)


# 3. Reconstructed covariance matches within relative 1e-9
def test_reconstruction_accuracy_full_rank():
    for n in (2, 3, 5, 8):
        A = rng.standard_normal((n, n))
        cov = A @ A.T + np.eye(n)  # strictly positive definite
        nom = rng.standard_normal(n)
        rebuilt, _ = rebuilt_cov(nom, cov)
        rel = np.abs(rebuilt - cov) / np.maximum(np.abs(cov), 1e-300)
        assert rel.max() < 1e-9, (n, rel.max())


def test_reconstruction_accuracy_singular():
    n, rank = 6, 3
    A = rng.standard_normal((n, rank))
    cov = A @ A.T
    rebuilt, _ = rebuilt_cov(np.zeros(n), cov)
    rel = np.abs(rebuilt - cov) / np.maximum(np.abs(cov), 1e-300)
    assert rel.max() < 1e-9, rel.max()


def test_reconstruction_with_correlation_form():
    x_std = np.array([0.1, 0.3, 0.5])
    corr = np.array([[1.0, 0.7, -0.2], [0.7, 1.0, 0.4], [-0.2, 0.4, 1.0]])
    vals = correlated_values_norm([(1.0, s) for s in x_std], corr)
    cov = corr * x_std * x_std[:, None]
    rebuilt = np.array(covariance_matrix(vals))
    rel = np.abs(rebuilt - cov) / np.maximum(np.abs(cov), 1e-300)
    assert rel.max() < 1e-9
    assert np.allclose([v.std_dev for v in vals], x_std)


# 4. Unit changes and variable ordering must not change feasibility
def test_scale_invariance():
    A = rng.standard_normal((5, 3))
    base_cov = A @ A.T
    for scales in [
        np.ones(5),
        np.logspace(-15, 15, 5),
        np.array([1e-100, 1e-50, 1.0, 1e50, 1e100]),
    ]:
        cov = base_cov * scales * scales[:, None]
        vals = correlated_values(np.zeros(5), cov)  # must not raise
        rebuilt = np.array(covariance_matrix(vals))
        # compare on the normalized correlation structure
        d = np.sqrt(np.diag(cov))
        norm = d.copy()
        norm[norm == 0] = 1
        corr_in = cov / norm / norm[:, None]
        d2 = np.sqrt(np.diag(rebuilt))
        n2 = d2.copy()
        n2[n2 == 0] = 1
        corr_out = rebuilt / n2 / n2[:, None]
        assert np.abs(corr_in - corr_out).max() < 1e-9


def test_permutation_invariance_feasibility():
    # Feasible matrix: feasible under every permutation
    A = rng.standard_normal((6, 3))
    cov = A @ A.T
    perm = rng.permutation(6)
    cov_p = cov[np.ix_(perm, perm)]
    v1 = correlated_values(np.zeros(6), cov)
    v2 = correlated_values(np.zeros(6), cov_p)
    c1 = np.array(covariance_matrix(v1))
    c2 = np.array(covariance_matrix(v2))
    # undo permutation
    inv = np.argsort(perm)
    assert np.allclose(c2[np.ix_(inv, inv)], c1, atol=1e-12)

    # Infeasible matrix: rejected under every permutation
    bad = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, 0.0], [0.9, 0.0, 1.0]])
    for p in [(0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)]:
        p = list(p)
        with pytest.raises(ValueError):
            correlated_values_norm([(0, 1)] * 3, bad[np.ix_(p, p)])


# 5. Zero-uncertainty measurements stay deterministic
def test_zero_variance_deterministic():
    cov = np.diag([0.0, 0.0, 10.0])
    nom = [1.0, 2.0, 3.0]
    vals = correlated_values(nom, cov)
    for v, n in zip(vals, nom):
        assert v.nominal_value == n
    assert vals[0].std_dev == 0.0
    assert vals[1].std_dev == 0.0
    assert vals[2].std_dev == pytest.approx(np.sqrt(10.0))
    assert np.allclose(np.array(covariance_matrix(vals)), cov)
    # A deterministic value combined with others stays fixed:
    combo = vals[0] + 2 * vals[2]
    assert combo.std_dev == pytest.approx(2 * np.sqrt(10.0))
    assert combo.nominal_value == pytest.approx(1 + 6)


def test_zero_std_norm_form_arbitrary_diagonal():
    # Docstring: diagonal of a zero-std row may be an arbitrary value
    for arbitrary_diag in (0.3, 5.0, -2.0):
        corr = [
            [arbitrary_diag, 0.0, 0.0],
            [0.0, 1.0, 0.5],
            [0.0, 0.5, 1.0],
        ]
        vals = correlated_values_norm(
            [(7.0, 0.0), (1.0, 1.0), (2.0, 2.0)], corr
        )
        assert vals[0].std_dev == 0.0
        assert vals[0].nominal_value == 7.0
        cov = np.array(covariance_matrix(vals))
        assert np.allclose(cov[0], 0.0)
        assert np.allclose(cov[:, 0], 0.0)


def test_zero_std_correlated_is_rejected():
    # A deterministic measurement cannot be correlated with anything
    corr = [[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="deterministic"):
        correlated_values_norm([(1, 0.0), (2, 1.0), (3, 1.0)], corr)


def test_all_zero_variance():
    cov = np.zeros((3, 3))
    vals = correlated_values([1.0, 2.0, 3.0], cov)
    assert all(v.std_dev == 0.0 for v in vals)
    assert np.allclose(np.array(covariance_matrix(vals)), 0.0)


def test_tags_preserved():
    corr = np.eye(3)
    vals = correlated_values_norm(
        [(0, 1)] * 3, corr, tags=["a", "b", "c"]
    )
    tags = set()
    for v in vals:
        tags.update(var.tag for var in v._derivatives)
    assert tags == {"a", "b", "c"}


def test_list_of_lists_input_works():
    cov = [[1.0, 0.5], [0.5, 2.0]]
    vals = correlated_values([0.0, 1.0], cov)
    rebuilt = np.array(covariance_matrix(vals))
    assert np.allclose(rebuilt, cov)


def test_mixed_zero_and_rank_deficient_reconstruction():
    # Zero-variance rows together with a singular non-deterministic block
    n_active, rank = 4, 2
    A = rng.standard_normal((n_active, rank))
    active_cov = A @ A.T
    cov = np.zeros((n_active + 2, n_active + 2))
    cov[:n_active, :n_active] = active_cov
    cov[-1, -1] = 7.0  # one independent, non-degenerate deterministic-free var
    nom = rng.standard_normal(cov.shape[0])
    vals = correlated_values(nom, cov)
    rebuilt = np.array(covariance_matrix(vals))
    assert vals[-2].std_dev == 0.0
    rel = np.abs(rebuilt - cov) / np.maximum(np.abs(cov), 1e-300)
    assert rel.max() < 1e-9


def test_input_matrices_are_not_mutated():
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    cov_copy = cov.copy()
    correlated_values([0.0, 1.0], cov)
    assert np.array_equal(cov, cov_copy)

    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    corr_copy = corr.copy()
    correlated_values_norm([(0.0, 1.0), (1.0, 2.0)], corr)
    assert np.array_equal(corr, corr_copy)
