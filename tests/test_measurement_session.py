"""
Tests for measurement-session cross-batch persistence.

A single measurement gives rise to two complementary readings whose common
error source cancels exactly in their sum.  When the readings are saved in
separate pickle batches and restored independently, ordinary pickle splits
the shared Variable identity and the cancellation is lost.  These tests
verify that :class:`uncertainties.MeasurementSession` keeps the common error
sources correlated across batches, keeps joint covariances identical to the
pre-save ones, isolates distinct sessions, and preserves the correlation
chain through further computation and re-persistence.
"""

import pickle

import pytest

import uncertainties
from uncertainties import (
    MeasurementSession,
    Session,
    covariance_matrix,
    measurement_session,
    ufloat,
)
from uncertainties.core import Variable

try:
    import numpy as np
except ImportError:  # NumPy is optional for the core package
    np = None


# The prompt's acceptance bound: the variance of the sum of the two
# complementary readings must not exceed one part in a trillion.
TRILLIONTH = 1e-12


def complementary_pair(session=None, nominal=10.0, std_dev=0.5, tag="measurement"):
    """
    Build a canonical pair of complementary readings derived from one
    measurement ``m``:

    * ``reading_a`` is the measurement itself (coefficient +1 on ``m``);
    * ``reading_b`` is its complement ``2*nominal - m`` (coefficient -1).

    Their sum is the exact constant ``2*nominal`` when the shared source
    identity is preserved.
    """
    own_session = session is None
    if own_session:
        session = MeasurementSession()
    measured = session.ufloat(nominal, std_dev, tag=tag)
    reading_a = measured
    reading_b = 2.0 * nominal - measured
    return session, measured, reading_a, reading_b


def assert_covariance_close(actual, expected, atol=1e-12):
    assert len(actual) == len(expected)
    for row_a, row_e in zip(actual, expected):
        assert len(row_a) == len(row_e)
        for value_a, value_e in zip(row_a, row_e):
            assert value_a == pytest.approx(value_e, rel=1e-12, abs=atol)


# ---------------------------------------------------------------------------
# Core requirement: separately saved / separately restored complementary
# readings keep their common error-source correlation.
# ---------------------------------------------------------------------------


def test_complementary_sum_variance_below_trillionth():
    session, measured, reading_a, reading_b = complementary_pair()

    # The cancellation is exact before persistence.
    assert (reading_a + reading_b).variance == 0.0

    # Two independent batches (the two readings are saved separately).
    batch_a = session.dumps(reading_a)
    batch_b = session.dumps(reading_b)
    assert isinstance(batch_a, bytes) and isinstance(batch_b, bytes)
    assert batch_a != batch_b

    restored_a = session.loads(batch_a)
    restored_b = session.loads(batch_b)

    total = restored_a + restored_b
    assert total.variance <= TRILLIONTH
    # Identity reconciliation makes the algebraic cancellation exact.
    assert total.variance == 0.0
    assert total.std_dev == 0.0
    assert total.nominal_value == pytest.approx(20.0)

    # Both restored readings reference the very same canonical source.
    vars_a = list(restored_a._derivatives)
    vars_b = list(restored_b._derivatives)
    assert vars_a[0] is vars_b[0] is measured


@pytest.mark.parametrize(
    "nominal,std_dev",
    [(1.0, 1e-3), (10.0, 0.5), (100.0, 1.0), (1e6, 1e3), (1e-6, 1e-9)],
)
def test_cancellation_holds_across_scales(nominal, std_dev):
    session, _, reading_a, reading_b = complementary_pair(
        nominal=nominal, std_dev=std_dev
    )
    ra = session.loads(session.dumps(reading_a))
    rb = session.loads(session.dumps(reading_b))
    assert (ra + rb).variance <= TRILLIONTH
    assert (ra + rb).variance == 0.0


def test_criterion_uses_variance_not_std_dev():
    # The bound is on the variance (square of the standard deviation).
    session, _, a, b = complementary_pair(std_dev=1.0)
    ra = session.loads(session.dumps(a))
    rb = session.loads(session.dumps(b))
    assert (ra + rb).variance == 0.0
    assert (ra + rb).std_dev == 0.0


# ---------------------------------------------------------------------------
# File-based batches (the realistic "save each reading to its own file" flow)
# ---------------------------------------------------------------------------


def test_separate_files_round_trip(tmp_path):
    session, measured, reading_a, reading_b = complementary_pair()
    path_a = tmp_path / "reading_a.pkl"
    path_b = tmp_path / "reading_b.pkl"

    session.save(reading_a, path_a)
    session.save(reading_b, path_b)
    assert path_a.exists() and path_b.exists()

    restored_a = session.load(path_a)
    restored_b = session.load(path_b)

    assert (restored_a + restored_b).variance == 0.0
    assert (
        list(restored_a._derivatives)[0] is list(restored_b._derivatives)[0] is measured
    )

    # file-like objects work too
    with open(path_a, "rb") as stream:
        again_a = session.load(stream)
    with open(path_b, "rb") as stream:
        again_b = session.load(stream)
    assert (again_a + again_b).variance == 0.0


def test_dumps_loads_are_pickle_compatible_streams():
    session, _, a, b = complementary_pair()
    import io

    buffer = io.BytesIO()
    session.dump(a, buffer)
    buffer.seek(0)
    restored_a = session.load(buffer)
    restored_b = session.loads(session.dumps(b))
    assert (restored_a + restored_b).variance == 0.0


# ---------------------------------------------------------------------------
# All other joint covariances are identical to before saving.
# ---------------------------------------------------------------------------


def test_full_joint_covariance_preserved_across_batches():
    session = MeasurementSession()
    common = session.ufloat(10.0, 0.5, tag="common")
    calibration = session.ufloat(2.0, 0.1, tag="calibration")
    independent = session.ufloat(7.0, 0.3, tag="independent")

    readings = [
        common,
        20.0 - common,
        common + calibration,
        common - calibration,
        3.0 * common + 0.5 * calibration,
        independent,
        umath_sin(common),
    ]

    cov_before = covariance_matrix(readings)

    # Every reading is persisted in its own batch.
    restored = [session.loads(session.dumps(reading)) for reading in readings]
    cov_after = covariance_matrix(restored)

    assert_covariance_close(cov_after, cov_before, atol=1e-12)
    # The shared-source structure is rebuilt identically.
    assert covariance_matrix([restored[0], restored[2], restored[4]]) == (
        covariance_matrix([readings[0], readings[2], readings[4]])
    )


def umath_sin(x):
    from uncertainties import umath

    return umath.sin(x)


def test_covariance_with_expressions_restored_from_mixed_batches():
    session = MeasurementSession()
    m = session.ufloat(5.0, 0.2, tag="m")
    n = session.ufloat(1.0, 0.05, tag="n")

    first = m + n
    second = m - n
    third = 2.0 * m + n

    # One batch per expression, restored in a different order than saved.
    batches = {
        name: session.dumps(expr)
        for name, expr in [("first", first), ("second", second), ("third", third)]
    }
    r_third = session.loads(batches["third"])
    r_first = session.loads(batches["first"])
    r_second = session.loads(batches["second"])

    before = covariance_matrix([first, second, third])
    after = covariance_matrix([r_first, r_second, r_third])
    assert_covariance_close(after, before, atol=1e-12)

    # The m/n correlations produce the expected exact linear dependencies:
    # first + second == 2*m (n cancels); first - second == 2*n (m cancels).
    assert (r_first + r_second - 2.0 * m).std_dev == pytest.approx(0.0, abs=1e-12)
    assert (r_first - r_second - 2.0 * n).std_dev == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Session isolation.
# ---------------------------------------------------------------------------


def test_distinct_sessions_are_independent():
    session_a = MeasurementSession(name="session-a")
    session_b = MeasurementSession(name="session-b")

    m_a = session_a.ufloat(10.0, 0.5, tag="measurement")
    m_b = session_b.ufloat(10.0, 0.5, tag="measurement")  # same values/tag

    a1, b1 = m_a, 20.0 - m_a
    a2, b2 = m_b, 20.0 - m_b

    ra1 = session_a.loads(session_a.dumps(a1))
    rb1 = session_a.loads(session_a.dumps(b1))
    ra2 = session_b.loads(session_b.dumps(a2))
    rb2 = session_b.loads(session_b.dumps(b2))

    # Each session keeps its own complementary cancellation.
    assert (ra1 + rb1).variance == 0.0
    assert (ra2 + rb2).variance == 0.0

    # The two sessions' sources are distinct objects and mutually
    # uncorrelated.
    assert m_a is not m_b
    cov = covariance_matrix([ra1, rb1, ra2, rb2])
    for i in (0, 1):
        for j in (2, 3):
            assert cov[i][j] == 0.0

    # And the covariance blocks match the independent reference.
    assert cov[0][0] == pytest.approx(0.25)
    assert cov[0][1] == pytest.approx(-0.25)
    assert cov[2][2] == pytest.approx(0.25)
    assert cov[2][3] == pytest.approx(-0.25)


def test_batches_from_one_session_loaded_in_another_stay_separate():
    session_a, m_a, a, b = complementary_pair()
    batch_a = session_a.dumps(a)
    batch_b = session_a.dumps(b)

    session_b = MeasurementSession()
    own = session_b.ufloat(10.0, 0.5, tag="other-measurement")

    foreign_a = session_b.loads(batch_a)
    foreign_b = session_b.loads(batch_b)

    # The two foreign batches still reconcile with each other (they originate
    # from the same measurement session).
    assert (foreign_a + foreign_b).variance == 0.0

    # But they do not share identity with session_b's own error source.
    cov = covariance_matrix([foreign_a, foreign_b, own])
    assert cov[0][2] == 0.0
    assert cov[1][2] == 0.0
    assert cov[2][2] == pytest.approx(0.25)


def test_default_session_ids_are_unique():
    assert MeasurementSession().session_id != MeasurementSession().session_id
    assert Session is MeasurementSession


def test_explicit_session_id_namespaces():
    first = MeasurementSession(session_id="lab-419")
    second = MeasurementSession(session_id="lab-419")
    other = MeasurementSession(session_id="lab-other")
    assert first.session_id == second.session_id == "lab-419"
    assert other.session_id != "lab-419"


# ---------------------------------------------------------------------------
# Continued computation and repeated persistence preserve the chain.
# ---------------------------------------------------------------------------


def test_restored_expressions_continue_and_repersist():
    session, measured, reading_a, reading_b = complementary_pair()

    restored_a = session.loads(session.dumps(reading_a))
    restored_b = session.loads(session.dumps(reading_b))

    # Compute new expressions from the restored readings.
    combined = restored_a + restored_b
    assert combined.variance == 0.0

    # Persist the derived aggregate in yet another batch and restore it.
    combined_batch = session.dumps(combined)
    restored_combined = session.loads(combined_batch)
    assert restored_combined.variance <= TRILLIONTH

    # Re-save the two restored readings as fresh separate batches and reload.
    again_a = session.loads(session.dumps(restored_a))
    again_b = session.loads(session.dumps(restored_b))
    assert (again_a + again_b).variance == 0.0

    # All generations resolve to the same canonical error source.
    total = again_a + again_b + restored_combined
    assert total.variance == 0.0

    # The original source's live standard deviation still drives the
    # reconciled graph (the session canonical object is shared).
    measured.std_dev = 0.7
    assert (again_a + again_b).variance == 0.0  # cancellation is insensitive
    assert restored_b.std_dev == pytest.approx(0.7)


def test_multiple_round_trips_preserve_correlation():
    session, _, a, b = complementary_pair(std_dev=0.3)
    current_a, current_b = a, b
    for _ in range(4):
        current_a = session.loads(session.dumps(current_a))
        current_b = session.loads(session.dumps(current_b))
        assert (current_a + current_b).variance <= TRILLIONTH
        assert covariance_matrix([current_a, current_b])[0][1] == pytest.approx(-0.09)


def test_fresh_session_object_same_id_rebuilds_relation():
    # Simulates restoring batches through a later session bound to the same
    # logical measurement session (e.g. a new stage of the same experiment).
    original = MeasurementSession(session_id="experiment-419")
    measured = original.ufloat(7.0, 0.3, tag="m")
    batch_a = original.dumps(measured)
    batch_b = original.dumps(14.0 - measured)

    later = MeasurementSession(session_id="experiment-419")
    ra = later.loads(batch_a)
    rb = later.loads(batch_b)

    assert ra.nominal_value == pytest.approx(7.0)
    assert ra.std_dev == pytest.approx(0.3)
    assert (ra + rb).variance <= TRILLIONTH
    assert (ra + rb).variance == 0.0

    # Re-persistence through the later session keeps the identity lineage.
    chain = later.loads(later.dumps(ra + rb))
    assert chain.variance == 0.0


# ---------------------------------------------------------------------------
# Pickle protocol coverage and container/array graphs.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4, 5])
def test_all_pickle_protocols(protocol):
    session = MeasurementSession(protocol=protocol)
    _, _, a, b = complementary_pair(session=session)
    ra = session.loads(session.dumps(a))
    rb = session.loads(session.dumps(b))
    assert (ra + rb).variance <= TRILLIONTH
    assert (ra + rb).variance == 0.0


def test_tuple_graph_batch():
    session, _, a, b = complementary_pair()
    # A single batch containing a tuple keeps the graph together; the session
    # registry still reconciles the shared source.
    restored = session.loads(session.dumps((a, b)))
    ra, rb = restored
    assert (ra + rb).variance == 0.0


@pytest.mark.skipif(np is None, reason="NumPy is not available")
def test_numpy_object_array_batches():
    session = MeasurementSession()
    measured = session.ufloat(4.0, 0.2, tag="m")
    array_a = np.array([measured, measured + 1.0], dtype=object)
    array_b = np.array([2.0 * measured, 5.0 - measured], dtype=object)

    restored_a = session.loads(session.dumps(array_a))
    restored_b = session.loads(session.dumps(array_b))

    # restored_a[0] is the shared measurement (nominal 4); restored_b[1] is
    # its complement 5 - m (nominal 1); their sum is the constant 5.
    total = restored_a[0] + restored_b[1]
    assert total.nominal_value == pytest.approx(5.0)
    assert total.variance == 0.0

    cov = covariance_matrix([restored_a[0], restored_b[1]])
    assert cov == [
        [pytest.approx(0.04), pytest.approx(-0.04)],
        [pytest.approx(-0.04), pytest.approx(0.04)],
    ]

    # Correlations inside the arrays are also preserved.
    assert (restored_a[1] - restored_a[0]).std_dev == pytest.approx(0.0)
    assert (restored_b[0] - 2.0 * restored_a[0]).std_dev == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Integration with the context-manager / module-level helper API and with
# plain pickle semantics.
# ---------------------------------------------------------------------------


def test_context_manager_and_module_helpers():
    assert uncertainties.current_session() is None

    with measurement_session() as session:
        assert isinstance(session, MeasurementSession)
        assert uncertainties.current_session() is session
        x = session.ufloat(1.0, 0.1, tag="x")
        y = 3.0 * x

        data = uncertainties.session.dumps(y)
        restored = uncertainties.session.loads(data)
        assert restored.std_dev == pytest.approx(0.3)
        assert list(restored._derivatives)[0] is x

        # Explicit session argument to the module helpers.
        data2 = uncertainties.session.dumps(y, session=session)
        assert uncertainties.session.loads(
            data2, session=session
        ).std_dev == pytest.approx(0.3)

    assert uncertainties.current_session() is None


def test_module_helpers_fall_back_to_plain_pickle_without_session():
    value = ufloat(1.0, 0.2)
    data = uncertainties.session.dumps(value)
    restored = uncertainties.session.loads(data)
    assert restored.nominal_value == 1.0
    assert restored.std_dev == pytest.approx(0.2)
    # Plain pickle creates a fresh copy (existing semantics).
    assert restored is not value


def test_plain_pickle_single_graph_correlation_unchanged():
    x = ufloat(2, 0.1)
    f = 2 * x
    f_unpickled, x_unpickled = pickle.loads(pickle.dumps((f, x)))
    assert f_unpickled - x_unpickled - x_unpickled == 0


def test_plain_pickle_separate_batches_remain_independent_without_session():
    # The session is opt-in: without a MeasurementSession, separate pickle
    # batches keep the historical (split-identity) behavior.  This test pins
    # the compatibility boundary so that the new mechanism does not alter
    # ordinary pickle semantics.
    measured = ufloat(10.0, 0.5)
    reading_a = measured
    reading_b = 20.0 - measured

    restored_a = pickle.loads(pickle.dumps(reading_a))
    restored_b = pickle.loads(pickle.dumps(reading_b))
    assert (restored_a + restored_b).variance > TRILLIONTH


def test_adopt_plain_variables_and_expressions():
    session = MeasurementSession()
    measured = ufloat(3.0, 0.1, tag="plain")
    session.adopt(measured)
    expression = measured + 1.0
    session.register(expression)  # alias

    ra = session.loads(session.dumps(measured))
    rb = session.loads(session.dumps(20.0 - measured))
    assert (ra + rb).variance == 0.0


class _TaggedVariable(Variable):
    """Variable subclass with an extra slotted attribute."""

    __slots__ = ("extra",)

    def __init__(self, *args, extra=None, **kwargs):
        super(_TaggedVariable, self).__init__(*args, **kwargs)
        self.extra = extra


def test_session_preserves_subclass_state_in_live_registry():
    session = MeasurementSession()
    tagged = _TaggedVariable(4.0, 0.2, tag="tagged", extra="payload")
    session.adopt(tagged)

    restored = session.loads(session.dumps(tagged))
    assert restored is tagged  # same-session resolution returns the canonical object
    assert isinstance(restored, _TaggedVariable)
    assert restored.extra == "payload"
    assert restored.tag == "tagged"


def test_session_reuse_for_multiple_measurement_groups():
    # One session can host several independent measurement groups; source
    # ids stay distinct, so groups never merge their error sources.
    session = MeasurementSession()

    m1 = session.ufloat(1.0, 0.1, tag="group-1")
    m2 = session.ufloat(2.0, 0.2, tag="group-2")

    g1_a, g1_b = m1, 2.0 - m1
    g2_a, g2_b = m2, 4.0 - m2

    r1a = session.loads(session.dumps(g1_a))
    r1b = session.loads(session.dumps(g1_b))
    r2a = session.loads(session.dumps(g2_a))
    r2b = session.loads(session.dumps(g2_b))

    assert (r1a + r1b).variance == 0.0
    assert (r2a + r2b).variance == 0.0

    cov = covariance_matrix([r1a, r1b, r2a, r2b])
    for i in (0, 1):
        for j in (2, 3):
            assert cov[i][j] == 0.0
    assert cov[2][3] == pytest.approx(-0.04)
