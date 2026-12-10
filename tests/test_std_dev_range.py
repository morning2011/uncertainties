import math
from decimal import Decimal, localcontext

import pytest

from uncertainties import ufloat


def decimal_norm(values):
    """
    High precision reference for the Euclidean norm of ``values``.
    """
    with localcontext() as context:
        context.prec = 90
        squared_sum = sum(Decimal.from_float(value) ** 2 for value in values)
        return float(squared_sum.sqrt())


@pytest.mark.parametrize(
    "scale", [1e-180, 1e-160, 1e-100, 1e-20, 1, 1e20, 1e100, 1e160, 1e180]
)
def test_std_dev_preserves_finite_component_norm(scale):
    """
    The standard deviation of an expression is a norm of its error
    components. Squaring those components must not underflow or
    overflow when the norm itself is representable.
    """
    x = ufloat(scale, scale * 0.01)
    y = ufloat(2 * scale, scale * 0.02)

    result = x + y
    expected = decimal_norm([scale * 0.01, scale * 0.02])

    # The norm is representable at these scales, so it must be accurate
    # to far better than 1e-10 (relative):
    assert result.std_dev == pytest.approx(expected, rel=1e-14, abs=0)

    # Shared variables still cancel or add coherently:
    assert (2 * x - x).std_dev == x.std_dev
    assert (x - x).std_dev == 0.0

    # Nominal values do not depend on the error propagation:
    assert result.nominal_value == 3 * scale


@pytest.mark.parametrize("scale", [1e-180, 1e-160, 1e-100, 1, 1e100, 1e160, 1e180])
def test_std_dev_scale_conversion(scale):
    """
    Rescaling an expression by a unit factor and rescaling the
    standard deviation back must not lose relative accuracy.
    """
    x = ufloat(1e5, scale)
    scaled = 1e-9 * x
    restored = 1e9 * scaled

    assert restored.nominal_value == x.nominal_value
    assert restored.std_dev == pytest.approx(x.std_dev, rel=1e-15, abs=0)


@pytest.mark.parametrize("scale", [1e-180, 1e-160, 1, 1e160, 1e180])
def test_std_dev_reflects_updated_source(scale):
    """
    The uncertainty of an already built expression follows later changes
    to the standard deviation of the variable it depends on.
    """
    x = ufloat(3, scale)
    expr = x + 2 * x

    assert expr.std_dev == pytest.approx(3 * scale, rel=1e-15, abs=0)
    x.std_dev = 2 * scale
    assert expr.std_dev == pytest.approx(6 * scale, rel=1e-15, abs=0)
    assert expr.nominal_value == 9


@pytest.mark.parametrize(
    "errors",
    [
        (math.inf,),
        (math.nan,),
        (math.inf, math.nan),
        (math.inf, 1e-180),
        (math.nan, 1e180),
    ],
)
def test_std_dev_preserves_nonfinite_propagation(errors):
    """
    Infinite and unknown uncertainties keep propagating, including when
    they are mixed with finite ones or with each other.
    """
    value = sum(ufloat(1, error) for error in errors)
    if any(math.isnan(error) for error in errors):
        assert math.isnan(value.std_dev)
    else:
        assert value.std_dev == math.inf
