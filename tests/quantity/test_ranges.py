import math
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from dirigo.quantity import (
    Angle,
    AngleRange,
    FloatRange,
    Frequency,
    FrequencyRange,
    IntRange,
    Length,
    LengthRange,
    SampleRate,
    SampleRateRange,
    Time,
    TimeRange,
    Voltage,
    VoltageRange,
)


# --- QuantityRange --------------------------------------------------------------------
def test_endpoints_are_normalized_to_the_range_quantity_type() -> None:
    limits = VoltageRange(-5, "5000 mV")

    assert type(limits.min) is Voltage
    assert type(limits.max) is Voltage
    assert limits.min == Voltage("-5 V")
    assert limits.max == Voltage("5 V")
    assert limits.base_unit == "V"
    assert limits.span == Voltage("10 V")
    assert limits == VoltageRange(Voltage(-5), Voltage(5))


def test_all_concrete_range_types_preserve_quantity_types() -> None:
    cases = [
        (AngleRange("-90 deg", "90 deg"), Angle, math.pi),
        (VoltageRange("-5 V", "5 V"), Voltage, 10.0),
        (LengthRange("0 um", "1 mm"), Length, 0.001),
        (TimeRange("0 ms", "2 s"), Time, 2.0),
        (FrequencyRange("1 kHz", "2 kHz"), Frequency, 1000.0),
        (
            SampleRateRange("1 kS/s", "2 MS/s"),
            SampleRate,
            1_999_000.0,
        ),
    ]

    for limits, quantity_type, span in cases:
        assert type(limits.min) is quantity_type
        assert type(limits.max) is quantity_type
        assert type(limits.span) is quantity_type
        assert math.isclose(float(limits.span), span)


def test_symmetric_ranges_reuse_quantity_parsing() -> None:
    for text in ("±5 V", " ± 5V ", "±5e-3 kV", "±+5 V"):
        assert VoltageRange(text) == VoltageRange(-5, 5)

    for text in ("±2 us", "±2 μs", "±2 µs"):
        assert TimeRange(text) == TimeRange("-2 us", "2 us")

    assert AngleRange("±90 deg") == AngleRange("-90 deg", "90 deg")


@pytest.mark.parametrize(
    ("arg", "message"),
    [
        ("5 V", "two endpoints"),
        ("±", "Invalid quantity"),
        ("±0 V", "min must be less than max"),
        ("±-5 V", "min must be less than max"),
        ("±5 s", "Invalid unit"),
        ("±5 bananas", "Invalid unit"),
        (5, "two endpoints"),
    ],
)
def test_invalid_symmetric_ranges_are_rejected(arg: str | float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VoltageRange(arg)


def test_endpoints_must_be_strictly_increasing() -> None:
    for lower, upper in (
        (1, 1),
        (2, 1),
        (math.nan, 1),
        (0, math.nan),
    ):
        with pytest.raises(ValueError, match="min must be less than max"):
            VoltageRange(lower, upper)


def test_endpoint_quantities_must_have_compatible_dimensions() -> None:
    with pytest.raises(TypeError):
        VoltageRange(Time(-1), Voltage(1))

    with pytest.raises(TypeError):
        VoltageRange(Voltage(-1), Time(1))


def test_membership_includes_endpoints() -> None:
    limits = VoltageRange("±5 V")

    assert Voltage("-5 V") in limits
    assert Voltage("250 mV") in limits
    assert Voltage("5 V") in limits
    assert Voltage("-6 V") not in limits
    assert Voltage("6 V") not in limits


def test_membership_requires_a_compatible_quantity() -> None:
    limits = VoltageRange("±5 V")

    with pytest.raises(TypeError):
        assert Time(1) in limits

    for invalid in (1, "1 V", object(), False, True):
        with pytest.raises(TypeError):
            assert cast(Voltage, invalid) in limits


def test_dimensionally_equivalent_quantities_are_accepted() -> None:
    limits = FrequencyRange(
        SampleRate("1 kS/s"),
        SampleRate("2 kS/s"),
    )

    assert type(limits.min) is Frequency
    assert type(limits.max) is Frequency
    assert SampleRate("1.5 kS/s") in limits


def test_span_calculation_preserves_precision() -> None:
    limits = VoltageRange("1.234567891 V", "2.345678912 V")

    assert math.isclose(
        float(limits.span),
        2.345678912 - 1.234567891,
        rel_tol=1e-15,
    )


def test_equality_and_hashing_use_range_type_and_normalized_endpoints() -> None:
    first = VoltageRange("-5 V", "5 V")
    second = VoltageRange("-5000 mV", "5000 mV")

    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    assert first != VoltageRange(-4, 5)
    assert first != object()
    assert FrequencyRange(1, 2) != SampleRateRange(1, 2)


def test_ranges_are_immutable() -> None:
    limits = VoltageRange("±5 V")

    for name in ("min", "max", "_min", "_max", "range", "unit"):
        with pytest.raises(FrozenInstanceError):
            setattr(limits, name, Voltage(0))

    with pytest.raises(FrozenInstanceError):
        delattr(limits, "_min")


def test_display_and_angle_convenience_properties() -> None:
    limits = VoltageRange("±5 V")

    assert str(limits) == "-5 V to 5 V"
    assert repr(limits) == "VoltageRange(Voltage('-5 V'), Voltage('5 V'))"

    angles = AngleRange("±90 deg")

    assert math.isclose(angles.min_degrees, -90.0)
    assert math.isclose(angles.max_degrees, 90.0)


# --- IntRange -------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("minimum", "maximum", "expected_count"),
    [
        (0, 1, 2),
        (1, 5, 5),
        (-5, -2, 4),
        (-256, 255, 512),
    ],
)
def test_range_counts_inclusive_integers(
    minimum: int,
    maximum: int,
    expected_count: int,
) -> None:
    bounds = IntRange(minimum, maximum)

    assert bounds.min == minimum
    assert bounds.max == maximum
    assert bounds.count == expected_count


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (1.0, 3),
        (1, 3.0),
        ("1", 3),
        (1, "3"),
        (None, 3),
        (1, None),
    ],
)
def test_noninteger_endpoints_are_rejected(
    minimum: object,
    maximum: object,
) -> None:
    with pytest.raises(TypeError, match="endpoints must be integers"):
        IntRange(minimum, maximum)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (False, 1),
        (True, 1),
        (0, False),
        (0, True),
        (False, True),
        (True, False),
    ],
)
def test_boolean_endpoints_are_rejected(
    minimum: int,
    maximum: int,
) -> None:
    with pytest.raises(TypeError, match="endpoints must be integers"):
        IntRange(minimum, maximum)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (0, 0),
        (4, 4),
        (-4, -4),
        (1, 0),
        (0, -1),
        (-2, -3),
    ],
)
def test_intrange_endpoints_must_be_strictly_increasing(
    minimum: int,
    maximum: int,
) -> None:
    with pytest.raises(ValueError, match="max must be greater than min"):
        IntRange(minimum, maximum)


@pytest.mark.parametrize(
    ("minimum", "maximum", "value", "expected"),
    [
        (-2, 2, -3, False),
        (-2, 2, -2, True),
        (-2, 2, 0, True),
        (-2, 2, 2, True),
        (-2, 2, 3, False),
        (4, 5, 3, False),
        (4, 5, 4, True),
        (4, 5, 5, True),
        (4, 5, 6, False),
    ],
)
def test_membership_includes_both_endpoints(
    minimum: int,
    maximum: int,
    value: int,
    expected: bool,
) -> None:
    bounds = IntRange(minimum, maximum)

    assert (value in bounds) is expected


@pytest.mark.parametrize("endpoint", ["min", "max"])
def test_endpoints_are_immutable(endpoint: str) -> None:
    bounds = IntRange(2, 5)

    with pytest.raises(FrozenInstanceError):
        setattr(bounds, endpoint, 0)

    assert bounds.min == 2
    assert bounds.max == 5


@pytest.mark.parametrize("value", ["1", object(), True, False])
def test_membership_rejects_nonintegers_and_bools(value: int) -> None:
    bounds = IntRange(2, 6)

    with pytest.raises(TypeError, match="membership requires an integer"):
        assert value in bounds


# --- FloatRange -----------------------------------------------------------------------
def test_float_range_stores_float_endpoints_and_reports_span() -> None:
    bounds = FloatRange(-1, 2)

    assert type(bounds.min) is float
    assert type(bounds.max) is float
    assert bounds.min == -1.0
    assert bounds.max == 2.0
    assert bounds.span == 3.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.25, False),
        (0, True),
        (0.5, True),
        (1, True),
        (1.25, False),
        (math.nan, False),
    ],
)
def test_float_range_membership_is_inclusive(
    value: float, expected: bool
) -> None:
    bounds = FloatRange(0.0, 1.0)

    assert (value in bounds) is expected


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (1.0, 1.0),
        (2.0, 1.0),
        (math.nan, 1.0),
        (0.0, math.nan),
    ],
)
def test_float_range_requires_strictly_increasing_endpoints(
    minimum: float, maximum: float
) -> None:
    with pytest.raises(ValueError, match="min must be less than max"):
        FloatRange(minimum, maximum)


@pytest.mark.parametrize("invalid", [False, "0.5", object(), Voltage("0.5 V")])
def test_float_range_rejects_unsupported_values(invalid: object) -> None:
    value = cast(float, invalid)

    with pytest.raises(TypeError):
        FloatRange(value, 1.0)

    with pytest.raises(TypeError):
        FloatRange(0.0, value)

    bounds = FloatRange(0.0, 1.0)
    with pytest.raises(TypeError):
        _ = value in bounds


def test_float_range_accepts_ordered_infinite_endpoints() -> None:
    bounds = FloatRange(-math.inf, math.inf)

    assert -math.inf in bounds
    assert math.inf in bounds
    assert bounds.span == math.inf


@pytest.mark.parametrize("endpoint", ["min", "max"])
def test_float_range_endpoints_are_immutable(endpoint: str) -> None:
    bounds = FloatRange(0.0, 1.0)

    with pytest.raises(FrozenInstanceError):
        setattr(bounds, endpoint, 0.5)
