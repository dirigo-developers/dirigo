import math
from dataclasses import dataclass
from typing import ClassVar, cast

from ._quantities import (
    Angle,
    Frequency,
    Length,
    Power,
    Quantity,
    SampleRate,
    Time,
    Voltage,
)


@dataclass(frozen=True, init=False, repr=False)
class QuantityRange[T: Quantity]:
    """An immutable quantity interval with inclusive endpoints and min < max.

    Use concrete subclasses such as VoltageRange or LengthRange.
    Subclasses select their endpoint quantity type through QUANTITY_TYPE;
    the generic type parameter alone does not select it at runtime.

    Args:
        min: The lower endpoint, or a symmetric range string such as
            "±5 V" when max is omitted. Numeric endpoints use base units;
            string endpoints use the selected quantity type's parser.
        max: The upper endpoint. Omit only when min supplies a symmetric
            range string with a strictly positive magnitude.

    Attributes:
        QUANTITY_TYPE: The concrete quantity class used to construct both
            endpoints. Subclasses should match this to their generic
            endpoint type.

    Raises:
        TypeError: If an endpoint has an unsupported type or incompatible
            dimensions.
        ValueError: If endpoint parsing fails, the symmetric form is
            invalid, or the lower endpoint is not strictly below the upper.

    Notes:
        Membership uses value in limits and includes both endpoints.
        The value must be a Quantity with compatible dimensions; it is
        not automatically converted from a string or plain number.

    Examples:
        >>> limits = VoltageRange("±5 V")
        >>> Voltage("-5 V") in limits
        True
        >>> Voltage("6 V") in limits
        False
        >>> limits.span
        Voltage('10 V')
    """

    _min: T
    _max: T

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Quantity

    def __init__(
        self,
        min: str | float,
        max: str | float | None = None,
    ) -> None:
        """Construct ordered endpoints using the QuantityRange input rules."""

        quantity_type = self.QUANTITY_TYPE

        if max is None:
            if not isinstance(min, str) or not min.strip().startswith("±"):
                raise ValueError("Provide two endpoints or a symmetric ± quantity.")

            upper = cast(
                T,
                quantity_type(min.strip()[1:].strip()),
            )
            lower = -upper

        else:
            lower = cast(T, quantity_type(min))
            upper = cast(T, quantity_type(max))

        if not lower < upper:
            raise ValueError("Range min must be less than max.")

        object.__setattr__(self, "_min", lower)
        object.__setattr__(self, "_max", upper)

    @property
    def min(self) -> T:
        """The inclusive lower endpoint as the selected quantity type."""

        return self._min

    @property
    def max(self) -> T:
        """The inclusive upper endpoint as the selected quantity type."""

        return self._max

    @property
    def base_unit(self) -> str:
        """The base-unit label shared by both endpoints."""

        return self._min.base_unit

    @property
    def span(self) -> T:
        """The difference max - min, preserving the endpoint quantity type."""

        return self._max - self._min

    def __contains__(self, value: Quantity) -> bool:
        """Return whether a quantity lies between the inclusive endpoints.

        Args:
            value: A Quantity with dimensions compatible with the endpoints.
                Its concrete type need not match the endpoint type.

        Raises:
            TypeError: If value is not a Quantity or has incompatible
                dimensions.
        """

        if not isinstance(value, Quantity) or isinstance(value, bool):
            raise TypeError("Range membership requires a Quantity.")

        return self._min <= value <= self._max

    def __str__(self) -> str:
        """Format both endpoints with automatic units and a 'to' separator."""

        return f"{self._min} to {self._max}"

    def __repr__(self) -> str:
        """Return the concrete range class with both endpoint representations."""

        return f"{type(self).__name__}({self._min!r}, {self._max!r})"


@dataclass(frozen=True, init=False, repr=False)
class VoltageRange(QuantityRange[Voltage]):
    """An immutable inclusive voltage interval with Voltage endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Voltage


@dataclass(frozen=True, init=False, repr=False)
class PowerRange(QuantityRange[Power]):
    """An immutable inclusive power interval with Power endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Power

@dataclass(frozen=True, init=False, repr=False)
class AngleRange(QuantityRange[Angle]):
    """An immutable inclusive angle interval with Angle endpoints.

    Membership uses ordinary numerical ordering; angles are not wrapped
    modulo a full turn.
    """

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Angle

    @property
    def min_degrees(self) -> float:
        """The inclusive lower endpoint in degrees as a plain float."""

        return math.degrees(float(self.min))

    @property
    def max_degrees(self) -> float:
        """The inclusive upper endpoint in degrees as a plain float."""

        return math.degrees(float(self.max))


@dataclass(frozen=True, init=False, repr=False)
class LengthRange(QuantityRange[Length]):
    """An immutable inclusive length interval with Length endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Length


@dataclass(frozen=True, init=False, repr=False)
class TimeRange(QuantityRange[Time]):
    """An immutable inclusive time interval with Time endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Time


@dataclass(frozen=True, init=False, repr=False)
class FrequencyRange(QuantityRange[Frequency]):
    """An immutable inclusive frequency interval with Frequency endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = Frequency


@dataclass(frozen=True, init=False, repr=False)
class SampleRateRange(QuantityRange[SampleRate]):
    """An immutable inclusive sampling-rate interval with SampleRate endpoints."""

    QUANTITY_TYPE: ClassVar[type[Quantity]] = SampleRate


@dataclass(frozen=True, slots=True)
class IntRange:
    """Immutable inclusive integer bounds with min strictly less than max.

    Args:
        min: The inclusive lower integer bound.
        max: The inclusive upper integer bound.

    Raises:
        TypeError: If either bound is not an int or is a bool.
        ValueError: If min is greater than or equal to max. Singleton
            ranges are not allowed.

    Examples:
        >>> bounds = IntRange(0, 255)
        >>> bounds.count
        256
        >>> 255 in bounds
        True
        >>> 256 in bounds
        False
    """

    min: int
    max: int

    def __post_init__(self) -> None:
        """Validate integer endpoint types and strictly increasing bounds."""

        if (
            not isinstance(self.min, int)
            or not isinstance(self.max, int)
            or isinstance(self.min, bool)
            or isinstance(self.max, bool)
        ):
            raise TypeError("Integer range endpoints must be integers.")

        if self.min >= self.max:
            raise ValueError("Range max must be greater than min.")

    @property
    def count(self) -> int:
        """The number of included integers, max - min + 1."""

        return self.max - self.min + 1

    def __contains__(self, value: int) -> bool:
        """Check inclusive membership, rejecting non-integers and booleans."""

        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("Integer range membership requires an integer.")

        return self.min <= value <= self.max


@dataclass(frozen=True, slots=True)
class FloatRange:
    """Inclusive bounds for plain numeric values, stored as floats."""

    min: float
    max: float

    def __post_init__(self) -> None:
        minimum = self._as_float(self.min)
        maximum = self._as_float(self.max)

        if not minimum < maximum:
            raise ValueError("Range min must be less than max.")

        object.__setattr__(self, "min", minimum)
        object.__setattr__(self, "max", maximum)

    @property
    def span(self) -> float:
        """Return the difference between the upper and lower bounds."""
        return self.max - self.min

    def __contains__(self, value: float) -> bool:
        """Return whether a plain numeric value lies within the bounds."""
        return self.min <= self._as_float(value) <= self.max

    @staticmethod
    def _as_float(value: object) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, (bool, Quantity)):
            raise TypeError("FloatRange requires an integer or float scalar.")
        return float(value)
