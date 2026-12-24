"""Field checks that the observation models share."""

import math

COORDINATES_PER_POINT = 2
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def check_int(name: str, value: object, minimum: int, maximum: int) -> None:
    """Require an int in an inclusive range.

    Raises:
        TypeError: The value is not an int.
        ValueError: The value is out of range.
    """
    # An exact type check rejects bool, which is a subclass of int.
    if type(value) is not int:
        msg = f"{name} must be an int, not {type(value).__name__}"
        raise TypeError(msg)
    if not minimum <= value <= maximum:
        msg = f"{name} must be from {minimum} to {maximum}, got {value}"
        raise ValueError(msg)


def check_finite(name: str, value: object) -> None:
    """Require a finite float or int.

    Raises:
        TypeError: The value is not a float or an int.
        ValueError: The value is not finite.
    """
    if type(value) is not float and type(value) is not int:
        msg = f"{name} must be a number, not {type(value).__name__}"
        raise TypeError(msg)
    if not math.isfinite(value):
        msg = f"{name} must be finite, got {value}"
        raise ValueError(msg)


def check_finite_pair(name: str, value: object) -> None:
    """Require an immutable (x, y) tuple of finite numbers.

    Raises:
        TypeError: The value is not a tuple, or a component is not a float or an int.
        ValueError: The tuple is not a pair, or a component is not finite.
    """
    if type(value) is not tuple:
        msg = f"{name} must be a tuple, not {type(value).__name__}"
        raise TypeError(msg)
    if len(value) != COORDINATES_PER_POINT:
        msg = f"{name} must be an (x, y) pair, got {len(value)} values"
        raise ValueError(msg)
    for component in value:
        check_finite(name, component)
