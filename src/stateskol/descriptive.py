
from math import fsum, isinf, isnan
from numbers import Real


def _prepare_data(data, policy):
    """Validate and prepare numeric observations."""
    if policy not in ("drop", "strict"):
        raise ValueError("policy must be either 'drop' or 'strict'")

    try:
        values = iter(data)
    except TypeError:
        raise TypeError("data must be an iterable of numbers") from None

    cleaned = []

    for value in values:
        if value is None or (
            isinstance(value, float) and isnan(value)
        ):
            if policy == "strict":
                raise ValueError("Missing values are not allowed")
            continue

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("All observations must be real numbers")

        if isinstance(value, float) and isinf(value):
            raise ValueError("Infinite values are not allowed")

        cleaned.append(value)

    if not cleaned:
        raise ValueError("No valid numeric observations remain")

    return cleaned


def mean(data, *, policy="drop"):
    """
    Calculate the arithmetic mean of numeric observations.

    Parameters
    ----------
    data : iterable of real numbers
        Numeric observations.
    policy : {'drop', 'strict'}, default='drop'
        Whether to drop missing values or reject them.

    Returns
    -------
    float
        Arithmetic mean.

    Raises
    ------
    TypeError
        If data is not iterable or contains non-numeric values.
    ValueError
        If the policy is invalid, an infinite value is found,
        strict mode encounters missing data, or no valid
        observations remain.
    """
    values = _prepare_data(data, policy)
    return fsum(values) / len(values)


def median(data, *, policy="drop"):
    """
    Calculate the median of numeric observations.

    Parameters
    ----------
    data : iterable of real numbers
        Numeric observations.
    policy : {'drop', 'strict'}, default='drop'
        Whether to drop missing values or reject them.

    Returns
    -------
    number or float
        Middle observation, or average of the two middle
        observations.

    Raises
    ------
    TypeError
        If data is not iterable or contains non-numeric values.
    ValueError
        If the policy is invalid, an infinite value is found,
        strict mode encounters missing data, or no valid
        observations remain.
    """
    values = sorted(_prepare_data(data, policy))
    n = len(values)
    middle = n // 2

    if n % 2:
        return values[middle]

    return (values[middle - 1] + values[middle]) / 2


def mode(data, *, policy="drop"):
    """
    Return all observations with the highest frequency.

    Parameters
    ----------
    data : iterable of real numbers
        Numeric observations.
    policy : {'drop', 'strict'}, default='drop'
        Whether to drop missing values or reject them.

    Returns
    -------
    list
        All modes, sorted in ascending order.

    Raises
    ------
    TypeError
        If data is not iterable or contains non-numeric values.
    ValueError
        If the policy is invalid, an infinite value is found,
        strict mode encounters missing data, or no valid
        observations remain.
    """
    values = _prepare_data(data, policy)
    frequencies = {}

    for value in values:
        frequencies[value] = frequencies.get(value, 0) + 1

    highest_frequency = max(frequencies.values())

    return sorted(
        value
        for value, frequency in frequencies.items()
        if frequency == highest_frequency
    )
