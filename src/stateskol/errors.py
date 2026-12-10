"""Exceptions raised by the Stateskol data contract."""


class StateskolError(Exception):
    """Base class for every error Stateskol raises on purpose."""


class EmptyDataError(StateskolError, ValueError):
    """No present values remain, so the summary is undefined."""


class InvalidTypeError(StateskolError, TypeError):
    """An input is not an int or float (bool, str, Decimal, ... are rejected)."""


class InvalidValueError(StateskolError, ValueError):
    """An input has an accepted type but an unacceptable value (inf, abs(n) > 2**53)."""


class MissingDataError(StateskolError, ValueError):
    """A missing value was found while policy="strict"."""


class DomainError(StateskolError, ValueError):
    """An argument is outside its allowed range, such as p outside 0 to 1."""


class UnsupportedRuleError(StateskolError, ValueError):
    """A rule or method was asked for that this release does not ship."""


class DimensionMismatchError(StateskolError, ValueError):
    """Paired inputs x and y have different lengths."""


class ZeroVarianceError(StateskolError, ValueError):
    """A variable has zero variance, so correlation (or standardized moments) is undefined."""


class DegenerateBinError(StateskolError, ValueError):
    """Freedman-Diaconis gives bin width 0 because IQR == 0. Supply explicit bin edges."""


class InsufficientDataError(StateskolError, ValueError):
    """Too few observations for this statistic (skewness n>=3, kurtosis n>=4, covariance n>ddof)."""


class ParameterError(StateskolError, ValueError):
    """A distribution parameter is invalid."""


class SupportError(StateskolError, ValueError):
    """A value lies outside the support of the distribution."""
