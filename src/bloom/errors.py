class EvalError(Exception):
    """Base evaluation error."""


class NoResponseError(EvalError):
    """Raised when assistant output is missing."""


class ParseError(EvalError):
    """Raised when output cannot be parsed into target structure."""
