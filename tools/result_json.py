"""Serialise unavailable observables as JSON null without changing in-memory analysis."""
import math
from numbers import Real


def json_values(value):
    if isinstance(value, dict):
        return {k: json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(v) for v in value]
    return None if isinstance(value, Real) and not math.isfinite(value) else value
