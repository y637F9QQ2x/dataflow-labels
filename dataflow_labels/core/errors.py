"""Exceptions raised on purpose by the core package.

Every error the core raises for bad input derives from :class:`DataflowError`,
which is itself a :class:`ValueError`, so callers need one ``except`` clause.
Malformed input never surfaces as ``IndexError``, ``KeyError``, ``TypeError``,
``struct.error``, ``RecursionError`` or ``MemoryError``.
"""

from __future__ import annotations

__all__ = ["DataflowError", "ModelError", "NewerFormatError", "ParseError"]


class DataflowError(ValueError):
    """Base class of every error the core package raises for bad input."""


class ModelError(DataflowError):
    """A model object or an engine input is malformed."""


class ParseError(DataflowError):
    """A serialized document (rules, alerts, snapshot, pattern) is malformed.

    ``path`` locates the problem: ``$.sinks[2].params`` inside a JSON document,
    ``@17`` for a byte offset.
    """

    def __init__(self, message: str, path: str = "") -> None:
        self.message = str(message)
        self.path = str(path)
        super().__init__(f"{self.path}: {self.message}" if self.path else self.message)


class NewerFormatError(ParseError):
    """A stored document was written by a newer version of Dataflow Labels (a format version this one does not know).

    It is well-formed as far as this version can tell, so callers keep it
    instead of treating it as corrupt.
    """
