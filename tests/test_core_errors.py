"""The core's exception hierarchy (core/errors.py)."""

from __future__ import annotations

import pytest

from dataflow_labels.core.errors import DataflowError, ModelError, NewerFormatError, ParseError


def test_every_core_error_is_a_value_error():
    for kind in (DataflowError, ModelError, ParseError, NewerFormatError):
        assert issubclass(kind, ValueError) and issubclass(kind, DataflowError)
    assert issubclass(NewerFormatError, ParseError) and not issubclass(ModelError, ParseError)


def test_parse_errors_name_their_location():
    error = ParseError("missing key 'labels'", "$.rules[2]")
    assert error.message == "missing key 'labels'" and error.path == "$.rules[2]"
    assert str(error) == "$.rules[2]: missing key 'labels'"
    plain = ParseError("not JSON")
    assert plain.path == "" and str(plain) == "not JSON"
    assert str(ParseError(5, 7)) == "7: 5"  # message and path are kept as text


def test_a_newer_format_is_a_parse_error_with_a_location():
    error = NewerFormatError("written by a newer version", "$.version")
    assert error.path == "$.version" and str(error) == "$.version: written by a newer version"
    with pytest.raises(ParseError):
        raise error
    with pytest.raises(DataflowError):
        raise ModelError("bad model")
