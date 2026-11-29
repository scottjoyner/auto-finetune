"""Hermetic tests for the pure helpers in src.flags.

Every input here is an in-memory string or an in-memory iterator of strings.
No filesystem, network, DB, GPU, subprocess, environment variable, clock, or
process-wide RNG is touched, so these tests are deterministic and safe to run
offline in any order. This file complements tests/test_flags.py: that file
covers the happy path plus repo-wide source guards, while this one pins the
edge cases and the exact (value, error) contract of the four pure helpers.
"""
from __future__ import annotations

import pytest

from src import flags as F

# --------------------------------------------------------------------------- #
# _type_name -- human-readable coercer names in error messages
# --------------------------------------------------------------------------- #

def test_type_name_special_cases():
    assert F._type_name(int) == "an integer"
    assert F._type_name(float) == "a number"


def test_type_name_falls_back_to_coercer_dunder_name():
    def parse_port(raw):
        return int(raw)

    assert F._type_name(parse_port) == "parse_port"
    assert F._type_name(str) == "str"


def test_custom_coercer_name_reaches_the_error_message():
    def hex_port(raw):
        return int(raw, 16)

    assert F.parse_number(["--port=zz"], "--port", cast=hex_port) == (
        None, "--port must be hex_port, got 'zz'",
    )


# --------------------------------------------------------------------------- #
# flag_value -- raw text extraction
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("argv, expected", [
    ([], None),
    (["cli", "--other=1", "--nope"], None),
    (["--n=7"], "7"),
    (["--n="], ""),
    (["--n=a=b"], "a=b"),
    (["--n=a=b=c"], "a=b=c"),
    (["--n= 7 "], " 7 "),
    (["--n=é中"], "é中"),
])
def test_flag_value_returns_raw_text_verbatim(argv, expected):
    assert F.flag_value(argv, "--n") == expected


def test_flag_value_first_occurrence_wins():
    assert F.flag_value(["--n=1", "--n=2", "--n=3"], "--n") == "1"


def test_flag_value_requires_the_exact_name_prefix():
    # startswith(name + "=") is literal: no abbreviations, no case folding,
    # no space-separated form, and no matching a longer flag name.
    assert F.flag_value(["--n2=7"], "--n") is None
    assert F.flag_value(["--n-other=7"], "--n") is None
    assert F.flag_value(["--N=7"], "--n") is None
    assert F.flag_value(["--n", "7"], "--n") is None
    assert F.flag_value(["n=7"], "--n") is None


def test_flag_value_accepts_a_name_without_dashes():
    # The helper is a raw prefix scanner; the caller supplies the full name.
    assert F.flag_value(["n=7"], "n") == "7"


def test_flag_value_treats_the_name_as_literal_text_not_a_pattern():
    assert F.parse_number(["--n[0]=7"], "--n[0]") == (7, None)
    assert F.parse_number(["--n0=7"], "--n[0]") == (None, None)


def test_flag_value_consumes_a_one_shot_iterable():
    argv = (arg for arg in ["--x=1", "--n=2", "--n=3"])
    assert F.flag_value(argv, "--n") == "2"


def test_flag_value_does_not_mutate_argv():
    argv = ["--n=1", "--n=2"]
    snapshot = list(argv)
    assert F.flag_value(argv, "--n") == "1"
    assert argv == snapshot


# --------------------------------------------------------------------------- #
# parse_number -- coercion and validation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("argv", [
    [],
    ["cli"],
    ["--other=1", "--nope"],
    iter(["--other=4"]),  # a generator whose values belong to another name
])
def test_parse_number_absent_flag_is_neutral(argv):
    assert F.parse_number(argv, "--bits") == (None, None)


@pytest.mark.parametrize("raw, cast, expected", [
    ("4", int, 4),
    ("-5", int, -5),
    ("+6", int, 6),
    (" 007 ", int, 7),   # int() tolerates surrounding whitespace/leading zeros
    ("0", int, 0),
    ("0.42", float, 0.42),
    ("-2.5e2", float, -250.0),
    (" 1.5 ", float, 1.5),
])
def test_parse_number_valid_coercion(raw, cast, expected):
    assert F.parse_number([f"--n={raw}"], "--n", cast=cast) == (expected, None)


@pytest.mark.parametrize("raw", [
    "", "  ", "abc", "1.2.3", "None", "0x10", "NaN", "é",
])
def test_parse_number_bad_input_returns_error_instead_of_raising(raw):
    assert F.parse_number([f"--bits={raw}"], "--bits") == (
        None, f"--bits must be an integer, got {raw!r}",
    )


def test_parse_number_float_bad_input_says_number():
    assert F.parse_number(["--loss=abc"], "--loss", cast=float) == (
        None, "--loss must be a number, got 'abc'",
    )


def test_parse_number_catches_typeerror_from_a_custom_coercer():
    def explode(raw):
        raise TypeError("cannot coerce")

    assert F.parse_number(["--n=1"], "--n", cast=explode) == (
        None, "--n must be explode, got '1'",
    )


@pytest.mark.parametrize("choices", [(2, 3, 4, 8), {2, 3, 4, 8}])
def test_parse_number_choices_accept_tuple_and_set(choices):
    assert F.parse_number(["--bits=8"], "--bits", choices=choices) == (8, None)
    assert F.parse_number(["--bits=7"], "--bits", choices=choices) == (
        None, "--bits must be one of [2, 3, 4, 8], got 7",
    )


def test_parse_number_choices_compare_the_coerced_value():
    # "02" is not a member as text, but the coerced int 2 is a member.
    assert F.parse_number(["--n=02"], "--n", choices=(2,)) == (2, None)
    # The reverse also holds: text "2" in choices=(str) fails for int cast.
    assert F.parse_number(["--n=2"], "--n", choices=("2",)) == (
        None, "--n must be one of ['2'], got 2",
    )


def test_parse_number_bounds_are_inclusive():
    assert F.parse_number(["--n=1"], "--n", minimum=1, maximum=3) == (1, None)
    assert F.parse_number(["--n=3"], "--n", minimum=1, maximum=3) == (3, None)
    assert F.parse_number(["--n=0"], "--n", minimum=1) == (
        None, "--n must be >= 1, got 0",
    )
    assert F.parse_number(["--n=4"], "--n", maximum=3) == (
        None, "--n must be <= 3, got 4",
    )


def test_parse_number_bounds_compare_the_coerced_value():
    assert F.parse_number(["--n=1.5"], "--n", cast=float, minimum=1) == (1.5, None)
    assert F.parse_number(["--n=0.5"], "--n", cast=float, minimum=1) == (
        None, "--n must be >= 1, got 0.5",
    )


def test_parse_number_choices_are_reported_before_bounds():
    # An out-of-set value must not be explained with an irrelevant bound.
    _, err = F.parse_number(
        ["--n=-5"], "--n", cast=int, choices=(0, 1), minimum=0, maximum=10,
    )
    assert err == "--n must be one of [0, 1], got -5"


def test_parse_number_a_choice_can_still_fail_a_bound():
    _, err = F.parse_number(["--n=2"], "--n", choices=(1, 2), maximum=1)
    assert err == "--n must be <= 1, got 2"


def test_parse_number_first_duplicate_wins_even_when_it_is_invalid():
    assert F.parse_number(["--n=abc", "--n=7"], "--n") == (
        None, "--n must be an integer, got 'abc'",
    )


@pytest.mark.parametrize("argv, kwargs, present", [
    ([], {}, False),
    (["cli", "--other=1"], {}, False),
    (["--n=7"], {}, True),
    (["--n=abc"], {}, True),
    (["--n=7"], {"choices": (7,)}, True),
    (["--n=7"], {"choices": (8,)}, True),
    (["--n=7"], {"minimum": 10}, True),
    (["--n=7"], {"maximum": 1}, True),
])
def test_parse_number_exactly_one_of_value_or_error(argv, kwargs, present):
    value, err = F.parse_number(argv, "--n", **kwargs)
    if present:
        assert (value is None) != (err is None)
    else:
        assert value is None and err is None


# --------------------------------------------------------------------------- #
# parse_text -- raw text validation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("argv", [[], ["cli"], ["--other=x"]])
def test_parse_text_absent_flag_is_neutral(argv):
    assert F.parse_text(argv, "--m") == (None, None)


def test_parse_text_returns_raw_text_verbatim():
    assert F.parse_text(["--m= gptq "], "--m") == (" gptq ", None)
    assert F.parse_text(["--m=a=b"], "--m") == ("a=b", None)
    assert F.parse_text(["--m=é中"], "--m") == ("é中", None)


@pytest.mark.parametrize("choices", [("gptq", "awq"), {"gptq", "awq"}])
def test_parse_text_choices_accept_tuple_and_set(choices):
    assert F.parse_text(["--m=gptq"], "--m", choices=choices) == ("gptq", None)
    assert F.parse_text(["--m=awq"], "--m", choices=choices) == ("awq", None)
    assert F.parse_text(["--m=bogus"], "--m", choices=choices) == (
        None, "--m must be one of ['awq', 'gptq'], got 'bogus'",
    )


def test_parse_text_choices_are_case_sensitive():
    assert F.parse_text(["--m=GPTQ"], "--m", choices=("gptq",)) == (
        None, "--m must be one of ['gptq'], got 'GPTQ'",
    )


@pytest.mark.parametrize("raw", ["", " ", "\t", "\n", "  \t "])
def test_parse_text_rejects_whitespace_only_when_required(raw):
    assert F.parse_text([f"--m={raw}"], "--m", allow_empty=False) == (
        None, "--m must not be empty",
    )


def test_parse_text_padded_value_is_not_empty():
    assert F.parse_text(["--m=  gptq  "], "--m", allow_empty=False) == (
        "  gptq  ", None,
    )


def test_parse_text_empty_check_precedes_choices():
    # The value is in choices, but a required-nonempty flag still rejects it.
    assert F.parse_text(["--m=   "], "--m", choices=("   ",), allow_empty=False) == (
        None, "--m must not be empty",
    )


def test_parse_text_allows_empty_by_default():
    assert F.parse_text(["--m="], "--m") == ("", None)
    assert F.parse_text(["--m="], "--m", allow_empty=True) == ("", None)
    assert F.parse_text(["--m=  "], "--m", allow_empty=True) == ("  ", None)


def test_parse_text_first_duplicate_wins():
    assert F.parse_text(["--m=first", "--m=second"], "--m") == ("first", None)


def test_parse_text_consumes_a_one_shot_iterable_without_mutating_a_list():
    argv = ["--m=first", "--m=second"]
    snapshot = list(argv)
    assert F.parse_text(iter(argv), "--m") == ("first", None)
    assert argv == snapshot


@pytest.mark.parametrize("argv, kwargs, present", [
    ([], {}, False),
    (["--m=gptq"], {}, True),
    (["--m=bogus"], {"choices": ("gptq",)}, True),
    (["--m="], {"allow_empty": False}, True),
    (["--m= "], {"allow_empty": False}, True),
    (["--m="], {"allow_empty": True}, True),
])
def test_parse_text_exactly_one_of_value_or_error(argv, kwargs, present):
    value, err = F.parse_text(argv, "--m", **kwargs)
    if present:
        assert (value is None) != (err is None)
    else:
        assert value is None and err is None


# --------------------------------------------------------------------------- #
# Statelessness: identical inputs must give identical results in any order
# --------------------------------------------------------------------------- #

def test_helpers_are_deterministic_across_repeated_calls():
    argv = ["cli", "--bits=8", "--mode=gptq", "--bits=4"]

    def snapshot():
        return (
            F.flag_value(argv, "--bits"),
            F.parse_number(argv, "--bits", choices=(4, 8)),
            F.parse_text(argv, "--mode", choices=("gptq",)),
        )

    first = snapshot()
    assert snapshot() == first
    assert F.parse_number(["--bits=abc"], "--bits") == (
        None, "--bits must be an integer, got 'abc'",
    )
    assert snapshot() == first


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
