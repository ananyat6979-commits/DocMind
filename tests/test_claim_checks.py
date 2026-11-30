import pytest
from docmind.claim_checks import numeric_conflicts


@pytest.mark.parametrize(
    "claim,quote,reason",
    [
        (
            "The limit is 900 degrees.",
            "The limit is 300 degrees.",
            "unsupported_numeric_literal",
        ),
        (
            "Temperature must exceed 300 degrees.",
            "Temperature must stay below 300 degrees.",
            "opposing_numeric_bound",
        ),
        (
            "Temperature is below 300 degrees.",
            "Temperature exceeds 300 degrees.",
            "opposing_numeric_bound",
        ),
    ],
)
def test_numeric_conflicts(claim, quote, reason):
    assert reason in numeric_conflicts(claim, [quote])


@pytest.mark.parametrize(
    "claim,quote",
    [
        ("Two seconds.", "It closes in two seconds."),
        ("2 seconds.", "It closes in two seconds."),
        ("1 hour.", "It takes 60 minutes."),
        ("1,000 units.", "There are 1000 units."),
        ("Ã Â¥Â§Ã Â¥Â¨.Ã Â¥Â« units.", "The number is 12.5 units."),
        ("Below 300 degrees.", "The limit must not exceed 300 degrees."),
        ("At least 300 degrees.", "The value is above 300 degrees."),
        ("A safe procedure.", "An unsafe procedure."),
    ],
)
def test_equivalence_and_explicit_semantic_limits(claim, quote):
    assert not numeric_conflicts(claim, [quote])


def test_extreme_exponents_cannot_crash_numeric_checks():
    assert numeric_conflicts("The value is 1e999999999.", ["The value is 300."])


@pytest.mark.parametrize(
    "claim,quote",
    [
        ("Not below 300.", "At least 300."),
        ("Not more than 300.", "Below 300."),
        ("It must not be below 300.", "At least 300."),
    ],
)
def test_negated_bounds_are_not_reversed(claim, quote):
    assert not numeric_conflicts(claim, [quote])



@pytest.mark.parametrize(
    "claim,quote",
    [
        ("The focal length is 55mm.", "Use an EF 50mm lens."),
        ("The bracket is 50cm long.", "The bracket is 50mm long."),
        ("\u0932\u0947\u0902\u0938 \u096b\u096bmm", "\u0932\u0947\u0902\u0938 50mm"),
    ],
)
def test_compact_metric_lengths_require_matching_value_and_unit(claim, quote):
    assert numeric_conflicts(claim, [quote]) == ["unsupported_numeric_literal"]


@pytest.mark.parametrize(
    "claim,quote",
    [
        ("The focal length is 50mm.", "Canon EF 50 mm lens."),
        ("The bracket is 50 mm long.", "The bracket is 5 centimeters long."),
        ("The focal length is 50 millimeters.", "Canon EF 50mm lens."),
        ("The line is 2 meters long.", "Allow two meters for the line."),
        ("\u0932\u0947\u0902\u0938 \u096b\u0966mm", "\u0932\u0947\u0902\u0938 50mm"),
        ("The camera is the EOS 6D.", "Use the Canon EOS 6D camera."),
    ],
)
def test_compact_metric_length_equivalence_preserves_model_names(claim, quote):
    assert not numeric_conflicts(claim, [quote])
