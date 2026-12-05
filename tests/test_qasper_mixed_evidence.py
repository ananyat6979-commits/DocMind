from benchmarks.qasper_mixed_evidence import locate_evidence


def test_float_marker_maps_to_exact_caption():
    caption_locations = {"Figure 2. Results for each model.": [4]}

    assert locate_evidence(
        "FLOAT SELECTED: Figure 2. Results for each model.",
        {},
        caption_locations,
    ) == (4, "matched")


def test_duplicate_caption_match_fails_closed():
    caption_locations = {"Table 1. Results.": [4, 9]}

    assert locate_evidence("FLOAT SELECTED: Table 1. Results.", {}, caption_locations) == (
        None,
        "ambiguous",
    )


def test_unmarked_text_ambiguous_across_paragraph_and_caption():
    text = "The measured result is 95 percent."

    assert locate_evidence(text, {text: [2]}, {text: [7]}) == (None, "ambiguous")


def test_missing_evidence_fails_closed():
    assert locate_evidence("Absent evidence.", {}, {}) == (None, "unmatched")
