from types import SimpleNamespace

import docmind.language as language
from docmind.language import detection_sample, language_info
from docmind.ingestion.quality import extraction_quality


def test_language_sample_spans_tail_and_deduplicates_repetition():
    text = 'A first English statement. ' * 300 + 'A distinct middle statement. ' + 'Un texte français distinct. ' * 300
    sample = detection_sample(text)
    assert 'first English' in sample and 'texte français' in sample
    assert sample.count('A first English statement.') == 1
    long = 'a'*5000 + 'A middle section.' + 'z'*5000
    assert 'z'*100 in detection_sample(long)


def test_legacy_font_patterns_need_no_caller_hint_and_are_not_font_conversion():
    quality = extraction_quality('Hkkjr esa foKku vkSj izkS|ksfxdh dk fodkl gqvk gS')
    assert quality['status'] == 'suspected_legacy_font' and quality['quarantined']
    assert extraction_quality('Ordinary English document prose remains readable.')['status'] == 'usable_unicode'
    assert extraction_quality('Unreadable source prose', font_names=['Preeti'])['quarantined']


def test_hindi_repetition_never_grants_english_permission():
    result = language_info('कंप्यूटर प्रणाली में जानकारी सुरक्षित रखी जाती है। '*20)
    assert result['language'] != 'en'


def test_detached_devanagari_signs_are_quarantined():
    examples = (
        ("\u0917\u093e\u0901\u0935", "\u0901"),
        ("\u092a\u0939\u0932\u0941\u0913\u0902", "\u0902"),
        ("\u0926\u0941\u0903\u0916", "\u0903"),
    )
    for word, mark in examples:
        assert not extraction_quality(word, "hi")["quarantined"]
        detached = word.replace(mark, "") + "\n" + mark
        quality = extraction_quality(detached, "hi")
        assert quality["status"] == "uncertain_or_mixed"
        assert "suspicious_combining_sequence" in quality["flags"]
        assert quality["quarantined"]



def test_document_language_pools_short_english_units(monkeypatch):
    passages = (
        "The limit is 300.",
        "Operators must check.",
        "Review within startup.",
        "What is the threshold?",
    )
    monkeypatch.setattr(
        language,
        "language_info",
        lambda text: {"language": "und", "confidence": 0.0, "flags": ["short_text"]},
    )

    class EnglishDetector:
        def compute_language_confidence_values(self, text):
            english = SimpleNamespace(
                iso_code_639_1=SimpleNamespace(name="EN")
            )
            french = SimpleNamespace(
                iso_code_639_1=SimpleNamespace(name="FR")
            )
            return [
                SimpleNamespace(language=english, value=0.97),
                SimpleNamespace(language=french, value=0.02),
            ]

    monkeypatch.setattr(
        language, "_english_context_detector", lambda: EnglishDetector()
    )
    units = [SimpleNamespace(content=text, metadata={}) for text in passages]

    result = language.document_language(units)

    assert result["language"] == "en"
    assert result["detection_method"] == "pooled_english_corroboration"
    assert result["fraction"] == 0.0
    assert result["prose_letters"] == sum(
        sum(char.isalpha() for char in text) for text in passages
    )


def test_pooled_fallback_does_not_guess_french_as_english(monkeypatch):
    passages = (
        "Deux secondes.",
        "La température reste stable.",
        "Le protocole définit la mesure.",
        "Cette valeur dépend de la procédure.",
    )
    monkeypatch.setattr(
        language,
        "language_info",
        lambda text: {"language": "und", "confidence": 0.0, "flags": ["short_text"]},
    )
    units = [SimpleNamespace(content=text, metadata={}) for text in passages]

    result = language.document_language(units)

    assert result["language"] == "und"
    assert result["detection_method"] == "unit_weighted"


def test_pooled_fallback_keeps_detected_foreign_units_as_veto(monkeypatch):
    english_marked_fragments = (
        "The valve is clear.",
        "Operators must check.",
        "Review within startup.",
        "What is the threshold?",
    )
    french_unit = "La procédure détaillée définit la température maximale."
    undetermined_units = english_marked_fragments * 4

    def detect(text):
        if text == french_unit:
            return {"language": "fr", "confidence": 0.99}
        return {"language": "und", "confidence": 0.0}

    monkeypatch.setattr(language, "language_info", detect)

    class EnglishDetector:
        calls = 0

        def compute_language_confidence_values(self, text):
            self.calls += 1
            english = SimpleNamespace(
                iso_code_639_1=SimpleNamespace(name="EN")
            )
            french = SimpleNamespace(
                iso_code_639_1=SimpleNamespace(name="FR")
            )
            return [
                SimpleNamespace(language=english, value=0.97),
                SimpleNamespace(language=french, value=0.02),
            ]

    detector = EnglishDetector()
    monkeypatch.setattr(language, "_english_context_detector", lambda: detector)
    units = [
        *(
            SimpleNamespace(content=text, metadata={})
            for text in undetermined_units
        ),
        SimpleNamespace(content=french_unit, metadata={}),
    ]

    result = language.document_language(units)

    assert result["language"] == "und"
    assert result["detection_method"] == "unit_weighted"
    assert detector.calls == 0
