# Hindi PDF supplied-page pilot

All five selected questions completed on the pinned quantized CPU reader. Three returned answers and two abstained. There were no format failures or output-cap hits. The release policy held all five. One of the three answers had an invalid citation and no usable quote.

The reader received one predetermined extracted page per question. The five questions cover three pages from one Hindi PDF. Four have proposed evidence spans and the fifth has no proposed answer on its selected page. The reader received no proposed answers. Human review was completed after generation and is recorded below.

A separate BM25 check indexed 11 chunks from the same 84-page document after extraction quarantine. Both word-only and word-plus-grapheme configurations ranked all four proposed spans first. The questions were selected from known extractable pages. This small check cannot estimate Hindi retrieval quality across a corpus.

The generation run finished in 535.1 seconds and was charged 540 seconds of free CPU time. Cumulative debit reached 17,040 of 21,600 seconds. It used zero GPU seconds and zero hosted inference calls.

The pilot establishes completion on these supplied pages. Retrieved-context answer quality and a balanced English/Hindi benchmark comparison remain open. The blinded review packet and raw outputs remain private.

[Numeric diagnostics](pilot_counts.json) | [Pinned runtime design](../r13/design.json)

## Review export

The private packet separates the source pass from candidate review. Validate the export before reporting human labels.

```text
python -m scripts.analyze_hindi_pilot_review --packet <private-html> --linkage <private-linkage-json> --labels <private-export-json>
```

The validator checks the packet and source identities, the frozen question and claim inventory, the required source pass and the 20-minute session limit. It reports saved answers and claim judgments against their respective denominators. Unfinished entries stay unreviewed. It emits aggregate counts, elapsed time and checksums. Keep the packet, linkage and reviewer export outside Git.

## Human review results

The reviewer completed the source-only pass before seeing the five responses. They marked four questions answerable from the supplied page and one unanswerable. All three pages were rated damaged but usable.

| Judgment | Reviewed | Result |
| --- | ---: | --- |
| Response correctness | 5 | 4 correct, 1 incorrect |
| Support for displayed claims | 3 | 3 supported |
| Extraction quality | 3 pages | 3 damaged but usable |

Response correctness includes the two abstentions. The claim denominator covers the three claims displayed by the review packet. One response had an invalid citation in the runtime checks, so the reviewer judgments and quote-validation outcomes measure different things. The product held every response under its release policy.

The packet recorded 830.359 seconds of review against its 1,200-second limit, including 464.967 seconds for the source pass and 365.392 seconds for candidate review. These are timer readings. A single reviewer, one PDF and selected pages limit the result to these five questions. This pilot leaves claim-extraction recall, retrieved-context performance and release risk unmeasured.

[Aggregate review record](human_review.json)
