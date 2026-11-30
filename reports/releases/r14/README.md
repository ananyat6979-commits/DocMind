# Hindi PDF supplied-page pilot

All five selected questions completed on the pinned quantized CPU reader. Three returned answers and two abstained. There were no format failures or output-cap hits. The release policy held all five. One of the three answers had an invalid citation and no usable quote.

The reader received one predetermined extracted page per question. The five questions cover three pages from one Hindi PDF. Four have proposed evidence spans and the fifth has no proposed answer on its selected page. These source proposals are awaiting human verification. The reader received no proposed answers. The two abstentions are observed decisions and have no assigned correctness labels.

A separate BM25 check indexed 11 chunks from the same 84-page document after extraction quarantine. Both word-only and word-plus-grapheme configurations ranked all four proposed spans first. The questions were selected from known extractable pages. This small check cannot estimate Hindi retrieval quality across a corpus.

The generation run finished in 535.1 seconds and was charged 540 seconds of free CPU time. Cumulative debit reached 17,040 of 21,600 seconds. It used zero GPU seconds and zero hosted inference calls.

The pilot establishes completion on these supplied pages. It leaves retrieved-context answer quality, human claim support, and an English/Hindi benchmark comparison open. The blinded review packet and raw outputs remain private.

[Numeric diagnostics](pilot_counts.json) | [Pinned runtime design](../r13/design.json)
