# Plain-language search terms

Enable **Plain-language search terms** in the library preparation settings to help
students find a passage before they know its technical vocabulary. For example,
a student might ask what happens when memory fills up before learning the term
*buffer pool eviction*.

The option defaults to off. It works with Basic and LLM-Based Chunking. Both
need a preparation model when this option is on. A cloud preparation model
receives document text and may incur charges. The first run makes one request
per eligible source unit, which can add several seconds per unit.

## Preparing an existing book

For a book with authored TokenSmith chunk markers, use Basic Chunking to keep
the existing boundaries. Enable the option and prepare the library again.
Open a passage in the preparation report to inspect its generated sentence.
Turning off the option and preparing again removes the terms from search.

- Each source unit of at least 120 characters gets one sentence, excluding
  code and tables. The model sees the section and up to 4,000 characters of
  the unit. The cache key includes the model configuration, prompt version,
  section and full text. Only valid sentences are cached.
- The first part stores the sentence in the existing SQLite `chunks.keywords`
  field. Keyword search and final ranking can use it. The embedding includes
  the sentence when it fits. If it would force the passage to split, only
  the original text is embedded.
- Chat, citations and verification use the original text. Generated sentences
  can affect which passages surface, so review them when a search looks wrong.
- A malformed response leaves that passage searchable with its original text.
  The report counts skips. Prepare again to retry them. A provider error stops
  the affected document and preserves the previous searchable index on update.

For a distributed book, prepare the library once before publishing it. Existing
libraries open without a generation step. To ship incremental updates separately,
a future patch format could key each sentence by the stable passage ID and
a hash of the section and source text, with a model and prompt version. Apply
only matching entries and refresh the affected search records and vectors.
Keep the source Markdown unchanged.

## Evaluation

The standard BuzzDB benchmark includes six everyday-language queries against
the original book, with passage IDs and source text checks. A separate
regression test uses frozen Gemma output and the full BuzzDB fixture to check
that a question about linking leaves finds the range-scan explanation without
including the generated sentence in the answer context.

The original PR experiment used Gemma 4 E4B to generate terms, Nomic embeddings,
and hybrid retrieval with four results. The author counted a hit when one
passage contained at least two expected answer keywords. The targeted subset
used knowledge of the test concepts and serves only as a diagnostic.

| passages given terms | retrieval (56) | won / lost | controls (28) |
| --- | --- | --- | --- |
| none | 40 | | 28 |
| every prose passage, one sentence | 45 | +5 / 0 | 28 |
| the 13 passages that answer the test concepts | 46 | +6 / 0 | 28 |

The author also reported recall of 98/150 without terms and 112/150 with terms
on a broader sample. Results depend on the book and the model. The benchmark
measures evidence retrieval. It does not measure answer accuracy.
