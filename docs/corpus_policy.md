# Dissertation Corpus Policy v1

## Locked v1 filter

The dissertation corpus definition for v1 is:

- `primary_topic.field.id:17`
- `primary_topic.subfield.id:1702`
- `publication_year:>2020`
- `language:en`
- `has_abstract:true`
- `has_references:true`
- `is_paratext:false`
- `is_retracted:false`

## Why Topics and Primary Topic are used

OpenAlex Topics and Primary Topic are the current basis for corpus selection.
They are preferred over Concepts because Concepts are deprecated and are no longer the right long-term selector for a reproducible dissertation corpus.

## Why the AI subfield is the corpus boundary

The dissertation targets Computer Science / AI / Machine Learning publications.
Using `primary_topic.field.id:17` plus `primary_topic.subfield.id:1702` gives a clear, inspectable, and reproducible boundary inside the OpenAlex topic hierarchy while remaining broad enough for an initial dissertation corpus.

## Why type is not hard-filtered yet

Computer Science scholarship is published across journals, conference venues, preprints, and related scholarly formats.
Adding a hard type filter too early risks excluding relevant CS/AI work before the corpus has been audited carefully.

## When later narrowing is justified

Later narrowing is justified only if corpus audits and manual review show meaningful off-scope noise.

Operational rule for later narrowing:

- if a 100-record manual review sample falls below 85% clearly relevant records, or
- if clearly off-scope records exceed 15%

then a narrower topic whitelist can be introduced and documented as a new corpus policy version.
