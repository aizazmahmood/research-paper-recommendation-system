# Final Limitations Summary

- The experimental corpus snapshot was built with deterministic `cited_by_count:desc` ordering, so corpus inclusion is not independent of citation prominence.
- The frozen evaluation set contains 258 proxy-user instances, which is adequate for baseline comparison but still modest for broad generalisation claims.
- Proxy-user training histories are short for many authors: train profile size ranges from 2 to 17, with mean 2.84 and median 2.0.
- Relevance is derived from filtered held-out references rather than explicit user feedback, with valid relevance counts ranging from 1 to 22 and median 4.0.
- The corpus scope is intentionally narrow: English-language Computer Science / Artificial Intelligence works under the locked OpenAlex primary-topic filter, so external validity beyond this slice is limited.
- The final workflow remains local and CPU-oriented; the evidence package records actual outputs, but environment-specific dependency availability affected which interpreter could run the packaging and plotting steps.
