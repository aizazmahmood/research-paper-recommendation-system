# Per-Instance Gain Summary

- TF-IDF > popularity on nDCG@10: 91 instances; ties: 127.
- Dense > TF-IDF on nDCG@10: 50 instances; TF-IDF > dense: 59; ties: 149.
- Hybrid > dense on nDCG@10: 65 instances; dense > hybrid: 31; ties: 162.
- Mean hybrid minus dense nDCG@10 gain: 0.032534.
- Median hybrid minus dense nDCG@10 gain: 0.000000.

## Best Model On nDCG@10 By Instance

| model_name | instance_count |
| --- | --- |
| TF-IDF | 157 |
| Hybrid Citation-Aware | 50 |
| Popularity | 29 |
| Dense Semantic | 22 |
