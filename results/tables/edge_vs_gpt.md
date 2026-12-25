| Model / configuration | N | Contract valid | Exact match | Routing accuracy | Accepted false proceed / 60 | p50 (s) | p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen base (NF4, strict parsing) | 150 | 0.00% | 0.00% | 0.00% | 0/60 | 4.094 | 5.633 |
| Edge v1 (NF4 + adapter) | 150 | 98.67% | 50.00% | 63.33% | 4/60 | 2.272 | 2.613 |
| Edge v2 (NF4 + adapter) | 150 | 99.33% | 69.33% | 79.33% | 18/60 | 2.234 | 2.604 |
| Edge v2 (llama.cpp BF16) | 150 | 99.33% | 69.33% | 78.67% | 18/60 | 0.862 | 0.922 |
| Edge v2 (llama.cpp Q8_0) | 150 | 98.67% | 66.00% | 76.67% | 18/60 | 0.507 | 0.542 |
| GPT-4o-mini (original prompt) | 150 | 100.00% | 27.33% | 42.67% | 0/60 | 1.916 | 2.394 |
| GPT-4o-mini (improved prompt) | 150 | 99.33% | 45.33% | 54.67% | 1/60 | 1.842 | 2.456 |
| GPT-4o-mini (improved + structured) | 150 | 97.33% | 54.67% | 69.33% | 1/60 | 1.576 | 1.977 |
