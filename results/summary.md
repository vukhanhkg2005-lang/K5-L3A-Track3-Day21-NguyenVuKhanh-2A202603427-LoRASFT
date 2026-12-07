# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.07 | 1.00 | 947 | 16457 | live |
| base-tool-few | tool | few | 0.29 | 0.25 | 1.00 | 1919 | 13565 | live |
| base-sql-few | sql | few | 0.27 | 0.18 | 0.72 | 471 | 1854 | live |
| adapted-tool-zero | tool | zero | 0.98 | 0.97 | 1.00 | 1055 | 3430 | live |
| adapted-sql-few | sql | few | 0.38 | 0.30 | 0.93 | 471 | 1351 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "pass_k": {
  "base_best": 0.25,
  "adapted": 0.9667
 },
 "tokens_per_solved": {
  "base_best": 13565,
  "adapted": 3430
 },
 "regression": {
  "contract": "sql",
  "base": 0.1833,
  "adapted": 0.3,
  "delta": 0.1167
 }
}
```
