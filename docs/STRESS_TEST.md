# Stress test
Run on: CPU.
| Concurrent clients | Status codes | p50 ms | p95 ms | Successful/s |
|---|---|---|---|---|
| 1 | {'200': 10} | 8830 | 9724 | 0.11 |
| 2 | {'200': 1, '503': 19} | 7835 | 7835 | 0.13 |
| 4 | {'503': 19, '200': 1} | 10260 | 10260 | 0.1 |
| 8 | {'503': 19, '200': 1} | 9762 | 9762 | 0.1 |
| 16 | {'200': 1, '503': 19} | 10302 | 10302 | 0.1 |

- Bad files: {'empty': 415, 'random': 415, 'svg': 415, 'truncated': 415, 'over_10mb': 413, 'too_many_pixels': 413}
- Odd images: {'1x1': 200, 'very_wide': 200, 'grayscale': 200, 'rgba': 200}
- Served normally afterwards: True
- Server memory growth: 660 MB
- New files in the project after uploads: none

The API runs one inference at a time, so extra concurrent requests get 503 by design.

## Memory follow-up
Five rounds of 8 sequential requests (CPU): memory stayed at 769 MB, all 40 returned 200. The 660 MB growth in the full stress run has not been traced.
