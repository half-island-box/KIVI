# E2 equal-byte curve: uniform

`B_target = R + P_l` is the nominal per-layer budget; `B_actual` is the realised mean over layers (uniform: constant; attention: min–max). `R->0` rows are proxies that use `R=group_size` and overshoot by one step; they are excluded from the trend.

| B_target | R | P_l | B_actual (min–max) | PPL | Δ vs R=B | note |
| ---: | ---: | ---: | --- | ---: | ---: | --- |
| 32 | 32 | 0 | 32.0 (32–32) | 7.4636 | +0.0000 |  |
| 32 | 32 | 32 | 64.0 (64–64) | 7.1115 | -0.3520 | R=0 proxy |
| 64 | 64 | 0 | 64.0 (64–64) | 7.4187 | +0.0000 |  |
| 64 | 32 | 32 | 64.0 (64–64) | 7.1115 | -0.3071 |  |
| 64 | 32 | 64 | 96.0 (96–96) | 7.1141 | -0.3046 | R=0 proxy |
| 128 | 128 | 0 | 128.0 (128–128) | 7.4027 | +0.0000 |  |
| 128 | 96 | 32 | 128.0 (128–128) | 7.0611 | -0.3416 |  |
| 128 | 64 | 64 | 128.0 (128–128) | 7.0656 | -0.3371 |  |
| 128 | 32 | 96 | 128.0 (128–128) | 7.1136 | -0.2890 |  |
| 128 | 32 | 128 | 160.0 (160–160) | 7.1072 | -0.2954 | R=0 proxy |

## Best split per B_l

| B_target | best R | best P_l | PPL | trend |
| ---: | ---: | ---: | ---: | --- |
| 32 | 32 | 0 | 7.4636 | no equal-byte trade-off at this B_l |
| 64 | 32 | 32 | 7.1115 | best at the smallest R (all bytes to protection) |
| 128 | 96 | 32 | 7.0611 | interior R optimum |

