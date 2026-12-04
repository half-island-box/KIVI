| method | allocation | selection | fp | slots | PPL | std | Δ vs KIVI | Δ vs FP16 | FP B/token | index B/row |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi_default | - | - | 0 | 0 | 7.4027 | - | 0.0000 | 0.4862 | 0.0000 | 0 |
| method | attention | attention | 0 | 320 | 7.0635 | - | 0.3392 | 0.1470 | 2560.0000 | 1280 |
| fixed_window | uniform | fixed_window | 0 | 320 | 7.3477 | - | 0.0550 | 0.4312 | 2560.0000 | 0 |
| all_prefill | - | first | 0 | 0 | 7.0314 | - | 0.3713 | 0.1150 | 131072.0000 | 0 |
| prefix_attention | attention | attention | 2 | 256 | 7.0635 | - | 0.3392 | 0.1470 | 2560.0000 | 1280 |
| prefix_only | - | first | 2 | 0 | 7.1076 | - | 0.2950 | 0.1912 | 512.0000 | 0 |
| full_random | attention | random | 0 | 320 | 7.3881 | 0.0051 | 0.0146 | 0.4716 | 2560.0000 | 1280 |
| uniform_attention | uniform | attention | 0 | 320 | 7.0626 | - | 0.3401 | 0.1461 | 2560.0000 | 1280 |
| static_attention | attention | static | 0 | 320 | 7.1048 | - | 0.2979 | 0.1883 | 2560.0000 | 1280 |
