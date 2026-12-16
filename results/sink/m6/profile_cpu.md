# M6 profiling and kernel prototype report

- Claim scope: prototype comparison / profiling only (no Triton kernel measured)
- Kernel backend measured: torch
- Equivalence tolerance: 0.001

## Configuration

| field | value |
| --- | --- |
| batch_size | 1 |
| block_size | 64 |
| decode_steps | 64 |
| device | cpu |
| dtype | float32 |
| force_prefix | 0 |
| group_size | 32 |
| k_bits | 2 |
| kernel_backend | torch |
| mode | synthetic |
| model | None |
| num_layers | 1 |
| prefill_length | 512 |
| profile_steps | 32 |
| query_fraction | 0.25 |
| residual_length | 128 |
| seed | 0 |
| selection | attention |
| slots_per_layer | 10 |
| triton_block_n | 32 |
| v_bits | 2 |
| warmup_steps | 2 |

## Latency / tokens/s / peak memory

All rows use the same output length, decode step count and timed token count; `max diff` is the maximum absolute output difference against the reference control.

| control | backend | steps | tokens | ms/step | tokens/s | × vs dense | × vs dual | peak mem (GB) | max diff | state match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| dense_dequant | torch | 64 | 64 | 0.368 | 2714.2 | 1.00 | 2.39 | - | 0.000e+00 | - |
| logical_dual_pool | torch | 64 | 64 | 0.881 | 1135.1 | 0.42 | 1.00 | - | 2.235e-08 | yes |
| segmented_kernel | torch | 64 | 64 | 1.137 | 879.4 | 0.32 | 0.77 | - | 2.235e-08 | yes |

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.0036 | 0.1120 | 0.294 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0002 | 0.0049 | 0.013 |  |
| dense_dequant | quantize_dequantize | 0.0063 | 0.1980 | 0.519 | * |
| dense_dequant | python_overhead | 0.0021 | 0.0666 | 0.175 |  |
| logical_dual_pool | attention | 0.0079 | 0.2457 | 0.265 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.0003 | 0.0079 | 0.009 |  |
| logical_dual_pool | quantize_dequantize | 0.0197 | 0.6155 | 0.664 | * |
| logical_dual_pool | python_overhead | 0.0019 | 0.0579 | 0.062 |  |
| segmented_kernel | attention | 0.0266 | 0.8306 | 0.701 | * |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 0.0064 | 0.1988 | 0.168 |  |
| segmented_kernel | quantize_dequantize | 0.0033 | 0.1021 | 0.086 |  |
| segmented_kernel | python_overhead | 0.0017 | 0.0538 | 0.045 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0027 | 0.548 | * |
| dense_dequant | score_update | 0.0002 | 0.043 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0008 | 0.155 |  |
| dense_dequant | python_overhead | 0.0012 | 0.253 |  |
| logical_dual_pool | attention | 0.0020 | 0.389 |  |
| logical_dual_pool | score_update | 0.0002 | 0.033 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.0021 | 0.407 | * |
| logical_dual_pool | python_overhead | 0.0009 | 0.170 |  |
| segmented_kernel | attention | 0.0020 | 0.399 | * |
| segmented_kernel | score_update | 0.0001 | 0.026 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.0020 | 0.397 |  |
| segmented_kernel | python_overhead | 0.0009 | 0.178 |  |

## Acceptance checks

- Profile hotspot: **attention** (70.1% of attention-forward time; 0.0266 s)
- [x] profile_hotspot_identified
- [x] same_output_length
- [x] same_timed_tokens
- [x] output_equivalence
- [x] kv_state_equivalence
- [x] speedup_requires_same_state
- [x] equivalence_ok

## Degradation note

No Triton CUDA kernel was measured in this run, so the M6 result is formally reported in the degraded mode allowed by the roadmap:

- fake-quant accuracy (M2-M4.5)
- logical dual-pool correctness (M5)
- theoretical memory accounting (M5)
- profiling bottleneck analysis (M6)

## Notes

- Speedup columns are ratios of measured tokens/s under identical output length and KV state; the torch reference backend is not a CUDA kernel and must not be read as deployment speedup.
- The functional prototype still maintains the 9-tuple dense cache for the outer contract, so peak memory here is a prototype measurement, not a deployment memory claim; the logical ledger is in M5.
