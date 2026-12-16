# M6 profiling and kernel prototype report

- Claim scope: prototype comparison / profiling only (no Triton kernel measured)
- Kernel backend measured: torch
- Equivalence tolerance: 0.1

## Configuration

| field | value |
| --- | --- |
| batch_size | 1 |
| block_size | 64 |
| decode_steps | 128 |
| device | cuda:1 |
| dtype | float16 |
| force_prefix | 0 |
| group_size | 32 |
| k_bits | 2 |
| kernel_backend | torch |
| mode | model |
| model | LLM-Research/Meta-Llama-3.1-8B-Instruct |
| num_layers | None |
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
| kivi_default | cuda_kivi | 128 | 128 | 121.246 | 8.2 | 0.86 | 1.60 | 15.355 | 2.315e+00 | - |
| dense_dequant | torch | 128 | 128 | 104.225 | 9.6 | 1.00 | 1.86 | 15.450 | 0.000e+00 | - |
| logical_dual_pool | torch | 128 | 128 | 194.238 | 5.1 | 0.54 | 1.00 | 15.491 | 4.297e-02 | yes |
| segmented_kernel | torch | 128 | 128 | 463.552 | 2.2 | 0.22 | 0.42 | 15.480 | 3.320e-02 | no |

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.3918 | 12.2452 | 0.140 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0646 | 2.0175 | 0.023 |  |
| dense_dequant | quantize_dequantize | 1.2827 | 40.0836 | 0.458 | * |
| dense_dequant | python_overhead | 1.0617 | 33.1789 | 0.379 |  |
| logical_dual_pool | attention | 2.1279 | 66.4961 | 0.344 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.1152 | 3.5985 | 0.019 |  |
| logical_dual_pool | quantize_dequantize | 2.7827 | 86.9602 | 0.450 | * |
| logical_dual_pool | python_overhead | 1.1556 | 36.1117 | 0.187 |  |
| segmented_kernel | attention | 9.1380 | 285.5626 | 0.661 | * |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 2.4529 | 76.6530 | 0.178 |  |
| segmented_kernel | quantize_dequantize | 1.1254 | 35.1675 | 0.081 |  |
| segmented_kernel | python_overhead | 1.1011 | 34.4080 | 0.080 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0215 | 0.128 |  |
| dense_dequant | score_update | 0.0436 | 0.261 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0442 | 0.264 |  |
| dense_dequant | python_overhead | 0.0580 | 0.347 | * |
| logical_dual_pool | attention | 0.0211 | 0.061 |  |
| logical_dual_pool | score_update | 0.0403 | 0.116 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.2310 | 0.666 | * |
| logical_dual_pool | python_overhead | 0.0542 | 0.157 |  |
| segmented_kernel | attention | 0.0203 | 0.063 |  |
| segmented_kernel | score_update | 0.0367 | 0.113 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.2196 | 0.677 | * |
| segmented_kernel | python_overhead | 0.0478 | 0.147 |  |

## Acceptance checks

- Profile hotspot: **attention** (66.1% of attention-forward time; 9.1380 s)
- [x] profile_hotspot_identified
- [x] same_output_length
- [x] same_timed_tokens
- [ ] output_equivalence
- [ ] kv_state_equivalence
- [x] speedup_requires_same_state
- [ ] equivalence_ok

## Degradation note

No Triton CUDA kernel was measured in this run, so the M6 result is formally reported in the degraded mode allowed by the roadmap:

- fake-quant accuracy (M2-M4.5)
- logical dual-pool correctness (M5)
- theoretical memory accounting (M5)
- profiling bottleneck analysis (M6)

## Notes

- Speedup columns are ratios of measured tokens/s under identical output length and KV state; the torch reference backend is not a CUDA kernel and must not be read as deployment speedup.
- The functional prototype still maintains the 9-tuple dense cache for the outer contract, so peak memory here is a prototype measurement, not a deployment memory claim; the logical ledger is in M5.
