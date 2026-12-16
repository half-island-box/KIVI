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
| kivi_default | cuda_kivi | 128 | 128 | 77.705 | 12.9 | 1.11 | 2.21 | 15.355 | 2.315e+00 | - |
| dense_dequant | torch | 128 | 128 | 86.495 | 11.6 | 1.00 | 1.98 | 15.450 | 0.000e+00 | - |
| logical_dual_pool | torch | 128 | 128 | 171.463 | 5.8 | 0.50 | 1.00 | 15.491 | 4.297e-02 | yes |
| segmented_kernel | torch | 128 | 128 | 440.529 | 2.3 | 0.20 | 0.39 | 15.480 | 3.320e-02 | no |

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.3720 | 11.6260 | 0.142 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0631 | 1.9723 | 0.024 |  |
| dense_dequant | quantize_dequantize | 1.1914 | 37.2326 | 0.454 | * |
| dense_dequant | python_overhead | 0.9987 | 31.2085 | 0.380 |  |
| logical_dual_pool | attention | 1.9560 | 61.1261 | 0.343 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.1095 | 3.4224 | 0.019 |  |
| logical_dual_pool | quantize_dequantize | 2.5724 | 80.3873 | 0.451 | * |
| logical_dual_pool | python_overhead | 1.0695 | 33.4223 | 0.187 |  |
| segmented_kernel | attention | 8.8383 | 276.1982 | 0.661 | * |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 2.3674 | 73.9828 | 0.177 |  |
| segmented_kernel | quantize_dequantize | 1.0884 | 34.0132 | 0.081 |  |
| segmented_kernel | python_overhead | 1.0758 | 33.6188 | 0.080 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0207 | 0.147 |  |
| dense_dequant | score_update | 0.0344 | 0.245 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0364 | 0.259 |  |
| dense_dequant | python_overhead | 0.0489 | 0.348 | * |
| logical_dual_pool | attention | 0.0204 | 0.066 |  |
| logical_dual_pool | score_update | 0.0348 | 0.113 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.2057 | 0.667 | * |
| logical_dual_pool | python_overhead | 0.0473 | 0.153 |  |
| segmented_kernel | attention | 0.0203 | 0.066 |  |
| segmented_kernel | score_update | 0.0349 | 0.114 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.2054 | 0.668 | * |
| segmented_kernel | python_overhead | 0.0468 | 0.152 |  |

## Acceptance checks

- Profile hotspot: **attention** (66.1% of attention-forward time; 8.8383 s)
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
