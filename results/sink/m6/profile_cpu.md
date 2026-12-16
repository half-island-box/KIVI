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

| control | backend | steps | tokens | ms/step | tokens/s | × vs dense | × vs dual | peak mem (GB) | max diff | state (struct) | state (values) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| dense_dequant | torch | 64 | 64 | 0.293 | 3417.7 | 1.00 | 2.72 | - | 0.000e+00 | - | - |
| logical_dual_pool | torch | 64 | 64 | 0.797 | 1254.8 | 0.37 | 1.00 | - | 2.235e-08 | yes | yes |
| segmented_kernel | torch | 64 | 64 | 1.100 | 908.8 | 0.27 | 0.72 | - | 2.235e-08 | yes | yes |

`kivi_default` uses no protection slots, so its diff against the protected dense reference is informational and excluded from the output-equivalence gate. `state (struct)` compares logical layout / schedule strictly; `state (values)` is a tensor-byte digest and may drift under fp16 rounding in a teacher-forced loop.

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.0028 | 0.0890 | 0.294 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0001 | 0.0034 | 0.011 |  |
| dense_dequant | quantize_dequantize | 0.0052 | 0.1612 | 0.533 | * |
| dense_dequant | python_overhead | 0.0016 | 0.0489 | 0.162 |  |
| logical_dual_pool | attention | 0.0114 | 0.3549 | 0.302 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.0003 | 0.0097 | 0.008 |  |
| logical_dual_pool | quantize_dequantize | 0.0231 | 0.7205 | 0.612 | * |
| logical_dual_pool | python_overhead | 0.0029 | 0.0916 | 0.078 |  |
| segmented_kernel | attention | 0.0252 | 0.7889 | 0.707 | * |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 0.0059 | 0.1836 | 0.165 |  |
| segmented_kernel | quantize_dequantize | 0.0029 | 0.0921 | 0.083 |  |
| segmented_kernel | python_overhead | 0.0016 | 0.0512 | 0.046 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0020 | 0.523 | * |
| dense_dequant | score_update | 0.0002 | 0.039 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0007 | 0.175 |  |
| dense_dequant | python_overhead | 0.0010 | 0.263 |  |
| logical_dual_pool | attention | 0.0021 | 0.437 | * |
| logical_dual_pool | score_update | 0.0001 | 0.031 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.0017 | 0.346 |  |
| logical_dual_pool | python_overhead | 0.0009 | 0.186 |  |
| segmented_kernel | attention | 0.0020 | 0.429 | * |
| segmented_kernel | score_update | 0.0001 | 0.024 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.0017 | 0.361 |  |
| segmented_kernel | python_overhead | 0.0009 | 0.186 |  |

## Acceptance checks

- Profile hotspot: **attention** (70.7% of attention-forward time; 0.0252 s)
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
