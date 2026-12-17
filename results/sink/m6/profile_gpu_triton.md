# M6 profiling and kernel prototype report

- Claim scope: segmented kernel prototype (Triton backend)
- Kernel backend measured: triton
- Equivalence tolerance: 0.1

## Configuration

| field | value |
| --- | --- |
| batch_size | 1 |
| block_size | 64 |
| decode_steps | 128 |
| device | cuda:7 |
| dtype | float16 |
| force_prefix | 0 |
| group_size | 32 |
| k_bits | 2 |
| kernel_backend | triton |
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
| warmup_steps | 16 |

## Latency / tokens/s / peak memory

All rows use the same output length, decode step count and timed token count; `max diff` is the maximum absolute output difference against the reference control.

| control | backend | steps | tokens | ms/step | tokens/s | × vs dense | × vs dual | peak mem (GB) | max diff | state (struct) | state (values) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| kivi_default | cuda_kivi | 128 | 128 | 79.425 | 12.6 | 1.16 | 2.30 | 15.355 | 2.315e+00 (info) | - | - |
| dense_dequant | torch | 128 | 128 | 91.970 | 10.9 | 1.00 | 1.99 | 15.443 | 0.000e+00 | - | - |
| logical_dual_pool | torch | 128 | 128 | 182.940 | 5.5 | 0.50 | 1.00 | 15.517 | 1.250e-01 | yes | yes |
| segmented_kernel | triton | 128 | 128 | 157.558 | 6.3 | 0.58 | 1.16 | 15.473 | 7.812e-02 | yes | no |

`kivi_default` uses no protection slots, so its diff against the protected dense reference is informational and excluded from the output-equivalence gate. `state (struct)` compares logical layout / schedule strictly; `state (values)` is a tensor-byte digest and may drift under fp16 rounding in a teacher-forced loop.

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.5646 | 17.6440 | 0.141 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0950 | 2.9689 | 0.024 |  |
| dense_dequant | quantize_dequantize | 1.8340 | 57.3139 | 0.457 | * |
| dense_dequant | python_overhead | 1.5180 | 47.4360 | 0.378 |  |
| logical_dual_pool | attention | 2.7852 | 87.0369 | 0.343 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.1562 | 4.8803 | 0.019 |  |
| logical_dual_pool | quantize_dequantize | 3.6960 | 115.5000 | 0.456 | * |
| logical_dual_pool | python_overhead | 1.4747 | 46.0846 | 0.182 |  |
| segmented_kernel | attention | 0.5085 | 15.8906 | 0.071 |  |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 3.5412 | 110.6628 | 0.494 | * |
| segmented_kernel | quantize_dequantize | 1.5999 | 49.9959 | 0.223 |  |
| segmented_kernel | python_overhead | 1.5212 | 47.5388 | 0.212 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0204 | 0.132 |  |
| dense_dequant | score_update | 0.0383 | 0.249 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0456 | 0.296 |  |
| dense_dequant | python_overhead | 0.0497 | 0.323 | * |
| logical_dual_pool | attention | 0.0201 | 0.064 |  |
| logical_dual_pool | score_update | 0.0346 | 0.110 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.2143 | 0.682 | * |
| logical_dual_pool | python_overhead | 0.0451 | 0.144 |  |
| segmented_kernel | attention | 0.0203 | 0.067 |  |
| segmented_kernel | score_update | 0.0346 | 0.114 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.2041 | 0.671 | * |
| segmented_kernel | python_overhead | 0.0451 | 0.148 |  |

## Acceptance checks

- Profile hotspot: **index_maintenance** (49.4% of attention-forward time; 3.5412 s)
- [x] profile_hotspot_identified
- [x] same_output_length
- [x] same_timed_tokens
- [ ] output_equivalence
- [x] kv_state_equivalence
- [ ] speedup_requires_same_state
- [ ] equivalence_ok

## Notes

- Speedup columns are ratios of measured tokens/s under identical output length and KV state; the torch reference backend is not a CUDA kernel and must not be read as deployment speedup.
- The functional prototype still maintains the 9-tuple dense cache for the outer contract, so peak memory here is a prototype measurement, not a deployment memory claim; the logical ledger is in M5.
