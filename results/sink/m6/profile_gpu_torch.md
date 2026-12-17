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
| device | cuda:7 |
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
| warmup_steps | 16 |

## Latency / tokens/s / peak memory

All rows use the same output length, decode step count and timed token count; `max diff` is the maximum absolute output difference against the reference control.

| control | backend | steps | tokens | ms/step | tokens/s | × vs dense | × vs dual | peak mem (GB) | max diff | state (struct) | state (values) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| kivi_default | cuda_kivi | 128 | 128 | 88.616 | 11.3 | 1.01 | 2.12 | 15.355 | 2.315e+00 (info) | - | - |
| dense_dequant | torch | 128 | 128 | 89.190 | 11.2 | 1.00 | 2.10 | 15.443 | 0.000e+00 | - | - |
| logical_dual_pool | torch | 128 | 128 | 187.574 | 5.3 | 0.48 | 1.00 | 15.517 | 1.250e-01 | yes | yes |
| segmented_kernel | torch | 128 | 128 | 457.104 | 2.2 | 0.20 | 0.41 | 15.473 | 4.688e-02 | yes | no |

`kivi_default` uses no protection slots, so its diff against the protected dense reference is informational and excluded from the output-equivalence gate. `state (struct)` compares logical layout / schedule strictly; `state (values)` is a tensor-byte digest and may drift under fp16 rounding in a teacher-forced loop.

## Section profile (decode)

Section shares are measured with the profiling pass; absolute latency above comes from a separate un-profiled pass because CUDA synchronisation inside the profiler inflates wall time.

| control | section | seconds | ms/step | fraction | hotspot |
| --- | --- | ---: | ---: | ---: | :---: |
| dense_dequant | attention | 0.5334 | 16.6678 | 0.140 |  |
| dense_dequant | score_update | 0.0000 | 0.0000 | 0.000 |  |
| dense_dequant | index_maintenance | 0.0868 | 2.7140 | 0.023 |  |
| dense_dequant | quantize_dequantize | 1.7331 | 54.1586 | 0.456 | * |
| dense_dequant | python_overhead | 1.4448 | 45.1490 | 0.380 |  |
| logical_dual_pool | attention | 3.0026 | 93.8314 | 0.341 |  |
| logical_dual_pool | score_update | 0.0000 | 0.0000 | 0.000 |  |
| logical_dual_pool | index_maintenance | 0.1652 | 5.1621 | 0.019 |  |
| logical_dual_pool | quantize_dequantize | 3.9680 | 123.9999 | 0.451 | * |
| logical_dual_pool | python_overhead | 1.6709 | 52.2169 | 0.190 |  |
| segmented_kernel | attention | 13.7744 | 430.4504 | 0.660 | * |
| segmented_kernel | score_update | 0.0000 | 0.0000 | 0.000 |  |
| segmented_kernel | index_maintenance | 3.6734 | 114.7923 | 0.176 |  |
| segmented_kernel | quantize_dequantize | 1.7232 | 53.8501 | 0.083 |  |
| segmented_kernel | python_overhead | 1.6915 | 52.8582 | 0.081 |  |

## Section profile (prefill)

| control | section | seconds | fraction | hotspot |
| --- | --- | ---: | ---: | :---: |
| dense_dequant | attention | 0.0207 | 0.135 |  |
| dense_dequant | score_update | 0.0390 | 0.255 |  |
| dense_dequant | index_maintenance | 0.0000 | 0.000 |  |
| dense_dequant | quantize_dequantize | 0.0413 | 0.270 |  |
| dense_dequant | python_overhead | 0.0519 | 0.339 | * |
| logical_dual_pool | attention | 0.0207 | 0.062 |  |
| logical_dual_pool | score_update | 0.0398 | 0.119 |  |
| logical_dual_pool | index_maintenance | 0.0000 | 0.000 |  |
| logical_dual_pool | quantize_dequantize | 0.2190 | 0.658 | * |
| logical_dual_pool | python_overhead | 0.0533 | 0.160 |  |
| segmented_kernel | attention | 0.0204 | 0.066 |  |
| segmented_kernel | score_update | 0.0350 | 0.113 |  |
| segmented_kernel | index_maintenance | 0.0000 | 0.000 |  |
| segmented_kernel | quantize_dequantize | 0.2087 | 0.672 | * |
| segmented_kernel | python_overhead | 0.0466 | 0.150 |  |

## Acceptance checks

- Profile hotspot: **attention** (66.0% of attention-forward time; 13.7744 s)
- [x] profile_hotspot_identified
- [x] same_output_length
- [x] same_timed_tokens
- [ ] output_equivalence
- [x] kv_state_equivalence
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
