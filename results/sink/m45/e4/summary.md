# E4: large residual window vs protected prefill

- protected: `pred/Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128/multi_news.jsonl` (`R=128 + 320 protection`)
- residual:  `pred/Meta-Llama-3.1-8B-Instruct_m45-r1024-kivi_default_4096_2bits_group32_residual1024/multi_news.jsonl` (`R=1024, no protection`)
- task: multi_news, samples: 200
- bootstrap: 10000 draws, seed 0, 95% CI

| metric | value |
| --- | ---: |
| protected mean | 27.28 |
| residual mean | 27.06 |
| mean Δ (protected − residual) | +0.21 |
| median Δ | -0.10 |
| 95% CI | [-0.25, +0.67] |
| wins / losses / ties | 95 / 105 / 0 |
| sign-test p | 0.525 |
| non-inferior at margin +0.00 | NO |

Verdict: the protection row is non-inferior to the large residual window when `mean Δ >= -margin` and the CI lower bound stays above `-margin`.
