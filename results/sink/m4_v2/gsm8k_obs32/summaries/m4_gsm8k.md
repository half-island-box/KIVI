| mode | accuracy | correct | total | mean_new_tokens | seconds | peak_mem_gb | kept | quantized | evicted | ms_per_step | skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_static | 0.7650 | 153 | 200 | 84.5200 | 1536.7507 | 15.6515 | 0 | 0 | 0 | - | False |
| dynamic_threshold | 0.7600 | 152 | 200 | 84.4350 | 2360.3194 | 15.6556 | 6176 | 345376 | 0 | 2.4148 | False |
| dynamic_score_rank | 0.7750 | 155 | 200 | 84.5100 | 2461.4688 | 15.6556 | 27692 | 324340 | 21516 | 2.5931 | False |
