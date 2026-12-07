| mode | accuracy | correct | total | mean_new_tokens | seconds | peak_mem_gb | kept | quantized | evicted | ms_per_step | skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_static | 0.7650 | 153 | 200 | 84.5200 | 1512.8714 | 15.6515 | 0 | 0 | 0 | - | False |
| dynamic_threshold | 0.7600 | 152 | 200 | 84.4850 | 2147.1037 | 15.6596 | 4224 | 174080 | 0 | 2.0412 | False |
| dynamic_score_rank | 0.7650 | 153 | 200 | 84.0900 | 2197.3996 | 15.6596 | 16967 | 158809 | 12743 | 2.1353 | False |
