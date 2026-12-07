| mode | accuracy | correct | total | mean_new_tokens | seconds | peak_mem_gb | kept | quantized | evicted | ms_per_step | skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined_static | 0.7650 | 153 | 200 | 84.5200 | 1507.8746 | 15.6515 | 0 | 0 | 0 | - | False |
| dynamic_threshold | 0.7700 | 154 | 200 | 84.2150 | 2525.3434 | 15.6537 | 6400 | 445408 | 0 | 2.6866 | False |
| dynamic_score_rank | 0.7600 | 152 | 200 | 83.9650 | 2647.2264 | 15.6537 | 32016 | 418192 | 25616 | 2.9166 | False |
