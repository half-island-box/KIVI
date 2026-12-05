| mode | accuracy | correct | total | mean_new_tokens | seconds | peak_mem_gb | kept | quantized | evicted | ms_per_step | skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi_default | 0.7050 | 141 | 200 | 86.8800 | 1477.2287 | 15.5065 | - | - | - | - | False |
| combined_static | 0.7600 | 152 | 200 | 83.7100 | 1554.2341 | 15.6508 | 0 | 0 | 0 | - | False |
| dynamic_immediate | 0.7650 | 153 | 200 | 83.6850 | 2775.6732 | 15.6510 | 31094 | 519626 | 24494 | 3.1746 | False |
| dynamic_threshold | 0.7700 | 154 | 200 | 83.2450 | 2034.1155 | 15.6667 | 791 | 21673 | 0 | 1.8061 | False |
| dynamic_score_rank | 0.7700 | 154 | 200 | 83.2800 | 2093.7375 | 15.6667 | 2741 | 19947 | 1950 | 1.8681 | False |
