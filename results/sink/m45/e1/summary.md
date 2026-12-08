# E1: prefix-detection regression

- generated: 2026-12-08T13:28:38+00:00
- stability threshold: 0.90
- passed: yes

| case | fp | expected | support | stability | registry key |
| --- | ---: | --- | --- | ---: | --- |
| default | 2 | [2] | [0, 29, 29, 29, 29, 29, 29, 29] | 1.000 | a6abe0f443bb99fe |
| no_template | 1 | [0, 1] | [26, 26, 26, 27, 27, 28, 28, 28] | 1.000 | 7123980aaf094b06 |
| no_bos | 1 | [0, 1] | [25, 25, 25, 26, 26, 27, 27, 27] | 1.000 | 5db2c1927ec4ba82 |
| system | 2 | any | [0, 29, 29, 29, 29, 29, 29, 29] | 1.000 | f6315f07e3ce32fe |

## Checks

- [PASS] `default:fp`: fp=2, expected [2]
- [PASS] `no_template:fp`: fp=1, expected [0, 1]
- [PASS] `no_bos:fp`: fp=1, expected [0, 1]
- [PASS] `system:fp`: fp=2 (any)
- [PASS] `default:token-ids`: 2 ids for fp=2
- [PASS] `default:bootstrap-stability`: stability=1.000 >= 0.90; distribution={'2': 1000}
- [PASS] `default:bootstrap-matches-full`: base_fp=2 vs fp=2
- [PASS] `no_template:token-ids`: 1 ids for fp=1
- [PASS] `no_template:bootstrap-stability`: stability=1.000 >= 0.90; distribution={'1': 1000}
- [PASS] `no_template:bootstrap-matches-full`: base_fp=1 vs fp=1
- [PASS] `no_bos:token-ids`: 1 ids for fp=1
- [PASS] `no_bos:bootstrap-stability`: stability=1.000 >= 0.90; distribution={'1': 1000}
- [PASS] `no_bos:bootstrap-matches-full`: base_fp=1 vs fp=1
- [PASS] `system:token-ids`: 2 ids for fp=2
- [PASS] `system:bootstrap-stability`: stability=1.000 >= 0.90; distribution={'2': 1000}
- [PASS] `system:bootstrap-matches-full`: base_fp=2 vs fp=2
- [PASS] `default:registry-entry`: key=a6abe0f443bb99fe
- [PASS] `default:registry-fp`: entry fp=2 vs detected 2
- [PASS] `no_template:registry-entry`: key=7123980aaf094b06
- [PASS] `no_template:registry-fp`: entry fp=1 vs detected 1
- [PASS] `no_bos:registry-entry`: key=5db2c1927ec4ba82
- [PASS] `no_bos:registry-fp`: entry fp=1 vs detected 1
- [PASS] `system:registry-entry`: key=f6315f07e3ce32fe
- [PASS] `system:registry-fp`: entry fp=2 vs detected 2
- [PASS] `registry:distinct-keys`: 4 distinct / 4 cases
- [PASS] `registry:distinct-template-hashes`: ['9de4b64693b59a14', '1c1c34eec4be68f1', 'd360233e7fe1a420', 'a3f8e7173f8c768c']
