# box-vllm-omni-910b1-937-v3.tar.gz byte shards

Split of the published v3 archive into ordinary Git blobs so it can be fetched
without the GitHub Release endpoint. Concatenate in order and verify the total.

- total bytes: 20798661
- total SHA-256: `0dc328f1b1fdf23e4d6f62ed51c0c8049d187c352576a647c5ed1e92a5ae3e3f`
- shards: 10 at 2097152 bytes, last one shorter

| # | file | bytes | SHA-256 |
| --- | --- | --- | --- |
| 1 | `part-01.bin` | 2097152 | `6e11e921c0bf6fe2f51ea95071d6ab348ed3fc6c51d8060b6bf3588693258f60` |
| 2 | `part-02.bin` | 2097152 | `09f016bb3f47ab51a95c8943a24dba368af5b02402bdf1fc66061b6795fa33f4` |
| 3 | `part-03.bin` | 2097152 | `02b0bf5551d3bd33940c2c954a79c1637946a20547b65e7ade4299792daa0fad` |
| 4 | `part-04.bin` | 2097152 | `ef22b896e3232413d86b44e1babab8bb71e9f1e7c63b01b6fbc8d1cc5d5384ec` |
| 5 | `part-05.bin` | 2097152 | `8cd2c7014347a0ca30fa1967743e27fbbf51d8f79dc8e293285e64a5106a5c4c` |
| 6 | `part-06.bin` | 2097152 | `55bb417453f1e6a7ecd76dabfe67c76a9fc184dc69806f208d1fcaf46348f1be` |
| 7 | `part-07.bin` | 2097152 | `fd269c06d89df16daeda934836aad313d51836c22a0a68223bfb762f6386e862` |
| 8 | `part-08.bin` | 2097152 | `5c824ff0bfbf025d431b6c7440a1c016cc304fb4ad8690f7a5e0336de51aac39` |
| 9 | `part-09.bin` | 2097152 | `242339c2a73981472d94752eb9732dcfe5aec595b9d2b8311db6d9c5e6c5a25d` |
| 10 | `part-10.bin` | 1924293 | `49829f210d1ce8b44404999add18c309847666f04085d0c474fb2b5ee946cd0d` |

## Reassemble

```bash
cat part-01.bin part-02.bin part-03.bin part-04.bin part-05.bin \
    part-06.bin part-07.bin part-08.bin part-09.bin part-10.bin > box-vllm-omni-910b1-937-v3.tar.gz
sha256sum box-vllm-omni-910b1-937-v3.tar.gz
# 0dc328f1b1fdf23e4d6f62ed51c0c8049d187c352576a647c5ed1e92a5ae3e3f
wc -c box-vllm-omni-910b1-937-v3.tar.gz
# 20798661
```
