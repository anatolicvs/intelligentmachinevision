### Part I: SAC+BC, BC weight alpha

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | a30 | 70 | 34 | 98 | 97, 98 |
| cube-single | a100 | 92 | 6 | 97 | 95, 99 |
| cube-single | a300 | 96 | 8 | 93 | 92, 94 |
| cube-single | a1000 | 82 | 30 | 52 | 69, 35 |

### Part I: FQL, BC weight alpha

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | a10 | 16 | 16 | 8 | 17, 0 |
| cube-single | a30 | 66 | 56 | 31 | 32, 30 |
| cube-single | a100 | 86 | 46 | 67 | 63, 71 |
| cube-single | a300 | 90 | 14 | 88 | 81, 94 |
| cube-single | a1000 | 90 | 8 | 96 | 97, 96 |

### Part II: SAC+BC, BC weight alpha

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-double | a30 | 18 | 10 | 24 | 1, 48 |
| cube-double | a100 | 34 | 32 | 6 | 11, 1 |
| cube-double | a300 | 32 | 32 | 0 | 0, 1 |
| cube-double | a1000 | 6 | 6 | 0 | 0, 0 |
| antsoccer | a30 | 4 | 4 | 0 | 1, 0 |
| antsoccer | a100 | 2 | 2 | 0 | 0, 0 |
| antsoccer | a300 | 4 | 4 | 0 | 1, 0 |
| antsoccer | a1000 | 0 | 0 | 0 | 0, 0 |

### Part II: FQL, BC weight alpha

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-double | a10 | 4 | 4 | 1 | 2, 0 |
| cube-double | a100 | 28 | 28 | 1 | 2, 0 |
| cube-double | a300 | 40 | 40 | 0 | 0, 0 |
| cube-double | a1000 | 8 | 8 | 2 | 0, 5 |
| antsoccer | a3 | 10 | 10 | 0 | 0, 0 |
| antsoccer | a10 | 40 | 40 | 0 | 0, 1 |
| antsoccer | a30 | 4 | 2 | 2 | 0, 3 |
| antsoccer | a100 | 0 | 0 | 0 | 1, 0 |

### Part II (4.1): FQL with K offline transitions in the online buffer

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | a300_k10000 | 90 | 2 | 98 | 100, 95 |
| cube-single | a300_k100000 | 90 | -6 | 100 | 100, 99 |
| cube-single | a300_k1000000 | 90 | -8 | 97 | 96, 98 |
| cube-double | a300_k10000 | 40 | -4 | 62 | 58, 65 |
| cube-double | a300_k100000 | 40 | -4 | 95 | 96, 94 |
| cube-double | a300_k1000000 | 40 | 0 | 86 | 94, 78 |
| antsoccer | a10_k10000 | 40 | 30 | 2 | 0, 3 |
| antsoccer | a10_k100000 | 40 | 0 | 44 | 33, 54 |
| antsoccer | a10_k1000000 | 40 | 0 | 62 | 60, 65 |

### Part II (4.2): WSRL, no update in the first W online steps

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | a300_w1000 | 90 | 12 | 98 | 98, 97 |
| cube-single | a300_w5000 | 90 | 6 | 94 | 91, 96 |
| cube-single | a300_w20000 | 90 | -4 | 97 | 99, 95 |
| cube-double | a300_w1000 | 40 | 38 | 4 | 0, 7 |
| cube-double | a300_w5000 | 40 | 6 | 43 | 33, 53 |
| cube-double | a300_w20000 | 40 | 10 | 44 | 48, 41 |
| antsoccer | a10_w1000 | 40 | 38 | 1 | 2, 0 |
| antsoccer | a10_w5000 | 40 | 36 | 8 | 12, 5 |
| antsoccer | a10_w20000 | 40 | -2 | 20 | 16, 24 |

### Part II (4.3): IFQL, expectile

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | e0.85 | 74 | 44 | 70 | 70, 70 |
| cube-single | e0.9 | 76 | 46 | 73 | 78, 67 |
| cube-single | e0.95 | 82 | 36 | 94 | 93, 94 |
| cube-double | e0.85 | 18 | 2 | 24 | 0, 47 |
| cube-double | e0.9 | 36 | 36 | 8 | 8, 7 |
| cube-double | e0.95 | 62 | 36 | 34 | 64, 4 |
| antsoccer | e0.85 | 20 | 16 | 2 | 4, 1 |
| antsoccer | e0.9 | 30 | 30 | 0 | 1, 0 |
| antsoccer | e0.95 | 24 | 24 | 0 | 0, 1 |

### Part II (4.4): DSRL, noise scale

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | n0.8 | 90 | 32 | 60 | 59, 61 |
| cube-single | n1.0 | 92 | 8 | 80 | 86, 75 |
| cube-single | n1.2 | 84 | 6 | 72 | 79, 65 |
| cube-double | n0.8 | 70 | 46 | 24 | 48, 0 |
| cube-double | n1.0 | 32 | 26 | 4 | 0, 8 |
| cube-double | n1.2 | 46 | 32 | 20 | 2, 39 |
| antsoccer | n0.8 | 40 | 40 | 0 | 1, 0 |
| antsoccer | n1.0 | 20 | 20 | 2 | 2, 2 |
| antsoccer | n1.2 | 20 | 20 | 0 | 0, 0 |

### Part II (4.5): QSM, inverse temperature and alpha

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | i10_a10 | 2 | -6 | 57 | 67, 46 |
| cube-single | i10_a30 | 32 | 22 | 80 | 79, 80 |
| cube-single | i10_a100 | 90 | 4 | 100 | 100, 99 |
| cube-single | i30_a10 | 0 | -6 | 37 | 47, 27 |
| cube-single | i30_a30 | 0 | 0 | 34 | 45, 22 |
| cube-single | i30_a100 | 78 | 38 | 98 | 98, 98 |
| cube-single | i100_a10 | 0 | 0 | 2 | 4, 0 |
| cube-single | i100_a30 | 0 | 0 | 0 | 0, 0 |
| cube-single | i100_a100 | 8 | 8 | 54 | 46, 62 |
| cube-double | i10_a10 | 0 | 0 | 0 | 0, 0 |
| cube-double | i10_a30 | 0 | 0 | 0 | 0, 0 |
| cube-double | i10_a100 | 34 | 34 | 0 | 0, 0 |
| cube-double | i30_a10 | 0 | 0 | 0 | 0, 0 |
| cube-double | i30_a30 | 16 | 16 | 0 | 0, 0 |
| cube-double | i30_a100 | 8 | 8 | 2 | 0, 5 |
| cube-double | i100_a10 | 0 | 0 | 0 | 0, 0 |
| cube-double | i100_a30 | 0 | 0 | 0 | 0, 0 |
| cube-double | i100_a100 | 2 | 2 | 1 | 0, 2 |
| antsoccer | i10_a10 | 20 | 20 | 0 | 1, 0 |
| antsoccer | i10_a30 | 6 | 6 | 0 | 0, 0 |
| antsoccer | i10_a100 | 2 | 2 | 0 | 0, 0 |
| antsoccer | i30_a10 | 2 | 2 | 0 | 0, 0 |
| antsoccer | i30_a30 | 20 | 20 | 0 | 0, 0 |
| antsoccer | i30_a100 | 4 | 4 | 0 | 0, 0 |
| antsoccer | i100_a10 | 0 | 0 | 0 | 0, 0 |
| antsoccer | i100_a30 | 0 | 0 | 0 | 0, 0 |
| antsoccer | i100_a100 | 24 | 22 | 0 | 0, 0 |

### Part III: seven methods, fresh seeds

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-double | dsrl_n0.8 | 52 | 41 | 13 +- 17 | 0, 0, 30, 5, 0, 57, 11, 2 |
| cube-double | ifql_e0.95 | 28 | 21 | 17 +- 25 | 0, 9, 40, 0, 0, 3, 0, 82 |
| cube-double | offline_a300_k100000 | 40 | -16 | 92 +- 7 | 95, 83, 98, 99, 95, 97, 76, 93 |
| cube-double | qsm_i30_a100 | 10 | 10 | 0 +- 0 | 0, 0, 0, 0, 0, 0, 0, 0 |
| cube-double | sacbc_a30 | 20 | 14 | 14 +- 13 | 46, 2, 21, 0, 0, 17, 5, 17 |
| cube-double | wsrl_a300_w20000 | 61 | 10 | 78 +- 6 | 81, 82, 71, 85, 64, 81, 85, 79 |
| cube-double | yours_utd2 | 46 | -30 | 99 +- 1 | 100, 98, 99, 100, 100, 96, 100, 98 |
| antsoccer | dsrl_n1.0 | 25 | 25 | 0 +- 0 | 0, 0, 0, 0, 0, 0, 0, 0 |
| antsoccer | fql_a30 | 6 | 6 | 0 +- 0 | 0, 0, 0, 0, 1, 0, 0, 0 |
| antsoccer | ifql_e0.85 | 24 | 24 | 1 +- 2 | 0, 6, 0, 0, 1, 0, 0, 4 |
| antsoccer | offline_a10_k1000000 | 60 | 16 | 59 +- 8 | 60, 44, 57, 61, 68, 51, 76, 56 |
| antsoccer | qsm_i10_a10 | 28 | 28 | 0 +- 0 | 0, 0, 1, 0, 0, 1, 0, 1 |
| antsoccer | wsrl_a10_w20000 | 64 | 9 | 39 +- 8 | 48, 45, 43, 18, 41, 40, 31, 44 |
| antsoccer | yours_c10 | 0 | -2 | 60 +- 5 | 58, 54, 54, 55, 67, 64, 69, 62 |

### Part III: ablation of the own method, fresh seeds

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-double | yours_utd2_h1 | 22 | -2 | 91 +- 4 | 91, 88, 94, 85, 96, 97, 88, 87 |
| cube-double | yours_utd2_n1 | 27 | -32 | 99 +- 1 | 99, 99, 96, 100, 100, 100, 100, 99 |
| cube-double | yours_utd2_r0 | 53 | 34 | 56 +- 39 | 96, 72, 92, 0, 95, 92, 0, 0 |
| antsoccer | yours_c10_h1 | 8 | 8 | 1 +- 1 | 0, 0, 2, 0, 2, 0, 2, 1 |
| antsoccer | yours_c10_n1 | 1 | -3 | 54 +- 7 | 62, 55, 59, 59, 61, 53, 44, 40 |
| antsoccer | yours_c10_r0 | 0 | 0 | 0 +- 0 | 0, 0, 0, 0, 0, 0, 0, 0 |

### Part III: own method, selection seeds

| environment | configuration | success at 500k (%) | dip (points) | final success (%) | final of each seed (%) |
|---|---|---|---|---|---|
| cube-single | c10 | 84 | -16 | 100 | 100, 100 |
| cube-single | full | 76 | -22 | 100 | 100, 100 |
| cube-single | h1 | 66 | -22 | 100 | 100, 100 |
| cube-single | h10 | 64 | -34 | 100 | 100, 100 |
| cube-single | n32 | 78 | -20 | 100 | 100, 100 |
| cube-single | utd2 | 84 | -14 | 100 | 100, 100 |
| cube-double | c10 | 66 | -28 | 99 | 99, 99 |
| cube-double | full | 62 | -14 | 99 | 100, 98 |
| cube-double | h1 | 34 | 12 | 92 | 90, 93 |
| cube-double | h10 | 56 | -22 | 98 | 100, 97 |
| cube-double | n32 | 66 | 0 | 99 | 100, 98 |
| cube-double | utd2 | 70 | -24 | 100 | 99, 100 |
| antsoccer | c10 | 0 | -6 | 59 | 59, 59 |
| antsoccer | full | 0 | 0 | 30 | 31, 30 |
| antsoccer | h1 | 16 | 16 | 2 | 0, 5 |
| antsoccer | h10 | 0 | 0 | 2 | 2, 1 |
| antsoccer | n32 | 0 | 0 | 35 | 35, 35 |
| antsoccer | utd2 | 2 | 2 | 38 | 48, 27 |

### Compute: GPU and CPU monitor per job

| job | GPU utilization (%) | GPU memory peak (%) | CPU busy (%) | updates/s (node) | wall (s) |
|---|---|---|---|---|---|
| 26236138 | 100 | 100 | 50 | 2287 | 1539 |
| 26279349 | 95 | 41 | 34 | 5422 | 31800 |
| 26281552 | 97 | 13 | 14 | 4199 | 9997 |
