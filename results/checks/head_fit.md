# Bridge head (145 training questions, out of fold; position: corpus)

## Round 1: 134 open hops, 120 with a candidate

| ranking | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- |
| the loop's new events (100) | 60 | | | | |
| head | 75 | 96 | 104 | 112 | 118 |
| question match alone (embedder) | 35 | 45 | 56 | 63 | 76 |
| word activation alone | 35 | 44 | 53 | 62 | 75 |
| seed match alone (embedder) | 17 | 35 | 43 | 54 | 72 |
| BM25 over all candidates | 19 | 31 | 41 | 49 | 68 |

head@100 - loop: +0.303 hops a question [+0.214, +0.393]

## Round 2: 74 open hops, 58 with a candidate

| ranking | @20 | @50 | @100 |
| --- | --- | --- | --- |
| the loop's new events (20) | 3 | | |
| head | 27 | 40 | 45 |
| question match alone (embedder) | 20 | 27 | 31 |
| word activation alone | 2 | 6 | 8 |
| seed match alone (embedder) | 6 | 17 | 19 |
| BM25 over all candidates | 7 | 8 | 9 |

head@20 - loop: +0.166 hops a question [+0.103, +0.234]

Largest standardized weights (full fit): tq_cos +0.580, dt_seed -0.427, z_dt_seed -0.414, z_tq_cos +0.373, seed_w +0.236, ph2_seed +0.198, ts_max +0.180, seed_g -0.163, z_len +0.131, len +0.126, z_ph2_seed +0.125, seed_rank -0.124

candidates, median: 12574.0
# Bridge head (145 training questions, out of fold; position: passage)

## Round 1: 134 open hops, 120 with a candidate

| ranking | @20 | @50 | @100 | @200 | @500 |
| --- | --- | --- | --- | --- | --- |
| the loop's new events (100) | 60 | | | | |
| head | 69 | 83 | 91 | 101 | 106 |
| question match alone (embedder) | 35 | 45 | 56 | 63 | 76 |
| word activation alone | 35 | 44 | 53 | 62 | 75 |
| seed match alone (embedder) | 17 | 35 | 43 | 54 | 72 |
| BM25 over all candidates | 19 | 31 | 41 | 49 | 68 |

head@100 - loop: +0.214 hops a question [+0.138, +0.290]

## Round 2: 74 open hops, 58 with a candidate

| ranking | @20 | @50 | @100 |
| --- | --- | --- | --- |
| the loop's new events (20) | 3 | | |
| head | 22 | 33 | 38 |
| question match alone (embedder) | 20 | 27 | 31 |
| word activation alone | 2 | 6 | 8 |
| seed match alone (embedder) | 6 | 17 | 19 |
| BM25 over all candidates | 7 | 8 | 9 |

head@20 - loop: +0.131 hops a question [+0.076, +0.186]

Largest standardized weights (full fit): tq_cos +0.712, z_tq_cos +0.372, ts_mean +0.259, best_act_rank -0.201, seed_g -0.187, z_len +0.176, len +0.173, ph2_seed +0.161, z_seed_g -0.158, seed_w +0.147, z_max_idf +0.147, z_seed_w +0.142

