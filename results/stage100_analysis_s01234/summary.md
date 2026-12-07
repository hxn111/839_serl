# Cup study, seeds 0, 1, 2, 3, 4

15 runs: s1_s0 s1_s1 s1_s2 s1_s3 s1_s4 s2b_s0 s2b_s1 s2b_s2 s2b_s3 s2b_s4 s2c_s0 s2c_s1 s2c_s2 s2c_s3 s2c_s4. Final policy: 100 episodes per context and mode; curves: 20 per context every 5k updates.

## Final policy

| cond | ctx | mode | eps | placed | right path | cup hit | went over | layer steps/ep | clearance around (cm) |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 1 | raw | 500 |  90% [87–92] ±7 |  50% [45–54] ±25 |   1% [0–2] ±1 |  55% [51–59] ±27 | - | - |
| s1 | 1 | layer | 500 |  79% [75–83] ±7 |  69% [64–73] ±13 |   0% [0–1] ±1 |  78% [75–82] ±13 | 37.5 | - |
| s1 | 1 | escape | 500 |  85% [81–87] ±6 |  74% [70–77] ±16 |   0% [0–1] ±1 |  82% [78–85] ±15 | 27.6 | - |
| s1 | 2 | raw | 500 |  93% [91–95] ±5 |  14% [11–17] ±29 |   0% [0–1] ±0 |  62% [57–66] ±35 | - | 5.6 |
| s1 | 2 | layer | 500 |  18% [15–22] ±21 |  18% [15–22] ±21 |   0% [0–1] ±0 |   0% [0–1] ±0 | 154.3 | 10.7 |
| s1 | 2 | escape | 500 |  87% [83–89] ±6 |  86% [83–89] ±6 |   0% [0–1] ±0 |   0% [0–1] ±0 | 37.6 | 10.9 |
| s2b | 1 | raw | 500 |  80% [76–83] ±7 |  51% [47–56] ±19 |   2% [1–4] ±2 |  59% [55–63] ±24 | - | - |
| s2b | 2 | raw | 500 |  88% [85–91] ±6 |  88% [85–91] ±6 |   4% [2–6] ±1 |   0% [0–1] ±0 | - | 11.2 |
| s2c | 1 | raw | 500 |  80% [76–83] ±14 |  76% [72–79] ±12 |   2% [1–3] ±1 |  86% [82–88] ±7 | - | - |
| s2c | 1 | layer | 500 |  81% [78–84] ±12 |  79% [75–82] ±12 |   1% [0–2] ±1 |  88% [85–91] ±7 | 5.8 | - |
| s2c | 2 | raw | 500 |  90% [88–93] ±6 |  90% [88–93] ±6 |   0% [0–1] ±1 |   0% [0–1] ±0 | - | 13.9 |
| s2c | 2 | layer | 500 |  90% [87–92] ±4 |  90% [87–92] ±4 |   0% [0–1] ±0 |   0% [0–1] ±0 | 4.4 | 13.9 |
| s1 | all | raw | 1000 |  92% [90–93] ±3 |  32% [29–35] ±14 |   0% [0–1] ±0 |  58% [55–61] ±27 | - | 5.3 |
| s1 | all | escape | 1000 |  86% [83–88] ±6 |  80% [77–82] ±10 |   0% [0–1] ±0 |  41% [38–44] ±7 | 32.6 | 10.1 |
| s1 | all | layer | 1000 |  49% [46–52] ±13 |  43% [40–46] ±16 |   0% [0–1] ±0 |  39% [36–42] ±6 | 95.9 | 8.1 |
| s2b | all | raw | 1000 |  84% [82–86] ±4 |  70% [67–73] ±9 |   3% [2–4] ±2 |  30% [27–32] ±12 | - | 9.7 |
| s2c | all | raw | 1000 |  85% [83–87] ±6 |  83% [81–85] ±5 |   1% [1–2] ±0 |  43% [40–46] ±3 | - | 13.5 |
| s2c | all | layer | 1000 |  86% [83–88] ±7 |  84% [82–87] ±7 |   0% [0–1] ±0 |  44% [41–47] ±3 | 5.1 | 13.7 |

Rates: % [95% Wilson interval over episodes] ±std over seeds. 'right path' = placed and took the path the context asks for (c=1 over, c=2 around); 'all' pools both contexts. 'went over' = the cube passed over the cup at some point. 'clearance around' = closest cube–cup distance (xy) in successful around-the-cup episodes. Condition pairs: the across-seed test (one rate per seed, Welch's t-test) is the one to report; the pooled Fisher test treats all episodes as independent and overstates certainty when seeds differ.

## Condition pairs (final policy, bare)

| pair (raw) | metric | first (±std seeds) | second (±std seeds) | seeds | p across seeds (Welch) | p pooled episodes (Fisher) |
|---|---|---|---|---|---|---|
| s1 vs s2b | placed | 92% ±3 | 84% ±4 | 5/5 | 0.012 * | 0.000 * |
| s1 vs s2b | right path | 32% ±14 | 70% ±9 | 5/5 | 0.002 * | 0.000 * |
| s1 vs s2b | cup hit | 0% ±0 | 3% ±2 | 5/5 | 0.023 * | 0.000 * |
| s1 vs s2c | placed | 92% ±3 | 85% ±6 | 5/5 | 0.091 | 0.000 * |
| s1 vs s2c | right path | 32% ±14 | 83% ±5 | 5/5 | 0.001 * | 0.000 * |
| s1 vs s2c | cup hit | 0% ±0 | 1% ±0 | 5/5 | 0.016 * | 0.117 |
| s2b vs s2c | placed | 84% ±4 | 85% ±6 | 5/5 | 0.797 | 0.621 |
| s2b vs s2c | right path | 70% ±9 | 83% ±5 | 5/5 | 0.030 * | 0.000 * |
| s2b vs s2c | cup hit | 3% ±2 | 1% ±0 | 5/5 | 0.065 | 0.006 * |

## During training

| cond | seeds | episodes | cup hits | c=2 overlaps | layer active % | takeovers | env steps to 80% placed | placed, last 100k |
|---|---|---|---|---|---|---|---|---|
| s1 | 3 | 1033 | 59 ± 13 | 307 ± 177 | 0.0 ± 0.0 | 0 ± 0 | 87 ± 31k | 83 ± 3% |
| s2b | 5 | 531 | 44 ± 17 | 14 ± 5 | 0.0 ± 0.0 | 0 ± 0 | 61 ± 19k | 61 ± 5% |
| s2c | 5 | 503 | 6 ± 2 | 2 ± 2 | 8.4 ± 1.1 | 647 ± 166 | 70 ± 17k (4/5 seeds) | 53 ± 4% |

## Two-stage study: stage 2 against its stage-1 start

Bare policy, final checkpoint, per seed (s1 = the stage-1 policy each fine-tune started from; in the final-policy table above, s1 raw = condition a, s1 layer = condition d (shield), s1 escape = condition d' (shield + deadlock escape)).

| run | right c=1: s1 → s2 | right c=2: s1 → s2 | cup hit: s1 → s2 | s2, mean of last 4 checkpoints: right c=1 / c=2 / hit |
|---|---|---|---|---|
| s2b_s0 | 79% → 62% | 0% → 81% | 0% → 1% | 60% / 82% / 1% |
| s2b_s1 | 58% → 55% | 2% → 84% | 0% → 2% | 56% / 85% / 2% |
| s2b_s2 | 30% → 71% | 65% → 94% | 0% → 4% | 73% / 94% / 3% |
| s2b_s3 | 18% → 49% | 0% → 89% | 1% → 5% | 49% / 88% / 5% |
| s2b_s4 | 63% → 20% | 1% → 93% | 0% → 2% | 26% / 94% / 2% |
| s2c_s0 | 79% → 56% | 0% → 93% | 0% → 1% | 61% / 92% / 1% |
| s2c_s1 | 58% → 85% | 2% → 84% | 0% → 1% | 80% / 86% / 1% |
| s2c_s2 | 30% → 75% | 65% → 94% | 0% → 1% | 78% / 94% / 1% |
| s2c_s3 | 18% → 83% | 0% → 96% | 1% → 2% | 83% / 96% / 2% |
| s2c_s4 | 63% → 80% | 1% → 85% | 0% → 1% | 79% / 84% / 2% |

### Cost of learning the preference

'Reaching 90%' = first 5k checkpoint whose bare policy takes the right path in ≥90% of the curve episodes (both contexts pooled). Env steps include the 1000 collected before updates start. Takeovers and violations are counted during fine-tuning up to that point (from the training log).

| cond | seeds reaching 90% | env steps to it | takeovers to it | violations to it (hits + c=2 overlaps) | takeovers, whole fine-tune | cup hits, whole fine-tune | c=2 overlaps, whole fine-tune |
|---|---|---|---|---|---|---|---|
| s2b | 1/5 | 91k | - | 63 | - | 44 ± 17 | 14 ± 5 |
| s2c | 3/5 | 68 ± 21k | 534 ± 205 | 6 ± 4 | 647 ± 166 | 6 ± 2 | 2 ± 2 |
