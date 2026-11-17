# ComBat parity check (scripts/23_combat_parity.py)

Our ComBat versus neuroCombat on real ABIDE connectivity (NYU and UM_1, all subjects, all non-constant connections). `corr_of_corrections`: correlation between the two implementations' corrections (harmonised minus raw); `max_diff_vs_largest_correction`: largest difference relative to the largest correction.

| eb | protected | max_abs_diff | max_diff_vs_largest_correction | corr_of_corrections |
|---|---|---|---|---|
| False | False | 0.006287 | 0.01593 | 0.9998 |
| False | True | 0.006326 | 0.01591 | 0.9998 |
| True | False | 0.003257 | 0.01126 | 0.9999 |
| True | True | 0.003216 | 0.01094 | 0.9999 |
