Reference (100 fixed test instances): nearest neighbor = 3.241, random tour = 5.200

| Group | Config | Seeds | Mean tour length ± std (across seeds) | Gap vs NN (%) | Seeds beating NN | Steps to beat NN (mean) | Train time (s) |
|---|---|---|---|---|---|---|---|
| batch | batch=256 | 5 | 3.367 ± 0.022 | +3.9 | 0/5 | - | 120 |
| batch | batch=32 | 5 | 3.462 ± 0.029 | +6.8 | 0/5 | - | 209 |
| batch | batch=64 | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 165 |
| clip | clip=0.1 | 5 | 3.374 ± 0.031 | +4.1 | 0/5 | - | 177 |
| clip | clip=0.2 | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 180 |
| clip | clip=0.3 | 5 | 3.399 ± 0.047 | +4.9 | 0/5 | - | 192 |
| epochs | epochs=10 | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 154 |
| epochs | epochs=20 | 5 | 3.447 ± 0.035 | +6.4 | 0/5 | - | 204 |
| epochs | epochs=3 | 5 | 3.476 ± 0.023 | +7.2 | 0/5 | - | 135 |
| gae | lambda=0.8 | 5 | 3.480 ± 0.034 | +7.4 | 0/5 | - | 193 |
| gae | lambda=0.95 | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 187 |
| gae | lambda=1.0 | 5 | 3.384 ± 0.022 | +4.4 | 0/5 | - | 160 |
| normalize | norm=off | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 163 |
| normalize | norm=on | 5 | 3.371 ± 0.013 | +4.0 | 0/5 | - | 122 |
| reward | final | 5 | 3.420 ± 0.030 | +5.5 | 0/5 | - | 153 |
| reward | step | 5 | 3.366 ± 0.020 | +3.8 | 0/5 | - | 167 |