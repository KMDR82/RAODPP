# RAOD++: study summary
_generated 2026-08-29 03:25_

| exp   |   mAP50 |   mAP50_95 |   ms_mean |     fps |   power_w |   imgsz |   n | note                                 |
|:------|--------:|-----------:|----------:|--------:|----------:|--------:|----:|:-------------------------------------|
| E0    |  0.331  |     0.1863 |    5.0015 | 200.244 |   58.2652 |     640 |  10 | baseline @640 (v1)                   |
| E1    |  0.3271 |     0.1839 |  nan      | nan     |  nan      |     640 |  10 | control: +20 ep, same data           |
| E2    |  0.3267 |     0.1838 |  nan      | nan     |  nan      |     640 |  10 | control: self-training pseudo-labels |
| E3    |  0.3276 |     0.1845 |  nan      | nan     |  nan      |     640 |  10 | control: random-neighbour paste      |
| E4    |  0.3276 |     0.1845 |  nan      | nan     |  nan      |     640 |  10 | treatment: kNN retrieval paste       |
| E5    |  0.3285 |     0.1849 |  nan      | nan     |  nan      |     640 |  10 | treatment: full RAOD++               |
| F3    |  0.33   |     0.1854 |  nan      | nan     |  nan      |     640 |   3 | from scratch: random paste           |
| F5    |  0.331  |     0.1859 |  nan      | nan     |  nan      |     640 |   3 | from scratch: RAOD++                 |
| F5b15 |  0.3313 |     0.1861 |  nan      | nan     |  nan      |     640 |   1 | from scratch: RAOD++ budget 15       |
| F5b30 |  0.3179 |     0.1786 |  nan      | nan     |  nan      |     640 |   1 | from scratch: RAOD++ budget 30       |
| R960  |  0.4284 |     0.2539 |    5.5039 | 181.73  |   71.2468 |     960 |   3 | resolution 960                       |
| R1280 |  0.4899 |     0.2985 |    6.6076 | 151.736 |   85.851  |    1280 |   3 | resolution 1280                      |
| S640  |  0.3884 |     0.2239 |    4.9773 | 200.926 |   94.6764 |     640 |   3 | capacity yolov8s @640                |
| S960  |  0.4892 |     0.2951 |    5.6096 | 178.466 |  128.145  |     960 |   3 | capacity yolov8s @960                |
| P640  |  0.3564 |     0.2077 |    5.5084 | 181.544 |   68.3352 |     640 |   3 | P2 head @640                         |
| P960  |  0.4426 |     0.2667 |    6.1667 | 162.281 |   95.7663 |     960 |   3 | P2 head @960                         |
| R1536 |  0.5245 |     0.3249 |    7.1621 | 139.826 |  108.897  |    1536 |   3 |                                      |
| S1280 |  0.5423 |     0.336  |    7.5068 | 133.328 |  143.363  |    1280 |   3 |                                      |

Every number here comes from `output/runs.csv`; nothing is typed by hand.
Per-run detail: `output/runs.csv`. Figure sources: `output/figdata/`.