### Figshare (independent test set), per photo, mean of seeds 0 and 1

| Method | Scenario | Accuracy (%) | QWK | Not Fresh called Highly Fresh (%) |
|---|---|---|---|---|
| FocalCORN-Swin (earlier model) | D | 26.4 | -0.076 | 100.0 |
| PAOA light | C | 68.9 | 0.649 | 6.0 |
| PAOA light | R | 44.9 | 0.284 | 21.8 |
| PAOA light | D | 29.4 | 0.100 | 61.1 |
| PAOA full | C | 70.5 | 0.662 | 9.4 |
| PAOA full | R | 38.3 | 0.258 | 10.1 |
| PAOA full | D | 26.8 | 0.027 | 61.8 |

Always predicting Not Fresh: 43.0 % of all photos, 43.9 % of the photos graded in R.

### Figshare accuracy per species (%), per photo

| Species | Highly Fresh / Fresh / Not Fresh (%) | C light | C full | D light | D full |
|---|---|---|---|---|---|
| Pangas | 37.7 / 17.1 / 45.2 | 62.9 | 64.4 | 34.4 | 37.5 |
| Rohu | 30.2 / 23.4 / 46.4 | 81.9 | 82.9 | 35.0 | 23.8 |
| Tilapia | 17.6 / 43.9 / 38.5 | 63.2 | 65.5 | 20.9 | 20.6 |

### MFED development set, mean of seeds 0 and 1

| Method | Scenario | Photo acc (%) | Photo QWK | Photo NF->HF (%) | Fish acc (%) | Fish QWK | Fish NF->HF (%) |
|---|---|---|---|---|---|---|---|
| FocalCORN-Swin (earlier model) | D | 39.5 | 0.090 | 74.4 | 40.4 | 0.099 | 75.0 |
| PAOA light | R | 54.4 | 0.512 | 11.7 | 56.4 | 0.546 | 9.2 |
| PAOA light | C | 59.5 | 0.586 | 12.4 | 63.9 | 0.648 | 8.4 |
| PAOA light | D | 44.2 | 0.222 | 55.4 | 42.8 | 0.212 | 55.6 |
| PAOA full | R | 55.7 | 0.549 | 6.7 | 58.8 | 0.597 | 3.9 |
| PAOA full | C | 62.4 | 0.625 | 8.7 | 66.5 | 0.686 | 5.2 |
| PAOA full | D | 51.9 | 0.425 | 22.7 | 54.8 | 0.465 | 19.4 |

### Components of PAOA light on Figshare, accuracy per photo (%), mean of two seeds

- : this scenario is graded exactly as with all components.

| Variant | C | R | D | C: Not Fresh called Highly Fresh (%) |
|---|---|---|---|---|
| All components | 68.9 | 44.9 | 29.4 | 6.0 |
| No adaptation (zero shift, source direction and cuts) | 28.9 | 28.4 | 28.9 | 64.0 |
| Shift only | 39.9 | 34.0 | - | 10.3 |
| No shift | 69.1 | 44.3 | - | 6.9 |
| MAP without the anchoring prior | 70.6 | 42.9 | - | 4.1 |
| No pseudo-labels | - | 43.2 | - | 6.0 |
| Few-shot only: nearest class mean of the calibration set | 65.1 | - | - | 11.1 |
