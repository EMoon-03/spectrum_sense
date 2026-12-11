# Extended model: which classifier?

Seven classes (noise, BPSK, QPSK, 8PSK, 16-QAM, AM, FM), 12 features, 120 synthetic captures per class of 4 windows each; a quarter of the captures held out (split by capture). Probes are never trained on. Seeds: 1, 2, 3, 4, 5. Mean ± standard deviation across seeds.

| Classifier | Top-class accuracy | Answered "uncertain" | Accuracy when answered | 2-FSK flagged at 10 dB | OFDM flagged at 10 dB | Tone flagged at 10 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic | 95.4% ± 0.6% | 10.0% ± 1.2% | 98.9% ± 0.5% | 87.2% ± 6.9% | 99.0% ± 1.1% | 0.0% ± 0.0% |
| boosted trees | 95.0% ± 0.8% | 3.4% ± 0.8% | 95.8% ± 1.0% | 87.2% ± 6.9% | 99.0% ± 1.1% | 0.0% ± 0.0% |
| random forest | 94.5% ± 0.9% | 11.0% ± 1.8% | 98.7% ± 0.7% | 87.2% ± 6.9% | 99.2% ± 0.7% | 0.0% ± 0.0% |

## By true class (top-class accuracy, seed 1)

| Class | logistic | boosted trees | random forest |
| --- | ---: | ---: | ---: |
| noise | 100.0% | 100.0% | 100.0% |
| BPSK | 100.0% | 100.0% | 100.0% |
| QPSK | 80.8% | 86.7% | 87.5% |
| 8PSK | 91.0% | 88.0% | 81.0% |
| 16-QAM | 96.4% | 96.4% | 94.3% |
| AM | 100.0% | 100.0% | 100.0% |
| FM | 100.0% | 100.0% | 100.0% |

## By SNR (signal windows, top-class accuracy, seed 1)

| SNR | logistic | boosted trees | random forest |
| --- | ---: | ---: | ---: |
| -2 to 2 dB | 81.1% | 83.9% | 81.1% |
| 2 to 6 dB | 98.4% | 97.9% | 95.7% |
| 6 to 10 dB | 100.0% | 100.0% | 100.0% |
| 10 to 14 dB | 100.0% | 100.0% | 100.0% |

## Confusion matrix, logistic regression (seed 1)

Rows are the true class, columns the top-scoring class.

| | noise | BPSK | QPSK | 8PSK | 16-QAM | AM | FM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **noise** | 144 | 0 | 0 | 0 | 0 | 0 | 0 |
| **BPSK** | 0 | 96 | 0 | 0 | 0 | 0 | 0 |
| **QPSK** | 0 | 0 | 97 | 12 | 11 | 0 | 0 |
| **8PSK** | 0 | 0 | 5 | 91 | 4 | 0 | 0 |
| **16-QAM** | 0 | 0 | 2 | 3 | 135 | 0 | 0 |
| **AM** | 0 | 0 | 0 | 0 | 0 | 112 | 0 |
| **FM** | 0 | 0 | 0 | 0 | 0 | 0 | 128 |

Generated 2026-12-11 with Python 3.13.18, NumPy 2.5.5, scikit-learn 1.10.0.
