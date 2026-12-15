# Facet

**Open quantum and classical machine learning for hackable diamond quantum sensors.**

Low-cost, open-source NV-diamond magnetometers such as Quantum Village's [Uncut Gem](https://github.com/QuantumVillage/UncutGem) make quantum sensing affordable. Turning their raw ODMR spectra into reliable magnetic-field readings, however, still takes expert curve fitting that is slow and fragile. Facet is an open machine-learning stack for this step. It also works as a public testbed for a question usually answered behind closed doors: where does quantum machine learning actually help with data from quantum sensors?

> Status: **early prototype, simulation only.** Nothing here has been validated on real hardware yet.

## What is in this repository

| Path | Content |
| --- | --- |
| `facet/odmr.py` | Digital twin of a low-cost NV-ensemble CW-ODMR magnetometer: exact S = 1 spin Hamiltonian for the four NV orientations, strain, temperature shift, power-broadened dips, microwave baseline ripple, laser drift, read-out noise |
| `facet/estimators.py` | Multi-start physics fit; deep ensemble of small neural networks; Gaussian-process regression with a quantum fidelity kernel (IQP feature map, PennyLane) |
| `notebooks/01_odmr_digital_twin_qml_baseline.ipynb` | End-to-end benchmark, executed, with outputs |
| `figures/` | Figures produced by the notebook |

## First results (simulated, seed 2027, 240 test spectra)

Mean absolute error of |B| (field range 0.5–6 mT), failure rate (error > 0.5 mT), coverage of the ±2σ band, and time per spectrum:

| Method | SNR 3 | SNR 10 | SNR 30 | Failures | ±2σ coverage | Time |
| --- | --- | --- | --- | --- | --- | --- |
| Classical multi-start fit | 539 µT | 329 µT | 224 µT | 20.4% | – | ~820 ms |
| Deep ensemble (128 inputs) | 402 µT | 197 µT | 217 µT | 17.1% | 79.6% | ~0.01 ms |
| RBF Gaussian process (8 PCs) | 526 µT | 433 µT | 410 µT | 32.5% | 91.7% | ~0.03 ms |
| Quantum-kernel GP (8 PCs, 8 qubits) | 561 µT | 462 µT | 430 µT | 35.8% | 91.7% | ~2.4 ms (classical simulation) |

![Error by SNR](figures/02_mae_by_snr.png)

What the numbers say:

- Learned estimators are about 80,000 times faster than the fit and avoid many of its local-minimum failures, which makes on-device inference realistic.
- Compared like-for-like with a classical GP on the same features, the quantum kernel comes within about 5–8%. Both are limited by the compression to 8 components. **No quantum advantage is shown or claimed.**
- The deep ensemble's error bars are over-confident (about 80% coverage at ±2σ), while the GPs are well calibrated: uncertainty needs as much attention as accuracy.

## Roadmap

1. Physics-aware quantum feature maps and variational models, benchmarked against strong classical baselines.
2. Real spectra from community-built Uncut Gem sensors: an open, community-contributed dataset and a public benchmark.
3. Small models running on the sensor's microcontroller; adaptive microwave sweeps.
4. Tutorials and workshops so that newcomers go from an assembled sensor to a calibrated reading.

## Run it

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook 01_odmr_digital_twin_qml_baseline.ipynb
```

A full run takes about 5 minutes on a laptop CPU.

## Author

Alessandro Marchetti ([@aledm1](https://github.com/aledm1)), personal project. Facet is a project proposal for the Mozilla Foundation Fellowship 2027, with Quantum Village as host organization.

## License

MIT, see `LICENSE`.
