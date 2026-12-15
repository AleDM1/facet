"""Estimators of |B| from ODMR spectra.

1. `fit_spectrum`  : classical least-squares fit of the physics model (multi-start).
2. `MLPEnsemble`   : deep ensemble of small neural networks on the full spectrum,
                     mean and spread across members as uncertainty.
3. `QuantumKernelGP`: Gaussian-process regression with a quantum fidelity kernel
                     built from an IQP-style feature map in PennyLane; the GP
                     posterior gives a predictive uncertainty.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .odmr import FREQ, model_spectrum, random_unit


# ---------------------------------------------------------------- classical fit
def fit_spectrum(y, rng, n_starts=6, freq=FREQ):
    """Multi-start least-squares fit; returns (|B| estimate, final cost)."""
    best = None
    lo = [-8, -8, -8, 2860, 3, 0.0, 0.9, -0.05]
    hi = [8, 8, 8, 2880, 20, 0.05, 1.1, 0.05]
    for _ in range(n_starts):
        b0 = random_unit(1, rng)[0] * rng.uniform(0.5, 6.0)
        p0 = [*b0, 2870.0, 9.0, 0.005, float(np.median(y)), 0.0]
        try:
            r = least_squares(lambda p: model_spectrum(p, freq) - y, p0,
                              bounds=(lo, hi), max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return float(np.linalg.norm(best.x[:3])), float(best.cost)


# ---------------------------------------------------------------- preprocessing
def normalise(spectra):
    """Divide by the median of each spectrum and subtract 1 (dips become negative)."""
    return spectra / np.median(spectra, axis=1, keepdims=True) - 1.0


# ---------------------------------------------------------------- deep ensemble
class MLPEnsemble:
    def __init__(self, n_members=5, hidden=(128, 64), seed=0):
        self.members = [MLPRegressor(hidden_layer_sizes=hidden, alpha=1e-4,
                                     early_stopping=True, max_iter=400,
                                     random_state=seed + k) for k in range(n_members)]
        self.scaler = StandardScaler()

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        for m in self.members:
            m.fit(Xs, y)
        return self

    def predict(self, X):
        Xs = self.scaler.transform(X)
        P = np.stack([m.predict(Xs) for m in self.members])
        return P.mean(0), P.std(0)


# ---------------------------------------------------------------- quantum kernel
def iqp_states(Z, n_layers=2):
    """Statevectors |psi(z)> of an IQP-style feature map, one per row of Z.

    Each layer: H on all qubits, RZ(z_i), then ZZ(z_i z_j) on a ring.
    Simulated exactly with PennyLane's default.qubit device.
    """
    import pennylane as qml

    n_q = Z.shape[1]
    dev = qml.device("default.qubit", wires=n_q)

    @qml.qnode(dev)
    def circuit(z):
        for _ in range(n_layers):
            for i in range(n_q):
                qml.Hadamard(wires=i)
                qml.RZ(z[i], wires=i)
            for i in range(n_q):
                j = (i + 1) % n_q
                qml.IsingZZ(z[i] * z[j], wires=[i, j])
        return qml.state()

    return np.stack([np.asarray(circuit(z)) for z in Z])


def fidelity_kernel(SA, SB):
    """k(x, x') = |<psi(x)|psi(x')>|^2 from precomputed statevectors."""
    return np.abs(SA.conj() @ SB.T) ** 2


def gp_posterior(K, Ks, kss_diag, y, noise, amp):
    """Exact GP regression with kernel amp*K plus white noise; y already centred."""
    n = K.shape[0]
    L = np.linalg.cholesky(amp * K + noise * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    mean = amp * Ks @ alpha
    v = np.linalg.solve(L, amp * Ks.T)
    var = amp * kss_diag - (v ** 2).sum(0) + noise
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)
    return mean, np.sqrt(np.clip(var, 1e-12, None)), lml


class QuantumKernelGP:
    """GP regression with a quantum fidelity kernel.

    Hyperparameters (feature-map bandwidth c, kernel amplitude, noise) are chosen
    by maximising the log marginal likelihood on the training set only.
    """

    def __init__(self, bandwidths=(0.05, 0.1, 0.2, 0.4, 0.8),
                 amps=(0.5, 1.0, 2.0), noises=(1e-3, 1e-2, 3e-2, 1e-1), n_layers=2):
        self.bandwidths, self.amps, self.noises, self.n_layers = bandwidths, amps, noises, n_layers

    def fit(self, Z, y):
        self.Z, self.mu, self.sd = Z, y.mean(), y.std()
        yc = (y - self.mu) / self.sd
        best = None
        for c in self.bandwidths:
            S = iqp_states(c * Z, self.n_layers)
            K = fidelity_kernel(S, S)
            for a in self.amps:
                for s2 in self.noises:
                    _, _, lml = gp_posterior(K, K[:1], np.ones(1), yc, s2, a)
                    if best is None or lml > best[0]:
                        best = (lml, c, a, s2, S, K)
        self.lml, self.c, self.amp, self.noise, self.S, self.K = best
        self.yc = yc
        return self

    def predict(self, Zt):
        St = iqp_states(self.c * Zt, self.n_layers)
        Ks = fidelity_kernel(St, self.S)
        m, s, _ = gp_posterior(self.K, Ks, np.ones(len(Zt)), self.yc, self.noise, self.amp)
        return m * self.sd + self.mu, s * self.sd
