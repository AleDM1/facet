"""Digital twin of a low-cost NV-ensemble CW-ODMR magnetometer.

The physics is the standard NV ground-state spin Hamiltonian (S = 1), solved
exactly for each of the four NV orientations of a diamond crystal:

    H / h = D S_z^2 + E (S_x^2 - S_y^2) + gamma_e (B . S)

with D ~ 2870 MHz (temperature dependent, dD/dT ~ -74 kHz/K),
gamma_e = 28.025 MHz/mT. Each orientation contributes two resonances
(m_s = 0 -> -1 and 0 -> +1). Low-cost hardware is modelled with power-broadened
Lorentzian dips, a sloped and rippled microwave baseline, slow laser drift
(a random walk along the sweep) and white read-out noise.
"""
from __future__ import annotations

import numpy as np

GAMMA_E = 28.025      # MHz / mT
D0 = 2870.0           # MHz at the reference temperature
DD_DT = -0.074        # MHz / K

# NV symmetry axes in the crystal frame
NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)

_SQ2 = 1 / np.sqrt(2)
SX = _SQ2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], complex)
SY = _SQ2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], complex)
SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)

FREQ = np.linspace(2700.0, 3040.0, 128)  # MHz, default sweep


def resonances(B: np.ndarray, D: np.ndarray, E: np.ndarray | float = 0.0) -> np.ndarray:
    """Exact ODMR transition frequencies.

    B : (N, 3) field in mT (crystal frame); D : (N,) zero-field splitting in MHz.
    Returns (N, 8) frequencies in MHz (2 transitions x 4 orientations).
    """
    B = np.atleast_2d(B)
    N = B.shape[0]
    D = np.broadcast_to(np.asarray(D, float), (N,))
    E = np.broadcast_to(np.asarray(E, float), (N,))
    b_par = B @ NV_AXES.T                                   # (N, 4)
    b_perp = np.sqrt(np.clip((B ** 2).sum(1, keepdims=True) - b_par ** 2, 0, None))
    H = (D[:, None, None, None] * (SZ @ SZ)
         + E[:, None, None, None] * (SX @ SX - SY @ SY)
         + GAMMA_E * (b_par[..., None, None] * SZ + b_perp[..., None, None] * SX))
    ev = np.linalg.eigvalsh(H)                              # (N, 4, 3), ascending
    f = np.stack([ev[..., 1] - ev[..., 0], ev[..., 2] - ev[..., 0]], -1)
    return f.reshape(N, 8)


def lorentz_dips(freq, f0, width, depth):
    """Sum of Lorentzian dips. f0: (N, K); width, depth: (N,)."""
    hw = (width / 2)[:, None, None]
    L = hw ** 2 / ((freq[None, None, :] - f0[..., None]) ** 2 + hw ** 2)
    return depth[:, None] * L.sum(1)


def random_unit(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def simulate(n, snr, rng, freq=FREQ, b_range=(0.5, 6.0), drift=1e-4):
    """Simulate n spectra.

    snr : scalar or (n,) array, depth of a single dip divided by the
          per-point read-out noise standard deviation.
    Returns dict with spectra (n, len(freq)), |B| in mT, B vector, and
    the nuisance parameters actually used.
    """
    snr = np.broadcast_to(np.asarray(snr, float), (n,))
    Bmag = rng.uniform(*b_range, n)
    B = random_unit(n, rng) * Bmag[:, None]
    dT = rng.uniform(-5, 5, n)                    # K, lab temperature swing
    D = D0 + DD_DT * dT
    E = rng.uniform(0.0, 3.0, n)                  # MHz, strain
    width = rng.uniform(6.0, 12.0, n)             # MHz FWHM, power broadened
    depth = rng.uniform(0.003, 0.008, n)          # contrast of one dip
    f0 = resonances(B, D, E)
    x = (freq - freq.mean()) / np.ptp(freq)
    slope = rng.uniform(-3e-3, 3e-3, n)
    ripple_amp = rng.uniform(0, 1e-3, n)
    ripple_per = rng.uniform(80, 200, n)
    ripple_ph = rng.uniform(0, 2 * np.pi, n)
    baseline = (1 + slope[:, None] * x
                + ripple_amp[:, None] * np.sin(2 * np.pi * freq / ripple_per[:, None] + ripple_ph[:, None]))
    laser = 1 + np.cumsum(rng.normal(0, drift, (n, freq.size)), axis=1)
    clean = baseline * laser * (1 - lorentz_dips(freq, f0, width, depth))
    noise = rng.normal(size=clean.shape) * (depth / snr)[:, None]
    return dict(spectra=clean + noise, Bmag=Bmag, B=B, D=D, E=E, width=width,
                depth=depth, snr=snr, f0=f0, freq=freq)


def model_spectrum(params, freq=FREQ):
    """Physics model used by the classical fit (no ripple, no drift)."""
    Bx, By, Bz, D, width, depth, b0, b1 = params
    f0 = resonances(np.array([[Bx, By, Bz]]), np.array([D]))
    x = (freq - freq.mean()) / np.ptp(freq)
    return (b0 + b1 * x) * (1 - lorentz_dips(freq, f0, np.array([width]), np.array([depth]))[0])
