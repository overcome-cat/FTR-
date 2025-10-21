
"""
small_scale_fading.py

A compact toolkit for small-scale fading channel modeling aligned with
common techniques often used in narrowband flat-fading analyses and
consistent with "Jakes/Clarke" Doppler spectrum assumptions where applicable.

Features
--------
1) Time-correlated Rayleigh diffuse process via Sum-of-Sinusoids (SoS) Jakes/Clarke model.
2) Rician process: adds a deterministic LOS phasor with K-factor control.
3) Nakagami-m envelope process using gamma statistics on power (optional AR(1) for slow variations).
4) TWDP (Two-Wave with Diffuse Power): two specular phasors + diffuse Rayleigh process.
5) FTR (Fluctuating Two-Ray): TWDP whose specular amplitudes are gamma-fluctuated (slow-lognormal alternative).
6) Utilities: empirical PDF/CDF, level crossing rate (LCR), average fade duration (AFD),
   and simple parameter estimators (K via moments; m via moments).

References
----------
- R. H. Clarke, "A statistical theory of mobile-radio reception," Bell Sys Tech J, 1968.
- W. C. Jakes, "Microwave Mobile Communications," Wiley, 1974.
- A. Abdi et al., "A New Simple Model for Land Mobile Satellite Channels: The Two-Wave with Diffuse Power (TWDP)," IEEE Trans. Veh. Tech.
- 3GPP TR 38.901: channel models (for general context, not explicitly implemented here).
"""

from dataclasses import dataclass
import numpy as np
from numpy.random import default_rng
from typing import Tuple, Optional, Dict
import math

_rng = default_rng()

# ------------------------------------------------------------
# Helper: Clarke/Jakes Sum-of-Sinusoids for diffuse Rayleigh
# ------------------------------------------------------------
def jakes_sos_complex(N:int, fD:float, fs:float, T:float, rng=None) -> np.ndarray:
    """
    Generate time-correlated complex Gaussian diffuse fading z(t) ~ CN(0,1)
    with approximately Clarke/Jakes Doppler PSD using Sum-of-Sinusoids (SoS).
    Returns complex baseband samples of length L = round(T*fs).

    Parameters
    ----------
    N   : number of sinusoids (>=8 recommended)
    fD  : maximum Doppler (Hz)
    fs  : sampling rate (Hz)
    T   : total duration (s)
    rng : numpy Generator

    Returns
    -------
    z : np.ndarray (complex), length L
        Diffuse complex process with E{|z|^2} ≈ 1.
    """
    if rng is None: rng = _rng
    L = int(round(T*fs))
    t = np.arange(L)/fs

    # Classic SoS angle set (Zheng-Xiao variant is fine too); randomize angles
    phi_n = rng.uniform(0, 2*np.pi, N)
    theta_n = np.arccos(rng.uniform(-1, 1, N))  # uniform on cos for isotropy
    # Doppler frequencies for each sinusoid
    f_n = fD * np.cos(theta_n)

    # Real and imag parts constructed from independent sums (to approximate CN(0,1))
    re = np.zeros(L)
    im = np.zeros(L)
    for k in range(N):
        re += np.cos(2*np.pi*f_n[k]*t + phi_n[k])
        im += np.sin(2*np.pi*f_n[k]*t + phi_n[k] + np.pi/2.0)

    # Normalize to unit variance for each quadrature
    re /= np.sqrt(N/2)
    im /= np.sqrt(N/2)
    z = (re + 1j*im) / np.sqrt(2)  # so E{|z|^2}≈1
    return z

# ------------------------------------------------------------
# Envelope Models
# ------------------------------------------------------------

@dataclass
class RayleighModel:
    fD: float          # max Doppler (Hz)
    fs: float          # sample rate (Hz)
    T: float           # duration (s)
    N_sos: int = 16    # SoS terms

    def generate(self, rng=None) -> np.ndarray:
        z = jakes_sos_complex(self.N_sos, self.fD, self.fs, self.T, rng=rng)
        return z  # CN(0,1)

@dataclass
class RicianModel:
    fD: float
    fs: float
    T: float
    K_dB: float        # K-factor in dB
    N_sos: int = 16
    los_freq: float = 0.0     # LOS extra Doppler (Hz), e.g., specular offset
    los_phase: float = 0.0    # initial phase (rad)

    def generate(self, rng=None) -> np.ndarray:
        if rng is None: rng = _rng
        K = 10**(self.K_dB/10.0)
        z = jakes_sos_complex(self.N_sos, self.fD, self.fs, self.T, rng=rng)  # diffuse CN(0,1)
        L = len(z)
        t = np.arange(L)/self.fs
        # Power normalization: total avg power = 1 => E{|s + sigma*w|^2} = 1
        s_amp = np.sqrt(K/(K+1))
        sigma = 1/np.sqrt(K+1)
        los = s_amp * np.exp(1j*(2*np.pi*self.los_freq*t + self.los_phase))
        return los + sigma*z

@dataclass
class NakagamiModel:
    fs: float
    T: float
    m: float = 1.5
    omega: float = 1.0
    # Optional: AR(1) on power to add slow variation
    ar_power_alpha: Optional[float] = None

    def generate_envelope(self, rng=None) -> np.ndarray:
        if rng is None: rng = _rng
        L = int(round(self.T*self.fs))
        if self.ar_power_alpha is None:
            # Gamma power; amplitude = sqrt(power)
            # Power ~ Gamma(shape=m, scale=omega/m)
            power = rng.gamma(shape=self.m, scale=self.omega/self.m, size=L)
        else:
            # AR(1) on power mean-reverting to omega with variance derived from gamma approx
            power = np.empty(L)
            # initialize
            power[0] = rng.gamma(shape=self.m, scale=self.omega/self.m)
            # innovation variance tuned heuristically to keep stationary variance
            sigma_eps = np.sqrt(self.omega**2/(self.m*10))
            for i in range(1, L):
                power[i] = self.ar_power_alpha*power[i-1] + (1-self.ar_power_alpha)*self.omega + sigma_eps*rng.normal()
                power[i] = max(power[i], 1e-6)
        return np.sqrt(power)

@dataclass
class TWDPModel:
    fD: float
    fs: float
    T: float
    Ktot_dB: float
    Delta: float = 1.0
    N_sos: int = 16

    def generate(self, rng=None) -> np.ndarray:
        if rng is None: rng = _rng
        K = 10**(self.Ktot_dB/10.0)
        z = jakes_sos_complex(self.N_sos, self.fD, self.fs, self.T, rng=rng)  # CN(0,1)
        L = len(z)
        t = np.arange(L)/self.fs
        # Two speculars with random relative phase varying slowly (or constant per block)
        # For simplicity, use iid phase per sample to emulate "worst-case" fast interference
        phi = rng.uniform(0, 2*np.pi, L)
        # Power normalization: total mean ≈ 1
        sA = np.sqrt(K/(K+1))
        A1 = sA*np.sqrt((1+self.Delta)/2)
        A2 = sA*np.sqrt((1-self.Delta)/2)
        sigma = 1/np.sqrt(K+1)
        spec = A1 + A2*np.exp(1j*phi)
        return spec + sigma*z

@dataclass
class FTRModel:
    fD: float
    fs: float
    T: float
    Ktot_dB: float
    Delta: float = 1.0
    m_slow: float = 3.0         # gamma shape for specular fluctuation
    N_sos: int = 16

    def generate(self, rng=None) -> np.ndarray:
        if rng is None: rng = _rng
        K = 10**(self.Ktot_dB/10.0)
        L = int(round(self.T*self.fs))
        z = jakes_sos_complex(self.N_sos, self.fD, self.fs, self.T, rng=rng)  # CN(0,1)
        # Fluctuation variable xi ~ Gamma(m, scale=1/m) so E[xi]=1
        xi = rng.gamma(shape=self.m_slow, scale=1.0/self.m_slow, size=L)
        # Random relative phase between two specular waves
        phi = rng.uniform(0, 2*np.pi, L)
        sA = np.sqrt(K/(K+1))
        A1 = sA*np.sqrt((1+self.Delta)/2) * np.sqrt(xi)
        A2 = sA*np.sqrt((1-self.Delta)/2) * np.sqrt(xi)
        sigma = 1/np.sqrt(K+1)
        spec = A1 + A2*np.exp(1j*phi)
        return spec + sigma*z

# ------------------------------------------------------------
# Statistics helpers
# ------------------------------------------------------------

def empirical_pdf(x: np.ndarray, bins:int=200, range=None) -> Tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(x, bins=bins, range=range, density=True)
    centers = 0.5*(edges[:-1] + edges[1:])
    return centers, hist

def empirical_cdf(x: np.ndarray, grids: np.ndarray) -> np.ndarray:
    xs = np.sort(x)
    idx = np.searchsorted(xs, grids, side='right')
    return idx/len(xs)

def estimate_K_factor(env: np.ndarray) -> float:
    """Moment-based Rician K estimator from envelope samples a=|r|.
    Returns linear K >= 0. If Rayleigh-like, K→0.
    """
    a2 = env**2
    m1 = np.mean(a2)
    m2 = np.mean(a2**2)
    if m2 <= 2*m1**2:
        return 0.0
    # method-of-moments approx (Greenstein's estimator)
    # Solve for K in terms of m1, m2 under Rician assumption
    R = m2/m1**2 - 2
    K = 0.5*(R + np.sqrt(R*(R+4)))
    return max(K, 0.0)

def estimate_m_nakagami(env: np.ndarray) -> float:
    """MoM estimator for Nakagami-m from envelope samples."""
    a2 = env**2
    m = (np.mean(a2))**2 / (np.var(a2) + 1e-12)
    return max(m, 0.5)

def level_crossing_rate(x: np.ndarray, fs: float, level: float) -> float:
    """Estimate LCR at given level for real-valued series x (e.g., envelope).
    Counts up-crossings per second.
    """
    above = x[:-1] < level
    crosses = above & (x[1:] >= level)
    return crosses.sum() * fs / (len(x)-1)

def average_fade_duration(x: np.ndarray, fs: float, level: float) -> float:
    """Estimate AFD (seconds) at given level: average time spent below the level per fade event."""
    below = x < level
    if not np.any(below):
        return 0.0
    # find contiguous runs below level
    idx = np.flatnonzero(np.diff(np.concatenate(([0], below.view(np.int8), [0]))))
    # starts at idx[0::2], ends at idx[1::2]
    durations = (idx[1::2] - idx[0::2]) / fs
    return durations.mean() if len(durations) else 0.0

# ------------------------------------------------------------
# Convenience factory
# ------------------------------------------------------------
def simulate_model(name:str, params:Dict, rng=None):
    if name.lower() == "rayleigh":
        mdl = RayleighModel(**params)
        s = mdl.generate(rng=rng)
    elif name.lower() == "rician":
        mdl = RicianModel(**params)
        s = mdl.generate(rng=rng)
    elif name.lower() == "nakagami":
        mdl = NakagamiModel(**params)
        env = mdl.generate_envelope(rng=rng)
        # create complex signal with random phase and target envelope
        phase = 2*np.pi*(default_rng().random(len(env)))
        s = env * np.exp(1j*phase)
    elif name.lower() == "twdp":
        mdl = TWDPModel(**params)
        s = mdl.generate(rng=rng)
    elif name.lower() == "ftr":
        mdl = FTRModel(**params)
        s = mdl.generate(rng=rng)
    else:
        raise ValueError("Unknown model name")
    return s
