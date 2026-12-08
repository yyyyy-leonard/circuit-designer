"""Pure calculation helpers for the filter designer (no Streamlit)."""
import numpy as np
from scipy import signal


def fmt(val, unit):
    """Format a value with an SI prefix, e.g. 1.5e-8 F -> '15.000 nF'."""
    for factor, prefix in [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"),
                           (1, ""), (1e-3, "m"), (1e-6, "μ"), (1e-9, "n"), (1e-12, "p")]:
        if abs(val) >= factor:
            return f"{val/factor:.3f} {prefix}{unit}"
    return f"{val:.3e} {unit}"


def pair_poles(poles):
    """Group poles into 1st-order (real) and 2nd-order (conjugate pair) sections."""
    done = [False] * len(poles)
    secs = []
    for i, pi in enumerate(poles):
        if done[i]:
            continue
        if abs(pi.imag) < abs(pi) * 1e-6:
            done[i] = True
            secs.append({"order": 1, "omega0": abs(pi.real)})
            continue
        for j in range(i + 1, len(poles)):
            pj = poles[j]
            if (not done[j]
                    and abs(pj.real - pi.real) < abs(pi) * 1e-5
                    and abs(abs(pj.imag) - abs(pi.imag)) < abs(pi) * 1e-5):
                done[i] = done[j] = True
                omega0 = abs(pi)
                secs.append({"order": 2, "omega0": omega0, "Q": omega0 / (-2.0 * pi.real)})
                break
    return secs


def get_sections(approx, order, fc, ripple_pass, highpass=False):
    """Sections of an all-pole LP or HP filter at fc (used for Sallen-Key).

    LP -> HP maps each prototype pole p to wc/p, so a section's w0 becomes
    wc/|p| while Q stays the same. Butterworth hides this because |p| = 1.
    """
    if approx == "Butterworth":
        _, p, _ = signal.buttap(order)
    elif approx == "Chebyshev I":
        _, p, _ = signal.cheb1ap(order, ripple_pass)
    else:  # Bessel
        _, p, _ = signal.besselap(order, norm='phase')
    wc = 2 * np.pi * fc
    return pair_poles(wc / p if highpass else p * wc)


def get_biquad_sections(b, a):
    _, p, _ = signal.tf2zpk(b, a)
    return pair_poles(p)


def sallen_key_w0_q(R1, R2, C1, C2, K, highpass=False):
    """w0 and Q of a Sallen-Key stage from actual component values.

    Needed for the Monte Carlo: with unequal (toleranced) parts the
    simple equal-component formula K = 3 - 1/Q no longer holds.
    """
    w0 = 1.0 / np.sqrt(R1 * R2 * C1 * C2)
    root = np.sqrt(R1 * R2 * C1 * C2)
    if highpass:
        inv_q = (R1 * C1 + R1 * C2 + R2 * C2 * (1 - K)) / root
    else:
        inv_q = (R1 * C1 * (1 - K) + C2 * (R1 + R2)) / root
    return w0, 1.0 / inv_q
