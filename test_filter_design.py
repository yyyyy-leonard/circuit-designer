import numpy as np
import pytest
from scipy import signal

from filter_design import get_sections, sallen_key_w0_q

FC = 1000.0
WC = 2 * np.pi * FC


def cascade(sections, highpass):
    """Multiply the sections back into one transfer function (unity passband gain)."""
    b, a = np.array([1.0]), np.array([1.0])
    for s in sections:
        w0 = s["omega0"]
        if s["order"] == 1:
            b_s, a_s = ([1, 0] if highpass else [w0]), [1, w0]
        else:
            b_s = [1, 0, 0] if highpass else [w0 ** 2]
            a_s = [1, w0 / s["Q"], w0 ** 2]
        b, a = np.polymul(b, b_s), np.polymul(a, a_s)
    return b, a


def reference(approx, order, btype):
    if approx == "Butterworth":
        return signal.butter(order, WC, btype=btype, analog=True)
    if approx == "Chebyshev I":
        return signal.cheby1(order, 0.5, WC, btype=btype, analog=True)
    return signal.bessel(order, WC, btype=btype, analog=True, norm="phase")


@pytest.mark.parametrize("approx", ["Butterworth", "Chebyshev I", "Bessel"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("highpass", [False, True])
def test_sections_match_scipy(approx, order, highpass):
    """The Sallen-Key sections must give the same response as scipy's filter."""
    secs = get_sections(approx, order, FC, 0.5, highpass=highpass)
    b, a = cascade(secs, highpass)
    b_ref, a_ref = reference(approx, order, "high" if highpass else "low")

    w = 2 * np.pi * np.logspace(1, 5, 400)
    _, h = signal.freqs(b, a, w)
    _, h_ref = signal.freqs(b_ref, a_ref, w)
    # compare shapes; scipy's Chebyshev even orders sit at -ripple in the passband
    mag = 20 * np.log10(np.abs(h))
    mag_ref = 20 * np.log10(np.abs(h_ref))
    offset = np.median(mag_ref - mag)
    assert np.allclose(mag + offset, mag_ref, atol=1e-6)


@pytest.mark.parametrize("Q", [0.5, 0.707, 1.3, 2.9])
@pytest.mark.parametrize("highpass", [False, True])
def test_equal_component_q(Q, highpass):
    """With equal parts, Q must equal 1/(3 - K)."""
    R, C = 10e3, 10e-9
    K = 3 - 1 / Q
    w0, q = sallen_key_w0_q(R, R, C, C, K, highpass=highpass)
    assert np.isclose(w0, 1 / (R * C))
    assert np.isclose(q, Q)
