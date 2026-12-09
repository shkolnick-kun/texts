#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter design (next generation) for windowed-sinc resampler.

Instead of a polynomial approximation of the Kaiser window, this module
returns an exact double-precision weight function w(x) built with
numpy/scipy. The 'fudge' multiplier is tuned iteratively (binary search)
so that the stop-band edge matches the target 0.5/oversample, exactly
as in the legacy make_filter.py.

Legacy mapping (generate_filter in make_filter.py):
    N   = (taps-1)*oversample + 1            (odd taps)
    wf  = 2*oversample / N                    (window factor)
    m   = centred integer index array
    x   = m / oversample                      (phase in input-sample units)
    w(x) = sinc(x * fudge) * poly((x * wf)^2)

Here poly((x*wf)^2) is replaced by the exact Kaiser window:
    Kaiser(u) = I0(beta*sqrt(1-u^2)) / I0(beta),  u = x * wf
    (zero for |u| > 1).

All internal computations use np.float64.
"""
import numpy as np
from scipy.special import i0
from scipy.fft import fft

# FFT length for frequency-response measurement (same as legacy SPEC_LEN)
SPEC_LEN = 1000000


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _compute_N_wf(taps, oversample):
    """
    Compute the tap-grid length N and the window factor wf.

    Matches generate_filter() from the legacy module:
        odd taps : N = (taps-1)*oversample + 1
        even taps: N =  taps   *oversample + 1
        wf = 2*oversample / N

    Returns (N, wf).
    """
    if taps % 2 == 0:
        N = int(taps * oversample + 1)
    else:
        N = int((taps - 1) * oversample + 1)
    wf = 2.0 * oversample / N
    return N, wf


# ---------------------------------------------------------------------------
# Weight function factory
# ---------------------------------------------------------------------------
def _make_weight_fn(taps, attenuation, oversample, fudge, N, wf):
    """
    Build the exact double-precision weight function for given parameters.

    The weight matches the legacy design formula:
        w(x) = sinc(x * fudge) * Kaiser(x * wf)
    where:
        x   is the phase in input-sample units,
        wf  = 2*oversample/N is the legacy window factor,
        Kaiser(u) = I0(beta*sqrt(1-u^2))/I0(beta) for |u| <= 1, 0 otherwise,
        beta = (attenuation + 0.5) / 10.

    Returns a callable w(x) -> np.float64 array (same shape as x).
    """
    beta = (attenuation + 0.5) / 10.0
    I0b = i0(beta)
    fudge = float(fudge)
    wf = float(wf)

    def weight(x):
        x = np.asarray(x, dtype=np.float64)
        # sinc kernel: same argument as legacy yarspy.sinc(m*fudge/oversample)
        s = np.sinc(x * fudge)
        # Kaiser window on u = x*wf, u in [-1, 1]
        u = x * wf
        inside = np.abs(u) <= 1.0
        win = np.zeros_like(u)
        arg = beta * np.sqrt(np.clip(1.0 - u[inside] ** 2, 0.0, None))
        win[inside] = i0(arg) / I0b
        return s * win

    return weight


# ---------------------------------------------------------------------------
# Impulse response generation
# ---------------------------------------------------------------------------
def _generate_impulse_response(taps, oversample, weight):
    """
    Sample the weight function on the filter tap grid to obtain the
    impulse response. Mirrors generate_filter() from the legacy module.

    Returns:
        f : impulse response (normalised to unit sum), float64
        x : sample positions in input-sample units
        wf: window factor (kept for compatibility)
    """
    N, wf = _compute_N_wf(taps, oversample)

    m = np.arange(-(N - 1) / 2, (N - 1) / 2 + 1, 1.0, dtype=np.float64)
    # x in input-sample units
    x = m / oversample

    f = weight(x)
    f = f / np.sum(f)          # normalise to unit sum
    return f, x, wf


# ---------------------------------------------------------------------------
# Frequency-response measurement
# ---------------------------------------------------------------------------
def measure_filter(f, atten):
    """
    Measure the frequency response of an impulse response.

    Identical logic to the legacy measure_filter: FFT with zero-padding to
    SPEC_LEN, find the first local minimum below -0.8*atten (start of
    stop-band), then the max attenuation in the stop-band, then interpolate
    the stop-band start and the -3 dB point.

    Returns:
        stop_atten      : achieved stop-band attenuation (dB)
        stop_band_start : normalised frequency (0..0.5) where stop-band begins
        minus_3db       : normalised -3 dB frequency
    """
    padded = np.zeros(SPEC_LEN, dtype=np.complex128)
    padded[:len(f)] = f
    spec = fft(padded)
    spec = 20.0 * np.log10(np.abs(spec[:SPEC_LEN // 2]) + 1e-15)

    # First local minimum below -0.8*atten
    first_null = 0
    for k in range(1, len(spec) - 1):
        if (spec[k] < -0.8 * atten and
                spec[k - 1] > spec[k] and
                spec[k] < spec[k + 1]):
            first_null = k
            break

    stop_atten = float(np.max(spec[first_null:]))

    # Crossing of the stop-band attenuation level in the transition band
    atten_start = 0
    for k in range(first_null):
        if spec[k] > stop_atten and spec[k + 1] < stop_atten:
            atten_start = k
            break

    stop_band_start = (atten_start +
                       (stop_atten - spec[atten_start]) /
                       (spec[atten_start + 1] - spec[atten_start]))
    stop_band_start /= SPEC_LEN

    # -3 dB point
    minus_3db = 0
    for k in range(first_null):
        if spec[k] > -3.0 and spec[k + 1] < -3.0:
            minus_3db = k
            break

    minus_3db_interp = (minus_3db +
                        (-3.0 - spec[minus_3db]) /
                        (spec[minus_3db + 1] - spec[minus_3db]))
    minus_3db_interp /= SPEC_LEN

    return stop_atten, float(stop_band_start), float(minus_3db_interp)


# ---------------------------------------------------------------------------
# Main design routine
# ---------------------------------------------------------------------------
def make_filter(taps, attenuation, oversample=1000, verbose=True):
    """
    Design a windowed-sinc low-pass filter (next generation).

    The fudge multiplier is tuned by binary search so that the stop-band
    edge equals the target 0.5/oversample, exactly as in the legacy
    make_filter. Quality is measured on the FFT of the impulse response
    generated by sampling the exact double-precision weight function.

    Args:
        taps        : number of taps (odd; even is rounded up)
        attenuation : desired stop-band attenuation (dB)
        oversample  : oversampling used for the tap grid (default 1000)
        verbose     : print binary-search trace and final statistics

    Returns:
        dict with keys:
            'weight'      : callable w(x) -> float64, exact double-precision
            'fudge'       : tuned sinc scaling multiplier
            'ntaps'       : number of taps (odd)
            'oversample'  : oversampling used for the tap grid
            'beta'        : Kaiser beta
            'N'           : tap-grid length (2*half_width*oversample + 1)
            'wf'          : window factor = 2*oversample/N
            'half_width'  : right edge of window in input-sample units
                            (= 1/wf = (taps-1)/2 for odd taps)
            'stop_atten'  : achieved stop-band attenuation (dB)
            'stop_start'  : normalised stop-band start frequency
            'minus3db'    : normalised -3 dB frequency
            'impulse'     : impulse response f (float64)
            'x'           : sample positions in input-sample units
    """
    taps = int(taps)
    if taps % 2 == 0:
        taps += 1
    oversample = int(oversample)
    target = 0.5 / oversample

    N, wf = _compute_N_wf(taps, oversample)
    half_width = 1.0 / wf          # right edge of window in x units

    def build(fudge_val):
        wfn = _make_weight_fn(taps, attenuation, oversample, fudge_val, N, wf)
        f, x, _ = _generate_impulse_response(taps, oversample, wfn)
        sa, ss, m3 = measure_filter(f, attenuation)
        return wfn, f, x, sa, ss, m3

    # --- Binary search on fudge -------------------------------------------
    # Same bracketing as legacy: fudge=1.0 gives stop_start > target,
    # fudge=0.75 gives stop_start < target.
    fudge1 = 1.0
    wfn1, f1, x1, sa1, ss1, m31 = build(fudge1)

    fudge2 = 0.75
    wfn2, f2, x2, sa2, ss2, m32 = build(fudge2)

    if verbose:
        print(f"    fudge: {fudge1:.10f}   stop_band_start: {ss1:.10f}   1")
        print(f"    fudge: {fudge2:.10f}   stop_band_start: {ss2:.10f}   2")

    # Initialise final state from the fudge=1.0 branch so that x / f /
    # stop_atten / stop_start / minus3db / fudge are always defined even
    # if the loop body never executes (e.g. initial bracket already tight).
    f = f1
    x = x1
    stop_atten, stop_start, minus3db = sa1, ss1, m31
    fudge = fudge1

    while (ss1 - ss2) > 1e-10:
        fudge = (fudge1 + fudge2) / 2.0
        wfn, f, x, stop_atten, stop_start, minus3db = build(fudge)

        if ss1 < ss2:
            if verbose:
                print("stop_band_start1 < stop_band_start2 during iteration")
            break

        if (np.abs(fudge2 - fudge1) / 2.0) < (fudge * 2.0 * np.finfo(float).eps):
            if verbose:
                print("No changes in fudge")
            break

        if stop_start > 1.0:
            raise ValueError(
                f"    Fail: {fudge1:.10f}   {fudge:.10f}   {fudge2:.10f}")

        if stop_start <= target:
            f2 = f
            ss2 = stop_start
            fudge2 = fudge
            choice = 2
        else:
            f1 = f
            ss1 = stop_start
            fudge1 = fudge
            choice = 1

        if verbose:
            print(f"    fudge: {fudge:.10f}   stop_band_start: "
                  f"{stop_start:.10f}   {choice}  "
                  f"delta: {ss1 - ss2:.3e}")

    # --- Final weight function with tuned fudge ---------------------------
    weight = _make_weight_fn(taps, attenuation, oversample, fudge, N, wf)

    if verbose:
        print(f"\n# make_filter({taps}, {attenuation}, oversample={oversample})")
        print(f"#   Pass band width  : {stop_start * oversample * 2:.10f} "
              f"(should be 1.0)")
        print(f"#   Stop band atten. : {abs(stop_atten):.2f} dB")
        print(f"#   -3dB band width  : {oversample * minus3db / 0.5:.3f}")
        print(f"#   length           : {taps}")
        print(f"#   Fudge            : {fudge:.10e}")
        print(f"#   Window factor    : {wf:.10e}")

    return {
        'weight':      weight,
        'fudge':       float(fudge),
        'ntaps':       taps,
        'oversample':  oversample,
        'beta':        float((attenuation + 0.5) / 10.0),
        'N':           int(N),
        'wf':          float(wf),
        'half_width':  float(half_width),
        'stop_atten':  float(stop_atten),
        'stop_start':  float(stop_start),
        'minus3db':    float(minus3db),
        'impulse':     f,
        'x':           x,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    params = make_filter(taps=79, attenuation=100.0, oversample=2000,
                         verbose=True)
    print(f"\n# half_width = {params['half_width']:.10f}")
    print(f"# wf         = {params['wf']:.10e}")
    print(f"# beta       = {params['beta']:.10f}")

    # Print tuned weight at a few sample points for inspection
    w = params['weight']
    for xv in [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, params['half_width']]:
        print(f"# w({xv:8.4f}) = {float(w(xv)):.10e}")
