#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filter design for windowed-sinc resampler, spline-based weight function.

This module is a full analogue of make_filter.py but uses the exact
double-precision weight function from make_filter_next.py as a reference,
then replaces it by a cubic-spline interpolation on a uniform grid
x >= 0 (as in approx_weight.py). The resulting weight function is
w_spline(x) = spline(abs(x)), and it is used for impulse-response
generation and filter measurement.

Legacy-compatible API:
    config, stop_atten, stop_start, minus3db, f_scaled, m = make_filter(...)

The returned `config` has the same keys as in make_filter.py:
    {'fudge', 'window', 'ntaps', 'poly'}
where `poly` is a float32 array of spline interval coefficients suitable
for a Horner-style evaluation in C (see below).

Spline representation returned in `config` (in addition to legacy keys):
    'npu'        : int, spline nodes per unit (density of the node grid)
    'nodes'      : float64 ndarray, spline node abscissae (0..N)
    'a_fit'      : float64 ndarray, per-interval constant coefficients
    'b_fit'      : float64 ndarray, per-interval linear coefficients
    'c_fit'      : float64 ndarray, per-interval quadratic coefficients
    'd_fit'      : float64 ndarray, per-interval cubic coefficients
    'half_width' : float, right edge of the window in x units
    'h_node'     : float, node-grid step (1/npu)

For C export the weight function becomes:
    static inline double w_spline(double x) {
        double ax = fabs(x);
        int j = (int)floor(ax / h_node);
        if (j < 0) j = 0;
        if (j >= n_intervals) j = n_intervals - 1;
        double dx = ax - nodes[j];
        return a_fit[j] + dx*(b_fit[j] + dx*(c_fit[j] + dx*d_fit[j]));
    }

All internal computations use np.float64.
"""
import numpy as np
from scipy.special import i0
from scipy.fft import fft
import matplotlib.pyplot as plt

from make_filter_next import (
    _compute_N_wf,
    _make_weight_fn,
    measure_filter as _measure_filter_next,
)
from spline_approx import SplineWLS, SplineLS

SPEC_LEN = 1000000


# ---------------------------------------------------------------------------
# Spline construction on x >= 0
# ---------------------------------------------------------------------------
def _build_spline_weight(w_exact, half_width, npu, oversample,
                         fitter_cls=SplineWLS,
                         fitter_kwargs=None):
    """
    Build a cubic-spline approximation of the exact weight w_exact(x)
    on the uniform grid x in [0, N], N = floor(half_width), step 1/npu.

    The spline is fit on x >= 0 (the weight is even, so w(-x) = w(x)).

    Args:
        w_exact       : callable, exact weight function w(x) (float64)
        half_width    : float, right edge of the window (1/wf)
        npu           : int, spline nodes per unit (NODES_PER_UNIT analogue)
        oversample    : int, M_QUERY (= LP/LS query density)
        fitter_cls    : spline approximator class (SplineWLS / SplineLS)
        fitter_kwargs : kwargs for fitter_cls constructor

    Returns:
        dict with keys:
            'nodes'      : float64 ndarray, spline node abscissae (0..N)
            'h_node'     : float, node-grid step (1/npu)
            'a_fit'..'d_fit' : float64 ndarray, per-interval coefficients
            'weights'    : float64 ndarray, raw basis weights (n+2,)
            'max_err'    : float, max |spline - exact| on the query grid
            'n_intervals': int, number of intervals (= len(a_fit))
            'N'          : int, floor(half_width)
    """
    npu = int(npu)
    if npu < 1:
        raise ValueError("npu must be >= 1")

    N = int(np.floor(half_width))
    if N < 1:
        raise ValueError("half_width < 1: cannot build a spline grid")

    h_node = 1.0 / npu
    n_nodes = N * npu
    nodes = np.linspace(0.0, float(N), n_nodes + 1, dtype=np.float64)

    # LP/LS query grid: M_QUERY = oversample subintervals per unit
    M_QUERY = int(oversample)
    if M_QUERY <= npu:
        raise ValueError(
            f"M_QUERY ({M_QUERY}) must be > npu ({npu})")
    n_seg = N * M_QUERY
    x_query = np.linspace(0.0, float(N), n_seg + 1, dtype=np.float64)

    y_query = w_exact(x_query)

    if fitter_kwargs is None:
        fitter_kwargs = {}
    ap = fitter_cls(nodes, **fitter_kwargs)
    ap.fit(x_query, y_query)

    # Diagnostic error on the query grid (already the fit criterion,
    # but recompute for LS to get max |err| rather than rms).
    y_hat_q = ap.predict(x_query)
    max_err = float(np.max(np.abs(y_hat_q - y_query)))

    return {
        'nodes':       nodes,
        'h_node':      float(h_node),
        'a_fit':       ap.a_fit.copy(),
        'b_fit':       ap.b_fit.copy(),
        'c_fit':       ap.c_fit.copy(),
        'd_fit':       ap.d_fit.copy(),
        'weights':     ap.weights.copy(),
        'max_err':     max_err,
        'n_intervals': int(len(ap.a_fit)),
        'N':           int(N),
    }


# ---------------------------------------------------------------------------
# Weight function factory: spline-based, evaluated at abs(x)
# ---------------------------------------------------------------------------
def _make_spline_weight_fn(spline, half_width):
    """
    Build a callable w_spline(x) = spline.predict(abs(x)).

    Outside the spline domain the spline clamps to the last interval
    (predict uses bisect_right), which is fine because for |x| > half_width
    the exact Kaiser window is zero; the spline's last value near half_width
    is already ~0.
    """
    nodes = spline['nodes']
    h_node = spline['h_node']
    a_fit = spline['a_fit']
    b_fit = spline['b_fit']
    c_fit = spline['c_fit']
    d_fit = spline['d_fit']
    n_int = len(a_fit)

    def w_spline(x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x)
        # interval index by uniform grid
        j = np.floor(ax / h_node).astype(np.int64)
        j = np.clip(j, 0, n_int - 1)
        dx = ax - nodes[j]
        return (a_fit[j]
                + dx * (b_fit[j]
                + dx * (c_fit[j]
                + dx * d_fit[j])))

    return w_spline


# ---------------------------------------------------------------------------
# Impulse-response generation using the spline weight
# ---------------------------------------------------------------------------
def _generate_impulse_response_spline(taps, oversample, w_spline):
    """
    Sample w_spline on the tap grid and normalise to unit sum.
    Mirrors _generate_impulse_response from make_filter_next.py.
    """
    N, wf = _compute_N_wf(taps, oversample)
    m = np.arange(-(N - 1) / 2, (N - 1) / 2 + 1, 1.0, dtype=np.float64)
    x = m / oversample
    f = w_spline(x)
    s = np.sum(f)
    if s == 0.0:
        raise ValueError("sum of impulse response is zero; check fudge/spline")
    f = f / s
    return f, x, wf


# ---------------------------------------------------------------------------
# Main design routine (legacy-compatible signature + npu)
# ---------------------------------------------------------------------------
def make_filter(taps, attenuation, oversample=1000, npu=8,
                fitter='wls', verbose=True):
    """
    Design a windowed-sinc low-pass filter using a cubic-spline weight.

    Full analogue of make_filter.py: same return tuple, same config keys,
    but the weight function is a spline approximation of the exact
    double-precision Kaiser-windowed sinc from make_filter_next.py.

    Args:
        taps        : number of filter taps (odd; even is rounded up)
        attenuation : desired stop-band attenuation (dB)
        oversample  : oversampling used for the tap grid (default 1000)
                      also used as M_QUERY for the spline fit
        npu         : spline nodes per unit (NODES_PER_UNIT analogue)
        fitter      : 'wls' (SplineWLS, default) or 'ls' (SplineLS)
        verbose     : print binary-search trace and final statistics

    Returns:
        config      : dict with legacy keys + spline arrays:
                        'fudge', 'window', 'ntaps', 'poly',
                        'npu', 'nodes', 'a_fit', 'b_fit', 'c_fit', 'd_fit',
                        'half_width', 'h_node'
                      'poly' is a float32 array = concatenation
                      [a_fit, b_fit, c_fit, d_fit] for convenience;
                      the per-interval arrays above are the canonical form.
        stop_atten  : achieved stop-band attenuation (dB)
        stop_start  : normalised stop-band start frequency
        minus3db    : normalised -3 dB frequency
        f_scaled    : scaled impulse response (f * oversample)
        m           : index array m / oversample
    """
    taps = int(taps)
    if taps % 2 == 0:
        taps += 1
    oversample = int(oversample)
    npu = int(npu)
    target = 0.5 / oversample

    if fitter == 'wls':
        fitter_cls = SplineWLS
        fitter_kwargs = {}
    elif fitter == 'ls':
        fitter_cls = SplineLS
        fitter_kwargs = {}
    else:
        raise ValueError(f"unknown fitter: {fitter}")

    N, wf = _compute_N_wf(taps, oversample)
    half_width = 1.0 / wf

    def build(fudge_val):
        """Build exact weight, spline, impulse, measure."""
        wfn_exact = _make_weight_fn(
            taps, attenuation, oversample, fudge_val, N, wf)

        spline = _build_spline_weight(
            wfn_exact, half_width, npu, oversample,
            fitter_cls=fitter_cls, fitter_kwargs=fitter_kwargs)

        wfn_spline = _make_spline_weight_fn(spline, half_width)
        f, x, _ = _generate_impulse_response_spline(
            taps, oversample, wfn_spline)
        sa, ss, m3 = _measure_filter_next(f, attenuation)

        return {
            'fudge': fudge_val,
            'w_exact': wfn_exact,
            'spline': spline,
            'w_spline': wfn_spline,
            'f': f,
            'x': x,
            'stop_atten': sa,
            'stop_start': ss,
            'minus3db': m3,
        }

    # --- Binary search on fudge (same bracketing as legacy) ---------------
    fudge1 = 1.0
    b1 = build(fudge1)

    fudge2 = 0.75
    b2 = build(fudge2)

    if verbose:
        print(f"    fudge: {fudge1:.10f}   stop_band_start: "
              f"{b1['stop_start']:.10f}   1")
        print(f"    fudge: {fudge2:.10f}   stop_band_start: "
              f"{b2['stop_start']:.10f}   2")

    # Initialise final state
    best = b1
    fudge = fudge1
    ss1 = b1['stop_start']
    ss2 = b2['stop_start']

    while (ss1 - ss2) > 1e-10:
        fudge = (fudge1 + fudge2) / 2.0
        cur = build(fudge)

        if ss1 < ss2:
            if verbose:
                print("stop_band_start1 < stop_band_start2 during iteration")
            break

        if (np.abs(fudge2 - fudge1) / 2.0) < (
                fudge * 2.0 * np.finfo(float).eps):
            if verbose:
                print("No changes in fudge")
            break

        if cur['stop_start'] > 1.0:
            raise ValueError(
                f"    Fail: {fudge1:.10f}   {fudge:.10f}   {fudge2:.10f}")

        if cur['stop_start'] <= target:
            fudge2 = fudge
            ss2 = cur['stop_start']
            choice = 2
        else:
            fudge1 = fudge
            ss1 = cur['stop_start']
            choice = 1

        best = cur
        if verbose:
            print(f"    fudge: {fudge:.10f}   stop_band_start: "
                  f"{cur['stop_start']:.10f}   {choice}  "
                  f"delta: {ss1 - ss2:.3e}")

    # --- Final spline & weight with the tuned fudge -----------------------
    final = build(fudge)
    spline = final['spline']
    w_spline = final['w_spline']
    f = final['f']
    x = final['x']
    stop_atten = final['stop_atten']
    stop_start = final['stop_start']
    minus3db = final['minus3db']

    # --- Legacy-compatible config ----------------------------------------
    config = {
        # legacy keys
        'fudge':  float(fudge),
        'window': float(wf),
        'ntaps':  int(taps),

        # Filter freq response params
        'minus3db': oversample * minus3db * 2.0,
        'stop_start': oversample * stop_start * 2.0,
        'stop_atten': stop_atten,

        #'poly':   poly,
        # spline extension keys
        'npu':         int(npu),
        'nodes':       spline['nodes'].astype(np.float64),
        'a_fit':       spline['a_fit'].astype(np.float64),
        'b_fit':       spline['b_fit'].astype(np.float64),
        'c_fit':       spline['c_fit'].astype(np.float64),
        'd_fit':       spline['d_fit'].astype(np.float64),
        'half_width':  int(half_width),
        'h_node':      float(spline['h_node']),
        'n_intervals': int(spline['n_intervals']),
        'spline_max_err': float(spline['max_err']),
    }

    if verbose:
        print(f"\n# make_filter({taps}, {attenuation}, "
              f"oversample={oversample}, npu={npu}, fitter='{fitter}')")
        print(f"#   Pass band width  : {stop_start * oversample * 2:.10f} "
              f"(should be 1.0)")
        print(f"#   Stop band atten. : {abs(stop_atten):.2f} dB")
        print(f"#   -3dB band width  : {oversample * minus3db / 0.5:.3f}")
        print(f"#   length           : {taps}")
        print(f"#   Fudge            : {fudge:.10e}")
        print(f"#   Window factor    : {wf:.10e}")
        print(f"#   npu              : {npu}")
        print(f"#   nodes            : {len(spline['nodes'])}")
        print(f"#   intervals        : {spline['n_intervals']}")
        print(f"#   spline max err   : {spline['max_err']:.6e}")

    f_scaled = f * oversample
    m_norm = x  # x is already m/oversample

    return config, stop_atten, stop_start, minus3db, f_scaled, m_norm


# ---------------------------------------------------------------------------
# Plotting (analogue of plot_filter.py)
# ---------------------------------------------------------------------------
def plot_filter(f, atten, stop_band_start, minus3db, target,
                filename=None, title_suffix=""):
    """
    Plot the frequency response of a filter (same as plot_filter.py,
    but with an optional title suffix so legacy vs spline plots can be
    distinguished).
    """
    padded = np.zeros(SPEC_LEN, dtype=np.complex128)
    padded[:len(f)] = f
    spec = fft(padded)
    spec_db = 20.0 * np.log10(np.abs(spec[:SPEC_LEN // 2]) + 1e-15)
    freq = np.linspace(0, 0.5, SPEC_LEN // 2)

    target *= 2.0
    freq_norm = freq / target

    print("\n# Frequency response:")
    current = 0.025
    for i, f_val in enumerate(freq_norm):
        if f_val >= current:
            print(f"#   freq = {2.0 * f_val:.3f}, "
                  f"level = {spec_db[i]:.2f}")
            current += 0.025
            if current > 0.6:
                break

    stop_band_start_norm = stop_band_start / target
    minus3db_norm = minus3db / target

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(freq_norm, spec_db, label='Frequency response')
    ax.axvline(x=stop_band_start_norm, color='r', linestyle='--',
               label='Stop-band start')
    ax.axvline(x=minus3db_norm, color='g', linestyle='--',
               label='-3 dB point')
    ax.axhline(y=-3, color='g', linestyle=':', alpha=0.5)
    ax.axhline(y=-atten, color='r', linestyle=':', alpha=0.5,
               label=f'Target attenuation {atten} dB')
    ax.axvspan(stop_band_start_norm, 1, alpha=0.2, color='grey',
               label='Stop-band')
    ax.set_xlabel('Normalised frequency (relative to 1/oversample)')
    ax.set_ylabel('Amplitude (dB)')
    title = 'Filter frequency response'
    if title_suffix:
        title += f' ({title_suffix})'
    ax.set_title(title)
    ax.grid(True)
    ax.legend()
    ax.set_xlim(0, 0.6)

    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")
        return None
    else:
        return fig


def plot_weight_comparison(w_exact, w_spline, half_width, n_points=8001,
                           filename=None, title_suffix=""):
    """
    Plot exact vs spline weight functions on x >= 0, and their difference.
    """
    x = np.linspace(0.0, half_width, n_points)
    ye = w_exact(x)
    ys = w_spline(x)
    err = ys - ye

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax = axes[0]
    ax.plot(x, ye, 'k-', lw=1.2, label='w(x) exact')
    ax.plot(x, ys, 'r--', lw=1.0, label='w_spline(x)')
    ax.axvline(half_width, color='g', ls=':', lw=0.8,
               label='half_width')
    ax.set_ylabel('w(x)')
    title = 'Weight approximation'
    if title_suffix:
        title += f' ({title_suffix})'
    ax.set_title(title)
    ax.grid(True)
    ax.legend()

    ax = axes[1]
    ax.plot(x, err, 'b-', lw=1.0)
    ax.axhline(0, color='k', lw=0.5)
    ax.axhline(np.max(np.abs(err)), color='r', ls=':', lw=0.8)
    ax.axhline(-np.max(np.abs(err)), color='r', ls=':', lw=0.8)
    ax.set_xlabel('x (input-sample units, x >= 0)')
    ax.set_ylabel('error')
    ax.set_title(f'max|error| = {np.max(np.abs(err)):.3e}')
    ax.grid(True)

    plt.tight_layout()
    if filename:
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")
        return None
    else:
        return fig


def print_filter_c(config, f_scaled, m, precision=10):
    """
    Print the filter configuration and spline coefficients in a
    C-copy-pasteable form.
    """
    print("\n/* ---- Filter configuration (C export) ---- */")
    print(f"#define FILTER_NTAPS       {config['ntaps']}")
    print(f"#define FILTER_NPU         {config['npu']}")
    print(f"#define FILTER_N_INTERVALS {config['n_intervals']}")
    print(f"#define FILTER_HALF_WIDTH  {config['half_width']:.{precision}e}")
    print(f"#define FILTER_H_NODE      {config['h_node']:.{precision}e}")
    print(f"#define FILTER_FUDGE       {config['fudge']:.{precision}e}")
    print(f"#define FILTER_WINDOW      {config['window']:.{precision}e}")

    print(f"\nstatic const double a_fit[FILTER_N_INTERVALS] = {{")
    for i, v in enumerate(config['a_fit']):
        print(f"    {v:.{precision}e},")
    print("};")

    print(f"\nstatic const double b_fit[FILTER_N_INTERVALS] = {{")
    for i, v in enumerate(config['b_fit']):
        print(f"    {v:.{precision}e},")
    print("};")

    print(f"\nstatic const double c_fit[FILTER_N_INTERVALS] = {{")
    for i, v in enumerate(config['c_fit']):
        print(f"    {v:.{precision}e},")
    print("};")

    print(f"\nstatic const double d_fit[FILTER_N_INTERVALS] = {{")
    for i, v in enumerate(config['d_fit']):
        print(f"    {v:.{precision}e},")
    print("};")

    print(f"\nstatic const double nodes[FILTER_N_INTERVALS + 1] = {{")
    for v in config['nodes']:
        print(f"    {v:.{precision}e},")
    print("};")

    print("\nstatic inline double w_spline(double x) {")
    print("    double ax = fabs(x);")
    print("    int j = (int)floor(ax / FILTER_H_NODE);")
    print("    if (j < 0) j = 0;")
    print("    if (j >= FILTER_N_INTERVALS) j = FILTER_N_INTERVALS - 1;")
    print("    double dx = ax - nodes[j];")
    print("    return a_fit[j] + dx*(b_fit[j] + dx*(c_fit[j] + dx*d_fit[j]));")
    print("}")

    print("\n/* Impulse response (scaled by oversample), for reference: */")
    print(f"/* m.length = {len(m)} */")
    n_show = min(len(f_scaled), 20)
    print("static const double f_scaled_head[] = {")
    for v in f_scaled[:n_show]:
        print(f"    {v:.{precision}e},")
    print(f"    /* ... {len(f_scaled) - n_show} more */")
    print("};")


# ---------------------------------------------------------------------------
# Self-test / demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    taps = 79
    attenuation = 100.0
    oversample = 2000
    npu = 8

    config, stop_atten, stop_start, minus3db, f_scaled, m = make_filter(
        taps, attenuation, oversample=oversample, npu=npu,
        fitter='wls', verbose=True)

    print("\n# config keys:", list(config.keys()))
    print(f"# spline max err: {config['spline_max_err']:.6e}")

    # Reconstruct the exact and spline weights for comparison
    from make_filter_next import _make_weight_fn, _compute_N_wf
    N, wf = _compute_N_wf(taps, oversample)
    half_width = 1.0 / wf
    w_exact = _make_weight_fn(taps, attenuation, oversample,
                              config['fudge'], N, wf)

    # Build the spline weight from config (same logic as _make_spline_weight_fn)
    spline_view = {
        'nodes': config['nodes'],
        'h_node': config['h_node'],
        'a_fit': config['a_fit'],
        'b_fit': config['b_fit'],
        'c_fit': config['c_fit'],
        'd_fit': config['d_fit'],
    }
    w_spline = _make_spline_weight_fn(spline_view, half_width)

    # Plot both views
    target = 0.5 / oversample
    fig1 = plot_weight_comparison(
        w_exact, w_spline, half_width,
        title_suffix=f'npu={npu}, oversample={oversample}')
    fig2 = plot_filter(
        f_scaled / oversample, attenuation, stop_start, minus3db, target,
        title_suffix=f'spline weight, npu={npu}')

    # Print C export (uncomment to see)
    # print_filter_c(config, f_scaled, m)

    plt.show()
