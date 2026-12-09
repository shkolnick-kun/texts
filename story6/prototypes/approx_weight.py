#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sketch: approximate the YARS weight function w(x) (x > 0) by cubic
splines on a uniform grid, minimax criterion.

Two independent knobs:
  NODES_PER_UNIT -- spline node density (the real accuracy driver)
  M_QUERY        -- LP query density (must be >= ~4*NODES_PER_UNIT to
                    ensure LP "sees" all error extrema between nodes)
"""
import numpy as np
import matplotlib.pyplot as plt

from make_filter_next import make_filter
from spline_approx import SplineWLS as SplineApprox

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
TAPS       = 79
ATTEN      = 100.0
OVERSAMPLE = 10000

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
TAPS       = 79
ATTEN      = 100.0
OVERSAMPLE = 2000

NODES_PER_UNIT = 8        # spline node density
M_QUERY        = 4 * NODES_PER_UNIT   # LP query density (>= 4*NPU)

# --------------------------------------------------------------------------
# Sanity check: x_query must be strictly denser than base
# --------------------------------------------------------------------------
assert M_QUERY > NODES_PER_UNIT, \
    f"M_QUERY ({M_QUERY}) must be > NODES_PER_UNIT ({NODES_PER_UNIT})"

# --------------------------------------------------------------------------
# Weight function
# --------------------------------------------------------------------------
params = make_filter(TAPS, ATTEN, OVERSAMPLE)
w = params['weight']
half_width = params['half_width']

print(f"# half_width = {half_width:.10f}")
print(f"# beta       = {params['beta']:.10f}")

# --------------------------------------------------------------------------
# Spline node grid: [0, N] with spacing 1/NODES_PER_UNIT
# --------------------------------------------------------------------------
N = int(np.floor(half_width))                    # 39
h_node = 1.0 / NODES_PER_UNIT
n_nodes = N * NODES_PER_UNIT
base = np.linspace(0.0, float(N), n_nodes + 1, dtype=np.float64)

# LP query grid: M_QUERY subintervals per unit
n_seg = N * M_QUERY
x_query = np.linspace(0.0, float(N), n_seg + 1, dtype=np.float64)

print(f"# spline nodes   : {len(base)}  (h = {h_node:.4f})")
print(f"# LP queries     : {len(x_query)}  (M_QUERY = {M_QUERY})")

# --------------------------------------------------------------------------
# Minimax spline fit
# --------------------------------------------------------------------------
ap = SplineApprox(base)
y_true  = w(base)
y_query = w(x_query)
ap.fit(x_query, y_query)

x_dense = np.linspace(0.0, float(N), 8001, dtype=np.float64)
y_dense = w(x_dense)
y_hat   = ap.predict(x_dense)
err     = y_hat - y_dense
max_abs_err = float(np.max(np.abs(err)))

print(f"# LP max err     : {ap.max_err:.6e}")
print(f"# max|err| dense : {max_abs_err:.6e}")
print(f"# ratio dense/LP : {max_abs_err / max(ap.max_err, 1e-300):.3f}")

# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

ax = axes[0]
ax.plot(x_dense, y_dense, 'k-',  lw=1.2, label='w(x) exact')
ax.plot(x_dense, y_hat,   'r--', lw=1.0, label='spline minimax')
ax.plot(base,    y_true,  'bo',  ms=2,   label=f'nodes (h={h_node:.3f})')
ax.axvline(half_width, color='g', ls=':', lw=0.8, label='half_width')
ax.set_ylabel('w(x)')
ax.set_title(f'Weight approximation  (nodes={len(base)}, '
             f'NODES_PER_UNIT={NODES_PER_UNIT}, M_QUERY={M_QUERY})')
ax.grid(True)
ax.legend()

ax = axes[1]
ax.plot(x_dense, err, 'b-', lw=1.0)
ax.axhline(0, color='k', lw=0.5)
ax.axhline( max_abs_err, color='r', ls=':', lw=0.8)
ax.axhline(-max_abs_err, color='r', ls=':', lw=0.8)
ax.axvline(half_width, color='g', ls=':', lw=0.8)
ax.set_xlabel('x (input-sample units, x >= 0)')
ax.set_ylabel('error')
ax.set_title(f'max|error| = {max_abs_err:.3e}   '
             f'(LP bound = {ap.max_err:.3e})')
ax.grid(True)

plt.tight_layout()
#plt.savefig('weight_approx.png', dpi=150, bbox_inches='tight')
plt.show()
