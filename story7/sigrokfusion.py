#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sigrok data fusion tool — merge several Sigrok/PulseView (.srzip) files
with time alignment by an anchor (splice point).

Author: anonimous <shkolnick.kun@gmail.com>

License: AGPLv3

Requires: Python 3, PyQt5, numpy, pyqtgraph.
"""

import sys
import os
import re
import struct
import zipfile
import colorsys
import json
import gettext
import locale as _locale
import site

import numpy as np

import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QFileDialog, QMessageBox, QLabel, QSpinBox, QGroupBox,
    QCheckBox, QLineEdit, QProgressBar, QSplitter, QScrollArea, QFrame,
    QToolBar, QAction, QStyle
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer, QSettings
from PyQt5.QtGui import QCursor, QKeySequence


# ============================================================================
# i18n (gettext)
# ============================================================================

DOMAIN = 'sigrokfusion'

# Заглушка до инициализации: возвращает строку как есть.
_ = lambda s: s

def _find_localedir():
    """Return the first existing locale directory.

    Search order:
      1. ``build/locale`` next to this script (development tree);
      2. ``<sys.prefix>/share/locale`` (pip / system install);
      3. ``/usr/share/locale`` (system-wide install);
      4. ``locale`` next to this script (fallback).

    Returns:
        Path to the locale directory (may not exist).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, 'build', 'locale'),
        os.path.join(sys.prefix, 'share', 'locale'),
        '/usr/share/locale',
        os.path.join(here, 'locale'),
    ]
    # Add user-level installation path (~/.local/share/locale)
    try:
        user_base = site.getuserbase()
        if user_base:
            candidates.insert(1, os.path.join(user_base, 'share', 'locale'))
    except Exception:
        pass
    for d in candidates:
        if os.path.isdir(d):
            return d
    return candidates[0]


def setup_i18n():
    """Initialize gettext and bind the global ``_`` function.

    The language is taken from the environment (``LANGUAGE``, ``LC_ALL``,
    ``LC_MESSAGES``, ``LANG``). If no translation is found, English
    (the source language) is used as a fallback.
    """
    global _
    try:
        lang = _locale.getlocale()[0] or 'en'
    except Exception:
        lang = 'en'

    localedir = _find_localedir()
    try:
        trans = gettext.translation(
            DOMAIN, localedir=localedir,
            languages=[lang, lang.split('_')[0]], fallback=True)
    except Exception:
        trans = gettext.NullTranslations()
    _ = trans.gettext


# ============================================================================
# Palette generation (golden ratio hue stepping)
# ============================================================================

def channel_color(index: int) -> str:
    """Return a hex color for a channel by its index.

    Uses the golden ratio to distribute hues evenly and avoid adjacent
    channels having similar colors.

    Args:
        index: Zero-based channel index.

    Returns:
        Color as a ``#rrggbb`` string.
    """
    h = (index * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.7, 0.9)
    return f'#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}'


# ============================================================================
# SRZIP I/O
# ============================================================================

def parse_samplerate(s: str):
    """Parse a samplerate string into a floating-point value in Hz.

    Accepts values such as ``"1 MHz"``, ``"500k"``, ``"1000 Hz"`` or a plain
    number. Returns ``None`` if the string cannot be parsed.

    Args:
        s: Samplerate string from the metadata file.

    Returns:
        Samplerate in Hz as ``float``, or ``None`` on failure.
    """
    if not s:
        return None
    s = s.strip().lower()
    s = re.sub(r'\s*(hz|per\s*second|/s)\s*$', '', s).strip()
    m = re.match(r'^\s*([0-9]*\.?[0-9]+)\s*([kmg]?)\s*$', s)
    if m:
        val = float(m.group(1))
        mult = {'': 1.0, 'k': 1e3, 'm': 1e6, 'g': 1e9}.get(m.group(2), 1.0)
        return val * mult
    try:
        return float(s)
    except ValueError:
        return None


def read_metadata(path: str) -> dict:
    """Read the ``metadata`` entry of an SRZIP file and parse it.

    Parses ``[section]`` blocks and ``key=value`` pairs, extracts probe and
    analog channel names, normalizes probe numbering to start at 1, and maps
    analog channel keys to the global analog file indices used in the archive.

    Args:
        path: Path to the ``.srzip`` file.

    Returns:
        A dictionary with keys:

        - ``sections``: raw parsed sections;
        - ``samplerate_hz``: samplerate in Hz or ``None``;
        - ``total_probes``: declared number of logic probes;
        - ``unitsize``: bytes per logic sample;
        - ``capturefile``: capture file base name;
        - ``probes``: mapping ``probe_index -> name``;
        - ``analog``: mapping ``analog_index -> name``;
        - ``analog_map``: mapping analog key to global file index;
        - ``total_analog``: number of analog channels;
        - ``raw_dev``: raw ``[device 1]`` dictionary.

    Raises:
        ValueError: If the archive has no ``metadata`` entry.
    """
    with zipfile.ZipFile(path, 'r') as zf:
        if 'metadata' not in zf.namelist():
            raise ValueError(_("File {path} has no metadata entry").format(path=path))
        txt = zf.read('metadata').decode('utf-8', errors='replace')
        names = zf.namelist()

    sections = {}
    cur = None
    for line in txt.splitlines():
        line = line.rstrip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('[') and line.endswith(']'):
            cur = line[1:-1].strip()
            sections.setdefault(cur, {})
        elif '=' in line and cur is not None:
            k, v = line.split('=', 1)
            sections[cur][k.strip()] = v.strip()

    dev = sections.get('device 1', {})

    probes = {}
    for k, v in dev.items():
        m = re.match(r'^probe(\d+)(?:\s+name)?$', k)
        if m:
            probes[int(m.group(1))] = v

    analog = {}
    for k, v in dev.items():
        m = re.match(r'^analog(\d+)(?:\s+name)?$', k)
        if m:
            analog[int(m.group(1))] = v

    probe_keys = sorted(probes.keys())
    if probe_keys and probe_keys[0] != 1:
        base = probe_keys[0]
        probes = {k - base + 1: v for k, v in probes.items()}
        print(f"[read_metadata] probe keys normalized: base={base} -> {sorted(probes.keys())}")

    analog_file_nums = sorted({
        int(m.group(1))
        for n in names
        for m in [re.match(r'^analog-1-(\d+)-\d+$', n)]
        if m
    })

    analog_keys = sorted(analog.keys())
    analog_map = {}
    if analog_file_nums:
        for key in analog_keys:
            if key in analog_file_nums:
                analog_map[key] = key
            else:
                idx = analog_keys.index(key)
                if idx < len(analog_file_nums):
                    analog_map[key] = analog_file_nums[idx]
    else:
        for key in analog_keys:
            analog_map[key] = key

    return {
        'sections': sections,
        'samplerate_hz': parse_samplerate(dev.get('samplerate', '')),
        'total_probes': int(dev.get('total probes', 0) or 0),
        'unitsize': max(1, int(dev.get('unitsize', 1) or 1)),
        'capturefile': dev.get('capturefile', 'logic-1'),
        'probes': probes,
        'analog': analog,
        'analog_map': analog_map,
        'total_analog': len(analog_keys),
        'raw_dev': dev,
    }


def read_logic_data(path: str, meta: dict) -> bytes:
    """Read raw logic sample bytes from an SRZIP archive.

    Supports chunked capture files (``logic-1-1``, ``logic-1-2``, ...),
    a single ``logic-1`` entry, and a custom capture file name from metadata.

    Args:
        path: Path to the ``.srzip`` file.
        meta: Metadata dictionary as returned by :func:`read_metadata`.

    Returns:
        Concatenated raw logic bytes, or an empty ``bytes`` object if no
        logic data is found.
    """
    with zipfile.ZipFile(path, 'r') as zf:
        names = zf.namelist()
        cap = meta['capturefile']

        chunks = []
        for n in names:
            m = re.match(rf'^{re.escape(cap)}-(\d+)$', n)
            if m:
                chunks.append((int(m.group(1)), n))
        if chunks:
            chunks.sort()
            return b''.join(zf.read(n) for _, n in chunks)

        if cap in names:
            return zf.read(cap)

        if 'logic-1' in names:
            return zf.read('logic-1')

        chunks = []
        for n in names:
            m = re.match(r'^logic-1-(\d+)$', n)
            if m:
                chunks.append((int(m.group(1)), n))
        if chunks:
            chunks.sort()
            return b''.join(zf.read(n) for _, n in chunks)

        return b''


def read_analog_data(path: str, global_idx: int):
    """Read one analog channel from an SRZIP archive.

    Analog samples are stored as little-endian 32-bit floats, possibly split
    into multiple chunks named ``analog-1-<global_idx>-<chunk>``.

    Args:
        path: Path to the ``.srzip`` file.
        global_idx: Global analog channel index used in archive entry names.

    Returns:
        A one-dimensional ``numpy.ndarray`` of ``float32`` samples, or
        ``None`` if no chunks for the channel are found.
    """
    with zipfile.ZipFile(path, 'r') as zf:
        names = zf.namelist()
        chunks = []
        for n in names:
            m = re.match(rf'^analog-1-{global_idx}-(\d+)$', n)
            if m:
                chunks.append((int(m.group(1)), n))
        if not chunks:
            return None
        chunks.sort()
        buf = b''.join(zf.read(n) for _, n in chunks)
    count = len(buf) // 4
    return np.frombuffer(buf[:count * 4], dtype='<f4').copy()


def write_srzip(path, logic_bytes, unitsize, probe_names,
                analog_names, analog_data, samplerate_hz):
    """Write a merged SRZIP archive.

    Args:
        path: Output ``.srzip`` file path.
        logic_bytes: Raw logic samples as ``bytes`` (empty if no logic).
        unitsize: Bytes per logic sample.
        probe_names: List of logic probe names.
        analog_names: List of analog channel names.
        analog_data: Mapping ``channel_number (1-based) -> list[float]``.
        samplerate_hz: Samplerate in Hz.

    Returns:
        ``None``.
    """
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as zf:
        zf.writestr('version', '2')

        meta_lines = [
            '[global]',
            'sigrok version=0.5.2',
            '',
            '[device 1]',
        ]
        if probe_names:
            meta_lines.append('capturefile=logic-1')
        meta_lines.append(f'total probes={len(probe_names)}')
        meta_lines.append(f'samplerate={samplerate_hz:.0f} Hz')
        meta_lines.append(f'unitsize={unitsize}')

        for i, name in enumerate(probe_names, 1):
            meta_lines.append(f'probe{i}={name}')

        if analog_names:
            meta_lines.append(f'total analog={len(analog_names)}')
            for i, name in enumerate(analog_names, 1):
                meta_lines.append(f'analog{i}={name}')

        zf.writestr('metadata', '\n'.join(meta_lines))

        if probe_names:
            if logic_bytes:
                chunk_size = 4 * 1024 * 1024
                for idx, start in enumerate(range(0, len(logic_bytes), chunk_size), 1):
                    zf.writestr(f'logic-1-{idx}', logic_bytes[start:start + chunk_size])
            else:
                zf.writestr('logic-1-1', b'')

        n_probes = len(probe_names)
        for ch_num, samples in analog_data.items():
            global_num = n_probes + ch_num
            buf = struct.pack(f'<{len(samples)}f', *samples)
            zf.writestr(f'analog-1-{global_num}-1', buf)


# ============================================================================
# SignalPlotWidget — fixed-height plots + vertical scrolling
# ============================================================================

class SignalPlotWidget(QWidget):
    """Plot widget displaying logic and analog channels in a scrollable area.

    Each channel is rendered in its own ``PlotItem`` with a fixed row height.
    X axes of all plots are linked to the master (first) plot, and only the
    bottom plot shows X tick labels. Vertical scrolling is provided by a
    ``QScrollArea``.

    Signals:
        sample_selected (int): Emitted when the user clicks a plot; carries
            the sample index under the cursor.
    """

    sample_selected = pyqtSignal(int)

    MAX_TOTAL_POINTS = 200_000
    LEFT_AXIS_WIDTH = 70
    ROW_HEIGHT = 140            # px per plot
    ROW_SPACING = 10            # px between plots
    BOTTOM_AXIS_HEIGHT = 60     # extra height for bottom axis with labels
    BOTTOM_AXIS_THIN = 10       # bottom axis height without labels (upper plots)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground('w')

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.glw)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.scroll)

        self._plots = []
        self._curves = []
        self._series = []
        self._vlines = []
        self._redraw_pending = False

        self.glw.scene().sigMouseClicked.connect(self._on_click)

    def _on_click(self, event):
        """Handle mouse clicks on plots and emit the selected sample index."""
        if event.button() != Qt.LeftButton:
            return
        pos = event.scenePos()
        for pi in self._plots:
            if pi.sceneBoundingRect().contains(pos):
                vb = pi.getViewBox()
                mouse_point = vb.mapSceneToView(pos)
                idx = int(round(mouse_point.x()))
                if idx >= 0:
                    self._set_vline(idx)
                    self.sample_selected.emit(idx)
                return

    def _set_vline(self, idx):
        """Move the vertical cursor line in all plots to ``idx``."""
        for vl in self._vlines:
            vl.setPos(idx)

    def _on_master_x_changed(self, vb, x_range):
        """Schedule a visible-range redraw when the master X range changes."""
        if self._redraw_pending:
            return
        self._redraw_pending = True
        QTimer.singleShot(0, lambda: self._do_redraw(x_range))

    def _do_redraw(self, x_range):
        """Execute a pending redraw for the given X range."""
        self._redraw_pending = False
        x0, x1 = x_range
        if x1 <= x0:
            return
        self._redraw_visible(x0, x1)

    def _redraw_visible(self, x0, x1):
        """Downsample and redraw the visible portion of every curve.

        Args:
            x0: Left visible sample index.
            x1: Right visible sample index.
        """
        n_vis = int(x1 - x0) + 1
        n_series = len(self._series)
        if n_vis <= 0 or n_series == 0:
            return
        per_curve = max(1000, self.MAX_TOTAL_POINTS // n_series)
        step = max(1, n_vis // per_curve)

        for item, series in zip(self._curves, self._series):
            x = series['x']
            y = series['y']
            i0 = max(0, int(x0))
            i1 = min(len(x), int(x1) + 1)
            if i1 <= i0:
                item.setData([], [])
                continue
            xs = x[i0:i1:step]
            ys = y[i0:i1:step]
            item.setData(xs, ys)

    def set_data(self, logic_arr, analog_dict, probes, analog_names):
        """Build plots for the given logic and analog data.

        Args:
            logic_arr: ``numpy`` array of shape ``(n_samples, unitsize)``
                with raw logic bytes.
            analog_dict: Mapping ``analog_index -> numpy.ndarray`` of samples.
            probes: Mapping ``probe_index -> name``.
            analog_names: Mapping ``analog_index -> name``.

        Returns:
            ``None``.
        """
        self.glw.clear()
        self._plots = []
        self._curves = []
        self._series = []
        self._vlines = []

        if logic_arr is None or logic_arr.shape[0] == 0:
            if not analog_dict:
                print("[set_data] no data")
                return
            logic_arr = np.zeros((0, 1), dtype=np.uint8)

        n = logic_arr.shape[0]
        x = np.arange(n, dtype=np.float32)

        channels = []

        for k, pidx in enumerate(sorted(probes)):
            bit_index = pidx - 1
            col = bit_index // 8
            bit = bit_index % 8
            if col >= logic_arr.shape[1]:
                print(f"[set_data] probe{pidx}: col={col} >= shape[1]={logic_arr.shape[1]} — SKIPPED")
                continue
            bits = ((logic_arr[:, col] >> bit) & 1).astype(np.float32)
            channels.append({
                'name': f'probe{pidx}',
                'is_logic': True,
                'x': x,
                'y': bits,
                'ymin': -0.1,
                'ymax': 1.1,
            })

        for aidx, arr in sorted(analog_dict.items()):
            if arr is None or arr.size == 0:
                print(f"[set_data] analog{aidx}: empty — SKIPPED")
                continue
            xa = np.arange(arr.size, dtype=np.float32)
            lo, hi = float(arr.min()), float(arr.max())
            if hi <= lo:
                hi = lo + 1.0
            pad = (hi - lo) * 0.05
            channels.append({
                'name': f'analog{aidx}',
                'is_logic': False,
                'x': xa,
                'y': arr.astype(np.float32),
                'ymin': lo - pad,
                'ymax': hi + pad,
            })

        if not channels:
            print("[set_data] no channels to display")
            return

        n_ch = len(channels)
        for i, ch in enumerate(channels):
            pi = self.glw.addPlot(row=i, col=0)

            pi.setMouseEnabled(x=True, y=False)
            pi.disableAutoRange()
            pi.showGrid(x=True, y=True, alpha=0.3)
            pi.setYRange(ch['ymin'], ch['ymax'], padding=0)

            # X axis on every plot; labels only on the bottom one
            pi.showAxis('bottom', True)
            if i == n_ch - 1:
                pi.setLabel('bottom', _("Sample"))
                pi.getAxis('bottom').setHeight(self.BOTTOM_AXIS_HEIGHT)
                pi.getAxis('bottom').setStyle(showValues=True)
            else:
                pi.getAxis('bottom').setStyle(showValues=False)
                pi.getAxis('bottom').setHeight(self.BOTTOM_AXIS_THIN)

            # Y axis without label, fixed width
            pi.showAxis('left', True)
            pi.getAxis('left').setWidth(self.LEFT_AXIS_WIDTH)

            # Row height is set in the layout, not on the PlotItem
            row_h = self.ROW_HEIGHT
            if i == n_ch - 1:
                row_h += self.BOTTOM_AXIS_HEIGHT
            self.glw.ci.layout.setRowFixedHeight(i, row_h)

            pen = pg.mkPen(channel_color(i), width=1)
            if ch['is_logic']:
                curve = pi.plot([], [], pen=pen, stepMode='left')
            else:
                curve = pi.plot([], [], pen=pen)

            vl = pg.InfiniteLine(angle=90, movable=False,
                                 pen=pg.mkPen('r', width=2))
            pi.addItem(vl, ignoreBounds=True)

            self._plots.append(pi)
            self._curves.append(curve)
            self._vlines.append(vl)
            self._series.append({
                'x': ch['x'],
                'y': ch['y'],
                'pen': pen,
                'is_logic': ch['is_logic'],
            })

        # Spacing between plots
        self.glw.ci.layout.setSpacing(self.ROW_SPACING)

        # Fixed content height + margin for the bottom axis and padding
        total_h = ((n_ch - 1) * self.ROW_HEIGHT
                   + (self.ROW_HEIGHT + self.BOTTOM_AXIS_HEIGHT)
                   + max(0, n_ch - 1) * self.ROW_SPACING
                   + self.BOTTOM_AXIS_HEIGHT)
        self.glw.setFixedHeight(total_h)
        self.glw.setContentsMargins(0, 0, 0, self.BOTTOM_AXIS_HEIGHT)

        master = self._plots[0]
        for pi in self._plots[1:]:
            pi.setXLink(master)

        master.getViewBox().sigXRangeChanged.connect(self._on_master_x_changed)

        max_len = 0
        for s in self._series:
            max_len = max(max_len, len(s['x']))
        if max_len > 0:
            master.setXRange(0, max_len - 1, padding=0)
            self._redraw_visible(0, max_len - 1)
        else:
            master.setXRange(0, 1, padding=0)

        print(f"[set_data] channels={n_ch} "
              f"series={len(self._series)} items={len(self._curves)} "
              f"content_h={total_h}")


# ============================================================================
# PlotTab
# ============================================================================

class PlotTab(QWidget):
    """One tab representing a single opened SRZIP file.

    Holds parsed metadata, raw logic/analog data, per-channel state
    (enabled flag and editable name), and the anchor sample used for
    alignment during export.
    """

    def __init__(self, path, meta, parent=None):
        super().__init__(parent)
        self.path = path
        self.meta = meta
        self._logic_arr = None
        self._analog_data = {}
        self._anchor = 0

        self.channel_state = {}
        for idx in sorted(meta['probes']):
            self.channel_state[('probe', idx)] = {
                'checked': True,
                'name': meta['probes'][idx] or f'probe{idx}',
            }
        for idx in sorted(meta['analog']):
            self.channel_state[('analog', idx)] = {
                'checked': True,
                'name': meta['analog'][idx] or f'analog{idx}',
            }

        self._setup_ui()
        self._load_data()

    def _setup_ui(self):
        """Create the tab UI: info label, plot widget, and anchor spinbox."""
        root = QVBoxLayout(self)

        sr_text = (f"{self.meta['samplerate_hz']:.0f}"
                   if self.meta['samplerate_hz'] is not None else "?")
        info = QLabel(_(
            "<b>File:</b> {path}<br>"
            "<b>Samplerate:</b> {sr} Hz<br>"
            "<b>Logic channels:</b> {n_logic}<br>"
            "<b>Analog channels:</b> {n_analog}"
        ).format(
            path=self.path,
            sr=sr_text,
            n_logic=len(self.meta['probes']),
            n_analog=len(self.meta['analog']),
        ))
        info.setWordWrap(True)
        root.addWidget(info)

        self.plot_widget = SignalPlotWidget()
        self.plot_widget.setMinimumHeight(250)
        self.plot_widget.sample_selected.connect(self._on_sample_selected)
        root.addWidget(self.plot_widget, 1)

        form = QFormLayout()
        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(0, 2_000_000_000)
        self.offset_spin.setSuffix(_(" samples"))
        self.offset_spin.setToolTip(_(
            "Splice point (anchor): sample index used to align files. "
            "Data before and after the anchor is preserved. "
            "Click on a plot to select."))
        self.offset_spin.valueChanged.connect(self._on_spin_changed)
        form.addRow(_("Anchor:"), self.offset_spin)
        root.addLayout(form)

    def _load_data(self):
        """Read logic and analog data from the file and pass it to the plot."""
        print(f"\n=== Loading {self.path} ===")
        print(f"[_load_data] probes={sorted(self.meta['probes'].keys())}")
        print(f"[_load_data] analog={sorted(self.meta['analog'].keys())}")
        print(f"[_load_data] analog_map={self.meta['analog_map']}")
        print(f"[_load_data] unitsize={self.meta['unitsize']}")

        try:
            data = read_logic_data(self.path, self.meta)
            us = self.meta['unitsize']
            n = len(data) // us if us > 0 else 0
            self._logic_arr = np.frombuffer(
                data[:n * us], dtype=np.uint8).reshape(n, us)
        except Exception as e:
            self._logic_arr = np.zeros((0, self.meta['unitsize']), dtype=np.uint8)
            print(f"[_load_data] logic read error: {e}")

        print(f"[_load_data] logic_arr.shape={self._logic_arr.shape}")

        for idx in sorted(self.meta['analog']):
            global_idx = self.meta['analog_map'].get(idx, idx)
            try:
                d = read_analog_data(self.path, global_idx)
                if d is not None:
                    self._analog_data[idx] = d
                    print(f"[_load_data] analog{idx} (global {global_idx}): len={len(d)}")
                else:
                    print(f"[_load_data] analog{idx} (global {global_idx}): NOT FOUND")
            except Exception as e:
                print(f"[_load_data] analog read error {idx} "
                      f"(global {global_idx}): {e}")

        print(f"[_load_data] analog_data keys={sorted(self._analog_data.keys())}")

        self.plot_widget.set_data(
            self._logic_arr, self._analog_data,
            self.meta['probes'], self.meta['analog'])

    def _on_sample_selected(self, idx):
        """Update the anchor when the user clicks a plot."""
        self._anchor = idx
        self.offset_spin.blockSignals(True)
        self.offset_spin.setValue(idx)
        self.offset_spin.blockSignals(False)

    def _on_spin_changed(self, val):
        """Update the anchor and cursor line when the spinbox changes."""
        self._anchor = val
        for vl in self.plot_widget._vlines:
            vl.setPos(val)

    def get_logic_arr(self):
        """Return the raw logic array ``(n_samples, unitsize)``."""
        return self._logic_arr

    def get_analog_data(self, ch_idx):
        """Return analog samples for channel ``ch_idx`` or ``None``."""
        return self._analog_data.get(ch_idx)

    def get_anchor(self):
        """Return the current anchor sample index."""
        return self._anchor

    def get_enabled_probes(self):
        """Return a list of enabled logic probe indices."""
        return [idx for (kind, idx), st in self.channel_state.items()
                if kind == 'probe' and st['checked']]

    def get_probe_name(self, idx):
        """Return the (possibly renamed) name of logic probe ``idx``."""
        st = self.channel_state.get(('probe', idx))
        return st['name'] if st else None

    def get_enabled_analog(self):
        """Return a list of enabled analog channel indices."""
        return [idx for (kind, idx), st in self.channel_state.items()
                if kind == 'analog' and st['checked']]

    def get_analog_name(self, idx):
        """Return the (possibly renamed) name of analog channel ``idx``."""
        st = self.channel_state.get(('analog', idx))
        return st['name'] if st else None


# ============================================================================
# ChannelsPanel
# ============================================================================

class ChannelsPanel(QWidget):
    """Side panel showing per-channel checkboxes and editable names.

    Reflects and updates ``channel_state`` of the currently selected
    :class:`PlotTab`.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_tab = None
        self._probe_checks = {}
        self._probe_edits = {}
        self._analog_checks = {}
        self._analog_edits = {}

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(4, 4, 4, 4)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._root.addWidget(self._scroll)

        self._inner = QWidget()
        self._inner_layout = QVBoxLayout(self._inner)
        self._inner_layout.setContentsMargins(0, 0, 0, 0)
        self._scroll.setWidget(self._inner)

    def set_tab(self, tab):
        """Bind the panel to ``tab`` and rebuild its widgets.

        Args:
            tab: A :class:`PlotTab` instance or ``None``.
        """
        self._current_tab = tab
        self._clear()
        if tab is None:
            return

        color_idx = 0

        probe_indices = sorted(
            idx for (kind, idx) in tab.channel_state if kind == 'probe')
        if probe_indices:
            gb = QGroupBox(_("Logic channels"))
            v = QVBoxLayout(gb)
            for idx in probe_indices:
                st = tab.channel_state[('probe', idx)]
                row = QHBoxLayout()
                marker = QLabel()
                marker.setFixedSize(12, 12)
                marker.setStyleSheet(
                    f"background-color: {channel_color(color_idx)}; "
                    f"border: 1px solid #333;")
                cb = QCheckBox(f"probe{idx}")
                cb.setChecked(st['checked'])
                le = QLineEdit(st['name'])
                row.addWidget(marker)
                row.addWidget(cb)
                row.addWidget(le)
                v.addLayout(row)

                cb.toggled.connect(
                    lambda checked, i=idx: self._on_probe_toggled(i, checked))
                le.textChanged.connect(
                    lambda text, i=idx: self._on_probe_name_changed(i, text))

                self._probe_checks[idx] = cb
                self._probe_edits[idx] = le
                color_idx += 1
            self._inner_layout.addWidget(gb)

        analog_indices = sorted(
            idx for (kind, idx) in tab.channel_state if kind == 'analog')
        if analog_indices:
            gb = QGroupBox(_("Analog channels"))
            v = QVBoxLayout(gb)
            for idx in analog_indices:
                st = tab.channel_state[('analog', idx)]
                row = QHBoxLayout()
                marker = QLabel()
                marker.setFixedSize(12, 12)
                marker.setStyleSheet(
                    f"background-color: {channel_color(color_idx)}; "
                    f"border: 1px solid #333;")
                cb = QCheckBox(f"analog{idx}")
                cb.setChecked(st['checked'])
                le = QLineEdit(st['name'])
                row.addWidget(marker)
                row.addWidget(cb)
                row.addWidget(le)
                v.addLayout(row)

                cb.toggled.connect(
                    lambda checked, i=idx: self._on_analog_toggled(i, checked))
                le.textChanged.connect(
                    lambda text, i=idx: self._on_analog_name_changed(i, text))

                self._analog_checks[idx] = cb
                self._analog_edits[idx] = le
                color_idx += 1
            self._inner_layout.addWidget(gb)

        self._inner_layout.addStretch()

    def _clear(self):
        """Remove all widgets from the panel."""
        self._probe_checks.clear()
        self._probe_edits.clear()
        self._analog_checks.clear()
        self._analog_edits.clear()
        while self._inner_layout.count():
            item = self._inner_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _clear_layout(self, layout):
        """Recursively delete widgets and sub-layouts."""
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _on_probe_toggled(self, idx, checked):
        """Sync logic probe enabled state to ``channel_state``."""
        if self._current_tab is not None:
            st = self._current_tab.channel_state.get(('probe', idx))
            if st is not None:
                st['checked'] = checked

    def _on_probe_name_changed(self, idx, text):
        """Sync logic probe name to ``channel_state``."""
        if self._current_tab is not None:
            st = self._current_tab.channel_state.get(('probe', idx))
            if st is not None:
                st['name'] = text

    def _on_analog_toggled(self, idx, checked):
        """Sync analog channel enabled state to ``channel_state``."""
        if self._current_tab is not None:
            st = self._current_tab.channel_state.get(('analog', idx))
            if st is not None:
                st['checked'] = checked

    def _on_analog_name_changed(self, idx, text):
        """Sync analog channel name to ``channel_state``."""
        if self._current_tab is not None:
            st = self._current_tab.channel_state.get(('analog', idx))
            if st is not None:
                st['name'] = text


# ============================================================================
# InputArea
# ============================================================================

class InputArea(QWidget):
    """Central widget combining the file tab bar and the channels panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._files = {}
        self._on_empty_callback = None

        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.tabCloseRequested.connect(self._on_close)
        self.tabs.currentChanged.connect(self._on_current_changed)

        self.channels_panel = ChannelsPanel()

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.tabs)
        self.splitter.addWidget(self.channels_panel)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([3, 1])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.splitter)

    def set_on_empty_callback(self, cb):
        """Set a callback invoked when the last tab is closed."""
        self._on_empty_callback = cb

    def add_file_tab(self, path, meta):
        """Open a file in a new tab or focus an existing one.

        Args:
            path: File path (used as the unique key).
            meta: Parsed metadata dictionary.
        """
        if path in self._files:
            self.tabs.setCurrentWidget(self._files[path])
            return

        widget = PlotTab(path, meta)
        self._files[path] = widget
        self.tabs.addTab(widget, os.path.basename(path))
        self.tabs.setCurrentWidget(widget)
        self._refresh_titles()
        self._on_current_changed(self.tabs.currentIndex())

    def _refresh_titles(self):
        """Update tab titles; use full paths if basenames collide."""
        basenames = {}
        for p in self._files:
            basenames.setdefault(os.path.basename(p), []).append(p)
        for p, w in self._files.items():
            idx = self.tabs.indexOf(w)
            if idx < 0:
                continue
            base = os.path.basename(p)
            title = p if len(basenames[base]) > 1 else base
            self.tabs.setTabText(idx, title)
            self.tabs.setTabToolTip(idx, p)

    def _on_current_changed(self, index):
        """Update the channels panel when the active tab changes."""
        widget = self.tabs.widget(index)
        self.channels_panel.set_tab(widget)

    def _on_close(self, index):
        """Close a tab and notify if no files remain."""
        widget = self.tabs.widget(index)
        for path, w in list(self._files.items()):
            if w is widget:
                del self._files[path]
                break
        self.tabs.removeTab(index)
        self._refresh_titles()
        self._on_current_changed(self.tabs.currentIndex())
        if not self._files and self._on_empty_callback:
            self._on_empty_callback()

    def get_file_tabs(self):
        """Return a list of all open :class:`PlotTab` instances."""
        return list(self._files.values())


# ============================================================================
# Merge logic
# ============================================================================

def merge_and_save(file_tabs, output_path, progress_cb=None):
    """Merge enabled channels from all tabs and write an SRZIP file.

    Files are aligned by their anchors: the earliest anchor becomes time
    zero, and each file's data is placed at ``T0 - anchor``. Logic channels
    are packed into a new byte layout; analog channels are zero-padded to
    the total length.

    Args:
        file_tabs: List of :class:`PlotTab` instances.
        output_path: Destination ``.srzip`` file path.
        progress_cb: Optional callable ``(current, total)`` invoked as
            channels are processed.

    Returns:
        ``None``.

    Raises:
        ValueError: If there are no files, no enabled channels, or the
            resulting length is zero.
    """
    if not file_tabs:
        raise ValueError(_("No files to process"))

    multiple = len(file_tabs) > 1

    all_probes = []
    all_analog = []
    for tab in file_tabs:
        prefix = f"{os.path.basename(tab.path)}:" if multiple else ""
        for pidx in sorted(tab.get_enabled_probes()):
            name = tab.get_probe_name(pidx) or f'probe{pidx}'
            all_probes.append((tab, pidx, prefix + name))
        for aidx in sorted(tab.get_enabled_analog()):
            if tab.get_analog_data(aidx) is not None:
                name = tab.get_analog_name(aidx) or f'analog{aidx}'
                all_analog.append((tab, aidx, prefix + name))

    if not all_probes and not all_analog:
        raise ValueError(_("No channels selected for saving"))

    file_lengths = {}
    anchors = {}
    for tab in file_tabs:
        logic_len = tab.get_logic_arr().shape[0]
        analog_lens = [len(d) for d in tab._analog_data.values()]
        max_len = logic_len
        if analog_lens:
            max_len = max(max_len, max(analog_lens))
        file_lengths[tab] = max_len
        anchors[tab] = tab.get_anchor()

    T0 = min(anchors.values())
    lefts = {tab: T0 - anchors[tab] for tab in file_tabs}
    rights = {tab: lefts[tab] + file_lengths[tab] for tab in file_tabs}

    out_start = min(lefts.values())
    out_end = max(rights.values())
    total_samples = out_end - out_start

    if total_samples <= 0:
        raise ValueError(_("Resulting data length is zero"))

    def to_out_index(p):
        return p - out_start

    N = len(all_probes)
    M = len(all_analog)
    out_unitsize = max(1, (N + 7) // 8)

    out_logic = np.zeros((total_samples, out_unitsize), dtype=np.uint8)

    for k, (tab, probe_idx, name) in enumerate(all_probes):
        if progress_cb:
            progress_cb(k, N + M)
        arr = tab.get_logic_arr()
        if arr.shape[0] == 0:
            continue
        bit_index = probe_idx - 1
        src_col = bit_index // 8
        src_bit = bit_index % 8
        if src_col >= arr.shape[1]:
            continue

        base = to_out_index(lefts[tab])
        n_copy = arr.shape[0]
        dst_start = base
        src_start = max(0, -dst_start)
        src_end = min(n_copy, total_samples - dst_start)
        if src_end <= src_start:
            continue
        dst_start += src_start
        dst_end = dst_start + (src_end - src_start)

        src_slice = arr[src_start:src_end, src_col]
        bits = (src_slice >> src_bit) & 1
        out_col = k // 8
        out_bit = k % 8
        out_logic[dst_start:dst_end, out_col] |= (bits << out_bit).astype(np.uint8)

    out_analog = {}
    for ch_num, (tab, aidx, name) in enumerate(all_analog, 1):
        if progress_cb:
            progress_cb(N + ch_num - 1, N + M)
        arr = tab.get_analog_data(aidx)
        if arr is None:
            continue
        base = to_out_index(lefts[tab])
        n_copy = len(arr)
        dst_start = base
        src_start = max(0, -dst_start)
        src_end = min(n_copy, total_samples - dst_start)
        if src_end <= src_start:
            continue
        dst_start += src_start
        result = np.zeros(total_samples, dtype=np.float32)
        result[dst_start:dst_start + (src_end - src_start)] = arr[src_start:src_end]
        out_analog[ch_num] = result.tolist()

    if progress_cb:
        progress_cb(N + M, N + M)

    samplerate = file_tabs[0].meta['samplerate_hz']
    write_srzip(
        output_path,
        out_logic.tobytes() if N > 0 else b'',
        out_unitsize,
        [name for _, _, name in all_probes],
        [name for _, _, name in all_analog],
        out_analog,
        samplerate,
    )


# ============================================================================
# Session path helpers
# ============================================================================

def _to_session_rel(abs_path: str, session_path: str) -> str:
    """Convert an absolute path to one relative to the session file directory.

    The result always uses ``/`` as a separator so that sessions remain
    portable between Windows and POSIX systems. If a relative path cannot
    be computed (e.g. different drives on Windows), the absolute path is
    returned unchanged.

    Args:
        abs_path: Absolute path to an input file.
        session_path: Path to the ``.srzipset`` session file.

    Returns:
        Relative path with ``/`` separators, or ``abs_path`` as a fallback.
    """
    base = os.path.dirname(os.path.abspath(session_path))
    try:
        rel = os.path.relpath(os.path.abspath(abs_path), base)
        return rel.replace(os.sep, '/')
    except ValueError:
        return abs_path


def _from_session_rel(rel_path: str, session_path: str) -> str:
    """Resolve a path stored in a session file to an absolute path.

    Absolute paths (old session format or a fallback) are returned as is.
    Relative paths are resolved against the directory containing the
    session file.

    Args:
        rel_path: Path as stored in the session file.
        session_path: Path to the ``.srzipset`` session file.

    Returns:
        Absolute, normalized path to the input file.
    """
    if os.path.isabs(rel_path):
        return rel_path
    base = os.path.dirname(os.path.abspath(session_path))
    return os.path.normpath(os.path.join(base, rel_path))


# ============================================================================
# MainWindow
# ============================================================================

class MainWindow(QMainWindow):
    """Application main window.

    Manages the toolbar, File menu, session (de)serialization, and the
    export workflow. The last export path and the last session path are
    persisted via ``QSettings``.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("Sigrok data fusion tool"))
        self.resize(1200, 800)

        self.expected_samplerate = None
        self._session_path = None

        self._settings = QSettings("SRZIP", "SignalCombiner")
        self._last_export_path = self._settings.value(
            "last_export_path", "", type=str)
        self._last_session_path = self._settings.value(
            "last_session_path", "", type=str)

        self.input_area = InputArea()
        self.input_area.set_on_empty_callback(self._on_input_empty)
        self.setCentralWidget(self.input_area)

        self._build_top_panel()

    def _build_top_panel(self):
        """Create the File menu, toolbar, and status-bar progress bar."""
        # --- File menu ---
        menubar = self.menuBar()
        file_menu = menubar.addMenu(_("&File"))

        new_act = QAction(self.style().standardIcon(QStyle.SP_FileIcon),
                          _("New"), self)
        new_act.setShortcut(QKeySequence.New)
        new_act.triggered.connect(self.new_session)
        file_menu.addAction(new_act)

        open_act = QAction(self.style().standardIcon(QStyle.SP_DirOpenIcon),
                           _("Open"), self)
        open_act.setShortcut(QKeySequence.Open)
        open_act.triggered.connect(self.load_session_dialog)
        file_menu.addAction(open_act)

        save_act = QAction(self.style().standardIcon(QStyle.SP_DialogSaveButton),
                           _("Save"), self)
        save_act.setShortcut(QKeySequence.Save)
        save_act.triggered.connect(self.save_session)
        file_menu.addAction(save_act)

        save_as_act = QAction(self.style().standardIcon(QStyle.SP_DialogSaveButton),
                              _("Save As..."), self)
        save_as_act.setShortcut(QKeySequence.SaveAs)
        save_as_act.triggered.connect(self.save_session_as)
        file_menu.addAction(save_as_act)

        file_menu.addSeparator()

        import_act = QAction(self.style().standardIcon(QStyle.SP_ArrowDown),
                             _("Import data"), self)
        import_act.setShortcut(QKeySequence("Ctrl+I"))
        import_act.triggered.connect(self.open_files_dialog)
        file_menu.addAction(import_act)

        export_act = QAction(self.style().standardIcon(QStyle.SP_ArrowUp),
                             _("Export data"), self)
        export_act.setShortcut(QKeySequence("Ctrl+E"))
        export_act.triggered.connect(self.process_and_save)
        file_menu.addAction(export_act)

        file_menu.addSeparator()

        quit_act = QAction(self.style().standardIcon(QStyle.SP_DialogCloseButton),
                           _("Quit"), self)
        quit_act.setShortcut(QKeySequence.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        # --- Toolbar with standard icons ---
        tb = QToolBar(_("Main"))
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.addToolBar(tb)

        new_tb = QAction(self.style().standardIcon(QStyle.SP_FileIcon),
                         _("New"), self)
        new_tb.setToolTip(_("New (Ctrl+N)"))
        new_tb.triggered.connect(self.new_session)
        tb.addAction(new_tb)

        open_tb = QAction(self.style().standardIcon(QStyle.SP_DirOpenIcon),
                          _("Open"), self)
        open_tb.setToolTip(_("Open session (Ctrl+O)"))
        open_tb.triggered.connect(self.load_session_dialog)
        tb.addAction(open_tb)

        save_tb = QAction(self.style().standardIcon(QStyle.SP_DialogSaveButton),
                          _("Save"), self)
        save_tb.setToolTip(_("Save session (Ctrl+S)"))
        save_tb.triggered.connect(self.save_session)
        tb.addAction(save_tb)

        tb.addSeparator()

        import_tb = QAction(self.style().standardIcon(QStyle.SP_ArrowDown),
                            _("Import data"), self)
        import_tb.setToolTip(_("Import data (Ctrl+I)"))
        import_tb.triggered.connect(self.open_files_dialog)
        tb.addAction(import_tb)

        export_tb = QAction(self.style().standardIcon(QStyle.SP_ArrowUp),
                            _("Export data"), self)
        export_tb.setToolTip(_("Export data (Ctrl+E)"))
        export_tb.triggered.connect(self.process_and_save)
        tb.addAction(export_tb)
        self.process_act = export_tb  # disabled during export

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setFixedWidth(250)
        self.statusBar().addPermanentWidget(self.progress)

    def open_files_dialog(self):
        """Show a file dialog and import the selected ``.srzip`` files."""
        paths, _filter = QFileDialog.getOpenFileNames(
            self, _("Select .srzip files"), "",
            _("SRZIP files (*.srzip *.sr);;All files (*)")
        )
        if paths:
            self.open_files(paths)

    def open_files(self, paths):
        """Validate and open the given ``.srzip`` files as tabs.

        Rejects files with unknown or mismatched samplerate.

        Args:
            paths: Iterable of file paths.
        """
        for path in paths:
            try:
                meta = read_metadata(path)
            except Exception as e:
                QMessageBox.critical(self, _("Error"),
                    _("Failed to read {path}:\n{error}").format(
                        path=path, error=e))
                continue

            sr = meta['samplerate_hz']
            if sr is None or sr <= 0:
                QMessageBox.warning(self, _("Error"),
                    _("Could not determine samplerate in:\n{path}").format(
                        path=path))
                continue

            if self.expected_samplerate is None:
                self.expected_samplerate = sr
            elif abs(sr - self.expected_samplerate) > 1e-6 * max(1.0, self.expected_samplerate):
                QMessageBox.warning(self, _("Samplerate mismatch"),
                    _("File:\n{path}\n\n"
                      "has samplerate {sr:.0f} Hz,\n"
                      "expected {expected:.0f} Hz.\n\n"
                      "The file will not be opened.").format(
                        path=path, sr=sr, expected=self.expected_samplerate))
                continue

            self.input_area.add_file_tab(path, meta)

    def _on_input_empty(self):
        """Reset samplerate when the last tab is closed."""
        self.expected_samplerate = None

    def new_session(self):
        """Close all tabs and reset the samplerate and session path."""
        while self.input_area.tabs.count() > 0:
            self.input_area._on_close(0)
        self.expected_samplerate = None
        self._session_path = None

    # ---------- Session save / load ----------

    def _collect_session(self, session_path):
        """Serialize current tabs, channel states, and anchors to a dict.

        Input file paths are stored relative to the directory containing
        ``session_path`` (using ``/`` separators) so that the session file
        can be moved together with the input files.

        Args:
            session_path: Path to the ``.srzipset`` file being written.

        Returns:
            A JSON-serializable session dictionary.
        """
        files = []
        for tab in self.input_area.get_file_tabs():
            probes = []
            for (kind, idx), st in sorted(tab.channel_state.items()):
                if kind == 'probe':
                    probes.append({
                        'index': idx,
                        'checked': st['checked'],
                        'name': st['name'],
                    })
            analog = []
            for (kind, idx), st in sorted(tab.channel_state.items()):
                if kind == 'analog':
                    analog.append({
                        'index': idx,
                        'checked': st['checked'],
                        'name': st['name'],
                    })
            files.append({
                'path': _to_session_rel(tab.path, session_path),
                'anchor': tab.get_anchor(),
                'probes': probes,
                'analog': analog,
            })
        return {
            'version': 2,
            'path_base': 'session_dir',
            'samplerate_hz': self.expected_samplerate,
            'files': files,
        }

    def _apply_session(self, data, session_path):
        """Restore tabs, channel states, and anchors from a session dict.

        Missing files and mismatched samplerates are skipped. For session
        format version 2 and above, relative paths are resolved against
        ``session_path``'s directory; for older versions, paths are treated
        as absolute.

        Args:
            data: Session dictionary as produced by :meth:`_collect_session`.
            session_path: Path to the ``.srzipset`` file being loaded.
        """
        while self.input_area.tabs.count() > 0:
            self.input_area._on_close(0)
        self.expected_samplerate = None

        version = data.get('version', 1)

        for fdesc in data.get('files', []):
            raw_path = fdesc.get('path')
            if not raw_path:
                continue
            if version >= 2:
                path = _from_session_rel(raw_path, session_path)
            else:
                path = raw_path

            if not os.path.exists(path):
                print(f"[session] file not found: {path}")
                continue
            try:
                meta = read_metadata(path)
            except Exception as e:
                print(f"[session] failed to read {path}: {e}")
                continue

            sr = meta['samplerate_hz']
            if sr is None or sr <= 0:
                continue
            if self.expected_samplerate is None:
                self.expected_samplerate = sr
            elif abs(sr - self.expected_samplerate) > 1e-6 * max(1.0, self.expected_samplerate):
                continue

            self.input_area.add_file_tab(path, meta)

            tab = None
            for t in self.input_area.get_file_tabs():
                if t.path == path:
                    tab = t
                    break
            if tab is None:
                continue

            for p in fdesc.get('probes', []):
                idx = p.get('index')
                st = tab.channel_state.get(('probe', idx))
                if st is not None:
                    st['checked'] = bool(p.get('checked', True))
                    st['name'] = p.get('name', st['name'])
            for a in fdesc.get('analog', []):
                idx = a.get('index')
                st = tab.channel_state.get(('analog', idx))
                if st is not None:
                    st['checked'] = bool(a.get('checked', True))
                    st['name'] = a.get('name', st['name'])

            if 'anchor' in fdesc:
                tab._anchor = int(fdesc['anchor'])
                tab.offset_spin.blockSignals(True)
                tab.offset_spin.setValue(tab._anchor)
                tab.offset_spin.blockSignals(False)
                for vl in tab.plot_widget._vlines:
                    vl.setPos(tab._anchor)

        self.input_area._on_current_changed(self.input_area.tabs.currentIndex())

    def save_session(self):
        """Save the session to the current path or prompt via ``Save As``."""
        if self._session_path:
            self._last_session_path = self._session_path
            self._settings.setValue("last_session_path", self._session_path)
            self._write_session(self._session_path)
        else:
            self.save_session_as()

    def save_session_as(self):
        """Prompt for a session file path and save the session there."""
        start_path = self._last_session_path or "session.srzipset"
        path, _filter = QFileDialog.getSaveFileName(
            self, _("Save session"), start_path,
            _("SRZIP Session (*.srzipset *.json);;All files (*)")
        )
        if not path:
            return
        self._session_path = path
        self._last_session_path = path
        self._settings.setValue("last_session_path", path)
        self._write_session(path)

    def _write_session(self, path):
        """Write the serialized session to ``path`` as JSON.

        Args:
            path: Destination path.
        """
        try:
            data = self._collect_session(path)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            QMessageBox.critical(self, _("Session save error"), str(e))
            return
        QMessageBox.information(self, _("Done"),
            _("Session saved:\n{path}").format(path=path))

    def load_session_dialog(self):
        """Prompt for a session file and load it."""
        start_path = self._last_session_path or ""
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Load session"), start_path,
            _("SRZIP Session (*.srzipset *.json);;All files (*)")
        )
        if not path:
            return
        self.load_session(path)

    def load_session(self, path):
        """Load a session from ``path`` and apply it.

        Args:
            path: Session file path.
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, _("Session load error"), str(e))
            return
        self._session_path = path
        self._last_session_path = path
        self._settings.setValue("last_session_path", path)
        self._apply_session(data, path)

    # ---------- Export ----------

    def process_and_save(self):
        """Run the export workflow: pick a path, merge, and write SRZIP.

        Remembers the chosen path in ``QSettings`` for the next export.
        Shows a progress bar and blocks the Export action while running.

        The initial dialog path is ``last_export_path``; if it is empty,
        the last session path is used, falling back to ``output.srzip``.
        """
        file_tabs = self.input_area.get_file_tabs()
        if not file_tabs:
            QMessageBox.warning(self, _("Error"), _("No files open"))
            return

        start_path = (self._last_export_path
                      or self._last_session_path
                      or "output.srzip")
        output_path, _filter = QFileDialog.getSaveFileName(
            self, _("Export"), start_path,
            _("SRZIP files (*.srzip *.sr)")
        )
        if not output_path:
            return

        self._last_export_path = output_path
        self._settings.setValue("last_export_path", output_path)

        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.process_act.setEnabled(False)
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))

        def progress_cb(cur, total):
            if total > 0:
                self.progress.setValue(int(cur * 100 / total))
                QApplication.processEvents()

        try:
            merge_and_save(file_tabs, output_path, progress_cb)
        except Exception as e:
            self.progress.setVisible(False)
            self.process_act.setEnabled(True)
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, _("Processing error"), str(e))
            return

        self.progress.setVisible(False)
        self.process_act.setEnabled(True)
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, _("Done"),
            _("File saved successfully:\n{path}").format(path=output_path))


# ============================================================================
# Entry point
# ============================================================================

def main():
    """Application entry point."""
    setup_i18n()
    app = QApplication(sys.argv)
    app.setApplicationName(_("Sigrok data fusion tool"))
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
