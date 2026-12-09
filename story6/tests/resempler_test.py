#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Тест ресемплера YARS: вход 48 кГц -> выход 8 кГц.
Тестовый сигнал: синус с линейно нарастающей частотой 100 Гц -> 6 кГц за 30 с.
Строится спектрограмма выходного сигнала (окно 2048 точек), печатаются
уровни первого/последнего окна и выполняется линейная регрессия пиковой
частоты (только по прямой ветви свипа, до Найквиста).

Copyright 2026 anonimous <shkolnick-kun@gmail.com> and contributors.
Licensed under the Apache License, Version 2.0.
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.rcParams['agg.path.chunksize'] = 10000
matplotlib.rcParams['path.simplify'] = False
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from scipy.stats import linregress

# ---------------------------------------------------------------------------
# Путь к собранному расширению yarspy (подстройте под свою сборку при необходимости)
# ---------------------------------------------------------------------------
SRC_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_PATH = os.path.join(os.path.join(SRC_PATH, 'src'), 'yarspy')
if EXT_PATH not in sys.path:
    sys.path.insert(0, EXT_PATH)

import yarspy

# ===========================================================================
#  Параметры теста
# ===========================================================================
FS_IN    = 48000.0          # входная частота дискретизации, Гц
FS_OUT   = 8000.0           # выходная частота дискретизации, Гц
DURATION = 30.0              # длительность теста, с
F_START  = 100.0             # начальная частота сигнала, Гц
F_END    = 6000.0           # конечная частота сигнала, Гц
AMPLITUDE = 0.999              # амплитуда свипа

# Режим ресемплера — задаётся константой (по умолчанию i16)
RESAMPLER_MODE = yarspy.YARS_I16   # yarspy.YARS_F32 | yarspy.YARS_I32 | yarspy.YARS_I16

RATIO = FS_IN / FS_OUT       # = 6.0  (f_in / f_out — см. документацию Resampler.ratio)

NPERSEG  = 2048              # окно спектрограммы (по условию)
NOVERLAP = NPERSEG // 4      # перекрытие (меньше кадров -> легче рендер)

# ===========================================================================
#  Генератор входного сигнала с плавным свипом частоты
# ===========================================================================
class ChirpSource:
    """
    Источник входных сэмплов: синус с линейно нарастающей мгновенной частотой
    от f_start до f_end за duration секунд при частоте дискретизации fs.

    Фаза вычисляется как интеграл мгновенной частоты, поэтому сигнал
    фазово-непрерывен:
        f(t) = f_start + k*t,  k = (f_end - f_start)/duration
        phi(t) = 2*pi * (f_start*t + k*t^2/2)
    """
    def __init__(self, fs, duration, f_start, f_end, amplitude=0.9):
        self.fs = fs
        self.duration = duration
        self.f_start = f_start
        self.f_end = f_end
        self.amplitude = amplitude
        self.k = (f_end - f_start) / duration
        self.n_total = int(round(fs * duration))
        self.n = 0

    def __call__(self, *args):
        if self.n >= self.n_total:
            return 0.0
        t = self.n / self.fs
        phase = 2.0 * np.pi * (self.f_start * t + 0.5 * self.k * t * t)
        val = self.amplitude * np.sin(phase)
        self.n += 1
        return float(val)


def chirp_instant_freq(t, f_start, f_end, duration):
    """Мгновенная частота линейного чирпа в момент t (Гц)."""
    k = (f_end - f_start) / duration
    return f_start + k * t


def run_resampler(source, ratio, mode):
    """
    Прогоняет ресемплер, вызывая его до тех пор, пока источник не исчерпается,
    и возвращает массив выходных отсчётов.
    """
    res = yarspy.Resampler(input_cb=source, ratio=ratio, mode=mode)
    out = []
    max_out = int(source.n_total / ratio) + 10
    while source.n < source.n_total and len(out) < max_out:
        out.append(res())
    return np.asarray(out, dtype=np.float64)


# ===========================================================================
#  Отчёт по уровням первого/последнего окна
# ===========================================================================
def report_window_levels(Sxx, f_spec, t_spec, amplitude_ref=0.9):
    """
    Печатает max и median уровни (в дБ) для первого и последнего окна
    спектрограммы.

    Sxx          : ndarray (n_freq, n_time) — магнитудный спектр из
                   scipy.signal.spectrogram (mode='magnitude').
    f_spec       : ndarray (n_freq,) — частотная ось.
    t_spec       : ndarray (n_time,) — временная ось (центры окон).
    amplitude_ref: амплитуда, соответствующая 0 dBFS.
    """
    eps = 1e-12
    scale = 20.0 * np.log10(np.maximum(amplitude_ref, eps))

    def _db(col):
        return 20.0 * np.log10(np.maximum(col, eps)) - scale

    for label, col_idx in (("первое", 0), ("последнее", -1)):
        col = Sxx[:, col_idx]
        col_db = _db(col)

        imax = int(np.argmax(col))
        f_peak = f_spec[imax]
        peak_db = col_db[imax]
        median_db = float(np.median(col_db))

        frame_no = col_idx if col_idx >= 0 else Sxx.shape[1] + col_idx
        print(f"--- {label.capitalize()} окно "
              f"(t = {t_spec[col_idx]:.3f} с, кадр {frame_no}) ---")
        print(f"  Пик:    {peak_db:8.2f} дБ  на частоте {f_peak:8.1f} Гц")
        print(f"  Медиана:{median_db:8.2f} дБ  "
              f"(по {Sxx.shape[0]} частотным бинам)")


# ===========================================================================
#  Линейная регрессия пиковой частоты
# ===========================================================================
def peak_freq_per_frame(Sxx, f_spec):
    """Частота пика в каждом кадре спектрограммы (Гц)."""
    idx = np.argmax(Sxx, axis=0)
    return f_spec[idx]


def test_linear_regression(Sxx, f_spec, t_spec,
                           f_start, f_end, duration, fs_out,
                           min_db_above_median=30.0):
    """
    Проверяет линейность пиковой частоты свипа по кадрам спектрограммы.

    Берутся только кадры, где:
      - теоретическая мгновенная частота < Найквиста (fs_out/2),
      - пик кадра заметно выше медианы кадра (чтобы отбросить кадры,
        где сигнала в полосе уже нет).

    Возвращает dict с результатами и массив годных кадров.
    """
    f_nyq = fs_out / 2.0
    f_peak = peak_freq_per_frame(Sxx, f_spec)

    # Теоретическая мгновенная частота в центре каждого кадра
    f_true = chirp_instant_freq(t_spec, f_start, f_end, duration)

    # Уровень пика над медианой кадра (в «сырых» единицах Sxx)
    eps = 1e-12
    peak_val   = Sxx.max(axis=0)
    median_val = np.median(Sxx, axis=0)
    snr_db = 20.0 * np.log10(np.maximum(peak_val, eps) /
                             np.maximum(median_val, eps))

    # Маска годных кадров:
    #   1) теоретическая частота ещё в полосе (с запасом 2%),
    #   2) в кадре реально есть сигнал (пик заметно выше медианы).
    mask = (f_true < 0.98 * f_nyq) & (snr_db > min_db_above_median)

    if mask.sum() < 10:
        raise RuntimeError(
            f"Слишком мало годных кадров для регрессии: {mask.sum()}. "
            f"Проверьте параметры теста."
        )

    t_fit = t_spec[mask]
    f_fit = f_peak[mask]

    # Линейная регрессия f = a + b*t
    lr = linregress(t_fit, f_fit)

    # Эталонные коэффициенты
    b_theory = (f_end - f_start) / duration          # Гц/с
    a_theory = f_start                               # Гц

    print("=" * 64)
    print("Линейная регрессия пиковой частоты (только прямая ветвь свипа)")
    print("=" * 64)
    print(f"Годных кадров: {mask.sum()} из {len(t_spec)}")
    print(f"  (отсечка: f_теор < {0.98*f_nyq:.1f} Гц и SNR > {min_db_above_median:.0f} дБ)")
    print()
    print(f"Измерено:   f(t) = {lr.intercept:9.3f} + {lr.slope:9.3f}·t  [Гц]")
    print(f"Теория:     f(t) = {a_theory:9.3f} + {b_theory:9.3f}·t  [Гц]")
    print()
    print(f"  Наклон:   измерено {lr.slope:8.3f} Гц/с, "
          f"теория {b_theory:8.3f} Гц/с, "
          f"отклонение {100*(lr.slope-b_theory)/b_theory:+.2f}%")
    print(f"  Смещение: измерено {lr.intercept:8.3f} Гц, "
          f"теория {a_theory:8.3f} Гц, "
          f"отклонение {lr.intercept-a_theory:+.2f} Гц")
    print(f"  R²: {lr.rvalue**2:.6f}   "
          f"(stderr наклона: {lr.stderr:.4f} Гц/с)")
    print()

    # Критерии приёмки
    slope_ok = abs(lr.slope - b_theory) / b_theory < 0.01      # < 1%
    r2_ok    = lr.rvalue**2 > 0.9999
    print(f"  Критерий |Δslope|/theory < 1%:  {'OK' if slope_ok else 'FAIL'}")
    print(f"  Критерий R² > 0.9999:           {'OK' if r2_ok else 'FAIL'}")
    print("=" * 64)

    return dict(
        mask=mask, t_fit=t_fit, f_fit=f_fit,
        f_peak=f_peak, f_true=f_true, snr_db=snr_db,
        lr=lr, b_theory=b_theory, a_theory=a_theory,
        slope_ok=slope_ok, r2_ok=r2_ok,
    )


# ===========================================================================
#  Основной сценарий
# ===========================================================================
def main():
    source = ChirpSource(FS_IN, DURATION, F_START, F_END, amplitude=AMPLITUDE)
    y = run_resampler(source, RATIO, RESAMPLER_MODE)
    t_out = np.arange(len(y)) / FS_OUT

    print(f"Режим ресемплера: {RESAMPLER_MODE}")
    print(f"Входных отсчётов: {source.n_total}, выходных: {len(y)}")
    print(f"Ожидаемое число выходных отсчётов ~ {source.n_total / RATIO:.0f}")

    # -----------------------------------------------------------------------
    # Спектрограмма, окно 2048 точек
    # -----------------------------------------------------------------------
    f_spec, t_spec, Sxx = spectrogram(
        y, fs=FS_OUT, window='hann', nperseg=NPERSEG,
        noverlap=NOVERLAP, scaling='density', mode='magnitude',
    )
    Sxx_db = 20.0 * np.log10(np.maximum(Sxx, 1e-12))

    # --- уровни первого/последнего окна ---
    report_window_levels(Sxx, f_spec, t_spec, amplitude_ref=AMPLITUDE)

    # --- линейная регрессия пиковой частоты ---
    reg = test_linear_regression(
        Sxx, f_spec, t_spec,
        f_start=F_START, f_end=F_END, duration=DURATION, fs_out=FS_OUT,
    )

    # -----------------------------------------------------------------------
    # Визуализация
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 8),
                             constrained_layout=True, dpi=100)

    # 1) Временной ряд — прореживаем
    step = max(1, len(y) // 20000)
    axes[0].plot(t_out[::step], y[::step], lw=0.5)
    axes[0].set_title(f"Выходной сигнал ресемплера ({FS_OUT/1000:.0f} кГц), "
                      f"режим = {RESAMPLER_MODE}")
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Амплитуда")
    axes[0].grid(True, alpha=0.3)

    # 2) Спектрограмма — через imshow (не pcolormesh!)
    im = axes[1].imshow(
        Sxx_db, aspect='auto', origin='lower',
        extent=[t_spec[0], t_spec[-1], f_spec[0], f_spec[-1]],
        cmap='magma',
    )
    axes[1].set_title(f"Спектрограмма выхода (окно {NPERSEG} точек, Hann); "
                      f"регрессия R² = {reg['lr'].rvalue**2:.6f}")
    axes[1].set_xlabel("Время, с")
    axes[1].set_ylabel("Частота, Гц")
    axes[1].set_ylim(0, FS_OUT / 2)

    # Линия Найквиста
    axes[1].axhline(FS_OUT / 2, color='red', ls=':', lw=1,
                    label="Найквист выхода = 4 кГц")

    # Годные кадры + регрессионная прямая
    m = reg['mask']
    #axes[1].plot(reg['t_fit'], reg['f_fit'], 'o', ms=3, color='cyan',
    #             label=f"Пики годных кадров (n={m.sum()})")
    t_line = np.array([t_spec[m][0], t_spec[m][-1]])
    f_line = reg['lr'].intercept + reg['lr'].slope * t_line
    axes[1].plot(t_line, f_line, '-', color='grey', lw=1.0,
                 label=f"Регрессия: b={reg['lr'].slope:.2f} Гц/с")
    axes[1].legend(loc='upper left', fontsize=8)

    fig.colorbar(im, ax=axes[1], label="Амплитуда, дБ")

    plt.show()


if __name__ == "__main__":
    main()
