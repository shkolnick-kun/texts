"""
PyQt5 + YARS: пересэмплирование WAV до 8 кГц и «расстройка» вверх/вниз.

Выходные файлы сохраняются в каталог ./output рядом со скриптом.

Требует:
    - собранный модуль yarspy (Cython-обёртка YARS);
    - numpy, PyQt5.
"""

import os
import sys
import wave

import numpy as np
from PyQt5 import QtWidgets, QtCore

from yarspy import Resampler, YARS_F32, YARS_I32, YARS_I16


TARGET_FS = 8000                 # целевая частота дискретизации, Гц
DRIFT_UPDATE_S = 0.010           # период обновления ratio, сек (10 мс)

# ---------------------------------------------------------------------------
#  Каталог вывода: ./output рядом со скриптом
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")


def ensure_output_dir() -> str:
    """Создаёт каталог output (если нужно) и возвращает его путь."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
#  WAV I/O
# ---------------------------------------------------------------------------

def read_wav_first_channel(path: str):
    """Читает первый канал WAV, возвращает (samples_float, fs, n_channels, sampwidth)."""
    with wave.open(path, "rb") as wf:
        fs = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)

    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sw} bytes")

    if nch > 1:
        data = data.reshape(-1, nch)[:, 0]

    return data.astype(np.float32), fs, nch, sw


def write_wav_mono_16(path: str, samples: np.ndarray, fs: int):
    """Пишет моно 16-битный WAV."""
    clipped = np.clip(samples, -1.0, 1.0)
    ints = (clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(ints.tobytes())


# ---------------------------------------------------------------------------
#  Источник сэмплов для Resampler
# ---------------------------------------------------------------------------

class ArraySource:
    """Источник для Resampler: по одному float-сэмплу из массива."""
    def __init__(self, samples: np.ndarray):
        self.samples = samples
        self.pos = 0
        self._zero_pad = 0

    def __call__(self, resampler):
        if self.pos < len(self.samples):
            v = float(self.samples[self.pos])
            self.pos += 1
            return v
        self._zero_pad += 1
        return 0.0


def run_resampler(samples_in: np.ndarray, ratio: float, n_out: int) -> np.ndarray:
    """Прогоняет массив через Resampler с заданным ratio и снимает n_out сэмплов."""
    src = ArraySource(samples_in)
    res = Resampler(input_cb=src, ratio=ratio, mode=YARS_F32)
    out = np.empty(n_out, dtype=np.float32)
    for i in range(n_out):
        out[i] = res()
    return out


def run_resampler_drifting(samples_in: np.ndarray,
                           base_ratio: float,
                           drift_hz_per_s: float,
                           fs_base: int,
                           update_s: float,
                           n_out: int) -> np.ndarray:
    """
    Resampler с плавно дрейфующим ratio.

        f_in(t) = fs_base + drift_hz_per_s * t
        ratio(t) = f_in(t) / fs_base

    Ratio обновляется каждые update_s секунд.
    """
    src = ArraySource(samples_in)
    res = Resampler(input_cb=src, ratio=base_ratio, mode=YARS_I16)

    out = np.empty(n_out, dtype=np.float32)
    update_every = max(1, int(round(update_s * fs_base)))
    for i in range(n_out):
        t = i / fs_base
        f_in_eff = fs_base + drift_hz_per_s * t
        f_in_eff = min(max(f_in_eff, fs_base * 2.0 / 79), fs_base * 19.0)
        if i % update_every == 0:
            res.ratio = f_in_eff / fs_base
        out[i] = res()
    return out


# ---------------------------------------------------------------------------
#  GUI
# ---------------------------------------------------------------------------

class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YARS WAV 8 kHz + Drift")
        self.resize(560, 260)

        self.file_edit = QtWidgets.QLineEdit()
        self.file_edit.setReadOnly(True)

        self.btn_open = QtWidgets.QPushButton("Открыть WAV…")
        self.btn_open.clicked.connect(self.on_open)

        self.drift_edit = QtWidgets.QLineEdit("80.0")
        self.drift_edit.setToolTip("Скорость дрейфа в Гц/с (например, 50 → ±50 Гц за секунду)")

        self.btn_run = QtWidgets.QPushButton("Обработать")
        self.btn_run.clicked.connect(self.on_process)
        self.btn_run.setEnabled(False)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)

        # Показываем путь вывода
        ensure_output_dir()
        self.log.appendPlainText(f"Каталог вывода: {OUTPUT_DIR}")

        form = QtWidgets.QFormLayout()
        form.addRow("Файл:", self.file_edit)
        form.addRow("", self.btn_open)
        form.addRow("Дрейф (Гц/с):", self.drift_edit)
        form.addRow("", self.btn_run)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.log)

        self.current_path = None

    # -- GUI ---------------------------------------------------------------

    def on_open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Открыть WAV", "", "WAV (*.wav)")
        if not path:
            return
        self.current_path = path
        self.file_edit.setText(path)
        self.btn_run.setEnabled(True)
        self.log.appendPlainText(f"Открыт файл: {path}")

    def on_process(self):
        if not self.current_path:
            return
        try:
            drift = float(self.drift_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Ошибка", "Дрейф должен быть числом")
            return

        try:
            self._process(self.current_path, drift)
        except Exception as e:
            self.log.appendPlainText(f"ОШИБКА: {e}")
            QtWidgets.QMessageBox.critical(self, "Ошибка", str(e))

    # -- Обработка ---------------------------------------------------------

    def _process(self, path: str, drift_hz_per_s: float):
        out_dir = ensure_output_dir()
        base = os.path.splitext(os.path.basename(path))[0]

        out_8k   = os.path.join(out_dir, f"{base}_8к.wav")
        out_up   = os.path.join(out_dir, f"{base}_8к_up.wav")
        out_down = os.path.join(out_dir, f"{base}_8к_down.wav")

        self.log.appendPlainText(f"Чтение {path} …")
        x, fs_in, nch, sw = read_wav_first_channel(path)
        self.log.appendPlainText(
            f"  fs_in={fs_in} Гц, каналов={nch}, {sw*8} бит, {len(x)} сэмплов, "
            f"{len(x)/fs_in:.3f} c")

        if fs_in == TARGET_FS:
            self.log.appendPlainText("  Внимание: fs уже 8000, ресемплер №1 не нужен.")

        # --- Ресемплер №1: fs_in -> 8 kHz ---------------------------------
        QtWidgets.QApplication.processEvents()
        n_out = int(round(len(x) * TARGET_FS / fs_in))
        if fs_in == TARGET_FS:
            y8 = x.copy()
        else:
            ratio1 = fs_in / TARGET_FS
            self.log.appendPlainText(f"  Ресемплер №1: ratio = {ratio1:.6f}, n_out = {n_out}")
            y8 = run_resampler(x, ratio1, n_out)
        write_wav_mono_16(out_8k, y8, TARGET_FS)
        self.log.appendPlainText(f"  → {out_8k}")

        # --- Ресемплер №2: 8k -> 8k с дрейфом -----------------------------
        QtWidgets.QApplication.processEvents()

        base_ratio = 1.0
        self.log.appendPlainText(
            f"  Ресемплер №2 (up): base_ratio={base_ratio}, drift=+{drift_hz_per_s} Гц/с, "
            f"update={DRIFT_UPDATE_S*1000:.1f} мс")
        y_up = run_resampler_drifting(
            y8, base_ratio, +drift_hz_per_s, TARGET_FS, DRIFT_UPDATE_S, n_out)
        write_wav_mono_16(out_up, y_up, TARGET_FS)
        self.log.appendPlainText(f"  → {out_up}")

        QtWidgets.QApplication.processEvents()

        self.log.appendPlainText(
            f"  Ресемплер №2 (down): base_ratio={base_ratio}, drift=-{drift_hz_per_s} Гц/с, "
            f"update={DRIFT_UPDATE_S*1000:.1f} мс")
        y_down = run_resampler_drifting(
            y8, base_ratio, -drift_hz_per_s, TARGET_FS, DRIFT_UPDATE_S, n_out)
        write_wav_mono_16(out_down, y_down, TARGET_FS)
        self.log.appendPlainText(f"  → {out_down}")

        self.log.appendPlainText("Готово.")


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
