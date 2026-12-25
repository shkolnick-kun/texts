#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import re
import sys
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QFileDialog, QTextEdit,
    QGroupBox, QFormLayout, QMessageBox, QComboBox, QCheckBox
)


# ---------- Логика проверки ----------

def read_bom_designators(bom_path, designator_col=None):
    """
    Читает BOM CSV и возвращает (множество обозначений, имя использованной колонки).
    designator_col: имя колонки (str) или индекс (int). Если None — автоопределение.
    """
    designators = set()
    with open(bom_path, 'r', encoding='utf-8-sig') as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',;\t')
        except csv.Error:
            dialect = csv.excel

        reader = csv.reader(f, dialect)
        try:
            headers = next(reader)
        except StopIteration:
            return designators, "(пустой файл)"

        col_idx = None
        col_name = None

        if designator_col is None:
            for i, h in enumerate(headers):
                if re.search(r'designator|ref|обознач', h, re.IGNORECASE):
                    col_idx = i
                    col_name = h
                    break
            if col_idx is None:
                col_idx = 1 if len(headers) > 1 else 0
                col_name = headers[col_idx] if headers else "?"
        elif isinstance(designator_col, int):
            if not (0 <= designator_col < len(headers)):
                raise ValueError(
                    f"Индекс колонки {designator_col} вне диапазона. "
                    f"В файле {len(headers)} колонок: {headers}"
                )
            col_idx = designator_col
            col_name = headers[col_idx]
        else:
            for i, h in enumerate(headers):
                if h.strip().lower() == str(designator_col).strip().lower():
                    col_idx = i
                    col_name = h
                    break
            if col_idx is None:
                raise ValueError(
                    f"Колонка '{designator_col}' не найдена. "
                    f"Доступные: {headers}"
                )

        for row in reader:
            if not row or len(row) <= col_idx:
                continue
            cell = row[col_idx].strip()
            if not cell:
                continue
            for p in re.split(r'[,;\s]+', cell):
                p = p.strip()
                if p:
                    designators.add(p.upper())

    return designators, col_name


def read_pnp_designators(pnp_path):
    """Читает PnP-файл KiCad, возвращает множество обозначений."""
    designators = set()
    with open(pnp_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if parts:
                ref = parts[0].strip()
                if ref:
                    designators.add(ref.upper())
    return designators


# ---------- Поток для проверки ----------

class CheckWorker(QThread):
    finished_ok = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, bom_path, top_path, bottom_path, bom_col, include_extra):
        super().__init__()
        self.bom_path = bom_path
        self.top_path = top_path
        self.bottom_path = bottom_path
        self.bom_col = bom_col
        self.include_extra = include_extra

    def run(self):
        try:
            bom_des, col_name = read_bom_designators(self.bom_path, self.bom_col)
            top_des = read_pnp_designators(self.top_path)
            bottom_des = read_pnp_designators(self.bottom_path)
            placed = top_des | bottom_des

            missing = bom_des - placed
            extra = placed - bom_des

            lines = []
            lines.append("=== Результат проверки ===\n")
            lines.append(f"BOM: {self.bom_path}")
            lines.append(f"  Использована колонка: «{col_name}»")
            lines.append(f"  Уникальных обозначений: {len(bom_des)}")
            lines.append("")
            lines.append(f"Top PnP:    {self.top_path}  ({len(top_des)} шт.)")
            lines.append(f"Bottom PnP: {self.bottom_path}  ({len(bottom_des)} шт.)")
            lines.append(f"Всего размещено (top ∪ bottom): {len(placed)}")
            lines.append("")
            lines.append(f"❌ Отсутствуют в размещении: {len(missing)}")
            if missing:
                for d in sorted(missing, key=_natural_key):
                    lines.append(f"    {d}")
            else:
                lines.append("    (нет — все компоненты из BOM размещены)")

            if self.include_extra:
                lines.append("")
                lines.append(f"⚠️  Лишние в размещении (нет в BOM): {len(extra)}")
                if extra:
                    for d in sorted(extra, key=_natural_key):
                        lines.append(f"    {d}")
                else:
                    lines.append("    (нет)")

            self.finished_ok.emit("\n".join(lines))
        except Exception as e:
            self.error.emit(f"{type(e).__name__}: {e}")


def _natural_key(s):
    """Сортировка C1, C2, C10, а не C1, C10, C2."""
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


# ---------- GUI ----------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BOM ↔ PnP Checker")
        self.resize(800, 600)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # --- Группа выбора файлов ---
        files_group = QGroupBox("Файлы")
        files_layout = QFormLayout()

        self.bom_edit = QLineEdit()
        self.bom_edit.setPlaceholderText("Выберите CSV-файл BOM…")
        files_layout.addRow("BOM (CSV):", self._file_row(self.bom_edit, self.choose_bom))

        self.top_edit = QLineEdit()
        self.top_edit.setPlaceholderText("top.PnP.txt")
        files_layout.addRow("Top PnP:", self._file_row(self.top_edit, self.choose_top))

        self.bottom_edit = QLineEdit()
        self.bottom_edit.setPlaceholderText("bottom.PnP.txt")
        files_layout.addRow("Bottom PnP:", self._file_row(self.bottom_edit, self.choose_bottom))

        files_group.setLayout(files_layout)
        main_layout.addWidget(files_group)

        # --- Группа настроек ---
        opts_group = QGroupBox("Настройки")
        opts_layout = QFormLayout()

        self.col_combo = QComboBox()
        self.col_combo.setEditable(True)
        self.col_combo.addItem("Автоопределение", None)
        self.col_combo.currentIndexChanged.connect(self.on_col_changed)
        opts_layout.addRow("Колонка BOM:", self.col_combo)

        self.extra_check = QCheckBox("Показывать лишние компоненты (которых нет в BOM)")
        self.extra_check.setChecked(True)
        opts_layout.addRow("", self.extra_check)

        opts_group.setLayout(opts_layout)
        main_layout.addWidget(opts_group)

        # --- Кнопка запуска ---
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.run_btn = QPushButton("Проверить")
        self.run_btn.setDefault(True)
        self.run_btn.clicked.connect(self.run_check)
        btn_row.addWidget(self.run_btn)
        main_layout.addLayout(btn_row)

        # --- Результаты ---
        self.result_view = QTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setStyleSheet("font-family: Consolas, monospace;")
        main_layout.addWidget(self.result_view, stretch=1)

        self.statusBar().showMessage("Готово")

        # После выбора BOM — попробуем подгрузить список колонок
        self.bom_edit.editingFinished.connect(self.load_bom_columns)

    def _file_row(self, line_edit, on_browse):
        """Создаёт строку: [QLineEdit][Обзор…]."""
        container = QWidget()
        h = QHBoxLayout(container)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(line_edit, stretch=1)
        btn = QPushButton("Обзор…")
        btn.clicked.connect(on_browse)
        h.addWidget(btn)
        return container

    # --- обработчики выбора файлов ---

    def choose_bom(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите BOM (CSV)", "", "CSV files (*.csv);;All files (*)"
        )
        if path:
            self.bom_edit.setText(path)
            self.load_bom_columns()

    def choose_top(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите top PnP", "", "Text files (*.txt);;All files (*)"
        )
        if path:
            self.top_edit.setText(path)

    def choose_bottom(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите bottom PnP", "", "Text files (*.txt);;All files (*)"
        )
        if path:
            self.bottom_edit.setText(path)

    # --- колонки BOM ---

    def on_col_changed(self):
        pass  # значение читается на лету в run_check

    def load_bom_columns(self):
        path = self.bom_edit.text().strip()
        if not path or not Path(path).is_file():
            return
        try:
            with open(path, 'r', encoding='utf-8-sig') as f:
                sample = f.read(4096)
                f.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=',;\t')
                except csv.Error:
                    dialect = csv.excel
                reader = csv.reader(f, dialect)
                headers = next(reader, [])
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось прочитать BOM:\n{e}")
            return

        current = self.col_combo.currentText()
        self.col_combo.blockSignals(True)
        self.col_combo.clear()
        self.col_combo.addItem("Автоопределение", None)
        for i, h in enumerate(headers):
            self.col_combo.addItem(f"{i}: {h}", i)
        # Пытаемся вернуть ранее выбранное
        idx = self.col_combo.findText(current)
        if idx >= 0:
            self.col_combo.setCurrentIndex(idx)
        self.col_combo.blockSignals(False)

    # --- запуск проверки ---

    def run_check(self):
        bom = self.bom_edit.text().strip()
        top = self.top_edit.text().strip()
        bottom = self.bottom_edit.text().strip()

        for label, path in [("BOM", bom), ("Top PnP", top), ("Bottom PnP", bottom)]:
            if not path:
                QMessageBox.warning(self, "Не хватает файла", f"Укажите файл: {label}")
                return
            if not Path(path).is_file():
                QMessageBox.warning(self, "Файл не найден", f"{label}: {path}")
                return

        # Определяем выбранную колонку
        col_data = self.col_combo.currentData()
        if col_data is None and self.col_combo.currentText() != "Автоопределение":
            # Пользователь вручную ввёл имя или индекс
            txt = self.col_combo.currentText().strip()
            if txt.isdigit():
                col_data = int(txt)
            else:
                col_data = txt

        self.run_btn.setEnabled(False)
        self.statusBar().showMessage("Проверка…")
        self.result_view.clear()

        self.worker = CheckWorker(bom, top, bottom, col_data, self.extra_check.isChecked())
        self.worker.finished_ok.connect(self.on_done)
        self.worker.error.connect(self.on_error)
        self.worker.finished.connect(lambda: self.run_btn.setEnabled(True))
        self.worker.start()

    def on_done(self, text):
        self.result_view.setPlainText(text)
        self.statusBar().showMessage("Готово")

    def on_error(self, msg):
        self.result_view.setPlainText(f"Ошибка:\n{msg}")
        self.statusBar().showMessage("Ошибка")


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
