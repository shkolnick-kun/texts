#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCB Preparation Tool
Автоматизация подготовки технологической документации на производство ПП.
Вход: *.gbrjob, stackup.txt, файлы сверловки, PnP, BOM.
Выход: папка <имя проекта> со всеми переименованными файлами,
       <проект>-stackup-ru.xlsx, <проект>-stackup-en.xlsx,
       ReadmeRU.txt, ReadmeEN.txt.
"""

import sys
import re
import json
import shutil
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QTextEdit, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QGroupBox,
    QComboBox, QHeaderView, QAbstractItemView, QScrollArea,
    QFormLayout, QSplitter
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QBrush

import openpyxl
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

DEFAULT_FINISH_OPTIONS = [
    'None',
    'HASL',
    'HASL Lead-Free',
    'HASL (бессвинцовый)',
    'ENIG',
    'ENEPIG',
    'OSP',
    'Immersion Silver',
    'Immersion Tin',
    'Hard Gold',
]

# Цвета по умолчанию (отображаются в выпадающих списках на русском)
DEFAULT_COLORS = [
    'Зелёный',
    'Красный',
    'Пурпурный',
    'Чёрный',
    'Белый',
    'Желтый',
]

# Перевод цветов для англоязычного readme (ключ — в нижнем регистре)
COLOR_TRANSLATIONS = {
    'зелёный': 'Green',
    'зеленый': 'Green',
    'красный': 'Red',
    'пурпурный': 'Purple',
    'фиолетовый': 'Purple',
    'чёрный': 'Black',
    'черный': 'Black',
    'белый': 'White',
    'белая': 'White',
    'желтый': 'Yellow',
    'жёлтый': 'Yellow',
    'синий': 'Blue',
    'серый': 'Gray',
    'зелёная': 'Green',
    'зеленая': 'Green',
    'красная': 'Red',
    'синяя': 'Blue',
    'серая': 'Gray',
    'чёрная': 'Black',
    'черная': 'Black',
    'жёлтая': 'Yellow',
    'желтая': 'Yellow',
}


def translate_color(value, lang):
    """Переводит название цвета для readme нужного языка.

    Для RU — возвращает как есть (или 'не задано').
    Для EN — ищет перевод; если не найдено, возвращает исходное значение.
    """
    value = (value or '').strip()
    if not value:
        return 'не задано' if lang == 'RU' else 'not set'
    if value.lower() in ('не задано', 'not set'):
        return 'не задано' if lang == 'RU' else 'not set'
    if lang == 'RU':
        return value
    return COLOR_TRANSLATIONS.get(value.lower(), value)


def load_finish_options():
    """Читает finish_options.txt рядом со скриптом.

    Один вариант в строке. Пустые строки и строки, начинающиеся с '#',
    игнорируются. Если файл отсутствует или пуст — возвращает DEFAULT_FINISH_OPTIONS.
    """
    path = Path(__file__).resolve().parent / 'finish_options.txt'
    if not path.is_file():
        return list(DEFAULT_FINISH_OPTIONS)
    options = []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for raw in f:
                s = raw.strip()
                if not s or s.startswith('#'):
                    continue
                options.append(s)
    except OSError:
        return list(DEFAULT_FINISH_OPTIONS)
    return options or list(DEFAULT_FINISH_OPTIONS)


def find_drl_map(drill_path):
    """Ищет файл карты сверловки рядом с drill-файлом.

    Для project-NPTH.drl(.txt) ищет project-NPTH-drl_map*.pdf в той же папке.
    Возвращает путь или None.
    """
    p = Path(drill_path)
    base = re.sub(r'\.drl(\.txt)?$', '', p.name, flags=re.IGNORECASE)
    for candidate in p.parent.glob(base + '-drl_map*'):
        if candidate.suffix.lower() == '.pdf' and candidate.is_file():
            return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Парсинг Gerber Job
# ---------------------------------------------------------------------------

class GbrJobParser:
    """Разбор Gerber Job (JSON)."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.files = []
        self.copper_files = []
        self._parse_files()

    def _parse_files(self):
        for item in self.data.get('FilesAttributes', []):
            p = item['Path']
            ext = Path(p).suffix.lstrip('.').lower()
            rec = {
                'path': p,
                'function': item['FileFunction'],
                'polarity': item.get('FilePolarity', 'Positive'),
                'ext': ext,
            }
            self.files.append(rec)

        copper = []
        for f in self.files:
            m = re.match(r'Copper,L(\d+),(.+)', f['function'])
            if m:
                copper.append((int(m.group(1)), m.group(2), f))
        copper.sort(key=lambda x: x[0])
        self.copper_files = [c[2] for c in copper]

    @property
    def name(self):
        return self.data['GeneralSpecs']['ProjectId']['Name']

    @property
    def revision(self):
        return self.data['GeneralSpecs']['ProjectId'].get('Revision', '')

    @property
    def size(self):
        s = self.data['GeneralSpecs']['Size']
        return (s['X'], s['Y'])

    @property
    def layer_number(self):
        return int(self.data['GeneralSpecs']['LayerNumber'])

    @property
    def board_thickness(self):
        return float(self.data['GeneralSpecs']['BoardThickness'])

    @property
    def finish(self):
        return self.data['GeneralSpecs'].get('Finish', 'None')

    @property
    def base_dir(self):
        return self.path.parent

    def find_file(self, file_function):
        for f in self.files:
            if f['function'] == file_function:
                return f
        return None

    def copper_count(self):
        return len(self.copper_files)


# ---------------------------------------------------------------------------
# Парсинг stackup.txt
# ---------------------------------------------------------------------------

class StackupLayer:
    __slots__ = ('name', 'type', 'color', 'thickness',
                 'material', 'epsilon_r', 'loss_tg', 'sublayers')

    def __init__(self):
        self.name = ''
        self.type = ''
        self.color = None
        self.thickness = None
        self.material = None
        self.epsilon_r = None
        self.loss_tg = None
        self.sublayers = []


class StackupParser:

    LAYER_RE = re.compile(r'^layer\s+"([^"]+)"\s+type\s+"([^"]+)"(.*)$')
    SUBLAYER_RE = re.compile(r'^\s+sublayer\s+"([^"]+)"(.*)$')
    FINISH_RE = re.compile(r'^Finish\s+"([^"]*)"')

    def __init__(self, path):
        self.path = Path(path)
        self.layers = []
        self.finish = None
        self._parse()

    @staticmethod
    def _extract(text):
        result = []
        for m in re.finditer(r'Color\s+("[^"]*"|#[0-9A-Fa-f]+)', text):
            result.append(('Color', m.group(1).strip('"')))
        for m in re.finditer(r'Thickness\s+([0-9.]+)', text):
            result.append(('Thickness', m.group(1)))
        for m in re.finditer(r'Material\s+"([^"]*)"', text):
            result.append(('Material', m.group(1)))
        for m in re.finditer(r'EpsilonR\s+([0-9.]+)', text):
            result.append(('EpsilonR', m.group(1)))
        for m in re.finditer(r'LossTg\s+([0-9.]+)', text):
            result.append(('LossTg', m.group(1)))
        return result

    @staticmethod
    def _to_float(s):
        try:
            return float(str(s).split()[0])
        except (ValueError, IndexError, AttributeError):
            return None

    def _apply_to_layer(self, layer, text):
        for key, val in self._extract(text):
            if key == 'Color':
                layer.color = val
            elif key == 'Thickness':
                layer.thickness = self._to_float(val)
            elif key == 'Material':
                layer.material = val
            elif key == 'EpsilonR':
                layer.epsilon_r = self._to_float(val)
            elif key == 'LossTg':
                layer.loss_tg = self._to_float(val)

    def _apply_to_sublayer(self, sub, text):
        for key, val in self._extract(text):
            if key == 'Color':
                sub['color'] = val
            elif key == 'Thickness':
                sub['thickness'] = self._to_float(val)
            elif key == 'Material':
                sub['material'] = val
            elif key == 'EpsilonR':
                sub['epsilon_r'] = self._to_float(val)
            elif key == 'LossTg':
                sub['loss_tg'] = self._to_float(val)

    def _parse(self):
        current = None
        with open(self.path, 'r', encoding='utf-8') as f:
            for raw in f:
                line = raw.rstrip('\n')

                m = self.FINISH_RE.match(line)
                if m:
                    self.finish = m.group(1)
                    continue

                m = self.LAYER_RE.match(line)
                if m:
                    layer = StackupLayer()
                    layer.name = m.group(1)
                    layer.type = m.group(2)
                    self._apply_to_layer(layer, m.group(3))
                    self.layers.append(layer)
                    current = layer
                    continue

                m = self.SUBLAYER_RE.match(line)
                if m and current is not None:
                    sub = {'name': m.group(1)}
                    self._apply_to_sublayer(sub, m.group(2))
                    current.sublayers.append(sub)

    def copper_layers(self):
        return [l for l in self.layers if l.type.lower() == 'copper']

    def dielectric_layers(self):
        return [l for l in self.layers
                if l.type.lower() in ('prepreg', 'core')]

    @staticmethod
    def effective_thickness(layer):
        """Толщина слоя: своя, либо сумма толщин саблоёв.

        Для меди/маски/шелкографии Thickness стоит прямо в строке layer,
        для диэлектриков (prepreg/core) — во вложенных sublayer.
        """
        if layer.thickness:
            return layer.thickness
        if layer.sublayers:
            s = sum((sub.get('thickness') or 0.0) for sub in layer.sublayers)
            return round(s, 4) if s > 0 else None
        return None

    def total_thickness(self):
        s = 0.0
        for l in self.layers:
            t = self.effective_thickness(l)
            if t:
                s += t
        return round(s, 4)


# ---------------------------------------------------------------------------
# Сверловка
# ---------------------------------------------------------------------------

class DrillHelper:

    @staticmethod
    def is_excellon(path):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    return s == 'M48'
        except OSError:
            return False
        return False

    @staticmethod
    def classify(path):
        name = Path(path).name.upper()
        for token in ('NPTH', 'NONPLATED', 'NON-PLATED', 'NON_PLATED'):
            if token in name:
                return 'NonPlated'
        for token in ('PTH', 'PLATED'):
            if token in name:
                return 'Plated'
        return None

    @staticmethod
    def info(path):
        info = {'metric': None, 'tools': 0, 'holes': 0, 'file_function': None}
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    s = line.strip()
                    if s == 'METRIC':
                        info['metric'] = True
                    elif s == 'INCH':
                        info['metric'] = False
                    elif s.startswith('; #@! TF.FileFunction'):
                        info['file_function'] = s.split(',', 1)[-1].strip()
                    elif re.match(r'^T\d+C[0-9.]+$', s):
                        info['tools'] += 1
                    elif re.match(r'^X[-0-9.]+Y[-0-9.]+', s):
                        info['holes'] += 1
        except OSError:
            pass
        return info


# ---------------------------------------------------------------------------
# PnP
# ---------------------------------------------------------------------------

class PnPHelper:

    @staticmethod
    def detect_side(path):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()

            for line in lines[:15]:
                m = re.search(r'##\s*Side\s*:\s*(top|bottom)', line, re.IGNORECASE)
                if m:
                    return m.group(1).lower()

            for line in lines:
                s = line.strip()
                if not s or s.startswith('#'):
                    continue
                parts = s.split()
                if parts and parts[-1].lower() in ('top', 'bottom'):
                    return parts[-1].lower()
                break
        except OSError:
            pass
        return None

    @staticmethod
    def count_components(path):
        n = 0
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    n += 1
        except OSError:
            pass
        return n


# ---------------------------------------------------------------------------
# Модель стека
# ---------------------------------------------------------------------------

class StackupModel:

    def __init__(self, stackup, gbrjob, project_name):
        self.project_name = project_name
        self.entries = []
        self._build(stackup, gbrjob)

    def _build(self, stackup, gbrjob):
        ext_by_func = {f['function']: f['ext'] for f in gbrjob.files}

        copper_total = len([l for l in stackup.layers
                            if l.type.lower() == 'copper'])
        copper_i = 0
        diel_i = 0

        for l in stackup.layers:
            tl = l.type.lower()
            e = {
                'layer': l,
                'type_ru': '',
                'type_en': '',
                'gerber_ext': None,
                'gerber_name': '-',
                'material': l.material or '',
                'thickness': StackupParser.effective_thickness(l),
                'in_xlsx': True,
            }

            if 'silk screen' in tl:
                if 'top' in tl:
                    e['gerber_ext'] = ext_by_func.get('Legend,Top', 'gto')
                    e['type_ru'] = 'Маркировка (верх)'
                    e['type_en'] = 'Legend (top)'
                else:
                    e['gerber_ext'] = ext_by_func.get('Legend,Bot', 'gbo')
                    e['type_ru'] = 'Маркировка (низ)'
                    e['type_en'] = 'Legend (bottom)'

            elif 'solder paste' in tl:
                e['in_xlsx'] = False
                e['type_ru'] = ('Трафарет (верх)' if 'top' in tl
                                else 'Трафарет (низ)')
                e['type_en'] = ('Stencil (top)' if 'top' in tl
                                else 'Stencil (bottom)')

            elif 'solder mask' in tl:
                if 'top' in tl:
                    e['gerber_ext'] = ext_by_func.get('SolderMask,Top', 'gts')
                    e['type_ru'] = 'Маска (верх)'
                    e['type_en'] = 'Solder mask (top)'
                else:
                    e['gerber_ext'] = ext_by_func.get('SolderMask,Bot', 'gbs')
                    e['type_ru'] = 'Маска (низ)'
                    e['type_en'] = 'Solder mask (bottom)'

            elif tl == 'copper':
                copper_i += 1
                if copper_i == 1:
                    e['gerber_ext'] = ext_by_func.get('Copper,L1,Top', 'gtl')
                    e['type_ru'] = 'Медь (верх)'
                    e['type_en'] = 'Copper (top)'
                elif copper_i == copper_total:
                    e['gerber_ext'] = 'gbl'
                    e['type_ru'] = 'Медь (низ)'
                    e['type_en'] = 'Copper (bottom)'
                else:
                    idx = copper_i - 1
                    e['gerber_ext'] = f'g{idx}'
                    e['type_ru'] = f'Медь (внутр. {idx})'
                    e['type_en'] = f'Copper (inner {idx})'
                e['material'] = 'Cu'

            elif tl in ('prepreg', 'core'):
                diel_i += 1
                ru_word = 'Препрег' if tl == 'prepreg' else 'Ядро'
                en_word = 'Prepreg' if tl == 'prepreg' else 'Core'
                e['type_ru'] = f'{ru_word} {diel_i}'
                e['type_en'] = f'{en_word} {diel_i}'
                if not e['material']:
                    e['material'] = 'FR4'

            else:
                e['in_xlsx'] = False
                e['type_ru'] = l.type
                e['type_en'] = l.type

            if e['gerber_ext'] and e['in_xlsx']:
                e['gerber_name'] = f'{self.project_name}.{e["gerber_ext"]}'

            self.entries.append(e)


# ---------------------------------------------------------------------------
# Readme
# ---------------------------------------------------------------------------

def _color_to_human(color):
    """Преобразует цвет из stackup.txt в каноничное название из DEFAULT_COLORS.

    Возвращает '' если цвет не распознан или 'Not specified'.
    """
    if not color:
        return ''
    c = color.strip()
    if c.lower() == 'not specified':
        return ''
    if c.startswith('#'):
        h = c[1:]
        if len(h) >= 6:
            r = int(h[0:2], 16); g = int(h[2:4], 16); b = int(h[4:6], 16)
            if r > 200 and g > 200 and b > 200: return 'Белый'
            if r < 60 and g < 60 and b < 60: return 'Чёрный'
            if abs(r - g) < 40 and abs(g - b) < 40: return 'Серый'
            if g > r + 40 and g > b + 40: return 'Зелёный'
            if r > g + 40 and r > b + 40 and b < 120: return 'Красный'
            if b > r + 40 and b > g + 40: return 'Пурпурный'
            if r > 180 and g > 180 and b < 120: return 'Желтый'
        return ''
    # текстовое имя из stackup
    low = c.lower()
    mapping = {
        'white': 'Белый',
        'black': 'Чёрный',
        'gray': 'Серый',
        'grey': 'Серый',
        'green': 'Зелёный',
        'red': 'Красный',
        'blue': 'Пурпурный',
        'purple': 'Пурпурный',
        'yellow': 'Желтый',
        'fr4 natural': '',
    }
    if low in mapping:
        return mapping[low]
    # уже русское название?
    for canon in DEFAULT_COLORS:
        if canon.lower() == low:
            return canon
    # частные формы
    for ru, canon in (('зелёная', 'Зелёный'), ('зеленая', 'Зелёный'),
                      ('зелёный', 'Зелёный'), ('зеленый', 'Зелёный'),
                      ('красная', 'Красный'), ('красный', 'Красный'),
                      ('синяя', 'Пурпурный'), ('синий', 'Пурпурный'),
                      ('пурпурная', 'Пурпурный'), ('пурпурный', 'Пурпурный'),
                      ('чёрная', 'Чёрный'), ('черная', 'Чёрный'),
                      ('чёрный', 'Чёрный'), ('черный', 'Чёрный'),
                      ('белая', 'Белый'), ('белый', 'Белый'),
                      ('жёлтая', 'Желтый'), ('желтая', 'Желтый'),
                      ('жёлтый', 'Желтый'), ('желтый', 'Желтый'),
                      ('серая', 'Серый'), ('серый', 'Серый')):
        if ru == low:
            return canon
    return ''


class ReadmeBuilder:

    def __init__(self, gbrjob, stackup, model, project_name, params):
        self.gbrjob = gbrjob
        self.stackup = stackup
        self.model = model
        self.project_name = project_name
        self.params = params

    def _size_str(self):
        x, y = self.gbrjob.size
        return f'{x:g} × {y:g} мм'

    def _materials_str(self):
        mats = {l.material for l in self.stackup.dielectric_layers() if l.material}
        return ', '.join(sorted(mats)) if mats else 'FR4'

    def _copper_thickness_str(self):
        th = {round(l.thickness * 1000) for l in self.stackup.copper_layers()
              if l.thickness}
        return ' / '.join(str(t) for t in sorted(th)) + ' мкм' if th else '—'

    def _has_drl_map(self, drill_type):
        for d in self.params.get('drills', []):
            if d['type'] == drill_type and d.get('drl_map'):
                return True
        return False

    def _file_list(self, lang):
        ru = lang == 'RU'
        entries = []

        prof = self.gbrjob.find_file('Profile')
        if prof:
            entries.append((f'*.{prof["ext"]}',
                            'контур платы' if ru else 'board outline'))

        for e in self.model.entries:
            if not e['gerber_ext']:
                continue
            entries.append((f'*.{e["gerber_ext"]}',
                            e['type_ru'] if ru else e['type_en']))

        for func, d_ru, d_en in (
            ('SolderPaste,Top', 'трафарет (верх)', 'stencil (top)'),
            ('SolderPaste,Bot', 'трафарет (низ)', 'stencil (bottom)'),
        ):
            f = self.gbrjob.find_file(func)
            if f:
                entries.append((f'*.{f["ext"]}', d_ru if ru else d_en))

        has_plated = any(d['type'] == 'Plated'
                         for d in self.params.get('drills', []))
        has_nonplated = any(d['type'] == 'NonPlated'
                            for d in self.params.get('drills', []))

        if has_plated:
            entries.append(('*-Plated.drl',
                            'сверловка (отверстия с металлизацией)' if ru
                            else 'drill (plated)'))
            if self._has_drl_map('Plated'):
                entries.append(('*-Plated-drl_map.pdf',
                                'карта сверловки (с металлизацией)' if ru
                                else 'drill map (plated)'))
        if has_nonplated:
            entries.append(('*-NonPlated.drl',
                            'сверловка (отверстия без металлизации)' if ru
                            else 'drill (non-plated)'))
            if self._has_drl_map('NonPlated'):
                entries.append(('*-NonPlated-drl_map.pdf',
                                'карта сверловки (без металлизации)' if ru
                                else 'drill map (non-plated)'))

        if ru:
            entries.append(('*-stackup-ru.xlsx', 'структура платы'))
        else:
            entries.append(('*-stackup-en.xlsx', 'board stackup'))

        return entries

    def build(self, lang):
        ru = lang == 'RU'
        L = []
        p = self.params

        mask_top = translate_color(p['mask_top'], lang)
        mask_bot = translate_color(p['mask_bot'], lang)
        silk_top = translate_color(p['silk_top'], lang)
        silk_bot = translate_color(p['silk_bot'], lang)

        if ru:
            L.append('Описание печатной платы:')
            L.append(f'1. Размер: {self._size_str()}')
            L.append(f'2. Количество слоёв: {self.gbrjob.layer_number}')
            L.append(f'3. Материал: {self._materials_str()}')
            L.append(f'4. Толщина платы: {self.gbrjob.board_thickness:g} мм')
            L.append(f'5. Толщина фольги: {self._copper_thickness_str()}')
            L.append(f'6. Маска: {mask_top} (верх), {mask_bot} (низ)')
            L.append(f'7. Маркировка: {silk_top} (верх), {silk_bot} (низ)')
            if p.get('finish'):
                L.append(f'8. Финишное покрытие: {p["finish"]}')
            L.append('')

            L.append('Описание технологических файлов для изготовления платы:')
            for i, (name, desc) in enumerate(self._file_list('RU'), 1):
                L.append(f'{i}. {name:<22} - {desc};')
            L.append('')

            pnp_lines = self._pnp_lines('RU')
            if pnp_lines:
                L.append('Описание технологических файлов для сборки печатного узла:')
                for i, line in enumerate(pnp_lines, 1):
                    L.append(f'{i}. {line};')
                L.append('')

            bom_lines = self._bom_lines('RU')
            if bom_lines:
                L.append('Списки ПКИ для закупки:')
                for i, line in enumerate(bom_lines, 1):
                    L.append(f'{i}. {line};')
                L.append('')

            L.append('Примечания:')
            L.append(f'* - {self.project_name}')
            if p.get('notes'):
                L.append(p['notes'])
        else:
            L.append('PCB description:')
            L.append(f'1. Size: {self._size_str()}')
            L.append(f'2. Layer count: {self.gbrjob.layer_number}')
            L.append(f'3. Material: {self._materials_str()}')
            L.append(f'4. Board thickness: {self.gbrjob.board_thickness:g} mm')
            L.append(f'5. Copper thickness: {self._copper_thickness_str()}')
            L.append(f'6. Solder mask: {mask_top} (top), {mask_bot} (bottom)')
            L.append(f'7. Legend: {silk_top} (top), {silk_bot} (bottom)')
            if p.get('finish'):
                L.append(f'8. Surface finish: {p["finish"]}')
            L.append('')

            L.append('Fabrication files:')
            for i, (name, desc) in enumerate(self._file_list('EN'), 1):
                L.append(f'{i}. {name:<22} - {desc};')
            L.append('')

            pnp_lines = self._pnp_lines('EN')
            if pnp_lines:
                L.append('Assembly files:')
                for i, line in enumerate(pnp_lines, 1):
                    L.append(f'{i}. {line};')
                L.append('')

            bom_lines = self._bom_lines('EN')
            if bom_lines:
                L.append('BOM files:')
                for i, line in enumerate(bom_lines, 1):
                    L.append(f'{i}. {line};')
                L.append('')

            L.append('Notes:')
            L.append(f'* - {self.project_name}')
            if p.get('notes'):
                L.append(p['notes'])

        return '\n'.join(L) + '\n'

    def _pnp_lines(self, lang):
        ru = lang == 'RU'
        lines = []
        sides = {p['side'] for p in self.params.get('pnp', [])}
        if 'top' in sides:
            lines.append('*-Top.PnP.txt    - ' +
                         ('размещение компонентов (верх)' if ru
                          else 'component placement (top)'))
        if 'bottom' in sides:
            lines.append('*-Bottom.PnP.txt - ' +
                         ('размещение компонентов (низ)' if ru
                          else 'component placement (bottom)'))
        return lines

    def _bom_lines(self, lang):
        ru = lang == 'RU'
        lines = []
        for i, b in enumerate(self.params.get('bom', []), 1):
            fname = Path(b['path']).name
            lines.append(f'{fname} - ' +
                         (f'Исполнение {i}' if ru else f'Assembly {i}'))
        return lines


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('PCB Preparation Tool')
        self.resize(1400, 1200)

        self.gbrjob = None
        self.stackup = None
        self.stackup_model = None
        self.drill_files = []
        self.pnp_files = []
        self.bom_files = []
        self.output_base = None

        self.finish_options = load_finish_options()

        self._build_ui()
        self._update_state()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        splitter = QSplitter(Qt.Vertical)
        root.addWidget(splitter)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        scroll.setWidget(content)
        vbox = QVBoxLayout(content)

        # Строка 1: Gerber Job | Stackup
        row1 = QHBoxLayout()
        row1.addWidget(self._group_gbrjob(), 1)
        row1.addWidget(self._group_stackup(), 1)
        vbox.addLayout(row1)

        # Строка 2: Сверловка | PnP
        row2 = QHBoxLayout()
        row2.addWidget(self._group_drill(), 1)
        row2.addWidget(self._group_pnp(), 1)
        vbox.addLayout(row2)

        # Строка 3: BOM | Параметры платы
        row3 = QHBoxLayout()
        row3.addWidget(self._group_bom(), 1)
        row3.addWidget(self._group_params(), 1)
        vbox.addLayout(row3)

        # Предпросмотр стека — на всю ширину
        vbox.addWidget(self._group_stackup_preview())

        # Строка 4: Имя проекта + каталог + кнопка
        vbox.addWidget(self._group_footer())

        vbox.addStretch()

        splitter.addWidget(scroll)

        log_widget = QWidget()
        log_layout = QVBoxLayout(log_widget)
        log_layout.setContentsMargins(6, 6, 6, 6)
        log_layout.addWidget(QLabel('Журнал:'))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        log_layout.addWidget(self.log)
        splitter.addWidget(log_widget)
        splitter.setSizes([1000, 220])

    def _group_gbrjob(self):
        g = QGroupBox('Gerber Job (*.gbrjob)')
        h = QHBoxLayout(g)
        self.lbl_gbrjob = QLabel('<не выбран>')
        self.lbl_gbrjob.setStyleSheet('color: gray;')
        btn = QPushButton('Выбрать...')
        btn.clicked.connect(self._pick_gbrjob)
        h.addWidget(self.lbl_gbrjob, 1)
        h.addWidget(btn)
        return g

    def _group_stackup(self):
        g = QGroupBox('Stackup (stackup.txt)')
        h = QHBoxLayout(g)
        self.lbl_stackup = QLabel('<не выбран>')
        self.lbl_stackup.setStyleSheet('color: gray;')
        btn = QPushButton('Выбрать...')
        btn.clicked.connect(self._pick_stackup)
        h.addWidget(self.lbl_stackup, 1)
        h.addWidget(btn)
        return g

    def _group_drill(self):
        g = QGroupBox('Файлы сверловки (*.drl / *.txt); '
                      'карта сверловки ищется автоматически рядом')
        v = QVBoxLayout(g)

        self.tbl_drill = QTableWidget(0, 6)
        self.tbl_drill.setHorizontalHeaderLabels(
            ['Файл', 'Тип', 'Инструментов', 'Отверстий', 'M48 ok', 'Карта'])
        self.tbl_drill.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_drill.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tbl_drill.verticalHeader().setVisible(False)
        self.tbl_drill.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_drill.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_drill.setMinimumHeight(200)
        v.addWidget(self.tbl_drill)

        hb = QHBoxLayout()
        b_add = QPushButton('+ Добавить')
        b_add.clicked.connect(self._add_drills)
        b_del = QPushButton('− Удалить')
        b_del.clicked.connect(lambda: self._del_rows(
            self.tbl_drill, self.drill_files, self._refresh_drill_table))
        hb.addWidget(b_add); hb.addWidget(b_del); hb.addStretch()
        v.addLayout(hb)
        return g

    def _group_pnp(self):
        g = QGroupBox('Pick&Place (PnP)')
        v = QVBoxLayout(g)
        self.tbl_pnp = QTableWidget(0, 3)
        self.tbl_pnp.setHorizontalHeaderLabels(['Файл', 'Side', 'Компонентов'])
        self.tbl_pnp.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_pnp.verticalHeader().setVisible(False)
        self.tbl_pnp.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_pnp.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_pnp.setMinimumHeight(200)
        v.addWidget(self.tbl_pnp)

        hb = QHBoxLayout()
        b_add = QPushButton('+ Добавить')
        b_add.clicked.connect(self._add_pnp)
        b_del = QPushButton('− Удалить')
        b_del.clicked.connect(lambda: self._del_rows(
            self.tbl_pnp, self.pnp_files, self._refresh_pnp_table))
        hb.addWidget(b_add); hb.addWidget(b_del); hb.addStretch()
        v.addLayout(hb)
        return g

    def _group_bom(self):
        g = QGroupBox('BOM')
        v = QVBoxLayout(g)
        self.tbl_bom = QTableWidget(0, 2)
        self.tbl_bom.setHorizontalHeaderLabels(['Файл', 'Исполнение'])
        self.tbl_bom.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_bom.verticalHeader().setVisible(False)
        self.tbl_bom.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_bom.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_bom.setMinimumHeight(200)
        v.addWidget(self.tbl_bom)

        hb = QHBoxLayout()
        b_add = QPushButton('+ Добавить')
        b_add.clicked.connect(self._add_bom)
        b_del = QPushButton('− Удалить')
        b_del.clicked.connect(lambda: self._del_rows(
            self.tbl_bom, self.bom_files, self._refresh_bom_table))
        hb.addWidget(b_add); hb.addWidget(b_del); hb.addStretch()
        v.addLayout(hb)
        return g

    def _group_params(self):
        g = QGroupBox('Параметры платы')
        f = QFormLayout(g)

        self.cmb_mask_top = QComboBox(); self.cmb_mask_top.setEditable(True)
        self.cmb_mask_bot = QComboBox(); self.cmb_mask_bot.setEditable(True)
        self.cmb_silk_top = QComboBox(); self.cmb_silk_top.setEditable(True)
        self.cmb_silk_bot = QComboBox(); self.cmb_silk_bot.setEditable(True)
        for c in (self.cmb_mask_top, self.cmb_mask_bot,
                  self.cmb_silk_top, self.cmb_silk_bot):
            c.addItems(DEFAULT_COLORS)

        self.cmb_finish = QComboBox()
        self.cmb_finish.setEditable(True)
        self.cmb_finish.addItems(self.finish_options)
        self.cmb_finish.setCurrentIndex(-1)

        self.ed_notes = QLineEdit()

        f.addRow('Маска (верх):', self.cmb_mask_top)
        f.addRow('Маска (низ):', self.cmb_mask_bot)
        f.addRow('Маркировка (верх):', self.cmb_silk_top)
        f.addRow('Маркировка (низ):', self.cmb_silk_bot)
        f.addRow('Финишное покрытие:', self.cmb_finish)
        f.addRow('Примечания:', self.ed_notes)
        return g

    def _group_stackup_preview(self):
        g = QGroupBox('Предпросмотр стека')
        v = QVBoxLayout(g)
        self.tbl_stack = QTableWidget(0, 6)
        self.tbl_stack.setHorizontalHeaderLabels(
            ['№', 'Тип слоя', 'Имя', 'Материал', 'Толщина, мм', 'Гербер'])
        self.tbl_stack.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tbl_stack.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tbl_stack.verticalHeader().setVisible(False)
        self.tbl_stack.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_stack.setMinimumHeight(320)
        v.addWidget(self.tbl_stack)
        return g

    def _group_footer(self):
        g = QGroupBox('Формирование')
        h = QHBoxLayout(g)

        h.addWidget(QLabel('Имя проекта:'))
        self.ed_project = QLineEdit()
        self.ed_project.textChanged.connect(self._refresh_stackup_preview)
        h.addWidget(self.ed_project, 2)

        h.addSpacing(16)

        h.addWidget(QLabel('Каталог вывода:'))
        self.ed_output = QLineEdit()
        self.ed_output.setReadOnly(True)
        b = QPushButton('Выбрать...')
        b.clicked.connect(self._pick_output)
        h.addWidget(self.ed_output, 3)
        h.addWidget(b)

        h.addSpacing(16)

        self.btn_run = QPushButton('Сформировать')
        self.btn_run.setMinimumHeight(34)
        self.btn_run.clicked.connect(self._run)
        h.addWidget(self.btn_run)

        return g

    # ------------------------------------------------------------ actions
    def _pick_gbrjob(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Выбор Gerber Job', '', 'Gerber Job (*.gbrjob);;Все файлы (*)')
        if not path:
            return
        try:
            self.gbrjob = GbrJobParser(path)
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Не удалось прочитать gbrjob:\n{e}')
            return
        self.lbl_gbrjob.setText(str(path))
        self.lbl_gbrjob.setStyleSheet('color: black;')
        if not self.ed_project.text():
            self.ed_project.setText(self.gbrjob.name)
        self._set_finish(self.gbrjob.finish or '')
        self._log(f'Загружен gbrjob: {path}')
        self._log(f'  Проект: {self.gbrjob.name}  Ревизия: {self.gbrjob.revision}')
        self._log(f'  Размер: {self.gbrjob.size[0]} × {self.gbrjob.size[1]} мм, '
                  f'слоёв меди: {self.gbrjob.copper_count()}, '
                  f'толщина: {self.gbrjob.board_thickness} мм')
        self._refresh_stackup_preview()
        self._update_state()

    def _pick_stackup(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Выбор stackup.txt', '', 'Stackup (*.txt);;Все файлы (*)')
        if not path:
            return
        try:
            self.stackup = StackupParser(path)
        except Exception as e:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Не удалось прочитать stackup:\n{e}')
            return
        self.lbl_stackup.setText(str(path))
        self.lbl_stackup.setStyleSheet('color: black;')
        self._log(f'Загружен stackup: {path}')
        self._log(f'  Слоёв: {len(self.stackup.layers)}, меди: '
                  f'{len(self.stackup.copper_layers())}, диэлектриков: '
                  f'{len(self.stackup.dielectric_layers())}, '
                  f'сумма толщин: {self.stackup.total_thickness()} мм')
        if self.stackup.finish:
            self._set_finish(self.stackup.finish)
        self._autofill_colors()
        self._refresh_stackup_preview()
        self._update_state()

    def _set_finish(self, value):
        value = (value or '').strip()
        if not value:
            return
        idx = self.cmb_finish.findText(value, Qt.MatchFixedString)
        if idx < 0:
            self.cmb_finish.addItem(value)
            idx = self.cmb_finish.findText(value, Qt.MatchFixedString)
        if idx >= 0:
            self.cmb_finish.setCurrentIndex(idx)

    def _autofill_colors(self):
        if not self.stackup:
            return
        for l in self.stackup.layers:
            tl = l.type.lower()
            c = _color_to_human(l.color)
            if not c:
                continue
            if 'solder mask' in tl and 'top' in tl:
                self.cmb_mask_top.setCurrentText(c)
            elif 'solder mask' in tl and 'bottom' in tl:
                self.cmb_mask_bot.setCurrentText(c)
            elif 'silk screen' in tl and 'top' in tl:
                self.cmb_silk_top.setCurrentText(c)
            elif 'silk screen' in tl and 'bottom' in tl:
                self.cmb_silk_bot.setCurrentText(c)

    def _pick_output(self):
        path = QFileDialog.getExistingDirectory(self, 'Каталог вывода')
        if path:
            self.output_base = path
            self.ed_output.setText(path)
            self._update_state()

    def _add_drills(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Выбор файлов сверловки', '',
            'Excellon (*.drl *.txt);;Все файлы (*)')
        for p in paths:
            ok = DrillHelper.is_excellon(p)
            typ = DrillHelper.classify(p)
            if not ok:
                QMessageBox.warning(self, 'Ошибка',
                    f'Файл не является Excellon (нет M48 в первой строке):\n{p}')
                continue
            if typ is None:
                QMessageBox.warning(self, 'Ошибка',
                    f'Не удалось определить тип сверловки по имени файла:\n{p}')
                continue
            drl_map = find_drl_map(p)
            self.drill_files.append({
                'path': p, 'type': typ, 'drl_map': drl_map})
            msg = f'  + сверловка {typ}: {Path(p).name}'
            if drl_map:
                msg += f'  [карта: {Path(drl_map).name}]'
            self._log(msg)
        self._refresh_drill_table()
        self._update_state()

    def _add_pnp(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Выбор PnP-файлов', '',
            'PnP (*.txt *.csv *.pnp *.pos);;Все файлы (*)')
        for p in paths:
            side = PnPHelper.detect_side(p)
            if side not in ('top', 'bottom'):
                QMessageBox.warning(self, 'Ошибка',
                    f'Не удалось определить сторону (колонка Side):\n{p}')
                continue
            self.pnp_files.append({'path': p, 'side': side})
            self._log(f'  + PnP {side}: {Path(p).name}')
        self._refresh_pnp_table()

    def _add_bom(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Выбор BOM', '',
            'BOM (*.xlsx *.csv *.xls);;Все файлы (*)')
        for p in paths:
            self.bom_files.append({'path': p})
            self._log(f'  + BOM: {Path(p).name}')
        self._refresh_bom_table()

    @staticmethod
    def _del_rows(table, model, refresh):
        rows = sorted({i.row() for i in table.selectedIndexes()}, reverse=True)
        for r in rows:
            if 0 <= r < len(model):
                del model[r]
        refresh()

    def _refresh_drill_table(self):
        self.tbl_drill.setRowCount(len(self.drill_files))
        for i, d in enumerate(self.drill_files):
            info = DrillHelper.info(d['path'])
            map_name = Path(d['drl_map']).name if d.get('drl_map') else '—'
            vals = [Path(d['path']).name, d['type'],
                    str(info['tools']), str(info['holes']),
                    'да' if DrillHelper.is_excellon(d['path']) else 'нет',
                    map_name]
            for j, v in enumerate(vals):
                self.tbl_drill.setItem(i, j, QTableWidgetItem(v))

    def _refresh_pnp_table(self):
        self.tbl_pnp.setRowCount(len(self.pnp_files))
        for i, d in enumerate(self.pnp_files):
            vals = [Path(d['path']).name, d['side'],
                    str(PnPHelper.count_components(d['path']))]
            for j, v in enumerate(vals):
                self.tbl_pnp.setItem(i, j, QTableWidgetItem(v))

    def _refresh_bom_table(self):
        self.tbl_bom.setRowCount(len(self.bom_files))
        for i, d in enumerate(self.bom_files):
            self.tbl_bom.setItem(i, 0, QTableWidgetItem(Path(d['path']).name))
            self.tbl_bom.setItem(i, 1, QTableWidgetItem(f'Исполнение {i + 1}'))

    def _refresh_stackup_preview(self):
        if not (self.gbrjob and self.stackup):
            self.tbl_stack.setRowCount(0)
            return
        pname = self.ed_project.text().strip() or self.gbrjob.name
        try:
            self.stackup_model = StackupModel(self.stackup, self.gbrjob, pname)
        except Exception as e:
            self._log(f'Ошибка построения стека: {e}')
            self.tbl_stack.setRowCount(0)
            return

        self.tbl_stack.setRowCount(len(self.stackup_model.entries))
        for i, e in enumerate(self.stackup_model.entries):
            l = e['layer']
            vals = [
                str(i + 1),
                e['type_ru'],
                l.name,
                e['material'] or '—',
                f'{e["thickness"]:g}' if e['thickness'] else '—',
                e['gerber_name'],
            ]
            for j, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if not e['in_xlsx']:
                    item.setForeground(QBrush(QColor('gray')))
                self.tbl_stack.setItem(i, j, item)

    def _update_state(self):
        ok = (self.gbrjob is not None
              and self.stackup is not None
              and bool(self.ed_project.text().strip())
              and self.output_base is not None)
        self.btn_run.setEnabled(ok)

    def _log(self, msg):
        self.log.append(msg)

    # ------------------------------------------------------------ Запуск
    def _run(self):
        if not (self.gbrjob and self.stackup and self.stackup_model):
            QMessageBox.warning(self, 'Ошибка', 'Не все входные данные заданы.')
            return

        project_name = self.ed_project.text().strip()
        if not project_name:
            QMessageBox.warning(self, 'Ошибка', 'Не задано имя проекта.')
            return

        copper_stack = len(self.stackup.copper_layers())
        copper_job = self.gbrjob.copper_count()
        if copper_stack != copper_job:
            r = QMessageBox.question(self, 'Предупреждение',
                f'Число слоёв меди в stackup ({copper_stack}) не совпадает '
                f'с gbrjob ({copper_job}).\nПродолжить?',
                QMessageBox.Yes | QMessageBox.No)
            if r != QMessageBox.Yes:
                return

        diff = abs(self.stackup.total_thickness() - self.gbrjob.board_thickness)
        if diff > 0.02:
            self._log(f'! Сумма толщин стека ({self.stackup.total_thickness()} мм) '
                      f'расходится с толщиной платы в gbrjob '
                      f'({self.gbrjob.board_thickness} мм)')

        out_dir = Path(self.output_base) / project_name
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, 'Ошибка',
                                 f'Не удалось создать каталог:\n{e}')
            return

        self._log(f'\n=== Формирование в {out_dir} ===')

        try:
            self._copy_gerbers(out_dir, project_name)
            self._copy_drills(out_dir, project_name)
            self._copy_pnp(out_dir, project_name)
            self._copy_bom(out_dir)
            self._write_stackup_xlsx(out_dir, project_name)
            self._write_readme(out_dir, project_name)
        except Exception as e:
            self._log(f'ОШИБКА: {e}')
            QMessageBox.critical(self, 'Ошибка', str(e))
            return

        self._log('=== Готово ===')
        QMessageBox.information(self, 'Готово',
            f'Документация сформирована:\n{out_dir}')

    # ---- Копирование ----------------------------------------------------
    def _copy_gerbers(self, out_dir, project_name):
        base = self.gbrjob.base_dir
        for f in self.gbrjob.files:
            src = Path(f['path'])
            if not src.is_absolute():
                src = base / src
            if not src.exists():
                self._log(f'! Не найден гербер: {src}')
                continue
            dst = out_dir / f'{project_name}.{f["ext"]}'
            shutil.copy2(src, dst)
            self._log(f'  {src.name} -> {dst.name}')

    def _copy_drills(self, out_dir, project_name):
        plated = [d for d in self.drill_files if d['type'] == 'Plated']
        nonplated = [d for d in self.drill_files if d['type'] == 'NonPlated']
        self._copy_drill_group(
            plated,
            out_dir / f'{project_name}-Plated.drl',
            out_dir / f'{project_name}-Plated-drl_map.pdf')
        self._copy_drill_group(
            nonplated,
            out_dir / f'{project_name}-NonPlated.drl',
            out_dir / f'{project_name}-NonPlated-drl_map.pdf')

    def _copy_drill_group(self, files, dst_drl, dst_map):
        if not files:
            return
        if len(files) > 1:
            self._log(f'! Несколько файлов сверловки одного типа; '
                      f'беру первый: {Path(files[0]["path"]).name}')
        first = files[0]
        shutil.copy2(first['path'], dst_drl)
        self._log(f'  {Path(first["path"]).name} -> {dst_drl.name}')
        if first.get('drl_map'):
            shutil.copy2(first['drl_map'], dst_map)
            self._log(f'  {Path(first["drl_map"]).name} -> {dst_map.name}')

    def _copy_pnp(self, out_dir, project_name):
        top = [p for p in self.pnp_files if p['side'] == 'top']
        bot = [p for p in self.pnp_files if p['side'] == 'bottom']
        if top:
            dst = out_dir / f'{project_name}-Top.PnP.txt'
            shutil.copy2(top[0]['path'], dst)
            self._log(f'  {Path(top[0]["path"]).name} -> {dst.name}')
        if bot:
            dst = out_dir / f'{project_name}-Bottom.PnP.txt'
            shutil.copy2(bot[0]['path'], dst)
            self._log(f'  {Path(bot[0]["path"]).name} -> {dst.name}')

    def _copy_bom(self, out_dir):
        for b in self.bom_files:
            src = Path(b['path'])
            dst = out_dir / src.name
            shutil.copy2(src, dst)
            self._log(f'  {src.name} -> {dst.name}')

    # ---- XLSX (два отдельных файла) -------------------------------------
    def _write_stackup_xlsx(self, out_dir, project_name):
        wb_ru = openpyxl.Workbook()
        ws_ru = wb_ru.active
        ws_ru.title = 'stackup-ru'
        self._write_stackup_sheet(
            ws_ru,
            headers=['№', 'Имя файла гербер', 'Тип слоя',
                     'Материал', 'Толщина, мм'],
            type_field='type_ru',
            material_dash='—')
        dst_ru = out_dir / f'{project_name}-stackup-ru.xlsx'
        wb_ru.save(dst_ru)
        self._log(f'  -> {dst_ru.name}')

        wb_en = openpyxl.Workbook()
        ws_en = wb_en.active
        ws_en.title = 'stackup-en'
        self._write_stackup_sheet(
            ws_en,
            headers=['#', 'Gerber file name', 'Layer type',
                     'Material', 'Thickness, mm'],
            type_field='type_en',
            material_dash='—')
        dst_en = out_dir / f'{project_name}-stackup-en.xlsx'
        wb_en.save(dst_en)
        self._log(f'  -> {dst_en.name}')

    def _write_stackup_sheet(self, ws, headers, type_field, material_dash):
        ws.append(headers)
        for c in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center')

        row = 2
        n = 1
        for e in self.stackup_model.entries:
            if not e['in_xlsx']:
                continue
            ws.cell(row=row, column=1, value=n)
            ws.cell(row=row, column=2, value=e['gerber_name'] or '-')
            ws.cell(row=row, column=3, value=e[type_field])
            ws.cell(row=row, column=4, value=e['material'] or material_dash)
            ws.cell(row=row, column=5,
                    value=e['thickness'] if e['thickness'] is not None else '—')
            row += 1
            n += 1

        widths = [6, 24, 22, 12, 14]
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    # ---- Readme ---------------------------------------------------------
    def _write_readme(self, out_dir, project_name):
        params = {
            'mask_top': self.cmb_mask_top.currentText().strip() or 'не задано',
            'mask_bot': self.cmb_mask_bot.currentText().strip() or 'не задано',
            'silk_top': self.cmb_silk_top.currentText().strip() or 'не задано',
            'silk_bot': self.cmb_silk_bot.currentText().strip() or 'не задано',
            'finish': self.cmb_finish.currentText().strip(),
            'notes': self.ed_notes.text().strip(),
            'drills': self.drill_files,
            'pnp': self.pnp_files,
            'bom': self.bom_files,
        }
        builder = ReadmeBuilder(self.gbrjob, self.stackup,
                                self.stackup_model, project_name, params)

        for lang, fname in (('RU', 'ReadmeRU.txt'), ('EN', 'ReadmeEN.txt')):
            text = builder.build(lang)
            dst = out_dir / fname
            dst.write_text(text, encoding='utf-8')
            self._log(f'  -> {dst.name}')


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
