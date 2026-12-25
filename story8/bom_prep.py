#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bom_tool.py

Формирование BOM по правилам ввода покупных изделий.

Запуск:
    python bom_tool.py

Зависимости:
    pip install PyQt5 openpyxl
"""

import sys
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

try:
    from openpyxl import load_workbook, Workbook
except ImportError:
    print("Не установлен openpyxl. Выполните: pip install openpyxl")
    raise

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTableView, QCheckBox,
    QMessageBox, QHeaderView, QAbstractItemView, QProgressBar,
)
from PyQt5.QtCore import Qt, QAbstractTableModel, QModelIndex
from PyQt5.QtGui import QFont


# ============================================================================
#                          МОДЕЛЬ ДАННЫХ BOM
# ============================================================================

@dataclass
class BomRow:
    """Одна строка исходного BOM."""
    designator_raw: str          # как в файле: "A1:C131", "*1", "A1:A2"
    prefix: str                  # "A1" (исполнение/узел) — часть до ":"
    pos: str                     # "C131" — часть после ":"
    description: str             # "Конденсатор"
    value: str                   # "0.1 мкФ"
    param1: str                  # "10В"
    param2: str                  # "X7R"
    param3: str
    param4: str
    param5: str
    partnumber: str              # "CC0603KRX7R6BB104"
    manufacture: str             # "Yageo"
    swap_equivalence: str        # пусто в текущем файле
    razdel: str
    package: str
    mount: str                   # SMD / THT / NotSolder
    comment: str
    tolerance: str

    # сформированное наименование по правилам
    generated_name: str = ""
    # категория (для отладки/сортировки)
    category: str = ""


# ============================================================================
#                     РАЗБОР DESIGNATOR НА ПРЕФИКС/ПОЗИЦИЮ
# ============================================================================

def split_designator(raw: str) -> Tuple[str, str]:
    """
    "A1:C131" -> ("A1", "C131")
    "*1"      -> ("",   "*1")
    "A1:A2"   -> ("A1", "A2")
    """
    raw = (raw or "").strip()
    if not raw:
        return "", ""
    if ":" in raw:
        prefix, pos = raw.split(":", 1)
        return prefix.strip(), pos.strip()
    return "", raw


# ============================================================================
#                  ОПРЕДЕЛЕНИЕ ВЗАИМОЗАМЕНЯЕМОСТИ
# ============================================================================

def is_interchangeable(row: BomRow) -> bool:
    """
    Эвристика (SwapEquivalence в файле пустая):
      - если есть PartNumber и Manufacture и Value — считаем НЕ взаимозаменяемым
        (характеристика = артикул);
      - если PartNumber пуст, а Value/Parameter заполнены — взаимозаменяемый
        (составная характеристика).
    Для типов вне правил (общий шаблон) это не важно — там характеристика
    всё равно артикул/значение.
    """
    if row.partnumber and row.manufacture and (row.value or row.param1):
        return False
    return True


# ============================================================================
#                     ФОРМИРОВАНИЕ НАИМЕНОВАНИЯ
# ============================================================================

# ------------------------- вспомогательные --------------------------------

def _join(*parts: str, sep: str = " ") -> str:
    """Склеить непустые части через пробел, схлопнуть лишние пробелы."""
    s = sep.join(p.strip() for p in parts if p and str(p).strip())
    return re.sub(r"\s+", " ", s).strip()


def _fmt_tol(tol: str) -> str:
    """Нормализовать допуск: '10' -> '10%', '0.25пФ' -> '0.25пФ', '5' -> '5%'."""
    tol = (tol or "").strip()
    if not tol:
        return ""
    if "%" in tol or "пФ" in tol or "ppm" in tol:
        return tol
    # чистое число — это проценты
    if re.fullmatch(r"\d+([.,]\d+)?", tol):
        return tol + "%"
    return tol


def _mount_suffix(mount: str) -> str:
    """SMD -> ' SMD', THT -> '', NotSolder -> ''."""
    m = (mount or "").strip().upper()
    return " SMD" if m == "SMD" else ""


# ------------------------- микросхемы --------------------------------------

def name_microcircuit(row: BomRow) -> str:
    """
    1.1 отечественные: <Микросхема> <тип> <ТУ>
    1.2 импортные:     <Микросхема> <тип> <Производитель>
    Признак отечественной: производитель отсутствует ИЛИ partnumber содержит ТУ.
    """
    typ = row.value or row.partnumber
    # очистка от упаковки (R4G, TR, TR4G и т.п.) — по правилу «по возможности»
    typ_clean = re.sub(r"(TR\d*|R\d*G|TR4G|TR)$", "", typ).strip() or typ
    mfg = row.manufacture.strip()

    # отечественная: есть ТУ в partnumber или нет производителя
    is_domestic = ("ТУ" in row.partnumber.upper()) or (not mfg)
    if is_domestic:
        tu = row.partnumber if "ТУ" in row.partnumber.upper() else ""
        return _join("Микросхема", typ_clean, tu)
    # импортная
    return _join("Микросхема", typ_clean, mfg)


# ------------------------- резисторы ---------------------------------------

def name_resistor(row: BomRow) -> str:
    """
    <Резистор>[<вариант>] <характеристика>[<ТУ либо производитель>]
    варианты: переменный, подстроечный, мощный
    Взаимозаменяемый: <тип> <мощность/размер> <номинал> <допуск>
       выводной: мощность ("0,25 Вт"); SMD: размер корпуса ("0603")
    Не взаимозаменяемый: артикул.
    П.2.3: если есть и артикул, и характеристики:
       <Резистор> <характеристики> <артикул> [<производитель>]
    Для SMD корпус указывается после «SMD».
    """
    mount = (row.mount or "").upper()
    variant = ""

    if is_interchangeable(row):
        # взаимозаменяемый: тип + мощность/размер + номинал + допуск
        if mount == "SMD":
            size_or_power = row.package            # "0603"
            typ = _join("Резистор", "SMD", size_or_power)  # «Резистор SMD 0603»
        else:
            size_or_power = row.param1             # "0.1Вт"
            typ = _join("Резистор", variant)
        tol = _fmt_tol(row.tolerance)
        char = _join(row.value, tol)
        return _join(typ, char)

    else:
        # не взаимозаменяемый — по п.2.3, если есть и артикул, и характеристики
        if row.value and row.partnumber:
            if mount == "SMD":
                size_or_power = row.package
                typ = _join("Резистор", "SMD", size_or_power)
            else:
                size_or_power = row.param1
                typ = _join("Резистор", variant)
            tol = _fmt_tol(row.tolerance)
            char = _join(row.value, tol)
            return _join(typ, char, row.partnumber, row.manufacture)
        return _join("Резистор", variant, row.partnumber, row.manufacture)


# ------------------------- конденсаторы ------------------------------------

def name_capacitor(row: BomRow) -> str:
    """
    <Конденсатор>[<вариант>] <характеристика>[<ТУ либо производитель>]
    Взаимозаменяемый:
       <тип> <номинал>[ <тип диэлектрика>] <напряжение>[ <допуск %>][ <Маркировка>]
    Не взаимозаменяемый: артикул.
    Для SMD корпус указывается после «SMD».
    """
    variant = _cap_variant(row)              # "керамический SMD" / "электролитический" ...
    mount = (row.mount or "").upper()

    # Формируем «тип»: если вариант содержит SMD и есть корпус — вставляем его после SMD
    if "SMD" in variant and mount == "SMD" and row.package:
        typ = variant.replace("SMD", f"SMD {row.package}", 1)  # «керамический SMD 0603»
    else:
        typ = variant

    if is_interchangeable(row):
        diel = row.param2 if "керамический" in variant else ""
        voltage = row.param1
        tol = _fmt_tol(row.tolerance)
        char = _join(row.value, diel, voltage, tol)
        return _join("Конденсатор", typ, char)
    else:
        if row.value:
            diel = row.param2 if "керамический" in variant else ""
            voltage = row.param1
            tol = _fmt_tol(row.tolerance)
            char = _join(row.value, diel, voltage, tol)
            return _join("Конденсатор", typ, char, row.partnumber, row.manufacture)
        return _join("Конденсатор", typ, row.partnumber, row.manufacture)


# ------------------------- индуктивности -----------------------------------

def name_inductance(row: BomRow) -> str:
    """
    <Индуктивность выводная|SMD>[<вариант>] <характеристика>[<ТУ либо производитель>]
    Взаимозаменяемый: <серия/размер> <номинал>[ <допуск %>][ <R мОм/Ом>] <ток>
       выводная — серия; SMD — размер.
    Не взаимозаменяемый: артикул.
    Для SMD корпус указывается после «SMD».
    """
    mount = (row.mount or "").upper()
    if mount == "SMD":
        kind = _join("Индуктивность", "SMD", row.package)   # «Индуктивность SMD 0805»
    else:
        kind = "Индуктивность выводная"

    if is_interchangeable(row):
        # размер уже в «kind» для SMD, для выводной серия пустая в данных
        size_or_series = row.package if mount == "SMD" and row.package else ""
        # чтобы не дублировать размер, для SMD в характеристику его не кладём
        tol = _fmt_tol(row.tolerance)
        char = _join(size_or_series if mount != "SMD" else "", row.value, tol)
        return _join(kind, char)
    else:
        return _join(kind, row.partnumber, row.manufacture)


# # ------------------------- конденсаторы ------------------------------------

# варианты конденсаторов из правил (для формирования «варианта»)
CAP_VARIANTS = [
    "переменный SMD", "подстроечный SMD",
    "керамический SMD", "керамический дисковый", "керамический высоковольтный",
    "керамический",
    "электролитический SMD", "электролитический полимерный SMD",
    "электролитический полимерный", "электролитический",
    "ниобиевый SMD", "ниобиевый",
    "танталовый SMD", "танталовый",
    "плёночный SMD", "плёночный",
    "металлобумажный", "пусковой", "силовой", "подавления ЭМП",
]


def _cap_variant(row: BomRow) -> str:
    """
    Определяем вариант конденсатора.
    В текущем BOM в Description просто «Конденсатор», тип диэлектрика —
    в Parameter 2 (X7R, X5R, C0G, NP0). Для керамических SMD ставим
    вариант «керамический SMD». Электролитические (THT, D6.3*L6.0) —
    «электролитический» / «электролитический SMD».
    """
    mount = (row.mount or "").upper()
    diel = (row.param2 or "").upper()
    pkg = (row.package or "").upper()

    if diel in ("X7R", "X5R", "C0G", "NP0", "NPO"):
        return "керамический SMD" if mount == "SMD" else "керамический"
    # электролитические: THT-корпуса вида D6.3*L6.0*P2.5
    if pkg.startswith("D") and "*" in pkg:
        return "электролитический SMD" if mount == "SMD" else "электролитический"
    return ""


# ------------------------- общий шаблон ------------------------------------

def name_generic(row: BomRow) -> str:
    """
    <Тип> <Характеристика> <Производитель/Стандарт>
    Используется для типов вне отдельных правил:
    L-Фильтр, C-Фильтр, LC-Фильтр, Экран, Плата, DC/DC, Предохранитель,
    Тиристор, Реле, Оптрон, Диод, Стабилитрон, Транзистор, Разъём,
    Джампер, Кварцевый резонатор, Кнопка, Трансформатор и т.п.
    Характеристика = Value (или PartNumber, если Value пуст).
    """
    typ = row.description
    char = row.value or row.partnumber
    std_or_mfg = row.manufacture
    return _join(typ, char, std_or_mfg)


# ============================================================================
#                     ДИСПЕТЧЕР ПО ТИПАМ
# ============================================================================

def generate_name(row: BomRow) -> str:
    d = (row.description or "").strip().lower()
    if d == "микросхема":
        row.category = "microcircuit"
        return name_microcircuit(row)
    if d == "резистор":
        row.category = "resistor"
        return name_resistor(row)
    if d == "конденсатор":
        row.category = "capacitor"
        return name_capacitor(row)
    if d == "индуктивность":
        row.category = "inductance"
        return name_inductance(row)
    # всё остальное — общий шаблон
    row.category = "generic"
    return name_generic(row)


# ============================================================================
#                     СВЁРТКА ПОЗИЦИОННЫХ ОБОЗНАЧЕНИЙ
# ============================================================================

_NUM_RE = re.compile(r"^([A-Za-zА-Яа-я_]*?)(\d+)$")


def _pos_sort_key(pos: str):
    """Ключ сортировки: (буквенный префикс, число)."""
    m = _NUM_RE.match(pos)
    if m:
        return (m.group(1), int(m.group(2)))
    return (pos, 0)


def collapse_designators(items: List[Tuple[str, str]]) -> str:
    """
    items: [(prefix, pos), ...]  например [("A1","C131"), ("A1","C132"), ...]
    Возвращает строку с диапазонами, префикс — один раз на диапазон:
        "A1:C131–C135, A1:C142"
    Если префикс пустой: "C131–C135, C142".
    """
    if not items:
        return ""

    # группируем по (prefix, букв.префикс позиции)
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    raw_by_key: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for prefix, pos in items:
        m = _NUM_RE.match(pos)
        if m:
            groups[(prefix, m.group(1))].append(int(m.group(2)))
        else:
            raw_by_key[(prefix, pos)].append(pos)

    result_parts: List[str] = []

    # числовые позиции — сворачиваем в диапазоны
    for (prefix, letter), nums in groups.items():
        nums = sorted(set(nums))
        start = prev = nums[0]
        intervals = []
        for n in nums[1:]:
            if n == prev + 1:
                prev = n
            else:
                intervals.append((start, prev))
                start = prev = n
        intervals.append((start, prev))

        for a, b in intervals:
            if a == b:
                # одиночная позиция — префикс явно
                token = f"{letter}{a}"
                result_parts.append(f"{prefix}:{token}" if prefix else token)
            else:
                # диапазон — префикс один раз, второй конец без префикса
                if prefix:
                    result_parts.append(f"{prefix}:{letter}{a}–{letter}{b}")
                else:
                    result_parts.append(f"{letter}{a}–{letter}{b}")

    # нечисловые — как есть
    for (prefix, pos), _ in raw_by_key.items():
        result_parts.append(f"{prefix}:{pos}" if prefix else pos)

    # сортируем по (prefix, буква, число начала)
    def sort_key(s: str):
        if ":" in s:
            pref, rest = s.split(":", 1)
        else:
            pref, rest = "", s
        m = _NUM_RE.match(rest.split("–")[0])
        if m:
            return (pref, m.group(1), int(m.group(2)))
        return (pref, rest, 0)

    result_parts.sort(key=sort_key)
    return ", ".join(result_parts)

# ============================================================================
#                     ГРУППЫ ПО ПОЗИЦИОННЫМ ОБОЗНАЧЕНИЯМ
# ============================================================================

# Порядок групп — как задал заказчик.
# (префикс, название группы)
DESIGNATOR_GROUPS = [
    ("C",  "Конденсаторы"),
    ("DA", "Аналоговые ИС"),
    ("DD", "Цифровые ИС"),
    ("DL", "Логические элементы"),
    ("G",  "Генераторы, кварцевые резонаторы"),
    ("HL", "Светодиоды и лампы индикации"),
    ("K",  "Реле"),
    ("L",  "Катушки индуктивности, дроссели"),
    ("M",  "Электродвигатели"),
    ("P",  "Приборы измерительные"),
    ("R",  "Резисторы"),
    ("S",  "Выключатели, переключатели"),
    ("T",  "Трансформаторы"),
    ("U",  "Преобразователи"),
    ("V",  "Диоды, стабилитроны"),
    ("VT", "Транзисторы"),
    ("X",  "Разъёмы, клеммы"),
    ("Z",  "Фильтры, линии задержки"),
]

# Индекс для быстрого поиска: префикс -> (порядок, название)
_GROUP_ORDER = {p: i for i, (p, _) in enumerate(DESIGNATOR_GROUPS)}
_GROUP_NAME = {p: n for p, n in DESIGNATOR_GROUPS}

# Сортировка префиксов по длине убывания — чтобы VD/VT/DA/DD/DL/HL
# матчились раньше одиночных V/D/X/Z.
_PREFIXES_BY_LEN = sorted(_GROUP_ORDER.keys(), key=len, reverse=True)

# «Хвост» группы — всё, что не попало в список
_GROUP_TAIL_ORDER = len(DESIGNATOR_GROUPS)
_GROUP_TAIL_NAME = "Прочее"


def _pos_letter_prefix(pos: str) -> str:
    """
    "C131" -> "C", "DA5" -> "DA", "VD18" -> "VD", "*1" -> "*", "" -> ""
    """
    m = re.match(r"^([A-Za-zА-Яа-я_*]+)", pos or "")
    return m.group(1).upper() if m else ""


def group_by_designator(prefixes: List[str]) -> Tuple[int, str]:
    """
    По списку буквенных префиксов позиций определяет группу.
    Берётся самый «старший» (минимальный по порядку) префикс,
    который встречается у позиций группы. Если ни один не подошёл —
    группа «Прочее».
    """
    found = set()
    for p in prefixes:
        for cand in _PREFIXES_BY_LEN:
            if p == cand:
                found.add(cand)
                break
        else:
            # не нашли точного совпадения — попробуем «начало» префикса
            for cand in _PREFIXES_BY_LEN:
                if p.startswith(cand):
                    found.add(cand)
                    break
    if not found:
        return _GROUP_TAIL_ORDER, _GROUP_TAIL_NAME
    best = min(found, key=lambda x: _GROUP_ORDER[x])
    return _GROUP_ORDER[best], _GROUP_NAME[best]


# ============================================================================
#                     АГРЕГАЦИЯ
# ============================================================================

@dataclass
class AggregatedRow:
    position_no: int
    name: str
    designators: str
    quantity: int
    comment: str
    category: str = ""
    group_order: int = 999
    group_name: str = ""


# ============================================================================
#                     КЛЮЧ ЕСТЕСТВЕННОЙ СОРТИРОВКИ ПОЗИЦИЙ
# ============================================================================

def _natural_designator_key(designators: str):
    """
    Строит ключ сортировки по ПЕРВОМУ позиционному обозначению строки
    (той, что в начале свёрнутого списка).

    Порядок: (буквенный префикс, число).
      "C131"          -> ("C", 131)
      "DA5"           -> ("DA", 5)
      "VD16"          -> ("VD", 16)
      "A1:C131–A1:C135, ..." -> ("C", 131)   (берём часть после ':')
      "*1"            -> ("*", 1)

    Если обозначение не разбирается — ("~", 10**9), чтобы ушло в конец.
    """
    if not designators:
        return ("~", 10**9)
    first = designators.split(",")[0].strip()
    # отрезаем префикс исполнения "A1:"
    if ":" in first:
        first = first.split(":", 1)[1].strip()
    # берём начало диапазона "C131–C135" -> "C131"
    first = first.split("–")[0].strip()
    m = _NUM_RE.match(first)
    if m:
        return (m.group(1).upper(), int(m.group(2)))
    return (first.upper(), 10**9)


# ============================================================================
#                     АГРЕГАЦИЯ
# ============================================================================

def aggregate(rows: List[BomRow],
              split_by_swap: bool,
              progress=None) -> List[AggregatedRow]:
    """
    Группирует строки по сформированному наименованию.
    Если split_by_swap=True и внутри группы разные SwapEquivalence —
    каждая позиция отдельно (группируем ещё и по swap_equivalence).

    Сортировка результата:
      1) по ПЕРВОМУ позиционному обозначению (буква, затем число) —
         это главный ключ, «естественный» порядок;
      2) при равных обозначениях — по группе (C, DA, DD, ...);
      3) затем по сформированному наименованию.
    """
    buckets: "OrderedDict[Tuple[str, str], List[BomRow]]" = OrderedDict()

    total = len(rows)
    for i, r in enumerate(rows):
        if progress and i % 500 == 0:
            progress(int(i * 100 / max(total, 1)))
        key = (r.generated_name, r.swap_equivalence if split_by_swap else "")
        buckets.setdefault(key, []).append(r)

    result: List[AggregatedRow] = []
    for (name, _swap), items in buckets.items():
        positions = [(it.prefix, it.pos) for it in items]
        collapsed = collapse_designators(positions)
        qty = len(items)
        comment = items[0].comment or ""

        letters = [_pos_letter_prefix(it.pos) for it in items]
        g_order, g_name = group_by_designator(letters)

        result.append(AggregatedRow(
            position_no=0,
            name=name,
            designators=collapsed,
            quantity=qty,
            comment=comment,
            category=items[0].category,
            group_order=g_order,
            group_name=g_name,
        ))

    # ГЛАВНЫЙ ключ — само позиционное обозначение, группа — вторичный.
    result.sort(key=lambda x: (
        _natural_designator_key(x.designators),
        x.group_order,
        x.name,
    ))

    for i, r in enumerate(result, start=1):
        r.position_no = i

    if progress:
        progress(100)
    return result

# ============================================================================
#                     ЧТЕНИЕ XLSX
# ============================================================================

HEADER_MAP = {
    "designator": "designator_raw",
    "description": "description",
    "value": "value",
    "parameter 1": "param1",
    "parameter 2": "param2",
    "parameter 3": "param3",
    "parameter 4": "param4",
    "parameter 5": "param5",
    "partnumber": "partnumber",
    "manufacture": "manufacture",
    "swapequivalence": "swap_equivalence",
    "razdel": "razdel",
    "package": "package",
    "mount": "mount",
    "comment": "comment",
    "tolerance": "tolerance",
    # Ispolnenie, Library Name — не используем
}


def read_bom(path: str) -> List[BomRow]:
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)

    header = next(rows_iter, None)
    if not header:
        return []

    col_idx: Dict[int, str] = {}
    for i, h in enumerate(header):
        if h is None:
            continue
        key = str(h).strip().lower()
        if key in HEADER_MAP:
            col_idx[i] = HEADER_MAP[key]

    result: List[BomRow] = []
    for raw in rows_iter:
        if raw is None or all(v is None for v in raw):
            continue
        data: Dict[str, str] = {}
        for i, fld in col_idx.items():
            v = raw[i] if i < len(raw) else None
            data[fld] = str(v).strip() if v is not None else ""

        designator_raw = data.get("designator_raw", "")
        if not designator_raw:
            continue

        prefix, pos = split_designator(designator_raw)
        row = BomRow(
            designator_raw=designator_raw,
            prefix=prefix,
            pos=pos,
            description=data.get("description", ""),
            value=data.get("value", ""),
            param1=data.get("param1", ""),
            param2=data.get("param2", ""),
            param3=data.get("param3", ""),
            param4=data.get("param4", ""),
            param5=data.get("param5", ""),
            partnumber=data.get("partnumber", ""),
            manufacture=data.get("manufacture", ""),
            swap_equivalence=data.get("swap_equivalence", ""),
            razdel=data.get("razdel", ""),
            package=data.get("package", ""),
            mount=data.get("mount", ""),
            comment=data.get("comment", ""),
            tolerance=data.get("tolerance", ""),
        )
        row.generated_name = generate_name(row)
        result.append(row)

    return result


# ============================================================================
#                     ЗАПИСЬ XLSX
# ============================================================================

def write_bom(path: str, rows: List[AggregatedRow]):
    wb = Workbook()
    ws = wb.active
    ws.title = "BOM"

    headers = ["Поз.", "Наименование по правилам",
               "Позиционные обозначения", "Кол-во", "Комментарий"]
    ws.append(headers)

    # оформление заголовка
    for c in ws[1]:
        c.font = QFontBold()
        c.alignment = CenterAlign()

    for r in rows:
        ws.append([r.position_no, r.name, r.designators, r.quantity, r.comment])

    widths = [8, 60, 40, 8, 30]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = w

    # заморозка шапки + автофильтр
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    wb.save(path)


# для оформления (без импорта из openpyxl.styles в шапке)
from openpyxl.styles import Font as QFontBold, Alignment as CenterAlign

# ============================================================================
#                     Qt-МОДЕЛЬ ДЛЯ ТАБЛИЦЫ
# ============================================================================

class BomTableModel(QAbstractTableModel):
    # «Поз.» в GUI не показываем; в Excel выгружается отдельно
    HEADERS = ["Наименование", "Позиционные обозначения", "Кол-во", "Комментарий"]

    def __init__(self, rows: List[AggregatedRow] = None):
        super().__init__()
        self._rows: List[AggregatedRow] = rows or []

    def set_rows(self, rows: List[AggregatedRow]):
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return self.HEADERS[section]
        return section + 1

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role != Qt.DisplayRole:
            return None
        r = self._rows[index.row()]
        return [
            r.name,
            r.designators,
            str(r.quantity),
            r.comment,
        ][index.column()]


# ============================================================================
#                     ГЛАВНОЕ ОКНО
# ============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Формирование BOM по правилам")
        self.resize(1200, 700)

        self._bom_rows: List[BomRow] = []
        self._aggregated: List[AggregatedRow] = []

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # верхняя панель
        top = QHBoxLayout()
        self.btn_open = QPushButton("Открыть BOM (.xlsx)")
        self.btn_save = QPushButton("Сохранить результат (.xlsx)")
        self.chk_split_swap = QCheckBox("Разделять по SwapEquivalence")
        self.chk_split_swap.setToolTip(
            "Если включено и внутри группы разные значения SwapEquivalence — "
            "каждая позиция выводится отдельно. Если выключено — значение игнорируется."
        )

        top.addWidget(self.btn_open)
        top.addWidget(self.btn_save)
        top.addSpacing(20)
        top.addWidget(self.chk_split_swap)
        top.addStretch(1)
        layout.addLayout(top)

        # статус
        self.lbl_status = QLabel("Готово. Откройте файл BOM.")
        layout.addWidget(self.lbl_status)

        # прогресс
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        # таблица (без колонки «Поз.»)
        self.model = BomTableModel()
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        # сигналы
        self.btn_open.clicked.connect(self.on_open)
        self.btn_save.clicked.connect(self.on_save)
        self.chk_split_swap.stateChanged.connect(self.on_split_swap_changed)

        self.btn_save.setEnabled(False)

    # ------------------------- обработчики --------------------------------

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть BOM", "", "Excel (*.xlsx *.xlsm)"
        )
        if not path:
            return
        self.progress.setVisible(True)
        self.progress.setValue(0)
        QApplication.processEvents()
        try:
            self._bom_rows = read_bom(path)
        except Exception as e:
            self.progress.setVisible(False)
            QMessageBox.critical(self, "Ошибка чтения", str(e))
            return
        self.progress.setVisible(False)

        # сразу формируем позиции
        self._rebuild()

    def on_split_swap_changed(self):
        # если чекбокс переключили после загрузки — пересобираем
        if self._bom_rows:
            self._rebuild()

    def _rebuild(self):
        """Пересобирает агрегацию по текущим данным и настройкам."""
        if not self._bom_rows:
            self.model.set_rows([])
            self.btn_save.setEnabled(False)
            return

        self.progress.setVisible(True)
        self.progress.setValue(0)
        QApplication.processEvents()

        def upd(v):
            self.progress.setValue(v)
            QApplication.processEvents()

        try:
            self._aggregated = aggregate(
                self._bom_rows,
                split_by_swap=self.chk_split_swap.isChecked(),
                progress=upd,
            )
        except Exception as e:
            self.progress.setVisible(False)
            QMessageBox.critical(self, "Ошибка формирования", str(e))
            return
        self.progress.setVisible(False)

        self.model.set_rows(self._aggregated)
        self.lbl_status.setText(
            f"Сформировано позиций: {len(self._aggregated)} "
            f"(из {len(self._bom_rows)} строк BOM)."
        )
        self.btn_save.setEnabled(True)

    def on_save(self):
        if not self._aggregated:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить BOM", "BOM_result.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        try:
            write_bom(path, self._aggregated)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка сохранения", str(e))
            return
        self.lbl_status.setText(f"Сохранено: {path}")


# ============================================================================
#                     ТОЧКА ВХОДА
# ============================================================================

def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
