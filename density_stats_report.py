"""Сводная таблица параметров плотности плазмы по наборам и дням.

Скрипт обходит папки с результатами обработки (DATA_ROOTS), сам находит в них
подпапки наборов с файлом density_stats.txt (его пишет Perst_quadrature.py) и
собирает все параметры в одну таблицу:
    дата, набор, файл, график, размах, СКО, среднее, max, min, sample_rait, отсчётов

Папки можно перечислить на любом уровне: каждая папка дня отдельно
(04_12_2026, 03_12_2026, ...) или один общий корень, внутри которого лежат папки
дней — наборы находятся на любой глубине. Дата = имя папки, внутри которой
лежит папка набора.

Результат:
    density_stats_all.csv — сводная таблица (UTF-8 с BOM, открывается в Excel);
    density_stats_by_day.png — параметры экспериментов по дням: по оси X день,
    по оси Y значение параметра, каждая точка — отдельный эксперимент.

Запуск:  python density_stats_report.py [папка_дня ...]
         без аргументов берутся DATA_ROOTS.
"""

import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SHOW_FIGURES = False         # True — открыть окно с графиком, False — только сохранить
SAVE_CSV = True              # True — сохранить сводную таблицу в OUT_CSV
SAVE_PNG = True              # True — сохранить рисунок в OUT_PNG

import matplotlib

matplotlib.use("TkAgg" if SHOW_FIGURES else "Agg")
import matplotlib.pyplot as plt

# Папки с результатами обработки: отдельные дни или общий корень с папками дней.
DATA_ROOTS = [
    Path(r"E:\ZIZIPHUS\Data\Processed"),
    # Path(r"E:\ZIZIPHUS\Data\Raw\04_12_2026"),
]

STATS_FILE = "density_stats.txt"
# Какой график сравнивать на рисунке и в консольной сводке (подпись из графика).
GRAPH = "Плотность ЗЕЛ+ИК диагност"
LOG_SCALE = False            # True — логарифмическая шкала (дни различаются на порядки)
# Параметры записи на рисунке: по подграфику на каждый (любые из COLUMNS).
METRICS = ["размах", "СКО", "среднее"]
VALUE_LABELS = True          # True — подписывать значения у точек (до 12 записей)
OUT_CSV = Path(__file__).resolve().parent / "density_stats_all.csv"
OUT_PNG = Path(__file__).resolve().parent / "density_stats_by_day.png"

COLUMNS = ["дата", "набор", "файл", "график", "размах", "СКО", "среднее",
           "max", "min", "sample_rait", "отсчётов"]


def natural_key(text):
    """Сортировка "sborka_2" раньше "sborka_10"."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)]


DAY_RE = re.compile(r"^(\d{1,2})_(\d{1,2})_(\d{4})$")


def day_date(day):
    """Дата из имени папки дня «ДД_ММ_ГГГГ»; None — если это не дата."""
    match = DAY_RE.match(day)
    if not match:
        return None
    try:
        return date(*(int(part) for part in reversed(match.groups())))
    except ValueError:
        return None


def day_sort_key(day):
    """Хронологический порядок дней; не-даты — после дат, по алфавиту."""
    moment = day_date(day)
    return (0, moment.toordinal()) if moment else (1, day.lower())


def short_set(name):
    """Подпись записи без даты в начале имени и счётчика сохранения."""
    name = name.removesuffix("_00000")
    match = re.match(r"^\d{1,2}_\d{1,2}_", name)
    return name[match.end():] if match else name


def read_stats(path):
    """Разобрать density_stats.txt одного набора: (шапка, строки параметров)."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    meta = {'sample_rait': float('nan'), 'samples': float('nan')}
    for line in lines:
        if not line.startswith('#'):
            continue
        name, _, value = line.lstrip('# ').partition(':')
        name = name.strip().lower()
        if name == 'sample_rait':
            try:
                meta['sample_rait'] = float(value.split('Гц')[0].strip())
            except ValueError:
                pass
        elif name.startswith('отсчёт'):
            try:
                meta['samples'] = int(value.strip())
            except ValueError:
                pass

    rows = []
    for line in lines:
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 7:
            print(f"  пропущена строка в {path.name}: {line!r}")
            continue
        rows.append({
            'файл': parts[0], 'график': parts[1],
            'размах': float(parts[2]), 'СКО': float(parts[3]),
            'среднее': float(parts[4]), 'max': float(parts[5]),
            'min': float(parts[6]),
        })
    return meta, rows


def find_stats_files(roots):
    """Все density_stats.txt из папок: {(дата, набор): путь} без дублей."""
    found = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            print(f"  нет папки: {root}")
            continue
        for path in root.rglob(STATS_FILE):
            found[path.resolve()] = path
    files = []
    for path in found.values():
        files.append((path.parent.parent.name, path.parent.name, path))
    files.sort(key=lambda item: (day_sort_key(item[0]), natural_key(item[1])))
    return files


def collect(roots):
    """Сводная таблица параметров по всем найденным наборам."""
    files = find_stats_files(roots)
    records = []
    last_day = None
    for day, set_name, path in files:
        if day != last_day:
            print(f"  {day}:")
            last_day = day
        meta, rows = read_stats(path)
        print(f"    {set_name}: {len(rows)} строк, "
              f"sample_rait={meta['sample_rait']:.6g} Гц")
        for row in rows:
            records.append({'дата': day, 'набор': set_name, **row,
                            'sample_rait': meta['sample_rait'],
                            'отсчётов': meta['samples']})
    return pd.DataFrame(records, columns=COLUMNS)


def print_summary(df):
    """Консольная сводка по выбранному графику."""
    part = df[df['график'] == GRAPH]
    if part.empty:
        print(f"\nГрафика «{GRAPH}» в таблице нет — сводка пропущена "
              f"(поменяйте GRAPH в настройках скрипта)")
        return
    show = part[['дата', 'набор', 'размах', 'СКО', 'среднее']].copy()
    show['набор'] = show['набор'].map(short_set)
    print(f"\nСводка по графику «{GRAPH}»:")
    print(show.to_string(index=False,
                         formatters={'размах': '{:.3e}'.format,
                                     'СКО': '{:.3e}'.format,
                                     'среднее': '{:.3e}'.format}))


def make_plot(df):
    """Параметры экспериментов по дням: X — день, Y — параметр, точка — запись.

    Дни идут хронологически; точки одного дня разнесены по горизонтали, чтобы
    не сливаться, когда экспериментов в день много.
    """
    part = df[df['график'] == GRAPH]
    if part.empty:
        return

    days = sorted(part['дата'].unique(), key=day_sort_key)
    by_day = {}
    for day in days:
        sub = part[part['дата'] == day]
        order = sorted(range(len(sub)),
                       key=lambda i: natural_key(sub['набор'].iloc[i]))
        by_day[day] = sub.iloc[order]

    spread = 0.7                 # ширина полосы точек внутри дня
    positions = {}
    for i, day in enumerate(days):
        count = len(by_day[day])
        offsets = (np.zeros(1) if count == 1
                   else np.linspace(-spread / 2, spread / 2, count))
        for k, offset in enumerate(offsets):
            positions[(day, k)] = i + offset

    # Чем больше экспериментов в самом полном дне, тем мельче маркеры.
    max_count = max(len(sub) for sub in by_day.values())
    marker_size = min(50.0, max(16.0, 500.0 / max_count))

    cmap = plt.get_cmap('tab10' if len(days) <= 10 else 'tab20')
    day_colors = {day: cmap(i % cmap.N) for i, day in enumerate(days)}
    annotate = VALUE_LABELS and len(part) <= 12

    fig, axes = plt.subplots(len(METRICS), 1, squeeze=False, sharex=True,
                             figsize=(max(9.0, 1.5 * len(days)),
                                      3.0 * len(METRICS)))
    axes = axes[:, 0]
    for ax, metric in zip(axes, METRICS):
        for day in days:
            sub = by_day[day]
            x = np.array([positions[(day, k)] for k in range(len(sub))])
            y = sub[metric].to_numpy(float)
            ax.scatter(x, y, s=marker_size, color=day_colors[day], alpha=0.9,
                       edgecolors='white', linewidths=0.8, zorder=3)
            if annotate:
                for xi, yi in zip(x, y):
                    ax.annotate(f"{yi:.2e}", (xi, yi), xytext=(0, 7),
                                textcoords='offset points', ha='center',
                                fontsize=7)
        ax.margins(y=0.12)          # воздух над подписями значений
        if LOG_SCALE and (part[metric].to_numpy(float) > 0).all():
            ax.set_yscale('log')
        ax.set_ylabel(f"{metric}, м^-2")
        ax.grid(True, axis='y', alpha=0.3)

    axes[0].set_title(f"{GRAPH}: дней {len(days)}, экспериментов {len(part)}")

    dates = {day: day_date(day) for day in days}
    known = [moment for moment in dates.values() if moment is not None]
    same_year = len(known) == len(days) and len({moment.year for moment in known}) == 1
    tick_labels = []
    for day in days:
        moment = dates[day]
        if moment is None:
            tick_labels.append(day)
        elif same_year:
            tick_labels.append(f"{moment.day:02d}.{moment.month:02d}")
        else:
            tick_labels.append(moment.strftime('%d.%m.%Y'))
    rotate = len(days) > 4
    axes[-1].set_xlim(-0.6, len(days) - 0.4)
    axes[-1].set_xticks(range(len(days)))
    axes[-1].set_xticklabels(tick_labels, rotation=30 if rotate else 0,
                             ha='right' if rotate else 'center')

    fig.tight_layout()
    if SAVE_PNG:
        fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
        print(f"Сохранено: {OUT_PNG}")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def main():
    roots = [Path(arg) for arg in sys.argv[1:]] or DATA_ROOTS
    print("Папки с результатами:")
    for root in roots:
        print(f"  {root}")

    df = collect(roots)
    if df.empty:
        print(f"\nНе найдено файлов {STATS_FILE}. Сначала отработайте наборы "
              f"через Perst_quadrature.py.")
        return

    print(f"\nНаборов: {len(df[['дата', 'набор']].drop_duplicates())}, "
          f"дней: {df['дата'].nunique()}, строк: {len(df)}")

    if SAVE_CSV:
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig',
                  float_format='%.6e')
        print(f"Сохранено: {OUT_CSV}")

    print_summary(df)
    make_plot(df)


if __name__ == "__main__":
    main()
