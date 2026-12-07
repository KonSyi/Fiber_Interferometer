"""Спектры "ЗЕЛ+ИК диагност" всех наборов на одном графике.

Скрипт обходит папки с результатами обработки (DATA_ROOTS), сам находит в них
подпапки наборов с файлом 14_spectrum_zel_ik_diagnost.txt и рисует эти спектры
одной фигурой. Новые наборы, которые появятся в этих папках, попадут на график
автоматически — достаточно запустить скрипт ещё раз.

Запуск:  python plot_spectra.py
"""

import re
from pathlib import Path

import numpy as np

SHOW_FIGURES = True          # True — открыть окно с графиком, False — не открывать
SAVE_PNG = True             # True — дополнительно сохранить картинку в OUT_PNG

import matplotlib

matplotlib.use("TkAgg" if SHOW_FIGURES else "Agg")
import matplotlib.pyplot as plt

# Папки с результатами обработки: внутри каждой — подпапки наборов.
# Можно перечислить несколько папок — спектры со всех попадут на один график.
DATA_ROOTS = [
    Path(r"F:\HARNESS\Data\Processed_Data\Новая папка (3)"),
    # старые наборы 04.12.2026 (подпапки "1-ый", "2-ой", ...):
    # Path(r"F:\HARNESS\Data\04_12_2026"),
]
SPECTRUM_FILE = "14_spectrum_zel_ik_diagnost.txt"   # какой спектр рисовать
OUT_PNG = Path(__file__).resolve().parent / "zel_ik_spectra.png"

# Наборы, которые не нужно рисовать: добавьте имя папки набора (как в легенде).
SKIP_SETS = [
    # "3_12_sborka_1_00000",
    # "3_12_sborka_2_00000",
    # "3_12_sborka_3_00000",
    # "3_12_sborka_4_00000",
    # "3_12_sborka_5_00000",
    # "3_12_sborka_6_00000",
    # "3_12_sborka_7_00000",
    # "3_12_sborka_8_00000",
    "4_12_sborka_1_00000",
    "4_12_sborka_2_00000",
    "4_12_sborka_3_00000",
    "4_12_sborka_4_00000",
    "4_12_sborka_5_00000",
    "4_12_sborka_6_00000",
    "4_12_sborka_7_00000",
    "4_12_sborka_8_00000",
    "4_12_sborka_9_00000",
    "4_12_sborka_10_00000",
    "4_12_sborka_11_00000",
    "4_12_sborka_12_00000",
    "4_12_sborka_13_00000",
    "4_12_sborka_14_00000",
    "4_12_sborka_15_00000",
    "4_12_sborka_16_00000",
    "4_12_sborka_17_00000",
    "4_12_sborka_18_00000",
    "4_12_sborka_19_00000",
    "4_12_sborka_20_00000",
]


def natural_key(text):
    """Сортировка "sborka_2" раньше "sborka_10"."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)]


def find_spectra():
    """Все файлы SPECTRUM_FILE из подпапок наборов, по порядку номеров наборов."""
    found = []
    for root in DATA_ROOTS:
        if not root.is_dir():
            print(f"  нет папки: {root}")
            continue
        found.extend(root.glob(f"*/{SPECTRUM_FILE}"))
    found = [p for p in dict.fromkeys(found) if p.parent.name not in SKIP_SETS]
    found.sort(key=lambda p: natural_key(p.parent.name))
    return found


def main():
    paths = find_spectra()
    if not paths:
        print(f"Не найдено файлов {SPECTRUM_FILE} в папках:")
        for root in DATA_ROOTS:
            print(f"  {root}")
        return

    # Цвета: до 10 наборов — tab10, больше — tab20.
    cmap = plt.get_cmap("tab10" if len(paths) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(13, 8))
    drawn = 0
    for i, path in enumerate(paths):
        data = np.loadtxt(path, skiprows=1)     # 1-я строка — заголовок
        if data.ndim != 2 or data.shape[1] < 2:
            print(f"  пропущено (ожидаются 2 колонки): {path}")
            continue
        set_name = path.parent.name
        if drawn == 0:
            print("Наборы на графике:")
        print(f"  {set_name}")
        ax.plot(data[:, 0], data[:, 1],
                color=cmap(i % cmap.N),
                linewidth=1.5,
                label=set_name.removesuffix("_00000"))
        drawn += 1

    if not drawn:
        print("Не удалось прочитать ни один спектр.")
        plt.close(fig)
        return

    ax.set_title(f"Спектры ЗЕЛ+ИК диагност: {drawn} наборов", fontsize=14)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитуда, дБ")     # SPECTRUM_DB = True в Perst_quadrature.py
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, title="набор")
    fig.tight_layout()

    if SAVE_PNG:
        fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
        print(f"Сохранено: {OUT_PNG}")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
