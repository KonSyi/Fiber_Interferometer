"""Квадратурная обработка данных интерферометра: все наборы из указанной папки.

Скрипт сам находит в папке данных (DEFAULT_DATA_DIR или PERST_DATA_DIR) все
наборы из четырёх каналов осциллографа C1..C4 ("сборки"), для каждого набора
считает фазу и линейную плотность плазмы и строит 16 графиков:

    C1 — ЗЕЛ диагност      C2 — ЗЕЛ короткий
    C3 — ИК  диагност      C4 — ИК  короткий

Результаты каждого набора складываются в свою подпапку <SAVE_ROOT>/<набор>/, так
что наборы не перезаписывают файлы друг друга. Рядом с PNG сохраняются точки
спектров в .txt (частота, амплитуда).

Частота дискретизации не задаётся константой: она определяется по оси времени из
CSV (первый столбец, время в секундах). 0.5 ГГц — только резерв, если шаг по
времени определить не удалось.

Что перенесено из версии "для Тимофея" (G:\\Тимофею\\Perst_quadrature.py)
и относится к отрисовке спектров:
  * spectr() возвращает амплитуду в дБ (10*lg|X|), диапазон до SPECTRUM_FMAX;
  * add_peak_freq() — вертикальная линия, точка и подпись пиковой частоты
    на каждом спектре (DC из поиска исключается);
  * Saver.spectrum() — выгрузка точек спектра в .txt рядом с PNG.

Переменные окружения:
  PERST_DATA_DIR — папка с CSV (по умолчанию DEFAULT_DATA_DIR);
  PERST_NPY_DIR  — где держать кэш .npy (по умолчанию папка с CSV);
  PERST_SAVE_DIR — куда сохранять PNG/TXT (иначе один диалог выбора папки);
  PERST_WORKERS  — число потоков расчёта и слива CSV -> .npy
                   (по умолчанию min(4, cpu_count));
  PERST_MERGE    — auto | on | off: когда пересобирать .npy из CSV
                   (auto — если .npy нет или он старее CSV; по умолчанию auto);
  PERST_DATASETS — подмножество наборов через запятую, например "sborka_1,sborka_2".

Запуск:  python Perst_quadrature.py
"""

import gc
import os
import re
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib

SHOW_FIGURES = False                 # True — открыть окна в конце, False — только сохранить
matplotlib.use("TkAgg" if SHOW_FIGURES else "Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.signal import butter, sosfiltfilt
from scipy import constants as const
from scipy.fft import next_fast_len, rfft, rfftfreq

wavelength_ik = 1550.12e-9
wavelength_zel = 532.00e-9
DEFAULT_SAMPLE_RATE = 0.5e9  # резерв; рабочее значение берётся из оси времени
sample_rait = DEFAULT_SAMPLE_RATE
lowcut = 39.9e6 #Для ИК
highcut = 40.1e6 #Для ИК
generator_freq = 40e6 #Для ИК
generator_freq_2 = 100e6 #Для зелёного
win_len = 1e-3
lowcut_2 = 99.9e6 #Для зелёного
highcut_2 = 100.1e6 #Для зелёного

# ---------- Где лежат исходники и куда пишем результаты ----------
# Папка, все наборы которой обрабатываются (можно переопределить PERST_DATA_DIR).
DEFAULT_DATA_DIR = r"E:\ZIZIPHUS\Data\Raw\05_12_2026"
# Кэш CSV -> .npy: по умолчанию кладём рядом с исходными CSV, в папку данных
# (можно переопределить PERST_NPY_DIR).

# ---------- Параметры обработки ----------
TRIM = 50_000                # сколько отсчётов отрезать с каждого края (int(5e4))
PLOT_POINTS = 100_000        # сколько точек оставлять на графике после прореживания
CSV_SKIPROWS = 5             # первые 5 строк CSV — паспорт осциллографа и "Time,Ampl"
CSV_USECOLS = [0, 1]         # время (или частота у SpecAn) + амплитуда

MAX_WORKERS = int(os.environ.get("PERST_WORKERS", min(4, os.cpu_count() or 1)))

# ---------- Спектры (перенесено из версии "для Тимофея") ----------
SPECTRUM_DB = True           # True — амплитуда в дБ, False — нормированная 0..1
SPECTRUM_FMAX = 5000.0       # верхняя граница спектра, Гц (в старой версии было 3200)
SPECTRUM_TXT = True          # выгружать точки спектра в .txt рядом с PNG
SPECTRUM_UNIT = "дБ" if SPECTRUM_DB else "отн. ед."
SPECTRUM_YLABEL = "Амплитуда, дБ" if SPECTRUM_DB else "Нормированная амплитуда"

PROCESS_SPECAN = True        # строить спектр анализатора (SpecAn*.csv), если он есть

# ---------- Сохранение ----------
SAVE_ENABLED = True          # False = вообще не сохранять файлы
SAVE_DPI = 150

CHANNEL_FILE_RE = re.compile(r"C([1-4])(.*)\.(csv|npy)", re.IGNORECASE)
CHANNELS = (1, 2, 3, 4)      # номера каналов осциллографа


class Reading:
    def __init__(self, files_for_read, skiprows=0, usecols=None, filename='merged.npy'):
        self._files_for_read = files_for_read
        self._skiprows = skiprows
        self._usecols = usecols
        self._filename = filename

    @staticmethod
    def read_npy(filename, usecols=None):
        res = np.load(filename)
        if usecols is not None:
            return [res[:, i] for i in usecols]
        return res

    def merge_to_single_npy(self):
        all_chunks = []
        for i, file in enumerate(self._files_for_read, 1):
            print(f'Объединение файла {i}/{len(self._files_for_read)}: {file}')
            df = pd.read_csv(
                file,
                header=None,
                skiprows=self._skiprows,
                engine='c',
                dtype=np.float32,
                encoding='latin1',
                encoding_errors='ignore',
                on_bad_lines='skip',
                low_memory=False,
                chunksize=250000
            )

            file_chunks = []
            if isinstance(df, pd.io.parsers.TextFileReader):
                for chunk in df:
                    if self._usecols is not None:
                        chunk = chunk.iloc[:, self._usecols]
                    file_chunks.append(chunk.to_numpy(copy=False))
                file_arr = np.concatenate(file_chunks)
            else:
                if self._usecols is not None:
                    df = df.iloc[:, self._usecols]
                file_arr = df.to_numpy(copy=False)
            all_chunks.append(file_arr)
            del file_arr, file_chunks
            gc.collect()

        full_arr = np.concatenate(all_chunks, axis=0)
        print('Объединение завершено')

        np.save(self._filename, full_arr)
        del full_arr
        gc.collect()


class Signal:
    def __init__(self, data, time = None, generator_freq=None):
        self._time = time
        self._data = data
        self._generator_freq = generator_freq

    def generate_reference(self):
        if self._generator_freq is None or self._time is None:
            raise ValueError("Нет данных времени или частоте генератора")
        n = np.arange(len(self._time), dtype=np.float64)
        return np.sin(2 * np.pi * self._generator_freq * n / sample_rait)

    @staticmethod
    def hilbert_transform(signal):
        analytic_signal = hilbert(signal)
        return np.imag(analytic_signal), np.real(analytic_signal)

    @staticmethod
    def bandpass_filter(signal, lowcut, highcut, fs = sample_rait):
        sos = butter(3, [lowcut / (fs * 0.5), highcut / (fs * 0.5)],
                     btype='bandpass', output='sos')
        return sosfiltfilt(sos, signal)

    @staticmethod
    def butter_lowpass_filter(data, cutoff, fs=sample_rait, order=5):
        sos = butter(order, cutoff / (0.5 * fs), btype='low', analog=False, output='sos')
        return sosfiltfilt(sos, data)

    def process_signal(self, lowcut, highcut, sample_rait = sample_rait):
        generator_signal = self.generate_reference()
        filtred_data = self.bandpass_filter(self._data, lowcut, highcut, sample_rait)

        hilbert_transform, amplitude_envelope = self.hilbert_transform(generator_signal)

        min_len = min(len(filtred_data), len(hilbert_transform), len(amplitude_envelope))

        qwadrature_Ix = -filtred_data[:min_len] * hilbert_transform[:min_len]
        qwadrature_Iy = filtred_data[:min_len] * amplitude_envelope[:min_len]

        filt_qwadrature_Ix = self.butter_lowpass_filter(qwadrature_Ix, 10e6, sample_rait, order=4)
        filt_qwadrature_Iy = self.butter_lowpass_filter(qwadrature_Iy, 10e6, sample_rait, order=4)

        return filt_qwadrature_Iy, filt_qwadrature_Ix

    @staticmethod
    def phase_unwrap_1d_2actan(input_data, phase_breack_coeff):
        signal_breacks = np.diff(input_data)
        breack_point_negativ = np.zeros_like(signal_breacks)
        breack_point_negativ = np.where(signal_breacks > phase_breack_coeff * np.pi, -1, 0)
        breack_point_negativ += np.where(signal_breacks < - phase_breack_coeff * np.pi, 1, 0)
        corr = np.cumsum(breack_point_negativ) * np.pi

        return np.hstack([input_data[0], input_data[1:] + corr])

    @staticmethod
    def phase_unwrap_1d_2atan(input_data, phase_breack_coeff):

        signal_breacks = np.diff(input_data)
        breack_point_negativ = np.zeros_like(signal_breacks)
        breack_point_negativ = np.where(signal_breacks > phase_breack_coeff * np.pi / 2, -1, 0)
        breack_point_negativ += np.where(signal_breacks < -phase_breack_coeff * np.pi / 2, 1, 0)
        corr = np.cumsum(breack_point_negativ) * np.pi / 2 * 2


        return np.hstack([input_data[0], input_data[1:] + corr])

    @staticmethod
    def phase(tan_phase):
        res = Signal.phase_unwrap_1d_2atan(np.arctan(tan_phase), 1)
        res_teor_1 = np.pi / 2  - Signal.phase_unwrap_1d_2atan(np.arctan(1 / tan_phase), 1)
        res_ac = Signal.phase_unwrap_1d_2actan(res_teor_1, 1)
        fin = (res[:min(len(res), len(res_ac))] + res_ac[:min(len(res), len(res_ac))]) / 2

        dx = fin

        return dx

    @staticmethod
    def unphase(filt_qwadrature_Iy, filt_qwadrature_Ix, len_wave, average_window=0.001, k=sample_rait, aver_neded = False, prohod=2):
        tan_phase = filt_qwadrature_Iy / filt_qwadrature_Ix
        phase = Signal.phase(tan_phase) * len_wave / (2 * np.pi) / prohod
        if aver_neded:
            return moving_average_same(phase, average_window, k)
        return phase
    @staticmethod
    def density(slave_data, slave_wave_lenth, master_data, master_wave_lenth, time, minus=True):

        plasma_denth_max = 1e19  # m^-3
        diagn_chord_length = 0.45  # meters
        full_time = 0.01  # sec
        sample_rait = 500000000  # samp/sec

        plasma_const = const.elementary_charge**2 / -4 / const.pi / const.speed_of_light**2 / const.epsilon_0 / const.electron_mass
        if minus:
            linear_plasma_density = 1 / plasma_const * (slave_data * slave_wave_lenth - master_data * master_wave_lenth) / (master_wave_lenth**2 - slave_wave_lenth**2)
        else:
            linear_plasma_density = 1 / plasma_const * (slave_data * slave_wave_lenth + master_data * master_wave_lenth) / (master_wave_lenth**2 - slave_wave_lenth**2)
        return linear_plasma_density

    @staticmethod
    def solve_quadratic(a, b, c):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)

        d = b**2 - 4*a*c
        sqrt_d = np.sqrt(np.where(d >= 0, d, np.nan))

        x1 = (-b + sqrt_d) / (2*a)
        x2 = (-b - sqrt_d) / (2*a)
        print(x1, x2)
        return x1, x2

    @staticmethod
    def density_find_coef(slave_data, slave_wave_lenth, master_data, master_wave_lenth, density, minus=True):

        plasma_denth_max = 1e19  # m^-3
        diagn_chord_length = 0.45  # meters
        full_time = 0.01  # sec
        sample_rait = 500000000  # samp/sec

        plasma_const = const.elementary_charge**2 / -4 / const.pi / const.speed_of_light**2 / const.epsilon_0 / const.electron_mass
        if minus:
            x1, x2 = Signal.solve_quadratic(
                plasma_const * density,
                master_data,
                -slave_wave_lenth**2 * density * plasma_const - slave_data * slave_wave_lenth,
            )
        else:
            x1, x2 = Signal.solve_quadratic(
                plasma_const * density,
                -master_data,
                -slave_wave_lenth**2 * density * plasma_const - slave_data * slave_wave_lenth,
            )
        return np.where(x1 > 0, x1, x2)


def moving_average_same(arr, window=0.001, k=sample_rait):
    w = int(window * k)
    if w <= 1:
        return arr.copy()
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode='constant')
    csum = np.cumsum(padded, dtype=np.float64)
    csum[w:] = csum[w:] - csum[:-w]
    return csum[w - 1:] / w


def naklon(point1, point2, data, time):
    dy = data[point2] - data[point1]
    dx = time[point2]  - time[point1]

    k = dy / dx

    graph = data[point1:point2] - k * time[point1:point2]
    return graph, time[point1:point2]


def spectr(amp, time=None, db=SPECTRUM_DB, fmax=SPECTRUM_FMAX):
    """Амплитудный спектр по полным (не прореженным) данным.

    db=True  — 10*lg|X| в дБ (как в версии "для Тимофея"), ось — "Амплитуда, дБ";
    db=False — нормировка на максимум, 0..1 (как было в этой версии).

    Вход дополняется нулями до next_fast_len: "плохая" длина ~15.9 млн отсчётов
    считалась бы на порядок дольше, а частотная сетка от этого почти не меняется.
    Аргумент time оставлен для совместимости вызовов (длина берётся из amp,
    шаг — из sample_rait).
    """
    n = next_fast_len(len(amp))
    df = sample_rait / n                      # шаг частотной сетки, Гц
    if fmax < 2.0 * df:
        # Короткая запись: разрешение FFT грубее SPECTRUM_FMAX. Показываем первые
        # бины, иначе график спектра и метка пика остаются пустыми.
        fmax = 8.0 * df
        print(f"[spectrum] короткая запись: шаг сетки {df:.0f} Гц, "
              f"диапазон спектра расширен до {fmax:.0f} Гц")
    fft_amp = rfft(amp, n=n)
    fft_freq = rfftfreq(n, 1/sample_rait)
    mask = (fft_freq > 0) & (fft_freq < fmax)
    fft_freq = fft_freq[mask]
    mag = np.abs(fft_amp[mask])
    if db:
        mag = 10.0 * np.log10(np.maximum(mag, np.finfo(np.float64).tiny))
        return mag, fft_freq
    peak = float(mag.max()) if mag.size else 0.0
    return (mag / peak if peak > 0 else mag), fft_freq


def load_column(npy_path, column):
    """Достать одну колонку из .npy (файл ~122 МБ: 2 колонки float32) без лишних копий."""
    arr = np.load(npy_path, mmap_mode="r")
    return np.ascontiguousarray(arr[:, column])


def detect_sample_rate(time):
    """Частота дискретизации по оси времени из CSV: (N-1)/(t[N-1]-t[0]).

    Средний шаг по краям записи, а не разность соседних отсчётов: время в кэше
    хранится как float32, и на длинной записи (десятки млн отсчётов) соседние
    метки различаются всего на пару единиц младшего разряда — diff дал бы шум.
    None — если по оси времени шаг определить нельзя.
    """
    t = np.asarray(time)
    if t.size < 2:
        return None
    dt = (float(t[-1]) - float(t[0])) / (t.size - 1)
    if not np.isfinite(dt) or dt <= 0:
        return None
    return 1.0 / dt


def run_channel(sig, lowcut, highcut, trim=TRIM):
    iy, ix = sig.process_signal(lowcut, highcut, sample_rait)
    phase = sig.unphase(iy, ix, len_wave=2*np.pi, aver_neded=False,
                        k=sample_rait, prohod=1)
    return phase[trim:-trim]


def compute_channels(specs, max_workers=MAX_WORKERS):
    """specs: [(имя, Signal, lowcut, highcut), ...] — расчёт каналов в потоках."""
    max_workers = max(1, min(max_workers, len(specs)))
    t0 = perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers,
                            thread_name_prefix="channel") as pool:
        futures = {pool.submit(run_channel, sig, lo, hi): name
                   for name, sig, lo, hi in specs}
        results = {}
        for fut in as_completed(futures):
            name = futures[fut]
            results[name] = fut.result()
            print(f"  канал готов: {name:<14} {perf_counter() - t0:5.1f} с")
    print(f"Расчёт {len(results)} каналов в {max_workers} потоках: "
          f"{perf_counter() - t0:.1f} с")
    return results


# --------------------------------------------------------------------------
# Поиск наборов C1..C4 в папке и кэш CSV -> .npy
# --------------------------------------------------------------------------
def _natural_key(text):
    """Сортировка "sborka_2" раньше "sborka_10"."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", text)]


def find_datasets(data_dir):
    """Все наборы из папки: {суффикс: {канал: {"csv": Path, "npy": Path}}}.

    Суффикс — это имя после номера канала: у C3_3_12_sborka_1_00000.csv
    суффикс "_3_12_sborka_1_00000". Набор попадает в результат, если в папке
    есть файлы C1..C4 с одинаковым суффиксом (полноту проверяет main()).
    """
    datasets = {}
    for path in sorted(data_dir.iterdir()):
        if not path.is_file():
            continue
        m = CHANNEL_FILE_RE.fullmatch(path.name)
        if not m:
            continue
        channel, suffix, kind = int(m.group(1)), m.group(2), m.group(3).lower()
        if not suffix or suffix.endswith(".part"):
            continue
        datasets.setdefault(suffix, {}).setdefault(channel, {})[kind] = path
    return dict(sorted(datasets.items(), key=lambda item: _natural_key(item[0])))


def ensure_npy(csv_path, npy_path, mode="auto"):
    """Вернуть .npy с данными канала, при необходимости слив CSV.

    mode="auto" — сливать, только если .npy нет или он старее CSV;
    mode="on"   — сливать всегда (CSV обязателен);
    mode="off"  — никогда не сливать (нужен готовый .npy).
    """
    have_npy = npy_path.exists()
    if mode == "off":
        if not have_npy:
            raise FileNotFoundError(
                f"PERST_MERGE=off, но нет готового файла: {npy_path}")
        return npy_path

    if csv_path is None:
        if have_npy:
            return npy_path
        raise FileNotFoundError(f"Нет ни CSV, ни .npy для {npy_path.name}")

    stale = have_npy and csv_path.stat().st_mtime > npy_path.stat().st_mtime
    if have_npy and mode == "auto" and not stale:
        return npy_path

    if mode == "auto" and have_npy:
        print(f"  {csv_path.name} новее кэша — пересобираю .npy")
    # Пишем во временный файл: прерванное слияние не оставит битый кэш.
    tmp_path = npy_path.with_name(npy_path.stem + ".part.npy")
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    Reading(files_for_read=[str(csv_path)], usecols=CSV_USECOLS,
            skiprows=CSV_SKIPROWS, filename=str(tmp_path)).merge_to_single_npy()
    os.replace(tmp_path, npy_path)
    return npy_path


# --------------------------------------------------------------------------
# Помощники для графиков
# --------------------------------------------------------------------------
def dec(x, y, max_points=PLOT_POINTS):
    """Прореживание ТОЛЬКО для отрисовки: 15.9 млн точек на PNG неразличимы."""
    step = max(1, len(x) // max_points)
    return np.asarray(x)[::step], np.asarray(y)[::step]


class Saver:
    """Сохранение результатов одного набора в свою папку."""

    def __init__(self, out_dir, enabled=SAVE_ENABLED, dpi=SAVE_DPI):
        self.dir = Path(out_dir)
        self.enabled = enabled
        self.dpi = dpi
        self.count = 0
        self.density_rows = []       # (файл PNG, параметры плотности)
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def finish(self, fig, name):
        """Сохранить фигуру и сразу закрыть: не копим 16 фигур в памяти."""
        if self.enabled:
            stats = getattr(fig, "_density_stats", None)
            if stats is not None:
                self.density_rows.append((name, stats))
            path = self.dir / name
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            self.count += 1
            print(f"  сохранено: {name}")
        if not SHOW_FIGURES:
            plt.close(fig)

    def spectrum(self, name, freqs, amps):
        """Сохранить точки спектра (частота, амплитуда) в .txt."""
        if not (self.enabled and SPECTRUM_TXT):
            return
        path = self.dir / name
        np.savetxt(path, np.column_stack([freqs, amps]),
                   fmt="%.9e", delimiter="\t",
                   header="frequency_Hz\tamplitude", comments="")
        self.count += 1
        print(f"  сохранено: {name} ({len(freqs)} точек)")

    def write_density_stats(self, sample_rate, samples):
        """Таблица параметров всех плотностей набора -> density_stats.txt.

        Формат: пять строк шапки (последняя — названия колонок), далее по
        строке на график. Колонки разделены табуляцией — файл читается и
        глазами, и через np.loadtxt(..., delimiter='\\t', dtype=str,
        encoding='utf-8-sig') : строки с '#' numpy пропускает как комментарии.
        Кодировка UTF-8 с BOM, чтобы кириллица не портилась при открытии
        в Excel.
        """
        if not (self.enabled and self.density_rows):
            return None
        path = self.dir / "density_stats.txt"
        lines = [
            "# Параметры плотности плазмы",
            f"# набор: {self.dir.name}",
            f"# sample_rait: {sample_rate:.6g} Гц",
            f"# отсчётов (после TRIM): {samples}",
            "# файл\tграфик\tразмах (max−min), м^-2\tСКО, м^-2\t"
            "среднее, м^-2\tmax, м^-2\tmin, м^-2",
        ]
        for name, s in self.density_rows:
            lines.append("\t".join([
                name, s['label'],
                f"{s['span']:.6e}", f"{s['std']:.6e}", f"{s['mean']:.6e}",
                f"{s['max']:.6e}", f"{s['min']:.6e}",
            ]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        self.count += 1
        print(f"  сохранено: {path.name} ({len(self.density_rows)} строк)")
        return path


def add_peak_freq(freqs, amps, exclude_dc=True, unit=SPECTRUM_UNIT):
    """Отмечает на текущем графике пиковую частоту (по умолчанию без DC)."""
    freqs = np.asarray(freqs, dtype=float)
    amps = np.asarray(amps, dtype=float)
    valid = np.isfinite(freqs) & np.isfinite(amps)
    if not valid.any():
        return None
    mask = (valid & (freqs > 0)) if exclude_dc else valid
    if not mask.any():
        mask = valid
    idx = int(np.argmax(np.where(mask, amps, -np.inf)))
    f_peak = float(freqs[idx])
    a_peak = float(amps[idx])

    # Диагностика: если глобальный max на DC
    g_idx = int(np.argmax(np.where(valid, amps, -np.inf)))
    if abs(float(freqs[g_idx])) < 1e-12:
        print(f"[spectrum] Глобальный максимум при f≈0 (DC): A={amps[g_idx]:.3e}")

    ax = plt.gca()
    ax.axvline(f_peak, color='red', linestyle='--', linewidth=1.2, alpha=0.85,
               label=f'Пиковая частота: {f_peak:.3e} Гц')
    ax.plot([f_peak], [a_peak], 'ro', markersize=8, zorder=5)
    # Пик обычно у верхней границы (максимум спектра) — подпись уводим вниз,
    # внутрь осей, и выбираем сторону по положению пика, чтобы не задевать заголовок.
    xmin, xmax = ax.get_xlim()
    to_right = f_peak < xmin + 0.65 * (xmax - xmin)
    ax.annotate(f'f_пик = {f_peak:.3e} Гц\nA = {a_peak:.3e} {unit}',
                xy=(f_peak, a_peak),
                xytext=(15 if to_right else -15, -45),
                textcoords='offset points',
                ha='left' if to_right else 'right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.85),
                arrowprops=dict(arrowstyle='->', color='red'))
    ax.legend(loc='best', fontsize=8)
    print(f"[spectrum] Пиковая частота={f_peak:.3e} Гц, "
          f"амплитуда={a_peak:.3e} {unit}")
    return f_peak, a_peak


def add_density_stats(values, label, unit="м⁻²"):
    """Параметры плотности на текущем графике: размах, СКО, среднее, max/min.

    values — тот же массив, что нарисован на графике (не прореженный), поэтому
    линии max/min совпадают с кривой. Добавляет подпись с параметрами, полосу
    ±СКО и горизонтальные линии среднего, максимума и минимума.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    mean = float(v.mean())
    std = float(v.std())
    vmin = float(v.min())
    vmax = float(v.max())
    span = vmax - vmin

    ax = plt.gca()
    # Полоса ±СКО под кривой, линии — над ней.
    ax.axhspan(mean - std, mean + std, color='gray', alpha=0.2, label='± СКО')
    ax.axhline(mean, color='blue', linestyle='--', linewidth=1.2, alpha=0.85,
               label=f'Среднее: {mean:.3e} {unit}')
    ax.axhline(vmax, color='black', linestyle=':', linewidth=1.1,
               label=f'Max: {vmax:.3e}')
    ax.axhline(vmin, color='green', linestyle=':', linewidth=1.1,
               label=f'Min: {vmin:.3e}')
    ax.text(0.02, 0.97,
            f'Размах (max−min): {span:.3e} {unit}\n'
            f'СКО: {std:.3e} {unit}\n'
            f'Среднее: {mean:.3e} {unit}\n'
            f'Max: {vmax:.3e}  Min: {vmin:.3e}',
            transform=ax.transAxes, ha='left', va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85,
                      edgecolor='0.6'))
    print(f"[density] {label}: размах={span:.3e} {unit}, СКО={std:.3e} {unit}, "
          f"среднее={mean:.3e} {unit}, max={vmax:.3e}, min={vmin:.3e}")
    stats = {'label': label, 'span': span, 'std': std, 'mean': mean,
             'max': vmax, 'min': vmin}
    plt.gcf()._density_stats = stats       # Saver.finish() выгрузит в таблицу
    return stats


def plot_density(x, y, label, color=None):
    """Кривая плотности (прореженная только для отрисовки) + её параметры."""
    y = np.asarray(y, dtype=np.float64)
    plt.plot(*dec(x, y), label=label, color=color)
    return add_density_stats(y, label)


def choose_save_dir():
    """Корневая папка для PNG/TXT: PERST_SAVE_DIR из окружения или диалог (Tkinter)."""
    env_dir = os.environ.get("PERST_SAVE_DIR")
    if env_dir:
        return Path(env_dir)
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    selected = filedialog.askdirectory(title="Выберите папку для сохранения")
    root.destroy()
    return Path(selected) if selected else Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Графики по одному набору
# --------------------------------------------------------------------------
def make_plots(saver, time, result_ik_1, result_ik_2, result_zel_1, result_zel_2):
    """16 графиков набора: плотности, спектры, фаза, разности каналов."""
    new_y, new_x = naklon(0, -1, result_ik_1, time)
    new_y1, new_x1 = naklon(0, -1, result_zel_1, time)

    # ---------- ИК диагност ----------
    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ИК диагност")
    plot_density(new_x, 1.8e14 * (new_y - new_y[0]) / wavelength_ik,
                 'ИК диагност', color='red')
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()
    saver.finish(fig, "01_linear_density_ik_diagnost.png")

    fft_amp_1, fftfreq_1 = spectr(1.8e14 * (new_y - new_y[0]) / wavelength_ik, new_x)
    saver.spectrum("02_spectrum_ik_diagnost.txt", fftfreq_1, fft_amp_1)

    fig = plt.figure()
    plt.title("Спектр ИК диагност")
    plt.plot(fftfreq_1, fft_amp_1, label='ИК диагност спектр', color='blue')
    plt.xlabel('Частота, Гц'); plt.grid()
    plt.ylabel(SPECTRUM_YLABEL); plt.legend()
    add_peak_freq(fftfreq_1, fft_amp_1)
    saver.finish(fig, "02_spectrum_ik_diagnost.png")

    # ---------- ЗЕЛ диагност ----------
    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ЗЕЛ диагност")
    plot_density(new_x1, 1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel,
                 'ЗЕЛ диагност', color='green')
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()
    saver.finish(fig, "03_linear_density_zel_diagnost.png")

    fft_amp_2, fftfreq_2 = spectr(1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel, new_x1)
    saver.spectrum("04_spectrum_zel_diagnost.txt", fftfreq_2, fft_amp_2)

    fig = plt.figure()
    plt.title("Спектр ЗЕЛ диагност")
    plt.plot(fftfreq_2, fft_amp_2, label='ЗЕЛ диагност спектр', color='blue')
    plt.xlabel('Частота, Гц'); plt.grid()
    plt.ylabel(SPECTRUM_YLABEL); plt.legend()
    add_peak_freq(fftfreq_2, fft_amp_2)
    saver.finish(fig, "04_spectrum_zel_diagnost.png")

    # ---------- ИК короткий ----------
    new_y_2, new_x_2 = naklon(0, -1, result_ik_2, time)
    new_y3, new_x3    = naklon(0, -1, result_zel_2, time)

    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ИК короткий")
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2")
    plot_density(new_x_2, 1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik,
                 'ИК короткий', color='red')
    plt.legend()
    saver.finish(fig, "05_linear_density_ik_short.png")

    fft_amp_3, fftfreq_3 = spectr(1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik, new_x_2)
    saver.spectrum("06_spectrum_ik_short.txt", fftfreq_3, fft_amp_3)

    fig = plt.figure()
    plt.title("Спектр ИК короткий")
    plt.plot(fftfreq_3, fft_amp_3, label='ИК кор спектр', color='blue')
    plt.xlabel('Частота, Гц'); plt.grid()
    plt.ylabel(SPECTRUM_YLABEL); plt.legend()
    add_peak_freq(fftfreq_3, fft_amp_3)
    saver.finish(fig, "06_spectrum_ik_short.png")

    # ---------- ЗЕЛ короткий ----------
    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ЗЕЛ короткий")
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2")
    plot_density(new_x3, 1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel,
                 'ЗЕЛ короткий', color='green')
    plt.legend()
    saver.finish(fig, "07_linear_density_zel_short.png")

    fft_amp_4, fftfreq_4 = spectr(1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel, new_x3)
    saver.spectrum("08_spectrum_zel_short.txt", fftfreq_4, fft_amp_4)

    fig = plt.figure()
    plt.title("Спектр ЗЕЛ кор")
    plt.plot(fftfreq_4, fft_amp_4, label='ЗЕЛ кор спектр', color='blue')
    plt.xlabel('Частота, Гц'); plt.grid()
    plt.ylabel(SPECTRUM_YLABEL); plt.legend()
    add_peak_freq(fftfreq_4, fft_amp_4)
    saver.finish(fig, "08_spectrum_zel_short.png")

    # ---------- Разность каналов (плотность) ----------
    density_ik  = 1.8e14 * (result_ik_1  - result_ik_2)  / wavelength_ik
    density_zel = 1.8e14 * (result_zel_1 - result_zel_2) / wavelength_zel

    new_y1, new_x1 = naklon(0, -1, density_ik,  time)
    new_y2, new_x2 = naklon(0, -1, density_zel, time)

    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ЗЕЛ, как разность двух каналов")
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2")
    plot_density(new_x2, new_y2 - new_y2[0], 'ЗЕЛ как разность', color='green')
    plt.legend()
    saver.finish(fig, "09_linear_density_zel_diff.png")

    fig = plt.figure(figsize=(12, 6))
    plt.title("Линейная плотность плазмы для ИК, как разность двух каналов")
    plt.xlabel('Время, с'); plt.grid()
    plt.ylabel("Электронная плоность плазмы, м^-2")
    plot_density(new_x1, new_y1 - new_y1[0], 'ИК как разность', color='red')
    plt.legend()
    saver.finish(fig, "10_linear_density_ik_diff.png")

    # ---------- Фаза всех каналов ----------
    fig = plt.figure(figsize=(12, 6))
    plt.title('Фаза всех каналов')
    plt.xlabel('Время, с'); plt.ylabel("Фаза")
    plt.plot(*dec(time, result_zel_1), color='green',  label='ЗЕЛ диагност')
    plt.plot(*dec(time, result_zel_2), color='yellow', label='ЗЕЛ короткий')
    plt.plot(*dec(time, result_ik_1),  color='red',    label='ИК диагност')
    plt.plot(*dec(time, result_ik_2),  color='orange', label='ИК короткий')
    plt.grid(); plt.legend()
    saver.finish(fig, "11_phase_all_channels.png")

    # ---------- Итоговая плотность из разницы двух каналов ----------
    density = Signal.density(result_ik_1 - result_ik_2, wavelength_ik,
                             result_zel_1 - result_zel_2, wavelength_zel,
                             time, minus=True)
    new_y, new_x = naklon(0, -1, density, time)

    fig = plt.figure(figsize=(12, 6))
    plot_density(new_x, new_y - new_y[0], 'Плотность итоговая', color='black')
    plt.grid()
    plt.title('Плотность от разницы двух каналов')
    plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
    plt.legend()
    saver.finish(fig, "12_density_from_diff.png")

    # ---------- Плотность ЗЕЛ+ИК ----------
    density_1 = Signal.density(result_ik_1, wavelength_ik, result_zel_1, wavelength_zel, time, minus=True)  # Диагност
    density_2 = Signal.density(result_ik_2, wavelength_ik, result_zel_2, wavelength_zel, time, minus=True)  # Короткий

    new_y,   new_x   = naklon(0, -1, density,   time)
    new_y_1, new_x_1 = naklon(0, -1, density_1, time)
    new_y_2, new_x_2 = naklon(0, -1, density_2, time)

    fig = plt.figure(figsize=(12, 6))
    plot_density(new_x_1, new_y_1 - new_y_1[0],
                 'Плотность ЗЕЛ+ИК диагност', color='black')
    plt.grid()
    plt.title('Плотность ЗЕЛ+ИК диагност')
    plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
    plt.legend()
    saver.finish(fig, "13_density_zel_ik_diagnost.png")

    fft_amp_5, fftfreq_5 = spectr(new_y_1 - new_y_1[0], new_x_1)
    saver.spectrum("14_spectrum_zel_ik_diagnost.txt", fftfreq_5, fft_amp_5)

    fig = plt.figure()
    plt.title("Спектр ЗЕЛ+ИК диагност")
    # ВНИМАНИЕ: в исходнике были fftfreq_3 / fft_amp_3 — здесь исправлено на *_5
    plt.plot(fftfreq_5, fft_amp_5, label='ЗЕЛ+ИК диагност спектр', color='blue')
    plt.xlabel('Частота, Гц'); plt.grid()
    plt.ylabel(SPECTRUM_YLABEL); plt.legend()
    add_peak_freq(fftfreq_5, fft_amp_5)
    saver.finish(fig, "14_spectrum_zel_ik_diagnost.png")

    fig = plt.figure(figsize=(12, 6))
    plot_density(new_x_2, new_y_2 - new_y_2[0],
                 'Плотность ЗЕЛ+ИК короткий', color='brown')
    plt.grid()
    plt.title('Плотность ЗЕЛ+ИК короткий')
    plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
    plt.legend()
    saver.finish(fig, "15_density_zel_ik_short.png")

    fig = plt.figure(figsize=(12, 6))
    plot_density(new_x, new_y - new_y[0],
                 'Разность плотностей двух каналов', color='brown')
    plt.grid()
    plt.title('Разность плотностей двух каналов')
    plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
    plt.legend()
    saver.finish(fig, "16_density_diff_two_channels.png")

    # Таблица параметров всех плотностей набора — для сравнения наборов.
    saver.write_density_stats(sample_rait, len(time))


def plot_specan(saver, suffix, csv_path):
    """Спектр анализатора (SpecAn*.csv): готовые частоты и мощность в дБм."""
    df = pd.read_csv(csv_path, header=None, skiprows=CSV_SKIPROWS,
                     usecols=CSV_USECOLS, engine='c', dtype=np.float64,
                     encoding='latin1', encoding_errors='ignore',
                     on_bad_lines='skip')
    freq = df.iloc[:, CSV_USECOLS[0]].to_numpy(dtype=float)
    power = df.iloc[:, CSV_USECOLS[1]].to_numpy(dtype=float)

    fig = plt.figure()
    plt.title(f"Спектр анализатора, набор {suffix.lstrip('_')}")
    plt.plot(*dec(freq, power), label='SpecAn', color='blue', linewidth=0.8)
    plt.xlabel('Частота, Гц')
    plt.ylabel('Мощность, дБм')
    plt.grid(); plt.legend()
    add_peak_freq(freq, power, unit='дБм')
    saver.finish(fig, "17_specan.png")


# --------------------------------------------------------------------------
# Обработка одного набора
# --------------------------------------------------------------------------
def process_dataset(suffix, channels, npy_dir, specan_csv, out_dir, merge_mode):
    """Полный цикл по набору: .npy -> 4 канала -> графики -> папка результатов."""
    global sample_rait
    sample_rait = DEFAULT_SAMPLE_RATE        # пока не определили по оси времени
    t0 = perf_counter()

    # .npy из CSV по четырём каналам — параллельно: каналы независимы, а слив
    # упирается в чтение CSV (I/O), поэтому потоки дают заметный выигрыш.
    def merge_channel(channel):
        sources = channels[channel]
        npy_path = sources.get("npy") or (npy_dir / f"C{channel}{suffix}.npy")
        started = perf_counter()
        path = ensure_npy(sources.get("csv"), npy_path, merge_mode)
        print(f"  .npy: C{channel} готов за {perf_counter() - started:.1f} с")
        return channel, path

    workers = max(1, min(MAX_WORKERS, len(CHANNELS)))
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="merge") as pool:
        npy = dict(pool.map(merge_channel, CHANNELS))

    time = load_column(npy[2], 0)         # ось времени
    c1_ik = load_column(npy[3], 1)        # диагност ИК
    c2_ik = load_column(npy[4], 1)        # кор ИК
    c1_zel = load_column(npy[1], 1)       # диагност ЗЕЛ
    c2_zel = load_column(npy[2], 1)       # кор ЗЕЛ
    print(f"  отсчётов в канале: {len(time)}")

    # Частота дискретизации — из оси времени осциллографа (первый столбец CSV).
    rate = detect_sample_rate(time)
    if rate is None:
        print(f"  sample_rait: {sample_rait:.6g} Гц — ось времени не дала шаг, "
              f"оставляю значение по умолчанию")
    else:
        sample_rait = rate
        print(f"  sample_rait: {sample_rait:.6g} Гц (по оси времени)")
        if sample_rait < 2.0 * max(highcut, highcut_2):
            raise ValueError(
                f"Частота дискретизации {sample_rait:.6g} Гц ниже Найквиста для "
                f"полос {lowcut / 1e6:.4g}–{highcut / 1e6:.4g} и "
                f"{lowcut_2 / 1e6:.4g}–{highcut_2 / 1e6:.4g} МГц — "
                f"проверьте, что ось времени в CSV в секундах"
            )

    signal_zel_1 = Signal(data=c1_zel, time=time, generator_freq=generator_freq_2)  # диагност ЗЕЛ
    signal_zel_2 = Signal(data=c2_zel, time=time, generator_freq=generator_freq_2)  # кор ЗЕЛ
    signal_ik_1 = Signal(data=c1_ik, time=time, generator_freq=generator_freq)      # диагност ИК
    signal_ik_2 = Signal(data=c2_ik, time=time, generator_freq=generator_freq)      # кор ИК

    # ---------- Расчёт каналов в потоках ----------
    results = compute_channels([
        ("ЗЕЛ диагност", signal_zel_1, lowcut_2, highcut_2),
        ("ЗЕЛ короткий", signal_zel_2, lowcut_2, highcut_2),
        ("ИК короткий", signal_ik_2, lowcut, highcut),
        ("ИК диагност", signal_ik_1, lowcut, highcut),
    ])
    result_zel_1 = results["ЗЕЛ диагност"]
    result_zel_2 = results["ЗЕЛ короткий"]
    result_ik_1 = results["ИК диагност"]
    result_ik_2 = results["ИК короткий"]

    time = time[TRIM:-TRIM]

    min_len = min(len(time), len(result_ik_1), len(result_ik_2),
                  len(result_zel_1), len(result_zel_2))
    time = time[:min_len]

    result_zel_1 = result_zel_1[:min_len]
    result_zel_2 = result_zel_2[:min_len]
    result_ik_1 = result_ik_1[:min_len]
    result_ik_2 = result_ik_2[:min_len]

    del signal_zel_1, signal_zel_2, signal_ik_1, signal_ik_2
    del c1_ik, c2_ik, c1_zel, c2_zel, results
    gc.collect()

    # ---------- Графики ----------
    t_plot = perf_counter()
    saver = Saver(out_dir)
    print(f"  графики -> {saver.dir}")
    make_plots(saver, time, result_ik_1, result_ik_2, result_zel_1, result_zel_2)
    print(f"  графики: {perf_counter() - t_plot:.1f} с")

    if PROCESS_SPECAN and specan_csv is not None:
        try:
            plot_specan(saver, suffix, specan_csv)
        except Exception:                            # SpecAn не должен ронять набор
            print("  [SpecAn] не удалось построить спектр:")
            traceback.print_exc()

    if SHOW_FIGURES:
        plt.show()

    print(f"  набор целиком: {perf_counter() - t0:.1f} с, файлов: {saver.count}")
    return saver.count


def main():
    t_start = perf_counter()

    data_dir = Path(os.environ.get("PERST_DATA_DIR", DEFAULT_DATA_DIR)).expanduser()
    # По умолчанию кэш лежит там же, где CSV: PERST_NPY_DIR переопределяет.
    npy_dir = Path(os.environ.get("PERST_NPY_DIR") or data_dir).expanduser()
    if not data_dir.is_dir():
        raise SystemExit(f"Папка с данными не найдена: {data_dir}")

    merge_mode = os.environ.get("PERST_MERGE", "auto").strip().lower()
    if merge_mode not in ("auto", "on", "off"):
        raise SystemExit("PERST_MERGE должен быть auto, on или off")

    wanted = [part.strip().lower()
              for part in os.environ.get("PERST_DATASETS", "").split(",")
              if part.strip()]

    print(f"Папка данных: {data_dir}")
    print(f"Кэш .npy:     {npy_dir}")

    datasets = find_datasets(data_dir)
    complete, incomplete = {}, []
    for suffix, channels in datasets.items():
        if all(ch in channels and (channels[ch].get("csv") or channels[ch].get("npy"))
               for ch in CHANNELS):
            complete[suffix] = channels
        else:
            incomplete.append(suffix)

    if incomplete:
        print("Пропущены неполные наборы (нет C1..C4): " + ", ".join(incomplete))

    if wanted:
        complete = {suffix: channels for suffix, channels in complete.items()
                    if any(token in suffix.lower() for token in wanted)}
        print(f"Фильтр PERST_DATASETS: {', '.join(wanted)}")

    if not complete:
        raise SystemExit(f"В папке {data_dir} не найдено ни одного полного набора C1..C4")

    print(f"Наборов к обработке: {len(complete)}")

    save_root = choose_save_dir()
    save_root.mkdir(parents=True, exist_ok=True)
    print(f"Куда сохранять: {save_root}")

    failures = []
    total_files = 0
    for number, suffix in enumerate(complete, 1):
        print(f"\n=== Набор {number}/{len(complete)}: {suffix} ===")
        out_dir = save_root / suffix.lstrip("_")
        specan_csv = data_dir / f"SpecAn{suffix}.csv"
        try:
            total_files += process_dataset(
                suffix, complete[suffix], npy_dir,
                specan_csv if (PROCESS_SPECAN and specan_csv.is_file()) else None,
                out_dir, merge_mode)
        except Exception:
            traceback.print_exc()
            failures.append(suffix)
        finally:
            plt.close("all")
            gc.collect()

    print(f"\nГотово: наборов {len(complete) - len(failures)} из {len(complete)}, "
          f"файлов {total_files}, время {perf_counter() - t_start:.1f} с")
    if failures:
        print("Ошибки в наборах: " + ", ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
