"""Perst_quadrature.py — квадратурная обработка сигналов волоконного интерферометра.

Каналы считаются параллельно в ThreadPoolExecutor (по потоку на канал);
внутри потоков только numpy/scipy, поэтому потоки безопасны.
Из Perst_quadrature_parallel.py перенесены:
  * параллельный расчёт 4 каналов (run_channel / compute_channels);
  * графики строятся по прореженным данным (dec, PLOT_POINTS), расчёты — по полным;
  * каждая фигура сохраняется сразу и закрывается (finish) — экономия памяти;
  * спектры (spectr) дополняются нулями до next_fast_len — быстрый FFT;
  * исходные массивы каналов освобождаются до построения графиков.

Запуск: python Perst_quadrature.py
Необязательные переменные окружения:
  PERST_WORKERS  — число потоков (по умолчанию min(4, cpu_count));
  PERST_SAVE_DIR — папка для PNG (без диалога).
"""

import gc
import os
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
sample_rait = 2.5e9
lowcut = 39.9e6 #Для ИК
highcut = 40.1e6 #Для ИК
generator_freq = 40e6 #Для ИК
generator_freq_2 = 100e6 #Для зелёного
win_len = 1e-3
lowcut_2 = 99.9e6 #Для зелёного
highcut_2 = 100.1e6 #Для зелёного

PLOT_POINTS = 100_000        # точек на кривой после прореживания (только для отрисовки)

# Расчёт каналов: поток на канал, но не больше числа логических ядер.
MAX_WORKERS = int(os.environ.get("PERST_WORKERS", min(4, os.cpu_count() or 1)))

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
                    
def spectr(amp, time):
    # Длина после обрезки ~15.9 млн = 3 * 5 300 003 — «плохая» для FFT: scipy.fft
    # (DUCC) тратит на неё ~2.6 с вместо ~0.4 с. Дополняем нулями до next_fast_len;
    # на нормированном спектре в диапазоне до 3200 Гц это визуально не видно.
    n = next_fast_len(len(amp))
    fft_amp = rfft(amp, n=n)
    fft_freq = rfftfreq(n, 1/sample_rait)
    mask = (fft_freq > 0) & (fft_freq < 3200)
    fft_amp = fft_amp[mask]
    fft_freq = fft_freq[mask]
    return abs(fft_amp)/max(abs(fft_amp)), fft_freq

def load_column(npy_path, column):
    """Достать одну колонку из .npy (файл ~122 МБ: 2 колонки float32) без лишних копий."""
    arr = np.load(npy_path, mmap_mode="r")
    return np.ascontiguousarray(arr[:, column])

def run_channel(sig, lowcut, highcut):
    """Полный расчёт одного канала: фильтры -> квадратуры -> фаза.

    Вызывается из пула потоков, поэтому внутри только numpy/scipy:
    никаких plt/tkinter/глобальных кэшей.
    """
    iy, ix = sig.process_signal(lowcut, highcut, sample_rait)
    phase = sig.unphase(iy, ix, len_wave=2*np.pi, aver_neded=False,
                        k=sample_rait, prohod=1)
    return phase[int(5e4): -int(5e4)]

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

i = '_3_12_sborka_1_00000'

files1 = [rf"F:\HARNESS\Data\03_12_2026\C1{i}.csv"]

files2 = [rf'F:\HARNESS\Data\03_12_2026\C2{i}.csv']

files3 = [rf'F:\HARNESS\Data\03_12_2026\C3{i}.csv']

files4 = [rf'F:\HARNESS\Data\03_12_2026\C4{i}.csv']

reader_1 = Reading(files_for_read= files1, usecols=[0,1], skiprows=5, filename=f'C1{i}.npy')
reader_2 = Reading(files_for_read=files2, usecols=[0,1], skiprows=5, filename=f'C2{i}.npy')
reader_3 = Reading(files_for_read=files3, usecols=[0,1], skiprows=5, filename=f'C3{i}.npy')
reader_4 = Reading(files_for_read=files4, usecols=[0,1], skiprows=5, filename=f'C4{i}.npy')

if 0:
    reader_1.merge_to_single_npy()
    reader_2.merge_to_single_npy()
    reader_3.merge_to_single_npy()
    reader_4.merge_to_single_npy()

time = load_column(f'C2{i}.npy', 0) #ось времени (как и в исходнике — из последнего файла)
c1_ik = load_column(f'C3{i}.npy', 1) #диагност ИК
c2_ik = load_column(f'C4{i}.npy', 1) #кор ИК
c1_zel = load_column(f'C1{i}.npy', 1) #диагност ЗЕЛ
c2_zel = load_column(f'C2{i}.npy', 1) #кор ЗЕЛ

signal_zel_1 = Signal(data = c1_zel, time=time, generator_freq=generator_freq_2) #диагност ЗЕЛ
signal_zel_2 = Signal(data = c2_zel, time=time, generator_freq=generator_freq_2) #кор ЗЕЛ
signal_ik_1 = Signal(data = c1_ik, time=time, generator_freq=generator_freq) #диагност ИК
signal_ik_2 = Signal(data = c2_ik, time=time, generator_freq=generator_freq) #кор ИК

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

time = time[int(5e4): -int(5e4)]

min_len = min(len(time), len(result_ik_1), len(result_ik_2), len(result_zel_1), len(result_zel_2))
time = time[:min_len]

result_zel_1 = result_zel_1[:min_len]
result_zel_2 = result_zel_2[:min_len]
result_ik_1 = result_ik_1[:min_len]
result_ik_2 = result_ik_2[:min_len]

# Исходные данные каналов, объекты Signal и словарь результатов больше не нужны:
# освобождаем ~0.3-0.5 ГБ перед построением графиков.
del signal_zel_1, signal_zel_2, signal_ik_1, signal_ik_2
del c1_ik, c2_ik, c1_zel, c2_zel, results
gc.collect()

new_y, new_x = naklon(0, -1, result_ik_1, time)
new_y1, new_x1 = naklon(0, -1, result_zel_1, time)

def choose_save_dir():
    """Папка для PNG: PERST_SAVE_DIR из окружения или диалог выбора (Tkinter)."""
    env_dir = os.environ.get("PERST_SAVE_DIR")
    if env_dir:
        return Path(env_dir)
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    selected = filedialog.askdirectory(title="Выберите папку для сохранения")
    root.destroy()
    return Path(selected) if selected else Path(__file__).resolve().parent

SAVE_DIR = choose_save_dir()
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SAVE_ENABLED = True                       # False = вообще не сохранять
SAVE_DPI = 150

def dec(x, y, max_points=PLOT_POINTS):
    """Прореживание ТОЛЬКО для отрисовки.

    15.9 млн точек на PNG шириной ~1800 px неразличимы и стоят ~8 секунд
    на фигуру, поэтому на график оставляем max_points точек. Спектры и все
    расчёты при этом делаются по полным данным.
    """
    step = max(1, len(x) // max_points)
    return np.asarray(x)[::step], np.asarray(y)[::step]

def finish(fig, name):
    """Сохранить фигуру сразу и закрыть: не копим 16 фигур по 15.9 млн точек."""
    if SAVE_ENABLED:
        path = SAVE_DIR / name
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight")
        print(f"Сохранено: {path}")
    if not SHOW_FIGURES:
        plt.close(fig)

# ---------- ИК диагност ----------
fig = plt.figure()
plt.title("Линейная плотность плазмы для ИК диагност")
plt.plot(*dec(new_x, 1.8e14 * (new_y - new_y[0]) / wavelength_ik),
         label='ИК диагност', color='red')
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()
finish(fig, "01_linear_density_ik_diagnost.png")

fft_amp_1, fftfreq_1 = spectr(1.8e14 * (new_y - new_y[0]) / wavelength_ik, new_x)

fig = plt.figure()
plt.title("Спектр ИК диагност")
plt.plot(fftfreq_1, fft_amp_1, label='ИК диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()
finish(fig, "02_spectrum_ik_diagnost.png")

# ---------- ЗЕЛ диагност ----------
fig = plt.figure()
plt.title("Линейная плотность плазмы для ЗЕЛ диагност")
plt.plot(*dec(new_x1, 1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel),
         label='ЗЕЛ диагност', color='green')
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()
finish(fig, "03_linear_density_zel_diagnost.png")

fft_amp_2, fftfreq_2 = spectr(1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel, new_x1)

fig = plt.figure()
plt.title("Спектр ЗЕЛ диагност")
plt.plot(fftfreq_2, fft_amp_2, label='ЗЕЛ диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()
finish(fig, "04_spectrum_zel_diagnost.png")

# ---------- ИК короткий ----------
new_y_2, new_x_2 = naklon(0, -1, result_ik_2, time)
new_y3, new_x3    = naklon(0, -1, result_zel_2, time)

fig = plt.figure()
plt.title("Линейная плотность плазмы для ИК короткий")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(*dec(new_x_2, 1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik),
         label='ИК короткий', color='red')
plt.legend()
finish(fig, "05_linear_density_ik_short.png")

fft_amp_3, fftfreq_3 = spectr(1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik, new_x_2)

fig = plt.figure()
plt.title("Спектр ИК короткий")
plt.plot(fftfreq_3, fft_amp_3, label='ИК кор спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()
finish(fig, "06_spectrum_ik_short.png")

# ---------- ЗЕЛ короткий ----------
fig = plt.figure()
plt.title("Линейная плотность плазмы для ЗЕЛ короткий")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(*dec(new_x3, 1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel),
         label='ЗЕЛ короткий', color='green')
plt.legend()
finish(fig, "07_linear_density_zel_short.png")

fft_amp_4, fftfreq_4 = spectr(1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel, new_x3)

fig = plt.figure()
plt.title("Спектр ЗЕЛ кор")
plt.plot(fftfreq_4, fft_amp_4, label='ЗЕЛ кор спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()
finish(fig, "08_spectrum_zel_short.png")

# ---------- Разность каналов (плотность) ----------
density_ik  = 1.8e14 * (result_ik_1  - result_ik_2)  / wavelength_ik
density_zel = 1.8e14 * (result_zel_1 - result_zel_2) / wavelength_zel

new_y1, new_x1 = naklon(0, -1, density_ik,  time)
new_y2, new_x2 = naklon(0, -1, density_zel, time)

fig = plt.figure()
plt.title("Линейная плотность плазмы для ЗЕЛ, как разность двух каналов")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(*dec(new_x2, new_y2 - new_y2[0]), label='ЗЕЛ как разность', color='green')
plt.legend()
finish(fig, "09_linear_density_zel_diff.png")

fig = plt.figure()
plt.title("Линейная плотность плазмы для ИК, как разность двух каналов")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(*dec(new_x1, new_y1 - new_y1[0]), label='ИК как разность', color='red')
plt.legend()
finish(fig, "10_linear_density_ik_diff.png")

# ---------- Фаза всех каналов ----------
fig = plt.figure(figsize=(12, 6))
plt.title('Фаза всех каналов')
plt.xlabel('Время, с'); plt.ylabel("Фаза")
plt.plot(*dec(time, result_zel_1), color='green',  label='ЗЕЛ диагност')
plt.plot(*dec(time, result_zel_2), color='yellow', label='ЗЕЛ короткий')
plt.plot(*dec(time, result_ik_1),  color='red',    label='ИК диагност')
plt.plot(*dec(time, result_ik_2),  color='orange', label='ИК короткий')
plt.grid(); plt.legend()
finish(fig, "11_phase_all_channels.png")

# ---------- Итоговая плотность из разницы двух каналов ----------
density = Signal.density(result_ik_1 - result_ik_2, wavelength_ik,
                         result_zel_1 - result_zel_2, wavelength_zel,
                         time, minus=True)
new_y, new_x = naklon(0, -1, density, time)

fig = plt.figure(figsize=(12, 6))
plt.plot(*dec(new_x, new_y - new_y[0]), label='Плотность итоговая', color='black')
plt.grid()
plt.title('Плотность от разницы двух каналов')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()
finish(fig, "12_density_from_diff.png")

# ---------- Плотность ЗЕЛ+ИК ----------
density_1 = Signal.density(result_ik_1, wavelength_ik, result_zel_1, wavelength_zel, time, minus=True)  # Диагност
density_2 = Signal.density(result_ik_2, wavelength_ik, result_zel_2, wavelength_zel, time, minus=True)  # Короткий

new_y,   new_x   = naklon(0, -1, density,   time)
new_y_1, new_x_1 = naklon(0, -1, density_1, time)
new_y_2, new_x_2 = naklon(0, -1, density_2, time)

fig = plt.figure(figsize=(12, 6))
plt.plot(*dec(new_x_1, new_y_1 - new_y_1[0]),
         label='Плотность ЗЕЛ+ИК диагност', color='black')
plt.grid()
plt.title('Плотность ЗЕЛ+ИК диагност')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()
finish(fig, "13_density_zel_ik_diagnost.png")

fft_amp_5, fftfreq_5 = spectr(new_y_1 - new_y_1[0], new_x_1)

fig = plt.figure()
plt.title("Спектр ЗЕЛ+ИК диагност")
# ВНИМАНИЕ: в исходнике были fftfreq_3 / fft_amp_3 — здесь исправлено на *_5
plt.plot(fftfreq_5, fft_amp_5, label='ЗЕЛ+ИК диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()
finish(fig, "14_spectrum_zel_ik_diagnost.png")

fig = plt.figure(figsize=(12, 6))
plt.plot(*dec(new_x_2, new_y_2 - new_y_2[0]),
         label='Плотность ЗЕЛ+ИК короткий', color='brown')
plt.grid()
plt.title('Плотность ЗЕЛ+ИК короткий')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()
finish(fig, "15_density_zel_ik_short.png")

fig = plt.figure(figsize=(12, 6))
plt.plot(*dec(new_x, new_y - new_y[0]),
         label='Разность плотностей двух каналов', color='brown')
plt.grid()
plt.title('Разность плотностей двух каналов')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()
finish(fig, "16_density_diff_two_channels.png")

if SHOW_FIGURES:
    plt.show()