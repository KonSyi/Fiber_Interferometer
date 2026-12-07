import numpy as np
import pandas as pd
import gc
import matplotlib
SHOW_FIGURES = False                 # True — открыть окна в конце, False — только сохранить
matplotlib.use("TkAgg" if SHOW_FIGURES else "Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.signal import butter, filtfilt, sosfiltfilt
from scipy import constants as const
from scipy.fft import rfft, rfftfreq
from pathlib import Path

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
    fft_amp = rfft(amp)
    fft_freq = rfftfreq(len(time), 1/sample_rait)
    mask = (fft_freq > 0) & (fft_freq < 3200)
    fft_amp = fft_amp[mask]
    fft_freq = fft_freq[mask]
    return abs(fft_amp)/max(abs(fft_amp)), fft_freq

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

time, c1_ik = Reading.read_npy(f'C3{i}.npy', usecols=[0,1]) #диагност ИК
time, c2_ik = Reading.read_npy(f'C4{i}.npy', usecols=[0,1]) #кор ИК
time, c1_zel = Reading.read_npy(f'C1{i}.npy', usecols=[0,1]) #диагност ЗЕЛ
time, c2_zel = Reading.read_npy(f'C2{i}.npy', usecols=[0,1]) #кор ЗЕЛ

signal_zel_1 = Signal(data = c1_zel, time=time, generator_freq=generator_freq_2) #диагност ЗЕЛ
signal_zel_2 = Signal(data = c2_zel, time=time, generator_freq=generator_freq_2) #кор ЗЕЛ
signal_ik_1 = Signal(data = c1_ik, time=time, generator_freq=generator_freq) #диагност ИК
signal_ik_2 = Signal(data = c2_ik, time=time, generator_freq=generator_freq) #кор ИК

filt_qwadrature_Iy, filt_qwadrature_Ix = signal_zel_1.process_signal(lowcut=lowcut_2, highcut=highcut_2, sample_rait=sample_rait)
result_zel_1 = signal_zel_1.unphase(filt_qwadrature_Iy, filt_qwadrature_Ix, len_wave=2*np.pi, aver_neded=False, k=sample_rait, prohod=1)[int(5e4): -int(5e4)]

filt_qwadrature_Iy, filt_qwadrature_Ix = signal_zel_2.process_signal(lowcut=lowcut_2, highcut=highcut_2, sample_rait=sample_rait)
result_zel_2 = signal_zel_2.unphase(filt_qwadrature_Iy, filt_qwadrature_Ix, len_wave=2*np.pi, aver_neded=False, k=sample_rait, prohod=1)[int(5e4): -int(5e4)]

filt_qwadrature_Iy, filt_qwadrature_Ix = signal_ik_2.process_signal(lowcut=lowcut, highcut=highcut, sample_rait=sample_rait)
result_ik_2 = signal_ik_2.unphase(filt_qwadrature_Iy, filt_qwadrature_Ix, len_wave=2*np.pi, aver_neded=False, k=sample_rait, prohod=1)[int(5e4): -int(5e4)]

filt_qwadrature_Iy, filt_qwadrature_Ix = signal_ik_1.process_signal(lowcut=lowcut, highcut=highcut, sample_rait=sample_rait)
result_ik_1 = signal_ik_1.unphase(filt_qwadrature_Iy, filt_qwadrature_Ix, len_wave=2*np.pi, aver_neded=False, k=sample_rait, prohod=1)[int(5e4): -int(5e4)]

time = time[int(5e4): -int(5e4)]

min_len = min(len(time), len(result_ik_1), len(result_ik_2), len(result_zel_1), len(result_zel_2))
time = time[:min_len]

result_zel_1 = result_zel_1[:min_len]
result_zel_2 = result_zel_2[:min_len]
result_ik_1 = result_ik_1[:min_len]
result_ik_2 = result_ik_2[:min_len]

new_y, new_x = naklon(0, -1, result_ik_1, time)
new_y1, new_x1 = naklon(0, -1, result_zel_1, time)

from tkinter import Tk, filedialog
_r = Tk(); _r.withdraw()
SAVE_DIR = Path(filedialog.askdirectory(title="Выберите папку для сохранения"))
_r.destroy()

SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Список (figure, имя_файла) — заполняется автоматически
_figures = []

def new_fig(filename: str, **kwargs):
    """Создаёт фигуру и запоминает её имя файла для сохранения."""
    fig = plt.figure(**kwargs)
    _figures.append((fig, filename))
    return fig

SAVE_ENABLED = True                       # False = вообще не сохранять
SAVE_DPI = 150

def save_all(close=True):
    if not SAVE_ENABLED:
        return
    for fig, name in _figures:
        path = SAVE_DIR / name
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight")
        print(f"Сохранено: {path}")
        if close:
            plt.close(fig)

# ---------- ИК диагност ----------
new_fig("01_linear_density_ik_diagnost.png")
plt.title("Линейная плотность плазмы для ИК диагност")
plt.plot(new_x, 1.8e14 * (new_y - new_y[0]) / wavelength_ik,
         label='ИК диагност', color='red')
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()

fft_amp_1, fftfreq_1 = spectr(1.8e14 * (new_y - new_y[0]) / wavelength_ik, new_x)

new_fig("02_spectrum_ik_diagnost.png")
plt.title("Спектр ИК диагност")
plt.plot(fftfreq_1, fft_amp_1, label='ИК диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()

# ---------- ЗЕЛ диагност ----------
new_fig("03_linear_density_zel_diagnost.png")
plt.title("Линейная плотность плазмы для ЗЕЛ диагност")
plt.plot(new_x1, 1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel,
         label='ЗЕЛ диагност', color='green')
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2"); plt.legend()

fft_amp_2, fftfreq_2 = spectr(1.8e14 * (new_y1 - new_y1[0]) / wavelength_zel, new_x1)

new_fig("04_spectrum_zel_diagnost.png")
plt.title("Спектр ЗЕЛ диагност")
plt.plot(fftfreq_2, fft_amp_2, label='ЗЕЛ диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()

# ---------- ИК короткий ----------
new_y_2, new_x_2 = naklon(0, -1, result_ik_2, time)
new_y3, new_x3    = naklon(0, -1, result_zel_2, time)

new_fig("05_linear_density_ik_short.png")
plt.title("Линейная плотность плазмы для ИК короткий")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(new_x_2, 1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik,
         label='ИК короткий', color='red')
plt.legend()

fft_amp_3, fftfreq_3 = spectr(1.8e14 * (new_y_2 - new_y_2[0]) / wavelength_ik, new_x_2)

new_fig("06_spectrum_ik_short.png")
plt.title("Спектр ИК короткий")
plt.plot(fftfreq_3, fft_amp_3, label='ИК кор спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()

# ---------- ЗЕЛ короткий ----------
new_fig("07_linear_density_zel_short.png")
plt.title("Линейная плотность плазмы для ЗЕЛ короткий")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(new_x3, 1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel,
         label='ЗЕЛ короткий', color='green')
plt.legend()

fft_amp_4, fftfreq_4 = spectr(1.8e14 * (new_y3 - new_y3[0]) / wavelength_zel, new_x3)

new_fig("08_spectrum_zel_short.png")
plt.title("Спектр ЗЕЛ кор")
plt.plot(fftfreq_4, fft_amp_4, label='ЗЕЛ кор спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()

# ---------- Разность каналов (плотность) ----------
density_ik  = 1.8e14 * (result_ik_1  - result_ik_2)  / wavelength_ik
density_zel = 1.8e14 * (result_zel_1 - result_zel_2) / wavelength_zel

new_y1, new_x1 = naklon(0, -1, density_ik,  time)
new_y2, new_x2 = naklon(0, -1, density_zel, time)

new_fig("09_linear_density_zel_diff.png")
plt.title("Линейная плотность плазмы для ЗЕЛ, как разность двух каналов")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(new_x2, new_y2 - new_y2[0], label='ЗЕЛ как разность', color='green')
plt.legend()

new_fig("10_linear_density_ik_diff.png")
plt.title("Линейная плотность плазмы для ИК, как разность двух каналов")
plt.xlabel('Время, с'); plt.grid()
plt.ylabel("Электронная плоность плазмы, м^-2")
plt.plot(new_x1, new_y1 - new_y1[0], label='ИК как разность', color='red')
plt.legend()

# ---------- Фаза всех каналов ----------
new_fig("11_phase_all_channels.png", figsize=(12, 6))
plt.title('Фаза всех каналов')
plt.xlabel('Время, с'); plt.ylabel("Фаза")
plt.plot(time, result_zel_1, color='green',  label='ЗЕЛ диагност')
plt.plot(time, result_zel_2, color='yellow', label='ЗЕЛ короткий')
plt.plot(time, result_ik_1,  color='red',    label='ИК диагност')
plt.plot(time, result_ik_2,  color='orange', label='ИК короткий')
plt.grid(); plt.legend()

# ---------- Итоговая плотность из разницы двух каналов ----------
density = Signal.density(result_ik_1 - result_ik_2, wavelength_ik,
                         result_zel_1 - result_zel_2, wavelength_zel,
                         time, minus=True)
new_y, new_x = naklon(0, -1, density, time)

new_fig("12_density_from_diff.png", figsize=(12, 6))
plt.plot(new_x, new_y - new_y[0], label='Плотность итоговая', color='black')
plt.grid()
plt.title('Плотность от разницы двух каналов')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()

# ---------- Плотность ЗЕЛ+ИК ----------
density_1 = Signal.density(result_ik_1, wavelength_ik, result_zel_1, wavelength_zel, time, minus=True)  # Диагност
density_2 = Signal.density(result_ik_2, wavelength_ik, result_zel_2, wavelength_zel, time, minus=True)  # Короткий

new_y,   new_x   = naklon(0, -1, density,   time)
new_y_1, new_x_1 = naklon(0, -1, density_1, time)
new_y_2, new_x_2 = naklon(0, -1, density_2, time)

new_fig("13_density_zel_ik_diagnost.png", figsize=(12, 6))
plt.plot(new_x_1, new_y_1 - new_y_1[0], label='Плотность ЗЕЛ+ИК диагност', color='black')
plt.grid()
plt.title('Плотность ЗЕЛ+ИК диагност')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()

fft_amp_5, fftfreq_5 = spectr(new_y_1 - new_y_1[0], new_x_1)

new_fig("14_spectrum_zel_ik_diagnost.png")
plt.title("Спектр ЗЕЛ+ИК диагност")
# ВНИМАНИЕ: в исходнике были fftfreq_3 / fft_amp_3 — здесь исправлено на *_5
plt.plot(fftfreq_5, fft_amp_5, label='ЗЕЛ+ИК диагност спектр', color='blue')
plt.xlabel('Частота, Гц'); plt.grid()
plt.ylabel("Нормированная амплитуда"); plt.legend()

new_fig("15_density_zel_ik_short.png", figsize=(12, 6))
plt.plot(new_x_2, new_y_2 - new_y_2[0], label='Плотность ЗЕЛ+ИК короткий', color='brown')
plt.grid()
plt.title('Плотность ЗЕЛ+ИК короткий')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()

new_fig("16_density_diff_two_channels.png", figsize=(12, 6))
plt.plot(new_x, new_y - new_y[0], label='Разность плотностей двух каналов', color='brown')
plt.grid()
plt.title('Разность плотностей двух каналов')
plt.xlabel('Время,с'); plt.ylabel('Электронная плоность плазмы, м^-2')
plt.legend()

# ---------- Сохраняем все PNG перед показом ----------
save_all(close=not SHOW_FIGURES)

if SHOW_FIGURES:
    plt.show()