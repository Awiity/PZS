import os
import glob
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, butter, filtfilt

def bandpass_filter(data, lowcut=5.0, highcut=15.0, fs=250.0, order=1):
    nyq = 0.5 * fs
    low = lowcut
    high = highcut
    
    if high >= nyq:
        high = nyq - 0.1
    if low >= high:
        low = high / 2.0
        
    if low <= 0 or high <= 0:
        return data
        
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    y = filtfilt(b, a, data)
    return y

def detect_r_peaks(signal, fs):
    filtered_signal = bandpass_filter(signal, fs=fs)
    
    differentiated_signal = np.ediff1d(filtered_signal)
    squared_signal = differentiated_signal ** 2
    
    window_width = max(1, int(0.15 * fs)) 
    integrated_signal = np.convolve(squared_signal, np.ones(window_width)/window_width, mode='same')
    
    threshold = np.mean(integrated_signal) + 0.5 * np.std(integrated_signal)
    min_distance = max(1, int(0.3 * fs))
    
    peaks, _ = find_peaks(integrated_signal, height=threshold, distance=min_distance)
    
    if len(peaks) < (len(signal) / fs / 60) * 30: 
        p25, p75 = np.percentile(signal, [25, 75])
        iqr = p75 - p25 if (p75 - p25) > 0 else 1
        normalized_signal = (signal - np.median(signal)) / iqr
        
        peaks, _ = find_peaks(normalized_signal, height=1.5, distance=min_distance)
        
    return peaks

def calculate_hr(peaks, total_samples, fs):
    duration_minutes = (total_samples / fs) / 60.0
    return len(peaks) / duration_minutes

def process_drivedb(data_path):
    print("--- Finální výsledky pro DriveDB ---")
    records = glob.glob(os.path.join(data_path, '*.dat'))
    hr_results = {}
    
    for record_file in sorted(records):
        record_name = record_file.replace('.dat', '')
        base_name = os.path.basename(record_name)
        try:
            record = wfdb.rdrecord(record_name)
            
            ecg_idx = -1
            for i, name in enumerate(record.sig_name):
                if 'ecg' in name.lower() or 'ekg' in name.lower():
                    ecg_idx = i
                    break
                    
            if ecg_idx == -1:
                print(f"Měření: {base_name} | CHYBA: EKG kanál v souboru nenalezen.")
                continue
                
            signal = record.p_signal[:, ecg_idx]
            if np.isnan(signal).all():
                print(f"Měření: {base_name} | CHYBA: Záznam obsahuje prázdná data (NaN).")
                continue
                
            signal = np.nan_to_num(signal)
            fs = record.fs
            
            peaks = detect_r_peaks(signal, fs)
            hr = calculate_hr(peaks, len(signal), fs)
            
            hr_results[base_name] = hr
            print(f"Měření: {base_name} | Vzorkovací frekvence: {fs} Hz | Tepová frekvence: {hr:.2f} BPM")
            
        except Exception as e:
            print(f"Měření: {base_name} | NEOČEKÁVANÁ CHYBA: {e}")
            
    return hr_results

def test_nsrdb(data_path):

    print("\n--- Výsledky testování na NSRDB ---")
    
    records = glob.glob(os.path.join(data_path, '*.dat'))
    
    for record_file in sorted(records):
        record_name = record_file.replace('.dat', '')
        try:
            record = wfdb.rdrecord(record_name)
            annotation = wfdb.rdann(record_name, 'atr')
            
            ecg_idx = next((i for i, name in enumerate(record.sig_name) 
                            if 'ecg' in name.lower() or 'ekg' in name.lower()), 0)
            
            signal = np.nan_to_num(record.p_signal[:, ecg_idx])
            fs = record.fs
            
            detected_peaks = detect_r_peaks(signal, fs)
            
            true_peaks = annotation.sample
            
            tolerance = int(0.05 * fs)
            correct_detections = 0
            
            for peak in detected_peaks:
                if np.any(np.abs(true_peaks - peak) <= tolerance):
                    correct_detections += 1
                    

            sens = (correct_detections / len(true_peaks)) * 100 if len(true_peaks) > 0 else 0
            
            ppv = (correct_detections / len(detected_peaks)) * 100 if len(detected_peaks) > 0 else 0
            
            base_name = os.path.basename(record_name)
            print(f"Záznam: {base_name} | Úspěšnost (Senzitivita): {sens:.2f}% | Pozitivní predikce: {ppv:.2f}%")
            
        except Exception as e:
            pass

if __name__ == "__main__":
    hr_data = process_drivedb("./data-drive/")
    
    if hr_data:
        plt.figure(figsize=(12, 6))
        plt.bar(hr_data.keys(), hr_data.values(), color='#2CA02C')
        plt.axhline(y=60, color='blue', linestyle='--', alpha=0.5, label='Klidová hranice (60 BPM)')
        plt.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='Stresová hranice (100 BPM)')
        plt.xlabel('Měření (jízda)')
        plt.ylabel('Tepová frekvence (BPM)')
        plt.title('Tepová frekvence u jednotlivých měření z databáze DriveDB')
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig('hr_plot_final.png')
        print("\nSkvělé, graf byl úspěšně uložen jako 'hr_plot_final.png'.")
    test_nsrdb("./test-data/")