import os
import glob
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample, correlate, correlation_lags
from scipy.interpolate import interp1d
import seaborn as sns

def process_signal(signal, target_length=None):
    if np.isnan(signal).any():
        nan_idx = np.isnan(signal)
        valid_idx = ~nan_idx
        if valid_idx.any():
            x = np.arange(len(signal))
            f = interp1d(x[valid_idx], signal[valid_idx], bounds_error=False, fill_value="extrapolate")
            signal = f(x)
        else:
            signal = np.zeros_like(signal)
            
    signal = signal - np.mean(signal)
    
    if target_length is not None and len(signal) != target_length:
        signal = resample(signal, target_length)
        
    return signal

def align_signals(sig1, sig2):
    corr = correlate(sig1, sig2, mode='full')
    lags = correlation_lags(len(sig1), len(sig2), mode='full')
    best_lag = lags[np.argmax(np.abs(corr))]
    
    if best_lag > 0:
        sig1_aligned = sig1[best_lag:]
        sig2_aligned = sig2[:-best_lag]
    elif best_lag < 0:
        sig1_aligned = sig1[:best_lag]
        sig2_aligned = sig2[-best_lag:]
    else:
        sig1_aligned = sig1
        sig2_aligned = sig2
        
    min_len = min(len(sig1_aligned), len(sig2_aligned))
    return sig1_aligned[:min_len], sig2_aligned[:min_len]

def calculate_pearson_corr(sig1, sig2):
    sig1_aligned, sig2_aligned = align_signals(sig1, sig2)
    
    std1, std2 = np.std(sig1_aligned), np.std(sig2_aligned)
    if std1 == 0 or std2 == 0:
        return 0.0
        
    corr_matrix = np.corrcoef(sig1_aligned, sig2_aligned)
    return corr_matrix[0, 1]

def process_charisdb(data_path):
    print("--- Zpracování CharisDB ---")
    records = glob.glob(os.path.join(data_path, '*.dat'))
    
    target_fs = 50.0 
    target_length = int(target_fs * 3600)
    
    patient_data = {}
    
    for record_file in sorted(records):
        record_name = record_file.replace('.dat', '')
        base_name = os.path.basename(record_name)
        try:
            record = wfdb.rdrecord(record_name)
            
            signals = {'ECG': None, 'ABP': None, 'ICP': None}
            for i, name in enumerate(record.sig_name):
                for sig_type in signals.keys():
                    if sig_type in name.upper():
                        signals[sig_type] = record.p_signal[:, i]
                        break
            
            if any(v is None for v in signals.values()):
                print(f"Pacient: {base_name} | CHYBA: Chybí některé požadované kanály (EKG, ABP, ICP).")
                continue
                
            fs = record.fs
            max_samples = int(fs * 3600)
            
            processed_signals = {}
            for sig_type, sig in signals.items():
                sig_1h = sig[:max_samples] if len(sig) > max_samples else sig
                processed_signals[sig_type] = process_signal(sig_1h, target_length=target_length)
                
            patient_data[base_name] = processed_signals
            print(f"Pacient: {base_name} | Data úspěšně předzpracována.")
            
        except Exception as e:
            print(f"Pacient: {base_name} | NEOČEKÁVANÁ CHYBA: {e}")
            
    return patient_data

def analyze_correlations(patient_data):
    print("\n--- Analýza korelací ---")
    
    intra_patient_corr = {}
    for patient, signals in patient_data.items():
        corr_ecg_abp = calculate_pearson_corr(signals['ECG'], signals['ABP'])
        corr_ecg_icp = calculate_pearson_corr(signals['ECG'], signals['ICP'])
        corr_abp_icp = calculate_pearson_corr(signals['ABP'], signals['ICP'])
        
        intra_patient_corr[patient] = {
            'ECG-ABP': corr_ecg_abp,
            'ECG-ICP': corr_ecg_icp,
            'ABP-ICP': corr_abp_icp
        }
        print(f"Pacient {patient}: Korelace ECG-ABP={corr_ecg_abp:.3f}, ECG-ICP={corr_ecg_icp:.3f}, ABP-ICP={corr_abp_icp:.3f}")
        
    patients = list(patient_data.keys())
    n_patients = len(patients)
    inter_patient_abp_corr = np.zeros((n_patients, n_patients))
    
    print("\nVýpočet korelační matice pacientů (ABP signály)...")
    for i in range(n_patients):
        for j in range(n_patients):
            if i == j:
                inter_patient_abp_corr[i, j] = 1.0
            elif i < j:
                corr = calculate_pearson_corr(patient_data[patients[i]]['ABP'], patient_data[patients[j]]['ABP'])
                inter_patient_abp_corr[i, j] = corr
                inter_patient_abp_corr[j, i] = corr 
                
    return intra_patient_corr, inter_patient_abp_corr, patients

def create_plots(intra_patient_corr, inter_patient_abp_corr, patients):
    if intra_patient_corr:
        first_patient = list(intra_patient_corr.keys())[0]
        data = intra_patient_corr[first_patient]
        
        plt.figure(figsize=(8, 5))
        plt.bar(data.keys(), data.values(), color=['skyblue', 'lightgreen', 'salmon'])
        plt.title(f'Míra shody (korelace) signálů u pacienta: {first_patient}')
        plt.ylabel('Pearsonův korelační koeficient')
        plt.ylim(-1, 1)
        plt.axhline(0, color='black', linewidth=0.5)
        plt.tight_layout()
        plt.savefig('intra_patient_corr.png')
        print("\nGraf shody signálů jednoho pacienta uložen jako 'intra_patient_corr.png'.")
        
    if inter_patient_abp_corr is not None:
        plt.figure(figsize=(10, 8))
        sns.heatmap(inter_patient_abp_corr, xticklabels=patients, yticklabels=patients, 
                    annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Mapa míry shody (korelace) mezi pacienty na signálu ABP')
        plt.tight_layout()
        plt.savefig('inter_patient_abp_corr.png')
        print("Mapa míry shody mezi pacienty uložena jako 'inter_patient_abp_corr.png'.")

if __name__ == "__main__":
    charis_path = "./data-charis/"
    
    patient_data = process_charisdb(charis_path)
    
    if patient_data:
        intra_corr, inter_abp_corr, patient_list = analyze_correlations(patient_data)
        create_plots(intra_corr, inter_abp_corr, patient_list)