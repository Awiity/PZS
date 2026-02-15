import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import glob


def load_voiced_data(data_dir="./data-voice"):
    """
    Načte všechna data z adresáře. Očekává soubory .txt a .hea.
    Vrací seznam signálů, seznam vzorkovacích frekvencí a seznam diagnóz.
    """
    signals = []
    diagnoses = []
    fs_list = []
    
    hea_files = sorted(glob.glob(os.path.join(data_dir, "*.hea")))
    print(f"Nalezeno {len(hea_files)} .hea souborů.")
    
    for hea_file in hea_files:
        base_name = os.path.splitext(hea_file)[0]
        txt_file = base_name + ".txt"
        
        if not os.path.exists(txt_file):
            continue
            
        with open(hea_file, 'r') as f:
            hea_content = f.readlines()
            try:
                fs = int(hea_content[0].split()[2])
            except IndexError:
                fs = 8000 
            
            diag = "unknown"
            for line in hea_content:
                if "<diagnoses>:" in line:
                    diag = line.split("<diagnoses>:")[1].split("<")[0].strip()
                    break
        
        with open(txt_file, 'r') as f:
            sig = np.array([float(line.strip()) for line in f if line.strip()])
            
        signals.append(sig)
        diagnoses.append(diag)
        fs_list.append(fs)
        
    return signals, fs_list, diagnoses


def extract_features(signal, fs):
    features = {}
    signal = signal - np.mean(signal) 
    
    features['energy'] = np.sum(signal**2) / len(signal)
    features['zcr'] = np.sum(np.abs(np.diff(np.sign(signal)))) / (2 * len(signal))
    features['std'] = np.std(signal)
    
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, 1/fs)[:N//2]
    power_spectrum = 2.0/N * np.abs(yf[0:N//2])
    
    sum_power = np.sum(power_spectrum)
    features['spectral_centroid'] = np.sum(xf * power_spectrum) / sum_power if sum_power != 0 else 0
    features['dominant_freq'] = xf[np.argmax(power_spectrum)] if len(power_spectrum) > 0 else 0
    
    log_spectrum = np.log(np.abs(yf) + 1e-8)
    cepstrum = np.real(fft(log_spectrum))
    
    for i in range(1, 13):
        features[f'cepstrum_{i}'] = cepstrum[i] if i < len(cepstrum) else 0
        
    return list(features.values())


if __name__ == "__main__":
    print("1. Načítání dat...")
    signals, fs_list, diagnoses = load_voiced_data("./data-voice")
    
    if not signals:
        print("Chyba: Nepodařilo se načíst žádná data ze složky ./data-voice. Zkontrolujte prosím cestu k souborům.")
        exit()

    print("2. Extrakce příznaků...")
    X, y_binary, y_multi = [], [], []
    
    for sig, fs, diag in zip(signals, fs_list, diagnoses):
        feats = extract_features(sig, fs)
        X.append(feats)
        
        if diag.lower() in ['healthy', 'normal']:
            y_binary.append('normal')
            y_multi.append('normal')
        else:
            y_binary.append('pathological')
            y_multi.append(diag.lower())

    X, y_binary, y_multi = np.array(X), np.array(y_binary), np.array(y_multi)

    print("3. Klasifikace (Normal vs. Pathological)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.3, random_state=42, stratify=y_binary)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    clf_bin = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42) 
    clf_bin.fit(X_train_scaled, y_train)
    y_pred_bin = clf_bin.predict(X_test_scaled)
    print(classification_report(y_test, y_pred_bin))

    print("\n4. Klasifikace specifických poruch (pouze patologické vzorky)...")
    patho_idx = y_multi != 'normal'
    X_patho, y_patho = X[patho_idx], y_multi[patho_idx]
    
    if len(X_patho) > 0:
        X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_patho, y_patho, test_size=0.3, random_state=42)
        X_train_p_scaled = scaler.fit_transform(X_train_p)
        X_test_p_scaled = scaler.transform(X_test_p)
        
        clf_multi = RandomForestClassifier(n_estimators=100, random_state=42)
        clf_multi.fit(X_train_p_scaled, y_train_p)
        y_pred_multi = clf_multi.predict(X_test_p_scaled)
        print(classification_report(y_test_p, y_pred_multi))


    print("\n5. Generování a ukládání grafů...")
    sample_sig = signals[0]
    sample_fs = fs_list[0]
    sample_diag = diagnoses[0]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    t = np.arange(len(sample_sig)) / sample_fs
    axes[0].plot(t, sample_sig)
    axes[0].set_title(f'Časový průběh signálu ({sample_diag})')
    axes[0].set_xlabel('Čas [s]')
    axes[0].set_ylabel('Amplituda')
    
    N = len(sample_sig)
    yf = fft(sample_sig)
    xf = fftfreq(N, 1/sample_fs)[:N//2]
    axes[1].plot(xf, 2.0/N * np.abs(yf[0:N//2]))
    axes[1].set_title('Frekvenční spektrum (Fourierova transformace)')
    axes[1].set_xlabel('Frekvence [Hz]')
    axes[1].set_ylabel('Magnituda')
    axes[1].set_xlim(0, 1000)
    
    log_spectrum = np.log(np.abs(yf) + 1e-8)
    cepstrum = np.real(fft(log_spectrum))
    axes[2].plot(cepstrum[1:50])
    axes[2].set_title('Kepstrum (prvních 50 koeficientů)')
    axes[2].set_xlabel('Quefrency')
    axes[2].set_ylabel('Amplituda')
    
    plt.tight_layout()
    plt.savefig('Figure_voice.png', dpi=300)
    plt.close()
    print("Graf 'Figure_voice.png' byl úspěšně uložen.")

    cm = confusion_matrix(y_test, y_pred_bin)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Pathological'], yticklabels=['Normal', 'Pathological'])
    plt.title('Matice záměn: Dobré vs. Patologické')
    plt.ylabel('Skutečná třída')
    plt.xlabel('Predikovaná třída')
    plt.tight_layout()
    plt.savefig('Figure_voice_2.png', dpi=300)
    plt.close()
    print("Graf 'Figure_voice_2.png' byl úspěšně uložen.")