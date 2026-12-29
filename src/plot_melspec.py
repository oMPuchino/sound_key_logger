import os
import sys
import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
AUDIO_FILE = resolve('dataset_audio_0.wav')
CSV_FILE = resolve('dataset_labels_0.csv')

# Tus parámetros exactos de recorte
WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

def ver_primera_tecla():
    print(f"[*] Leyendo el CSV: {os.path.basename(CSV_FILE)}...")
    
    # 1. Leer el CSV y sacar la primera fila
    df = pd.read_csv(CSV_FILE)
    col_nombre = 'tecla' if 'tecla' in df.columns else df.columns[0] 
    
    primera_fila = df.iloc[0]
    tecla = str(primera_fila[col_nombre]).strip().upper()
    t_press = primera_fila['timestamp_press']
    
    print(f"[+] Primera tecla encontrada: '{tecla}' en el segundo {t_press}")
    print(f"[*] Cargando audio (esto puede tardar unos segundos)...")
    
    # 2. Cargar el audio
    audio_data, sr = librosa.load(AUDIO_FILE, sr=None)
    
    # ==========================================
    # 3. LA MAGIA DE TU RECORTE (Idéntica a tu entrenador)
    # ==========================================
    # Recorte Macro
    start_macro = int((t_press - 0.1) * sr)
    end_macro = int((t_press + 0.15) * sr)
    macro_chunk = audio_data[start_macro:end_macro]
    
    # Afinación fina (Onset Detect)
    onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
    if len(onsets) > 0:
        t_exact = (start_macro / sr) + librosa.frames_to_time(onsets, sr=sr)[0]
        print(f"[*] Ajuste dinámico: Onset detectado en el segundo {t_exact:.4f}")
    else:
        t_exact = t_press
        print("[*] No se detectó Onset, usando timestamp original.")
        
    # Recorte Micro Exacto
    start_sample = int((t_exact - WINDOW_BEFORE) * sr)
    end_sample = int((t_exact + WINDOW_AFTER) * sr)
    chunk = audio_data[start_sample:end_sample]
    
    # ==========================================
    # 4. GENERACIÓN DEL ESPECTROGRAMA MEL
    # ==========================================
    print("[*] Generando Espectrograma de Mel...")
    mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # ==========================================
    # 5. DIBUJAR LA GRÁFICA
    # ==========================================
    plt.style.use('dark_background')
    plt.figure(figsize=(10, 5))
    
    librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel', 
                             fmax=10000, cmap='magma')
    
    plt.colorbar(format='%+2.0f dB')
    plt.title(f"Fotografía Acústica de la Tecla: '{tecla}'\n(Ventana: -{WINDOW_BEFORE}s a +{WINDOW_AFTER}s)", 
              fontsize=14, fontweight='bold', color='white', pad=15)
    plt.xlabel('Tiempo (segundos)', fontsize=12, fontweight='bold')
    plt.ylabel('Filtros Mel (Frecuencia)', fontsize=12, fontweight='bold')
    
    # Truco para que el eje X empiece en 0 en lugar de mostrar los segundos absolutos del audio
    plt.xticks(np.linspace(0, WINDOW_BEFORE + WINDOW_AFTER, 5))
    
    plt.tight_layout()
    print("[+] Mostrando imagen...")
    plt.show()

if __name__ == "__main__":
    ver_primera_tecla()