import os
import sys
import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
MAX_DATOS_POR_CLASE = 100  # O el número que prefieras evaluar por tecla
# Usamos el último dataset o una combinación para validar
DATASETS_A_CARGAR = [
    ('dataset_audio_3.wav', 'dataset_labels_3.csv') # Puedes añadir más si quieres
]

MODELO_PATH = resolve('modelo_actual_cnn.h5')
CLASSES_PATH = resolve('clases_teclas.npy')

WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

def cargar_datos_aislados():
    print("[*] Extrayendo pulsaciones exactas para la Matriz de Confusión...")
    spectrograms, labels = [], []
    
    for audio_filename, csv_filename in DATASETS_A_CARGAR:
        audio_path = resolve(audio_filename)
        csv_path = resolve(csv_filename)
        
        if not os.path.exists(audio_path) or not os.path.exists(csv_path):
            print(f"[-] Omitiendo {audio_filename} (No encontrado)")
            continue
            
        print(f"[+] Procesando {audio_filename}...")
        audio_data, sr = librosa.load(audio_path, sr=None)
        df = pd.read_csv(csv_path)
        col_nombre = 'tecla' if 'tecla' in df.columns else df.columns[0]
        
        for index, row in df.iterrows():
            tecla = str(row[col_nombre]).strip().lower()
            if tecla in [' ', '', 'espacio']:
                tecla = 'space'  # <--- AHORA COINCIDE CON TU MODELO
                
            t_press = row['timestamp_press']
            
            start_macro = int((t_press - 0.1) * sr)
            end_macro = int((t_press + 0.15) * sr)
            if start_macro < 0 or end_macro > len(audio_data): continue
            macro_chunk = audio_data[start_macro:end_macro]
            
            onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
            if len(onsets) > 0:
                t_exact = (start_macro / sr) + librosa.frames_to_time(onsets, sr=sr)[0]
            else:
                t_exact = t_press
                
            start_micro = int((t_exact - WINDOW_BEFORE) * sr)
            end_micro = int((t_exact + WINDOW_AFTER) * sr)
            if start_micro < 0 or end_micro > len(audio_data): continue
            chunk = audio_data[start_micro:end_micro]
            
            mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels.append(tecla)

    # --- APLICACIÓN DEL LÍMITE (BALANCEO PARA LA MATRIZ) ---
    X_array = np.array(spectrograms)
    labels_array = np.array(labels)
    
    unique_classes = np.unique(labels_array)
    X_balanced = []
    labels_balanced = []
    
    print(f"[*] Balanceando clases para la matriz (Máximo {MAX_DATOS_POR_CLASE} por tecla)...")
    np.random.seed(42) # Semilla fija para reproducibilidad
    
    for cls in unique_classes:
        idx_cls = np.where(labels_array == cls)[0]
        
        if len(idx_cls) > MAX_DATOS_POR_CLASE:
            idx_selected = np.random.choice(idx_cls, MAX_DATOS_POR_CLASE, replace=False)
        else:
            idx_selected = idx_cls
            
        X_balanced.extend(X_array[idx_selected])
        labels_balanced.extend(labels_array[idx_selected])
        
    return np.array(X_balanced), np.array(labels_balanced)

def main():
    # 1. Cargar datos
    X, etiquetas_reales = cargar_datos_aislados()
    if len(X) == 0:
        print("[-] No hay datos para evaluar.")
        return

    X = X[..., np.newaxis]
    
    # 2. Cargar modelo y clases
    if not os.path.exists(MODELO_PATH):
        print(f"[-] No se encuentra el modelo en {MODELO_PATH}")
        return
        
    print("[*] Cargando CNN Optimizada y procesando audios...")
    modelo = load_model(MODELO_PATH)
    clases_guardadas = np.load(CLASSES_PATH)
    
    # Asegurarnos de que las etiquetas coinciden con el formato del modelo
    le = LabelEncoder()
    le.classes_ = clases_guardadas
    
    # Filtrar solo las letras que el modelo conoce
    indices_validos = [i for i, label in enumerate(etiquetas_reales) if label in clases_guardadas]
    X_filtrado = X[indices_validos]
    y_true = [etiquetas_reales[i] for i in indices_validos]
    
    # 3. Predecir
    predicciones_prob = modelo.predict(X_filtrado, verbose=1)
    y_pred_indices = np.argmax(predicciones_prob, axis=1)
    y_pred = [clases_guardadas[idx] for idx in y_pred_indices]
    
    # 4. Calcular la Matriz de Confusión
    # Usamos le.classes_ para que el orden (A, B, C...) sea siempre el mismo
    etiquetas_ordenadas = sorted(list(clases_guardadas))
    cm = confusion_matrix(y_true, y_pred, labels=etiquetas_ordenadas)
    
    # Convertir a porcentajes (opcional, pero queda más profesional)
    cm_porcentajes = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_porcentajes = np.nan_to_num(cm_porcentajes) * 100
    
    # 5. Dibujar el Mapa de Calor (Heatmap)
    print("[*] Generando gráfico de Matriz de Confusión...")
    plt.style.use('dark_background')
    plt.figure(figsize=(14, 12))
    
    # Paleta "mako" o "rocket" de seaborn quedan espectaculares en modo oscuro
    sns.heatmap(cm, annot=True, fmt='d', cmap='mako', 
                xticklabels=[e.upper() for e in etiquetas_ordenadas], 
                yticklabels=[e.upper() for e in etiquetas_ordenadas],
                cbar_kws={'label': 'Número de Predicciones'})
    
    plt.title('Matriz de Confusión Acústica - CNN Base Optimizada', fontsize=18, fontweight='bold', color='white', pad=20)
    plt.ylabel('Tecla Real Pulsada', fontsize=14, fontweight='bold', color='#a0aec0')
    plt.xlabel('Tecla Predicha por la IA', fontsize=14, fontweight='bold', color='#a0aec0')
    
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    archivo_salida = resolve('matriz_confusion_cnn.png')
    plt.savefig(archivo_salida, dpi=300, transparent=True)
    print(f"\n✅ Matriz guardada en: {archivo_salida}")
    
    plt.show()

if __name__ == "__main__":
    main()