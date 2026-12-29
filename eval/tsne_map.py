import os
import sys
import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model, Model, Sequential

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR

# Cargamos TODOS los datasets (del 0 al 3)
DATASETS_A_CARGAR = [
    ('dataset_audio_0.wav', 'dataset_labels_0.csv'),
    ('dataset_audio_1.wav', 'dataset_labels_1.csv'),
    ('dataset_audio_2.wav', 'dataset_labels_2.csv'),
    ('dataset_audio_3.wav', 'dataset_labels_3.csv')
]

# Cambiado para usar el modelo actual general
MODELO_PATH = resolve('modelo_actual_cnn.h5')

WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128
MAX_DATOS_POR_CLASE = 150 # Límite estricto por tecla

def cargar_datos():
    print("[*] Cargando audios para el análisis espacial...")
    spectrograms, labels = [], []
    for audio_filename, csv_filename in DATASETS_A_CARGAR:
        audio_path = resolve(audio_filename)
        csv_path = resolve(csv_filename)
        
        if not os.path.exists(audio_path) or not os.path.exists(csv_path):
            print(f"[-] Omitiendo {audio_filename} (No encontrado)")
            continue
            
        print(f"[+] Procesando {audio_filename}...")
        audio_data, sr = librosa.load(audio_path, sr=None)
        
        try:
            df = pd.read_csv(csv_path)
            # Buscar específicamente la columna de la tecla
            col_nombre = 'tecla' if 'tecla' in df.columns else df.columns[0] 
        except Exception as e:
            print(f"[-] Error leyendo CSV {csv_filename}: {e}")
            continue
        
        for index, row in df.iterrows():
            tecla = str(row[col_nombre]).strip().lower()
            if tecla in [' ', '', 'space']:
                tecla = 'espacio'
                
            t_press = row['timestamp_press']
            
            # Recorte macro
            start_macro = int((t_press - 0.1) * sr)
            end_macro = int((t_press + 0.15) * sr)
            if start_macro < 0 or end_macro > len(audio_data): continue
            macro_chunk = audio_data[start_macro:end_macro]
            
            # Ajuste de Onset
            onsets = librosa.onset.onset_detect(y=macro_chunk, sr=sr, delta=0.05)
            if len(onsets) > 0:
                t_exact_global = (start_macro / sr) + librosa.frames_to_time(onsets, sr=sr)[0]
            else:
                t_exact_global = t_press
            
            # Recorte micro exacto
            start_sample = int((t_exact_global - WINDOW_BEFORE) * sr)
            end_sample = int((t_exact_global + WINDOW_AFTER) * sr)
            
            if start_sample < 0 or end_sample > len(audio_data): continue
            chunk = audio_data[start_sample:end_sample]
            
            mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels.append(tecla)

    # --- APLICACIÓN DEL LÍMITE (UNDERSAMPLING) ---
    labels_array = np.array(labels)
    X_array = np.array(spectrograms)
    
    unique_classes = np.unique(labels_array)
    X_balanced = []
    labels_balanced = []
    
    print(f"\n[*] Aplicando límite máximo de {MAX_DATOS_POR_CLASE} datos por tecla...")
    np.random.seed(42) # Semilla para que el gráfico no cambie si lo ejecutas dos veces
    
    for cls in unique_classes:
        idx_cls = np.where(labels_array == cls)[0]
        
        # Si la clase tiene más de 150, elegimos 150 al azar. Si tiene menos, los cogemos todos.
        if len(idx_cls) > MAX_DATOS_POR_CLASE:
            idx_selected = np.random.choice(idx_cls, MAX_DATOS_POR_CLASE, replace=False)
        else:
            idx_selected = idx_cls
            
        X_balanced.extend(X_array[idx_selected])
        labels_balanced.extend(labels_array[idx_selected])
        
        print(f"    - Tecla '{cls}': {len(idx_selected)} muestras.")
        
    print(f"\n[+] Total de espectrogramas listos para t-SNE: {len(labels_balanced)}")
    return np.array(X_balanced), np.array(labels_balanced)

def main():
    # 1. Cargar datos balanceados a max 150
    X, etiquetas = cargar_datos()
    if len(X) == 0:
        print("[-] No se cargaron datos. Revisa las rutas.")
        return

    # Añadir canal para Keras (H, W, 1)
    X = X[..., np.newaxis]
    
    print("\n[*] Cargando la CNN Actual...")
    if not os.path.exists(MODELO_PATH):
        print(f"[-] ERROR: No se encontró el modelo en {MODELO_PATH}")
        return
        
    modelo_completo = load_model(MODELO_PATH)
    
    # 2. Operar el modelo: quitar la última capa (Softmax) para ver lo que piensan las neuronas
    # Asumimos que la penúltima capa es de características (Dense/Dropout)
    modelo_extractor = Sequential(modelo_completo.layers[:-1])
    
    print("[*] Pasando los audios por la IA para extraer sus firmas acústicas latentes...")
    vectores_latentes = modelo_extractor.predict(X, batch_size=32)
    print(f"[+] Dimensión de los vectores extraídos: {vectores_latentes.shape}")
    
    print("\n[*] Aplicando t-SNE para aplastar la alta dimensión a 2D. Esto puede tardar unos segundos...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    vectores_2d = tsne.fit_transform(vectores_latentes)
    
    print("\n[*] Generando el Mapa Visual...")
    df_tsne = pd.DataFrame({
        'Eje X': vectores_2d[:, 0],
        'Eje Y': vectores_2d[:, 1],
        'Tecla': etiquetas
    })
    
    plt.style.use('dark_background')
    plt.figure(figsize=(14, 10))
    sns.scatterplot(
        x='Eje X', y='Eje Y',
        hue='Tecla',
        palette=sns.color_palette("husl", len(np.unique(etiquetas))),
        data=df_tsne,
        legend="full",
        alpha=0.7,
        s=80 # Tamaño de los puntos
    )
    
    plt.title(f"Espacio Acústico de la CNN (Máx {MAX_DATOS_POR_CLASE} m/tecla)", fontsize=16, fontweight='bold', color='white', pad=20)
    plt.xlabel("Dimensión Oculta 1", fontsize=12, fontweight='bold', color='#a0aec0')
    plt.ylabel("Dimensión Oculta 2", fontsize=12, fontweight='bold', color='#a0aec0')
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0., facecolor='#121212', edgecolor='#4a5568', labelcolor='white')
    plt.tight_layout()
    
    archivo_salida = resolve('mapa_tsne_cnn_actual.png')
    plt.savefig(archivo_salida, dpi=300, transparent=True)
    print(f"\n✅ Gráfico t-SNE guardado en: {archivo_salida}")
    
    plt.show()

if __name__ == "__main__":
    main()