import os
import sys
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# CONFIGURACIÓN
# ==========================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
DATASETS_A_CARGAR = [
    ('dataset_audio_0.wav', 'dataset_labels_0.csv'),
    ('dataset_audio_1.wav', 'dataset_labels_1.csv'),
    ('dataset_audio_2.wav', 'dataset_labels_2.csv'),
    ('dataset_audio_3.wav', 'dataset_labels_3.csv')
]

WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

def cargar_y_procesar_datos():
    print("[*] Cargando audios base para los 21 especialistas...")
    spectrograms, labels = [], []
    for audio_filename, csv_filename in DATASETS_A_CARGAR:
        audio_path = resolve(audio_filename)
        csv_path = resolve(csv_filename)
        if not os.path.exists(audio_path) or not os.path.exists(csv_path): continue
            
        audio_data, sr = librosa.load(audio_path, sr=None) 
        df = pd.read_csv(csv_path)
        
        for index, row in df.iterrows():
            tecla = row['tecla']
            t_press = row['timestamp_press']
            
            start_sample = int((t_press - WINDOW_BEFORE) * sr)
            end_sample = int((t_press + WINDOW_AFTER) * sr)
            if start_sample < 0 or end_sample > len(audio_data): continue
                
            chunk = audio_data[start_sample:end_sample]
            mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalización Local
            mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels.append(tecla)

    X_raw = np.array(spectrograms)
    X = X_raw[..., np.newaxis]
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(np.array(labels))
    np.save(resolve('clases_teclas.npy'), label_encoder.classes_)
    
    return X, y_encoded, label_encoder.classes_

def construir_micro_cnn(input_shape):
    """Una CNN muy rápida para clasificación binaria"""
    model = Sequential([
        Conv2D(16, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid') # <--- BINARIO: 1 (Sí) o 0 (No)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def entrenar_especialistas():
    X, y_encoded, clases = cargar_y_procesar_datos()
    
    for id_clase, nombre_tecla in enumerate(clases):
        print(f"\n=========================================")
        print(f"[*] FORJANDO ESPECIALISTA PARA LA TECLA: '{nombre_tecla}'")
        
        # 1. Separar 50% Positivos y 50% Negativos
        idx_positivos = np.where(y_encoded == id_clase)[0]
        idx_negativos = np.where(y_encoded != id_clase)[0]
        
        np.random.shuffle(idx_negativos)
        # Cogemos tantos negativos como positivos haya para tener 50/50
        idx_negativos_balanceados = idx_negativos[:len(idx_positivos)]
        
        idx_totales = np.concatenate([idx_positivos, idx_negativos_balanceados])
        np.random.shuffle(idx_totales)
        
        X_bal = X[idx_totales]
        # Las etiquetas ahora son 1 (es mi tecla) o 0 (no es mi tecla)
        y_bal = (y_encoded[idx_totales] == id_clase).astype(int)
        
        X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=42)
        
        # 2. Entrenar el modelo
        modelo = construir_micro_cnn(X_train.shape[1:])
        callbacks = [EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)]
        
        # Nombre de archivo seguro (ej. si es espacio, evita problemas en windows)
        tecla_segura = "espacio" if nombre_tecla == "space" else nombre_tecla
        ruta_guardado = resolve(f"modelo_especialista_{tecla_segura}.h5")
        
        modelo.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test), callbacks=callbacks, verbose=0)
        
        # 3. Evaluar y Guardar
        loss, acc = modelo.evaluate(X_test, y_test, verbose=0)
        print(f"[+] Precisión Especialista '{nombre_tecla}': {acc*100:.2f}%")
        modelo.save(ruta_guardado)

if __name__ == "__main__":
    entrenar_especialistas()
    print("\n✅ LOS 21 MODELOS HAN SIDO ENTRENADOS Y GUARDADOS.")