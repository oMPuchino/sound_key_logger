import os
import sys
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# CONFIGURACIÓN
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
DATASETS = [f'dataset_audio_{i}.wav' for i in range(4)] # Ajusta según tus archivos
LABELS = [f'dataset_labels_{i}.csv' for i in range(4)]

N_MELS = 128

def cargar_datos_binarios():
    print("[*] Preparando datos para el Detector de Espacios...")
    spectrograms, labels = [], []
    
    for i in range(len(DATASETS)):
        audio_path = resolve(DATASETS[i])
        csv_path = resolve(LABELS[i])
        if not os.path.exists(audio_path): continue
            
        audio_data, sr = librosa.load(audio_path, sr=None) 
        df = pd.read_csv(csv_path)
        
        for _, row in df.iterrows():
            # ETIQUETA BINARIA: 1 si es espacio, 0 si es cualquier otra tecla
            es_espacio = 1 if row['tecla'] == 'space' else 0
            
            t_press = row['timestamp_press']
            start = int((t_press - 0.05) * sr)
            end = int((t_press + 0.15) * sr)
            if start < 0 or end > len(audio_data): continue
            
            chunk = audio_data[start:end]
            mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_norm = (mel_db - np.min(mel_db)) / (np.max(mel_db) - np.min(mel_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels.append(es_espacio)

    X = np.array(spectrograms)[..., np.newaxis]
    y = np.array(labels)
    return X, y

# Entrenar modelo binario
X, y = cargar_datos_binarios()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential([
    Input(shape=X_train.shape[1:]),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid') # 1 neurona: Probabilidad de Espacio
])

model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=15, validation_data=(X_test, y_test), 
          callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])

model.save(resolve('modelo_especialista_espacio.h5'))
print("✅ Detector de espacios guardado.")