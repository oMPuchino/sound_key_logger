import os
import sys
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import resolve, ROOT_DIR, TUNER_DIR  # noqa: E402
SCRIPT_DIR = ROOT_DIR
AUDIO_FILE = 'dataset_audio_10.wav'
CSV_FILE = 'dataset_labels_10.csv'

WINDOW_BEFORE = 0.05
WINDOW_AFTER = 0.15
N_MELS = 128

def procesar_audios_virgenes():
    print(f"\n[*] Procesando audios de validación: {AUDIO_FILE}...")
    audio_path = resolve(AUDIO_FILE)
    csv_path = resolve(CSV_FILE)
    
    audio_data, sr = librosa.load(audio_path, sr=None) 
    df = pd.read_csv(csv_path)
    spectrograms, labels = [], []
    
    for index, row in df.iterrows():
        tecla = row['tecla']
        t_press = row['timestamp_press']
        start_sample = int((t_press - WINDOW_BEFORE) * sr)
        end_sample = int((t_press + WINDOW_AFTER) * sr)
        if start_sample < 0 or end_sample > len(audio_data): continue
        chunk = audio_data[start_sample:end_sample]
        mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
        
        spectrograms.append(mel_norm)
        labels.append(tecla)

    X_raw = np.array(spectrograms)
    X = X_raw[..., np.newaxis]
    
    clases_guardadas = np.load(resolve('clases_teclas.npy'))
    y_encoded = np.array([np.where(clases_guardadas == l)[0][0] for l in labels])
    y_categorical = to_categorical(y_encoded, num_classes=len(clases_guardadas))
    
    return X, y_categorical, clases_guardadas

def entrenar_meta_modelo_ovr():
    X_imagenes, y_real, clases = procesar_audios_virgenes()
    
    print("\n[*] Consultando a los 21 Especialistas...")
    meta_inputs = []
    
    # IMPORTANTE: Cargamos los modelos exactamente en el mismo orden que las clases
    for nombre_tecla in clases:
        tecla_segura = "espacio" if nombre_tecla == "space" else nombre_tecla
        ruta_modelo = resolve(f"modelo_especialista_{tecla_segura}.h5")
        print(f"      -> Preguntando al especialista de '{nombre_tecla}'...")
        
        experto = load_model(ruta_modelo)
        # Cada experto da UNA sola probabilidad (1 columna)
        predicciones = experto.predict(X_imagenes, verbose=0)
        meta_inputs.append(predicciones)
        
    # Unimos las 21 columnas en una matriz de (N_muestras, 21)
    X_meta = np.hstack(meta_inputs)
    print(f"\n[+] Meta-Dataset creado. Forma: {X_meta.shape} (21 opiniones por audio)")
    
    X_train_m, X_val_m, y_train_m, y_val_m = train_test_split(X_meta, y_real, test_size=0.15, random_state=42)
    
    print("\n[*] Entrenando al Tribunal Final (Meta-Modelo)...")
    meta_model = Sequential([
        Input(shape=(len(clases),)), # Recibe tantas opiniones como teclas existan
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(len(clases), activation='softmax')
    ])
    
    meta_model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    history = meta_model.fit(X_train_m, y_train_m, validation_data=(X_val_m, y_val_m), epochs=50, batch_size=16, verbose=1)
    
    ruta_guardado = resolve("meta_modelo_ovr_final.h5")
    meta_model.save(ruta_guardado)
    
    acc_final = history.history['val_accuracy'][-1] * 100
    print(f"\n✅ ¡META-MODELO OVR COMPLETADO!")
    print(f"🎯 Precisión interna del Tribunal: {acc_final:.2f}%")

if __name__ == "__main__":
    entrenar_meta_modelo_ovr()