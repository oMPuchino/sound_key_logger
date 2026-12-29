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
from tensorflow.keras.utils import to_categorical

# ==========================================
# 1. CONFIGURACIÓN Y MACRO-GRUPOS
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

# ¡AQUÍ DEFINIMOS LA JERARQUÍA!
# Ajusta estas listas según lo que viste mezclado en tu mapa t-SNE
FAMILIAS_TECLAS = {
    'GRUPO_ESPACIO': ['space'],
    'GRUPO_DERECHA': ['y', 'u', 'i', 'o', 'p', 'h', 'j', 'k', 'l'],
    'GRUPO_IZQUIERDA': ['e', 'r', 't', 'a', 's', 'd', 'f', 'g'],
    'GRUPO_ABAJO': ['c', 'b'] 
}

def mapear_tecla_a_grupo(tecla):
    for nombre_grupo, teclas in FAMILIAS_TECLAS.items():
        if tecla in teclas:
            return nombre_grupo
    return None

def cargar_y_procesar_datos():
    print("[*] Cargando audios y extrayendo características...")
    spectrograms, labels_tecla, labels_grupo = [], [], []
    
    for audio_filename, csv_filename in DATASETS_A_CARGAR:
        audio_path = resolve(audio_filename)
        csv_path = resolve(csv_filename)
        if not os.path.exists(audio_path): continue
            
        audio_data, sr = librosa.load(audio_path, sr=None) 
        df = pd.read_csv(csv_path)
        
        for index, row in df.iterrows():
            tecla = row['tecla']
            t_press = row['timestamp_press']
            grupo = mapear_tecla_a_grupo(tecla)
            
            if not grupo: continue # Ignorar teclas que no estén en familias
                
            start_sample = int((t_press - WINDOW_BEFORE) * sr)
            end_sample = int((t_press + WINDOW_AFTER) * sr)
            if start_sample < 0 or end_sample > len(audio_data): continue
                
            chunk = audio_data[start_sample:end_sample]
            mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=N_MELS, fmax=10000)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            mel_norm = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db) + 1e-10)
            
            spectrograms.append(mel_norm)
            labels_tecla.append(tecla)
            labels_grupo.append(grupo)

    X = np.array(spectrograms)[..., np.newaxis]
    return X, np.array(labels_tecla), np.array(labels_grupo)

def construir_cnn(input_shape, num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def entrenar_arquitectura_jerarquica():
    X, y_teclas, y_grupos = cargar_y_procesar_datos()
    
    # ==========================================
    # FASE 1: ENTRENAR AL ENRUTADOR (Macro-Grupos)
    # ==========================================
    print("\n=========================================")
    print("[*] FASE 1: Entrenando al Modelo ENRUTADOR")
    print("=========================================")
    
    le_grupos = LabelEncoder()
    y_grupos_encoded = le_grupos.fit_transform(y_grupos)
    y_grupos_cat = to_categorical(y_grupos_encoded)
    np.save(resolve('clases_grupos.npy'), le_grupos.classes_)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_grupos_cat, test_size=0.2, random_state=42)
    
    enrutador = construir_cnn(X_train.shape[1:], len(le_grupos.classes_))
    cb = [EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)]
    
    enrutador.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test), callbacks=cb, verbose=1)
    enrutador.save(resolve('modelo_enrutador.h5'))
    
    loss, acc = enrutador.evaluate(X_test, y_test, verbose=0)
    print(f"[+] Enrutador Guardado. Precisión separando familias: {acc*100:.2f}%")
    
    # ==========================================
    # FASE 2: ENTRENAR A LOS ESPECIALISTAS
    # ==========================================
    for nombre_grupo in le_grupos.classes_:
        print(f"\n=========================================")
        print(f"[*] FASE 2: Entrenando Especialista -> {nombre_grupo}")
        
        # Filtrar solo las fotos que pertenecen a este grupo
        idx_grupo = np.where(y_grupos == nombre_grupo)[0]
        X_grupo = X[idx_grupo]
        y_teclas_grupo = y_teclas[idx_grupo]
        
        # Si el grupo solo tiene 1 tecla (ej. GRUPO_ESPACIO), no necesita especialista
        if len(np.unique(y_teclas_grupo)) <= 1:
            print(f"[!] El {nombre_grupo} solo tiene 1 tecla. No requiere modelo especialista.")
            continue
            
        le_teclas = LabelEncoder()
        y_t_encoded = le_teclas.fit_transform(y_teclas_grupo)
        y_t_cat = to_categorical(y_t_encoded)
        
        np.save(resolve(f'clases_especialista_{nombre_grupo}.npy'), le_teclas.classes_)
        
        X_tr, X_te, y_tr, y_te = train_test_split(X_grupo, y_t_cat, test_size=0.2, random_state=42)
        
        especialista = construir_cnn(X_tr.shape[1:], len(le_teclas.classes_))
        especialista.fit(X_tr, y_tr, epochs=40, batch_size=16, validation_data=(X_te, y_te), callbacks=cb, verbose=0)
        
        especialista.save(resolve(f'modelo_especialista_{nombre_grupo}.h5'))
        _, acc_esp = especialista.evaluate(X_te, y_te, verbose=0)
        print(f"[+] Especialista {nombre_grupo} guardado. Precisión interna: {acc_esp*100:.2f}%")

    print("\n✅ ¡ARQUITECTURA JERÁRQUICA COMPLETADA CON ÉXITO!")

if __name__ == "__main__":
    entrenar_arquitectura_jerarquica()