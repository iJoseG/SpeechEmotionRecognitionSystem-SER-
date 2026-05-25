"""
Entrenamiento del modelo Avanzado CNN + LSTM.
"""
import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Dropout, LSTM, Dense, TimeDistributed, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.utils.config import FEATURES_DIR, MODELS_DIR
from src.utils.logger import get_logger
from src.evaluation.metrics import save_dl_metrics

logger = get_logger(__name__)

def build_model(input_shape, num_classes):
    model = Sequential()
    
    # CNN Block 1
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.3))
    
    # CNN Block 2
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2, 2)))
    model.add(Dropout(0.3))
    
    # Reshape para LSTM usando TimeDistributed Flatten
    # Esto aplana las dimensiones espaciales y deja la dimensión de canal/tiempo libre para LSTM
    model.add(TimeDistributed(Flatten()))
    
    # LSTM Block
    model.add(LSTM(128, return_sequences=False))
    model.add(Dropout(0.3))
    
    # Dense Block
    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def train_cnn_lstm():
    logger.info("Iniciando entrenamiento de CNN+LSTM...")
    start_time = time.time()
    
    try:
        X = np.load(os.path.join(FEATURES_DIR, 'X_2d.npy'))
        y = np.load(os.path.join(FEATURES_DIR, 'y_labels.npy'))
    except Exception as e:
        logger.error("No se encontraron los datos procesados.")
        return
        
    # Añadir canal para CNN
    X = np.expand_dims(X, axis=-1)
    
    # Codificar etiquetas
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Normalizar imágenes min-max
    X_train = (X_train - np.min(X_train)) / (np.max(X_train) - np.min(X_train) + 1e-8)
    X_test = (X_test - np.min(X_test)) / (np.max(X_test) - np.min(X_test) + 1e-8)
    
    input_shape = X_train.shape[1:]
    num_classes = len(np.unique(y_encoded))
    
    model = build_model(input_shape, num_classes)
    
    os.makedirs(os.path.join(MODELS_DIR, 'cnn_lstm'), exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'cnn_lstm', 'cnn_lstm_model.h5')
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)
    ]
    
    history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), callbacks=callbacks)
    
    train_time = time.time() - start_time
    logger.info(f"CNN+LSTM entrenado en {train_time:.2f} segundos.")
    
    import joblib
    joblib.dump(le, os.path.join(MODELS_DIR, 'cnn_lstm', 'label_encoder.pkl'))
    with open(os.path.join(MODELS_DIR, 'cnn_lstm', 'history.json'), 'w') as f:
        json.dump(history.history, f)
        
    save_dl_metrics(model, X_test, y_test, le.classes_, 'CNN_LSTM', train_time, model_path)

if __name__ == "__main__":
    train_cnn_lstm()
