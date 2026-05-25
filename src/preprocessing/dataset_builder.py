"""
Organiza y unifica los datasets en estructuras procesadas listas para entrenamiento.
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.utils.config import RAW_DATA_DIR, FEATURES_DIR, TARGET_EMOTIONS, RAVDESS_MAP, TESS_MAP
from src.utils.logger import get_logger
from src.preprocessing.audio_processor import AudioProcessor

logger = get_logger(__name__)

def build_dataset():
    processor = AudioProcessor()
    
    X_1d, X_2d, labels = [], [], []
    
    # Procesar RAVDESS
    ravdess_path = os.path.join(RAW_DATA_DIR, 'RAVDESS')
    if os.path.exists(ravdess_path):
        logger.info("Procesando RAVDESS...")
        for root, _, files in os.walk(ravdess_path):
            for file in tqdm(files, desc="RAVDESS"):
                if file.endswith('.wav'):
                    parts = file.split('.')[0].split('-')
                    if len(parts) >= 3:
                        emotion_code = parts[2]
                        if emotion_code in RAVDESS_MAP:
                            emotion = RAVDESS_MAP[emotion_code]
                            if emotion in TARGET_EMOTIONS:
                                file_path = os.path.join(root, file)
                                y = processor.load_audio(file_path)
                                if y is not None:
                                    feat_1d = processor.extract_features_1d(y)
                                    feat_2d = processor.extract_features_2d(y)
                                    X_1d.append(feat_1d)
                                    X_2d.append(feat_2d)
                                    labels.append(emotion)
    else:
        logger.warning("No se encontró RAVDESS.")

    # Procesar TESS
    tess_path = os.path.join(RAW_DATA_DIR, 'TESS')
    if os.path.exists(tess_path):
        logger.info("Procesando TESS...")
        for root, _, files in os.walk(tess_path):
            for file in tqdm(files, desc="TESS"):
                if file.endswith('.wav'):
                    # El nombre del archivo en TESS es típicamente YAF_word_emotion.wav
                    parts = file.split('.')[0].split('_')
                    if len(parts) >= 3:
                        emotion_code = parts[-1].lower()
                        if emotion_code in TESS_MAP:
                            emotion = TESS_MAP[emotion_code]
                            if emotion in TARGET_EMOTIONS:
                                file_path = os.path.join(root, file)
                                y = processor.load_audio(file_path)
                                if y is not None:
                                    feat_1d = processor.extract_features_1d(y)
                                    feat_2d = processor.extract_features_2d(y)
                                    X_1d.append(feat_1d)
                                    X_2d.append(feat_2d)
                                    labels.append(emotion)
    else:
        logger.warning("No se encontró TESS.")

    if not X_1d:
        logger.error("No se procesaron audios. Verifique que los datasets estén descargados.")
        return

    # Guardar features
    os.makedirs(FEATURES_DIR, exist_ok=True)
    X_1d = np.array(X_1d)
    X_2d = np.array(X_2d)
    y_labels = np.array(labels)
    
    np.save(os.path.join(FEATURES_DIR, 'X_1d.npy'), X_1d)
    np.save(os.path.join(FEATURES_DIR, 'X_2d.npy'), X_2d)
    np.save(os.path.join(FEATURES_DIR, 'y_labels.npy'), y_labels)
    
    logger.info(f"Dataset generado con éxito. Total muestras: {len(labels)}")
    logger.info(f"Shapes - X_1d: {X_1d.shape}, X_2d: {X_2d.shape}")

if __name__ == "__main__":
    build_dataset()
