"""
Entrenamiento del modelo MLP Básico.
"""
import os
import time
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from src.utils.config import FEATURES_DIR, MODELS_DIR
from src.utils.logger import get_logger
from src.evaluation.metrics import evaluate_model

logger = get_logger(__name__)

def train_mlp():
    logger.info("Iniciando entrenamiento de MLP...")
    start_time = time.time()
    
    # Cargar datos
    try:
        X = np.load(os.path.join(FEATURES_DIR, 'X_1d.npy'))
        y = np.load(os.path.join(FEATURES_DIR, 'y_labels.npy'))
    except Exception as e:
        logger.error("No se encontraron los datos procesados. Ejecute primero el pipeline de preprocesamiento.")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Escalar datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Entrenar
    model = MLPClassifier(hidden_layer_sizes=(256, 128, 64), 
                          max_iter=500, 
                          alpha=0.01,
                          batch_size=32,
                          epsilon=1e-08,
                          random_state=42,
                          early_stopping=False)
    model.fit(X_train_scaled, y_train)
    
    train_time = time.time() - start_time
    logger.info(f"MLP entrenado en {train_time:.2f} segundos.")
    
    # Guardar modelo
    os.makedirs(os.path.join(MODELS_DIR, 'mlp'), exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, 'mlp', 'mlp_model.pkl'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'mlp', 'scaler.pkl'))
    
    # Evaluar
    evaluate_model(model, X_test_scaled, y_test, 'MLP', train_time, os.path.join(MODELS_DIR, 'mlp', 'mlp_model.pkl'))

if __name__ == "__main__":
    train_mlp()
