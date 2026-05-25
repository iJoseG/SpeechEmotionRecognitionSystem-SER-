import os
import json
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils.config import REPORTS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

def get_model_size(model_path):
    if os.path.exists(model_path):
        return os.path.getsize(model_path) / (1024 * 1024)
    return 0

def save_dl_metrics(model, X_test, y_test, classes, model_name, train_time, model_path):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    start_time = time.time()
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    inference_time = time.time() - start_time
    
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
        'train_time_seconds': float(train_time),
        'inference_time_seconds': float(inference_time),
        'model_size_mb': float(get_model_size(model_path))
    }
    
    with open(os.path.join(REPORTS_DIR, f'{model_name}_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(REPORTS_DIR, f'{model_name}_confusion_matrix.png'))
    plt.close()
    
    logger.info(f"Métricas y gráficos generados para {model_name}.")

def evaluate_model(model, X_test, y_test, model_name, train_time, model_path):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    
    classes = np.unique(y_test)
    
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
        'train_time_seconds': float(train_time),
        'inference_time_seconds': float(inference_time),
        'model_size_mb': float(get_model_size(model_path))
    }
    
    with open(os.path.join(REPORTS_DIR, f'{model_name}_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(os.path.join(REPORTS_DIR, f'{model_name}_confusion_matrix.png'))
    plt.close()
    
    logger.info(f"Métricas y gráficos generados para {model_name}.")
