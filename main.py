"""
Punto de entrada para ejecutar todo el pipeline automáticamente.
"""
import argparse
import os
import sys

# Agregar ruta base
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing.data_downloader import download_all
from src.preprocessing.dataset_builder import build_dataset
from src.training.mlp_trainer import train_mlp
from src.training.cnn_lstm_trainer import train_cnn_lstm
from src.utils.logger import get_logger

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Pipeline de SER")
    parser.add_argument('--step', type=str, default='all', choices=['download', 'preprocess', 'train_mlp', 'train_dl', 'all', 'app'], help='Paso a ejecutar')
    args = parser.parse_args()
    
    if args.step in ['download', 'all']:
        logger.info("--- PASO 1: Descarga de Datos ---")
        download_all()
        
    if args.step in ['preprocess', 'all']:
        logger.info("--- PASO 2: Preprocesamiento de Datos ---")
        build_dataset()
        
    if args.step in ['train_mlp', 'all']:
        logger.info("--- PASO 3: Entrenamiento MLP ---")
        train_mlp()
        
    if args.step in ['train_dl', 'all']:
        logger.info("--- PASO 4: Entrenamiento CNN-LSTM ---")
        train_cnn_lstm()
        
    if args.step == 'app':
        logger.info("--- Iniciando Streamlit App ---")
        os.system("streamlit run streamlit_app/app.py")

if __name__ == "__main__":
    main()
