"""
Módulo para descargar y organizar automáticamente los datasets RAVDESS y TESS.
"""
import os
import zipfile
import urllib.request
import tarfile
from src.utils.logger import get_logger
from src.utils.config import RAW_DATA_DIR

logger = get_logger(__name__)

def download_ravdess():
    ravdess_dir = os.path.join(RAW_DATA_DIR, 'RAVDESS')
    os.makedirs(ravdess_dir, exist_ok=True)
    zip_path = os.path.join(RAW_DATA_DIR, 'ravdess.zip')
    
    if os.path.exists(ravdess_dir) and len(os.listdir(ravdess_dir)) > 0:
        logger.info("RAVDESS ya está descargado y extraído.")
        return

    logger.info("Descargando RAVDESS...")
    url = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
    try:
        urllib.request.urlretrieve(url, zip_path)
        logger.info("Extrayendo RAVDESS...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(ravdess_dir)
        os.remove(zip_path)
        logger.info("RAVDESS descargado y organizado exitosamente.")
    except Exception as e:
        logger.error(f"Error descargando RAVDESS: {e}")

def download_tess():
    tess_dir = os.path.join(RAW_DATA_DIR, 'TESS')
    os.makedirs(tess_dir, exist_ok=True)
    
    if os.path.exists(tess_dir) and len(os.listdir(tess_dir)) > 0:
        logger.info("TESS ya está descargado y extraído.")
        return

    logger.info("Descargando TESS...")
    try:
        logger.info("Intentando descargar TESS con Kaggle API...")
        os.system(f"kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess -p {RAW_DATA_DIR}")
        zip_path = os.path.join(RAW_DATA_DIR, 'toronto-emotional-speech-set-tess.zip')
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(tess_dir)
            os.remove(zip_path)
            logger.info("TESS descargado y organizado exitosamente con Kaggle.")
        else:
            logger.warning("Kaggle API no disponible. Por favor descargue TESS manualmente de Kaggle a data/raw/TESS")
    except Exception as e:
        logger.error(f"Error descargando TESS: {e}. Descargue manualmente de Kaggle a data/raw/TESS")

def download_all():
    download_ravdess()
    download_tess()

if __name__ == "__main__":
    download_all()
