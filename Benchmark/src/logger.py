import os
import logging
from datetime import datetime


def setup_logger():
    """Logger'ı hem console hem file'a yazacak şekilde ayarla"""
    # Logs klasörü oluştur
    os.makedirs("logs", exist_ok=True)
    
    # Logger konfigürasyonu
    logger = logging.getLogger()
    
    # Eğer zaten handler varsa, yeni handler ekleme
    if logger.hasHandlers():
        return logger
    
    logger.setLevel(logging.INFO)
    
    # Log dosya adı
    log_file = f"logs/benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Formatter
    formatter = logging.Formatter('%(message)s')
    
    # File handler (dosyaya yazma)
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Console handler (konsola yazma)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Handler'ları logger'a ekle
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger
