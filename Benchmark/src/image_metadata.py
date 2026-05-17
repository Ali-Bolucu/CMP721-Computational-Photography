"""
Image Metadata Module
Exposure bilgilerini txt dosyası veya image metadata'sından elde etme fonksiyonları
"""

import os
import math


def get_exposure_from_txt(exp_txt_path):
    """
    Exposure değerlerini txt dosyasından oku
    
    Args:
        exp_txt_path: input_exp.txt dosyasının yolu
    
    Returns:
        tuple: (exposure_values_list, count)
    """
    try:
        if not os.path.exists(exp_txt_path):
            return [], 0
        
        with open(exp_txt_path, 'r') as f:
            exposure_values = [line.strip() for line in f.readlines() if line.strip()]
            return exposure_values, len(exposure_values)
    except Exception as e:
        return [], 0


def infer_exposure_from_filename(image_files):
    """
    Dosya isimlerindeki "_under", "_over", "normal" patterns'den exposure çıkar.
    
    Örnek:
    - image_under.jpg → -1.5 EV (darker)
    - image.jpg → 0 EV (normal baseline)
    - image_over.jpg → +1.5 EV (lighter)
    
    Args:
        image_files: Image dosyalarının listesi
    
    Returns:
        tuple: (exposure_values_list, count) or ([], 0)
    """
    if not image_files or len(image_files) < 3:
        return [], 0
    
    try:
        ev_values = []
        
        for img_file in image_files[:3]:
            filename_lower = img_file.lower()
            
            # Dosya isminden pattern bul
            if '_under' in filename_lower or 'under' in filename_lower:
                ev = -1.5  # Darker
            elif '_over' in filename_lower or 'over' in filename_lower or 'bright' in filename_lower:
                ev = 1.5   # Lighter
            else:
                ev = 0.0   # Normal/baseline
            
            ev_values.append(ev)
        
        # Eğer hepsi aynı ise (pattern bulunamadı) başarısız sayıl
        if len(set(ev_values)) == 1:
            return [], 0
        
        # Minimum değeri 0 olacak şekilde normalize et
        min_val = min(ev_values)
        normalized_evs = [val - min_val for val in ev_values]
        
        # Sıralı return: under -> base -> over
        sorted_pairs = sorted(zip(image_files[:3], normalized_evs), key=lambda x: x[1])
        sorted_evs = [val for _, val in sorted_pairs]
        
        result = [f"{val:.6f}" for val in sorted_evs]
        return result, len(result)
    except Exception:
        return [], 0


def get_exposure_from_exposure_time(image_set_dir, image_files):
    """
    ExposureTime (tag 33434) kullanarak relative EV hesapla.
    
    Formula: relative_EV = log2(baseline_exp_time / current_exp_time)
    
    Args:
        image_set_dir: Image set klasörünün yolu
        image_files: Image dosyalarının listesi
    
    Returns:
        tuple: (exposure_values_list, count) or ([], 0)
    """
    try:
        from PIL import Image
    except ImportError:
        return [], 0
    
    if not image_files or len(image_files) < 3:
        return [], 0
    
    try:
        exp_times = []
        
        for img_file in image_files[:3]:
            img_path = os.path.join(image_set_dir, img_file)
            try:
                img = Image.open(img_path)
                exif = img.getexif()
                exif_ifd = exif.get_ifd(34665) if hasattr(exif, 'get_ifd') else {}
                
                # ExposureTime (33434)
                exp_time = exif_ifd.get(33434) if exif_ifd else None
                if exp_time:
                    exp_times.append(float(exp_time))
                else:
                    return [], 0
            except Exception:
                return [], 0
        
        # Hepsi aynı ise (exposure farkı yok) başarısız sayıl
        if len(set(exp_times)) == 1:
            return [], 0
        
        # Baseline (min exposure time) belirle ve relative EV hesapla
        baseline_exp_time = min(exp_times)
        relative_evs = [math.log2(baseline_exp_time / et) for et in exp_times]
        
        # Sıralı return: shortest -> medium -> longest exposure
        sorted_pairs = sorted(zip(image_files[:3], relative_evs), key=lambda x: x[1])
        sorted_evs = [val for _, val in sorted_pairs]
        
        result = [f"{val:.6f}" for val in sorted_evs]
        return result, len(result)
    except Exception:
        return [], 0


def get_exposure_from_metadata(image_set_dir, image_files):
    """
    Exposure değerlerini JPEG EXIF metadata'sından oku.
    
    Strateji (öncelik sırasına göre):
    1. ExposureBiasValue (tag 37380) — kameranın EV offset değeri
    2. Dosya isimlerinden pattern çıkar (_under, _over, etc.)
    3. ExposureTime (tag 33434) kullanarak relative EV hesapla
    4. Başarısız ise [] döndür

    ExifIFD (tag 34665) içinde okunur; ana IFD'de bulunmaz.
    """
    try:
        from PIL import Image
    except ImportError:
        return [], 0

    if not image_files:
        return [], 0

    bias_values = []

    for img_file in image_files[:3]:
        img_path = os.path.join(image_set_dir, img_file)
        try:
            img      = Image.open(img_path)
            exif     = img.getexif()
            exif_ifd = exif.get_ifd(34665)   # ExifIFD

            # ExposureBiasValue (37380) — kameranın EV offset değeri
            bias = exif_ifd.get(37380)
            if bias is not None:
                bias_values.append(float(bias))
            else:
                bias_values.append(None)
        except Exception:
            bias_values.append(None)

    valid = [v for v in bias_values if v is not None]
    
    # Strategy 1: ExposureBiasValue varsa ve fark varsa kullan
    if len(valid) == len(image_files[:3]) and len(set(valid)) > 1:
        min_val = min(valid)
        normalized = [val - min_val for val in valid]
        ev_values = [f"{v:.6f}" for v in normalized]
        return ev_values, len(ev_values)
    
    # Strategy 2: Dosya isimlerinden pattern çıkar
    exp_values, exp_count = infer_exposure_from_filename(image_files)
    if exp_values:
        return exp_values, exp_count
    
    # Strategy 3: ExposureTime'dan hesapla
    exp_values, exp_count = get_exposure_from_exposure_time(image_set_dir, image_files)
    if exp_values:
        return exp_values, exp_count
    
    # Strategy 4: Başarısız
    return [], 0



def get_exposure_values(image_set_dir, exp_txt_path, image_files):
    """
    Exposure değerlerini txt dosyasından veya image metadata'sından al
    
    Öncelik sırası:
    1. input_exp.txt dosyasından oku
    2. Image EXIF metadata'sından oku
    
    Args:
        image_set_dir: Image set klasörünün yolu
        exp_txt_path: input_exp.txt dosyasının tam yolu
        image_files: Image dosyalarının listesi
    
    Returns:
        tuple: (exposure_values_list, source, count)
               source is 'txt' | 'metadata' | None
    """
    # 1. Txt dosyasından bak
    exp_values, exp_count = get_exposure_from_txt(exp_txt_path)
    
    if exp_values:
        return exp_values, 'txt', exp_count
    
    # 2. Metadata'dan bak
    exp_values, exp_count = get_exposure_from_metadata(image_set_dir, image_files)
    
    if exp_values:
        return exp_values, 'metadata', exp_count
    
    return [], None, 0
