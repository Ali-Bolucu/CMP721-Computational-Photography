import numpy as np
import os

def radiance_writer(out_path, image):
    """
    Görüntüyü endüstri standardı .hdr (Radiance RGBE) formatında diske yazar.
    Sıfıra bölme (division by zero) ve NaN hatalarına karşı korumalıdır.
    """
    # Dizin yoksa oluştur
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    with open(out_path, "wb") as f:
        f.write(b"#?RADIANCE\n# Made with Python & Numpy\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(b"-Y %d +X %d\n" %(image.shape[0], image.shape[1]))

        brightest = np.maximum(np.maximum(image[...,0], image[...,1]), image[...,2])
        mantissa = np.zeros_like(brightest)
        exponent = np.zeros_like(brightest)
        np.frexp(brightest, mantissa, exponent)
        
        # Sıfıra bölme (division by zero) kaynaklı NaN/Inf hatalarını önle
        valid_mask = brightest > 1e-8
        scaled_mantissa = np.zeros_like(brightest)
        scaled_mantissa[valid_mask] = mantissa[valid_mask] * 255.0 / brightest[valid_mask]
        
        rgbe = np.zeros((image.shape[0], image.shape[1], 4), dtype=np.uint8)
        
        rgbe_0_3 = np.zeros_like(image[..., 0:3], dtype=np.float32)
        rgbe_0_3[valid_mask] = np.around(image[valid_mask, 0:3] * scaled_mantissa[valid_mask, None])
        rgbe[...,0:3] = rgbe_0_3
        
        rgbe[...,3][valid_mask] = np.around(exponent[valid_mask] + 128)

        rgbe.flatten().tofile(f)

def save_hdr(path, image):
    """radiance_writer için sarmalayıcı (wrapper) fonksiyon."""
    return radiance_writer(path, image)


def tonemap_reinhard(hdr: np.ndarray, gamma: float = 2.2, exposure: float = 1.0) -> np.ndarray:
    """
    Reinhard global tone mapping: HDR [H,W,3] float → LDR [H,W,3] uint8

    Adımlar:
      1. Exposure ayarı: hdr * exposure
      2. Reinhard operatörü: L_out = L_in / (1 + L_in)  — doğal parlak alan sıkıştırması
      3. Gamma düzeltmesi: L_out ^ (1/gamma)
      4. [0, 255] uint8'e çevir

    Args:
        hdr:      HDR görüntü [H, W, 3] float32, değerler >= 0
        gamma:    Gamma değeri (genellikle 2.2)
        exposure: Parlaklık çarpanı (1.0 = değişmez, >1 = daha parlak)

    Returns:
        ldr: [H, W, 3] uint8
    """
    hdr = np.clip(hdr, 0.0, None).astype(np.float32)
    hdr = hdr * float(exposure)
    # Reinhard global
    ldr = hdr / (1.0 + hdr)
    # Gamma düzeltmesi
    ldr = np.power(np.clip(ldr, 0.0, 1.0), 1.0 / gamma)
    return (ldr * 255.0).clip(0, 255).astype(np.uint8)


def save_tonemapped_jpg(hdr_path: str, hdr_array: np.ndarray,
                        gamma: float = 2.2, exposure: float = 1.0,
                        quality: int = 95) -> str:
    """
    HDR array'i tone-map edip, aynı dizine .jpg olarak kaydeder.

    Args:
        hdr_path:  Orijinal .hdr dosya yolu (jpg yolu buradan türetilir)
        hdr_array: [H, W, 3] float32 HDR verisi
        gamma:     Gamma değeri
        exposure:  Parlaklık çarpanı
        quality:   JPEG kalitesi (0-100)

    Returns:
        jpg_path: Kaydedilen JPEG dosyasının yolu
    """
    from PIL import Image as _Image
    ldr     = tonemap_reinhard(hdr_array, gamma=gamma, exposure=exposure)
    jpg_path = os.path.splitext(hdr_path)[0] + '.jpg'
    _Image.fromarray(ldr, mode='RGB').save(jpg_path, format='JPEG', quality=quality)
    return jpg_path
