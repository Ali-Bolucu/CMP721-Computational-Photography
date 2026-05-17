"""
Image Preprocessing Module
Resim işleme utilities - BACKUP method için (primary: simple resize)
Patching/padding fonksiyonları 'full' method'unda kullanılır
"""

import numpy as np
from typing import Tuple, List, Dict


def get_max_dimensions(images: List[np.ndarray]) -> Tuple[int, int]:
    """Get maximum dimensions from image list (used in patch-based method only)
    
    Args:
        images: NumPy array listesi [H, W, C] formatında
    
    Returns:
        (max_height, max_width)
    """
    heights = [img.shape[0] for img in images]
    widths = [img.shape[1] for img in images]
    return max(heights), max(widths)


def pad_image(img: np.ndarray, target_h: int, target_w: int,
              pad_value: float = 0.0, pad_mode: str = 'reflect') -> Tuple[np.ndarray, Dict]:
    """Pad image to target size (symmetric, center-aligned)

    Args:
        img:       Input image [H, W, C] normalized [0-1]
        target_h:  Hedef height
        target_w:  Hedef width
        pad_value: Sabit padding değeri (pad_mode='constant' iken kullanılır)
        pad_mode:  'reflect' (önerilir, kenar pikseli yansıtır) veya 'constant'
                   Patch modunda 'reflect' kullan; model sıfır girdi görmez.

    Returns:
        padded_img: Padded image [target_h, target_w, C]
        pad_info:   {'top', 'bottom', 'left', 'right', 'original_shape', 'padded_shape'}
    """
    h, w = img.shape[:2]

    if h >= target_h and w >= target_w:
        return img, {'top': 0, 'left': 0, 'bottom': 0, 'right': 0,
                     'original_shape': (h, w), 'padded_shape': (h, w)}

    pad_h = target_h - h
    pad_w = target_w - w

    pad_top    = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left   = pad_w // 2
    pad_right  = pad_w - pad_left

    pads = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))

    # 'reflect' pad gerektirir: pad miktarı < ilgili boyut
    # Çok küçük resimler veya büyük padding için 'edge' ile fallback yap
    effective_mode = pad_mode
    if pad_mode == 'reflect':
        if pad_top >= h or pad_bottom >= h or pad_left >= w or pad_right >= w:
            effective_mode = 'edge'   # reflect için boyut yetersiz → edge kullan

    if effective_mode == 'constant':
        padded = np.pad(img, pads, mode='constant', constant_values=pad_value)
    else:
        padded = np.pad(img, pads, mode=effective_mode)

    pad_info = {
        'top':            pad_top,
        'bottom':         pad_bottom,
        'left':           pad_left,
        'right':          pad_right,
        'original_shape': (h, w),
        'padded_shape':   (target_h, target_w)
    }

    return padded, pad_info


def unpad_image(img: np.ndarray, pad_info: Dict) -> np.ndarray:
    """
    Padding'i kaldır (crop et)
    
    Args:
        img: Padded image
        pad_info: pad_image() fonksiyonundan dönen info
    
    Returns:
        Unpadded image (orijinal boyuta)
    """
    if all(v == 0 for k, v in pad_info.items() if k != 'original_shape' and k != 'padded_shape'):
        return img
    
    h, w = pad_info['original_shape']
    top = pad_info['top']
    left = pad_info['left']
    
    return img[top:top+h, left:left+w, :]


def create_patches(img: np.ndarray, patch_size: int = 256, overlap: int = 32) -> List[Dict]:
    """Create sliding window patches with overlap (BACKUP METHOD ONLY)
    
    Args:
        img: Input image [H, W, C]
        patch_size: Patch boyutu (256)
        overlap: Overlap piksel sayısı (blending için)
    
    Returns:
        List of dicts: {'patch': [patch_size, patch_size, C], 'coords': (y, x), 'size': patch_size}
    """
    h, w = img.shape[:2]
    stride = patch_size - overlap
    
    patches = []
    y = 0
    
    while y + patch_size <= h:
        x = 0
        while x + patch_size <= w:
            patch = img[y:y+patch_size, x:x+patch_size, :]
            patches.append({
                'patch': patch,
                'coords': (y, x),
                'size': patch_size
            })
            x += stride
        y += stride
    
    # Handle edge case - son satır/sütun
    # Eğer en sonda kalan alan var ama patch_size kadarını kapsayamıyorsa:
    if y < h:
        y_start = h - patch_size
        x = 0
        while x + patch_size <= w:
            patch = img[y_start:y_start+patch_size, x:x+patch_size, :]
            patches.append({
                'patch': patch,
                'coords': (y_start, x),
                'size': patch_size
            })
            x += stride
        
        # Bottom-right corner
        if x < w:
            x_start = w - patch_size
            patch = img[y_start:y_start+patch_size, x_start:x_start+patch_size, :]
            patches.append({
                'patch': patch,
                'coords': (y_start, x_start),
                'size': patch_size
            })
    
    return patches


def stitch_patches(patches_output: List[Dict], original_shape: Tuple[int, int], patch_size: int = 256, overlap: int = 32) -> np.ndarray:
    """Stitch patches back with cosine blending (BACKUP METHOD ONLY)
    
    Args:
        patches_output: List of {'output': patch_array, 'coords': (y, x)}
        original_shape: (height, width) - padded image boyutu
        patch_size: 256
        overlap: 32
    
    Returns:
        Stitched image [height, width, C]
    """
    h, w = original_shape
    c = patches_output[0]['output'].shape[2]
    
    # Initialize output
    output = np.zeros((h, w, c), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)
    
    stride = patch_size - overlap
    
    for patch_data in patches_output:
        patch = patch_data['output']
        y, x = patch_data['coords']

        if overlap > 0:
            # ── Yatay (H ekseni) ve dikey (W ekseni) ağırlıkları ayrı hesapla,
            #    sonra 2D çarp → köşeler her iki yönden de doğru blend alır.
            blend_zone  = np.linspace(0, 1, overlap)
            blend_curve = (1 - np.cos(np.pi * blend_zone)) / 2  # 0→1 cosine

            w_y = np.ones(patch_size, dtype=np.float32)   # satır ağırlıkları
            w_x = np.ones(patch_size, dtype=np.float32)   # sütun ağırlıkları

            if y > 0:                           # üst kenarda fade-in
                w_y[:overlap] = blend_curve
            if y + patch_size < h:              # alt kenarda fade-out
                w_y[-overlap:] = blend_curve[::-1]
            if x > 0:                           # sol kenarda fade-in
                w_x[:overlap] = blend_curve
            if x + patch_size < w:              # sağ kenarda fade-out
                w_x[-overlap:] = blend_curve[::-1]

            # 2D weight = outer product → köşelerde otomatik min-davranışı
            weights = np.outer(w_y, w_x)        # (patch_size, patch_size)
        else:
            weights = np.ones((patch_size, patch_size), dtype=np.float32)

        # Apply weights and accumulate
        # NOT: weight_map kanal döngüsünün DIŞINDA birikmeli;
        #      içeride olsaydı c=3 için 3x şişer ve output 3x bölünürdü.
        weight_map[y:y+patch_size, x:x+patch_size] += weights
        for c_idx in range(c):
            output[y:y+patch_size, x:x+patch_size, c_idx] += patch[:, :, c_idx] * weights
    
    # Normalize by weight map
    weight_map = np.maximum(weight_map, 1e-8)  # Avoid division by zero
    for c_idx in range(c):
        output[:, :, c_idx] /= weight_map
    
    return output
