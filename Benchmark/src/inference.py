"""
Step 4 Inference Logic
İki mod:
  'single' -> resmi orijinal boyutunda (8'in katina pad edip) tek seferde modele ver
  'patch'  -> resmi NxN patch'lere bol, her patch'i modele ver, cosine blending ile birlestir
"""

import os
import time
import importlib.util
import torch
import numpy as np
import json
from PIL import Image
from typing import Tuple, Dict, List
from src.utils import save_hdr, save_tonemapped_jpg
from src.image_preprocessing import pad_image, unpad_image, create_patches, stitch_patches

try:
    import psutil as _psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

MODEL_WINDOW_SIZE = 8


def estimate_ram_mb(H: int, W: int, model_cfg: dict, n_images: int = 3) -> float:
    """
    Bir forward pass için tahmini RAM kullanımını hesapla (MB).

    Formül:
      - Input tensors : n_images × in_chans × H × W × 4 bytes
      - Feature maps  : embed_dim × H × W × 4 bytes × toplam layer sayısı
      - MLP ara katman: mlp_ratio × embed_dim × H × W × 4 bytes × toplam layer
      - Overhead katsayısı: PyTorch buffer, attention matrisleri, normalizasyon vs.

    Gerçek değerden ±30% sapabilir; kesin ölçüm için psutil kullanılır.
    """
    embed_dim  = model_cfg.get('embed_dim',  60)
    depths     = model_cfg.get('depths',     [6, 6, 6])
    mlp_ratio  = model_cfg.get('mlp_ratio',  2)
    in_chans   = model_cfg.get('in_chans',   6)
    total_layers = sum(depths)

    bytes_per_float = 4
    pixels = H * W

    input_bytes    = n_images * in_chans * pixels * bytes_per_float
    feature_bytes  = embed_dim * pixels * bytes_per_float * total_layers
    mlp_bytes      = mlp_ratio * embed_dim * pixels * bytes_per_float * total_layers
    overhead_factor = 2.5  # attention buffers, residuals, PyTorch overhead

    total_bytes = (input_bytes + feature_bytes + mlp_bytes) * overhead_factor
    return round(total_bytes / (1024 ** 2), 1)


def _measure_peak_ram_mb(fn):
    """
    fn() fonksiyonunu çalıştırır ve process'in TRUE peak RSS kullanımını (MB) döndürür.
    Her 100ms'de bir RSS örnekleyerek gerçek tepe noktasını yakalar.
    PyTorch önceden allocate edilmiş bellek havuzundan kullandığında bile doğru çalışır.
    psutil yoksa None döner.
    """
    if not _PSUTIL_AVAILABLE:
        return fn(), None

    import threading
    proc        = _psutil.Process(os.getpid())
    baseline_rss = proc.memory_info().rss   # inference başlamadan önceki RSS
    peak_rss    = [baseline_rss]
    stop_evt    = threading.Event()

    def _poller():
        while not stop_evt.is_set():
            try:
                peak_rss[0] = max(peak_rss[0], proc.memory_info().rss)
            except Exception:
                pass
            stop_evt.wait(timeout=0.1)  # 100 ms aralık

    t = threading.Thread(target=_poller, daemon=True)
    t.start()
    try:
        result = fn()
    finally:
        stop_evt.set()
        t.join(timeout=2)

    peak_mb = round((peak_rss[0] - baseline_rss) / (1024 ** 2), 1)
    # Negatif çıkarsa (GC serbest bıraktı) None → tahmin kullanılır
    if peak_mb < 0:
        peak_mb = None
    return result, peak_mb




class InferenceEngine:

    def __init__(self, logger, format_configs, benchmark_config, model_registry):
        self.logger = logger
        self.format_configs = format_configs
        self.benchmark_config = benchmark_config
        self.model_registry = model_registry

    def order_images_by_exposure(self, image_files, exp_values):
        try:
            exp_nums = [float(e) for e in exp_values]
            idx = sorted(range(len(exp_nums)), key=lambda i: exp_nums[i])
            ordered_files = [image_files[i] for i in idx]
            ordered_exps  = [exp_values[i]  for i in idx]
            self.logger.info(f"    Exposure ordering: {ordered_exps}")
            return ordered_files, ordered_exps
        except Exception as e:
            self.logger.info(f"    [WARNING] Exposure ordering failed: {e}")
            return image_files, exp_values

    def load_and_prepare_images(self, image_files, image_dir):
        loaded, original_size, last_file = [], None, ""
        for img_file in image_files:
            img = Image.open(os.path.join(image_dir, img_file))
            if original_size is None:
                original_size = img.size
            if img.mode != 'RGB':
                img = img.convert('RGB')
            arr = np.array(img, dtype=np.float32) / 255.0
            # Modelin eğitim pipeline'ı cv2 kullandığı için BGR bekliyor.
            # PIL RGB okur → BGR'ye çevir.
            arr = arr[:, :, ::-1].copy()
            loaded.append(arr)
            last_file = img_file
            self.logger.info(f"    - {img_file}: {arr.shape} (W={original_size[0]}, H={original_size[1]})")
        return loaded, original_size, last_file.lower()


    def _make_6ch_inputs(self, images, exposures):
        try:
            exp_actual = np.array([2 ** float(e) for e in exposures])
        except Exception:
            exp_actual = np.ones(len(images))
            self.logger.info("    [WARNING] Exposure parse failed, defaulting to 1.0")
        gamma = 2.2
        result = []
        for idx, img in enumerate(images):
            img  = np.clip(img, 0.0, 1.0)
            exp  = float(exp_actual[idx]) if idx < len(exp_actual) else 1.0
            hdr  = np.clip(np.power(img, gamma) / (exp + 1e-8), 0.0, 1.0)
            result.append(np.concatenate([hdr, img], axis=2).astype(np.float32))
        return result

    # ── Method 1: Full-Single ──────────────────────────────────────────
    def method_full_single(self, images, exposures):
        self.logger.info("  [METHOD: FULL-SINGLE - Original Resolution]")
        orig_h, orig_w = images[0].shape[:2]
        pad_h = ((orig_h + MODEL_WINDOW_SIZE - 1) // MODEL_WINDOW_SIZE) * MODEL_WINDOW_SIZE
        pad_w = ((orig_w + MODEL_WINDOW_SIZE - 1) // MODEL_WINDOW_SIZE) * MODEL_WINDOW_SIZE
        self.logger.info(f"    Original: {orig_w}x{orig_h}  ->  Padded: {pad_w}x{pad_h} (8-aligned)")

        inputs_6ch = self._make_6ch_inputs(images, exposures)
        padded_inputs, pad_info = [], None
        for idx, inp in enumerate(inputs_6ch):
            padded, info = pad_image(inp, pad_h, pad_w, pad_value=0.0)
            padded_inputs.append(padded)
            if pad_info is None:
                pad_info = info
            if info['top'] > 0 or info['left'] > 0:
                self.logger.info(f"    - Image {idx+1}: padded (top={info['top']}, bottom={info['bottom']}, left={info['left']}, right={info['right']})")

        return {'type': 'single', 'images': padded_inputs, 'pad_info': pad_info, 'original_size': (orig_w, orig_h)}

    # ── Method 2: Full-Patch ───────────────────────────────────────────
    def method_full_patches(self, images, exposures, patch_size=256, overlap=32):
        self.logger.info(f"  [METHOD: FULL-PATCH - Patch-based]")
        self.logger.info(f"    Patch size: {patch_size}x{patch_size}, Overlap: {overlap}px")
        orig_h, orig_w = images[0].shape[:2]
        pad_h = ((orig_h + patch_size - 1) // patch_size) * patch_size
        pad_w = ((orig_w + patch_size - 1) // patch_size) * patch_size
        self.logger.info(f"    Original: {orig_w}x{orig_h}  ->  Padded: {pad_w}x{pad_h} ({patch_size}-aligned)")

        inputs_6ch = self._make_6ch_inputs(images, exposures)
        padded_inputs, pad_info = [], None
        for idx, inp in enumerate(inputs_6ch):
            padded, info = pad_image(inp, pad_h, pad_w, pad_mode='reflect')  # reflect: model sıfır görmez
            padded_inputs.append(padded)
            if pad_info is None:
                pad_info = info
            if info['top'] > 0 or info['left'] > 0:
                self.logger.info(f"    - Image {idx+1}: padded (top={info['top']}, bottom={info['bottom']}, left={info['left']}, right={info['right']})")

        patches_per_image = [create_patches(img, patch_size, overlap) for img in padded_inputs]
        num_patches = len(patches_per_image[0])
        self.logger.info(f"    Total patches: {num_patches} per image")

        return {
            'type': 'patch',
            'patches_per_image': patches_per_image,
            'images_6ch_orig': inputs_6ch,   # global ref pass icin orijinal boyut 6ch inputlar
            'pad_info': pad_info,
            'padded_size': (pad_h, pad_w),
            'patch_size': patch_size,
            'overlap': overlap,
            'original_size': (orig_w, orig_h),
        }

    # ── Forward: Single ───────────────────────────────────────────────
    def run_forward(self, model, device, images_6ch):
        if len(images_6ch) != 3:
            raise ValueError(f"Model 3 resim bekliyor, gelen: {len(images_6ch)}")

        def to_t(arr):
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(device)

        x1, x2, x3 = to_t(images_6ch[0]), to_t(images_6ch[1]), to_t(images_6ch[2])
        self.logger.info(f"    Input tensors: x1={list(x1.shape)}, x2={list(x2.shape)}, x3={list(x3.shape)}")
        t0 = time.perf_counter()
        try:
            import onnxruntime as _ort
            _is_onnx = isinstance(model, _ort.InferenceSession)
        except ImportError:
            _is_onnx = False
        if _is_onnx:
            feeds = {
                'x1': x1.cpu().numpy(),
                'x2': x2.cpu().numpy(),
                'x3': x3.cpu().numpy(),
            }
            out_np = model.run(['hdr_out'], feeds)[0]  # (1,3,H,W)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.logger.info(f"    Output shape: {list(out_np.shape)}")
            self.logger.info(f"    Inference time: {elapsed_ms:.1f} ms")
            result = out_np.squeeze(0).transpose(1, 2, 0)
        else:
            with torch.no_grad():
                out = model(x1, x2, x3)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.logger.info(f"    Output tensor: {list(out.shape)}")
            self.logger.info(f"    Inference time: {elapsed_ms:.1f} ms")
            result = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        # Model BGR çıktı üretiyor (BGR girişle eğitildi) → HDR kayıt için RGB'ye çevir
        result = result[:, :, ::-1].copy()
        return result, elapsed_ms

    # ── Forward: Patch ────────────────────────────────────────────────
    def run_forward_patches(self, model, device, result):
        patches_per_image = result['patches_per_image']
        patch_size = result['patch_size']
        overlap    = result['overlap']
        pad_h, pad_w = result['padded_size']
        num_patches  = len(patches_per_image[0])
        self.logger.info(f"    Running {num_patches} patches through model...")

        def to_t(arr):
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(device)

        try:
            import onnxruntime as _ort
            _is_onnx_sess = isinstance(model, _ort.InferenceSession)
        except ImportError:
            _is_onnx_sess = False

        output_patches = []
        t0 = time.perf_counter()
        for i in range(num_patches):
            coords = patches_per_image[0][i]['coords']
            x1 = to_t(patches_per_image[0][i]['patch'])
            x2 = to_t(patches_per_image[1][i]['patch'])
            x3 = to_t(patches_per_image[2][i]['patch'])
            if _is_onnx_sess:
                feeds = {'x1': x1.cpu().numpy(), 'x2': x2.cpu().numpy(), 'x3': x3.cpu().numpy()}
                out_np = model.run(['hdr_out'], feeds)[0].squeeze(0).transpose(1, 2, 0)
            else:
                with torch.no_grad():
                    out = model(x1, x2, x3)
                out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_np = out_np[:, :, ::-1].copy()  # BGR→RGB
            output_patches.append({'output': out_np, 'coords': coords})

            # Yerinde progress bar — sadece terminale, log dosyasına düşmez
            done      = i + 1
            bar_len   = 30
            filled    = int(bar_len * done / num_patches)
            bar       = '█' * filled + '░' * (bar_len - filled)
            pct       = done / num_patches * 100
            elapsed   = (time.perf_counter() - t0)
            eta       = (elapsed / done) * (num_patches - done) if done > 0 else 0
            print(f"\r    [{bar}] {done}/{num_patches}  {pct:5.1f}%  "
                  f"ETA: {eta:5.1f}s ", end='', flush=True)

        print()   # progress bar satırını kapat (bir alt satıra geç)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.logger.info(f"    Total patch inference time: {elapsed_ms:.1f} ms")
        stitched = stitch_patches(output_patches, (pad_h, pad_w), patch_size, overlap)
        return stitched, elapsed_ms

    # ── Histogram Matching ────────────────────────────────────────────
    @staticmethod
    def histogram_match(source: np.ndarray, reference: np.ndarray, n_bins: int = 256) -> np.ndarray:
        """
        source'un renk/parlaklık dağılımını reference'a eşitle.
        Her kanalı bağımsız olarak işler.

        Kullanım: patch çıktısını (karanlık, dar aralık) global referans
        (single/downscaled geçiş) ile eşitle → global ton + lokal detay.

        Args:
            source:    Eşleştirilecek görüntü   [H, W, 3] float32
            reference: Hedef dağılım             [H2, W2, 3] float32
            n_bins:    Histogram çözünürlüğü
        Returns:
            matched: source ile aynı boyut, reference dağılımında  [H, W, 3]
        """
        matched = np.zeros_like(source)
        for c in range(source.shape[2]):
            src_ch = source[:, :, c].ravel()
            ref_ch = reference[:, :, c].ravel()

            # CDF hesapla
            src_hist, bin_edges = np.histogram(src_ch, bins=n_bins, range=(0.0, 1.0))
            ref_hist, _         = np.histogram(ref_ch, bins=n_bins, range=(0.0, 1.0))

            src_cdf = np.cumsum(src_hist).astype(np.float64)
            ref_cdf = np.cumsum(ref_hist).astype(np.float64)
            src_cdf /= src_cdf[-1]
            ref_cdf /= ref_cdf[-1]

            # Her source bin değerini reference CDF'ine göre yeniden eşle
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            lut = np.interp(src_cdf, ref_cdf, bin_centers)

            src_indices = np.clip(
                np.searchsorted(bin_edges[1:], source[:, :, c]), 0, n_bins - 1
            )
            matched[:, :, c] = lut[src_indices]

        return matched.astype(np.float32)

    def run_forward_patches_with_global_ref(
        self, model, device, result: dict, ref_size: int = 256,
        use_histogram_matching: bool = True
    ) -> tuple:
        """
        İki (veya tek) aşamalı patch inference:
          1. [İsteğe bağlı] Tüm resmi ref_size x ref_size'a downscale et → single pass → global referans
          2. Patch-based inference → detaylı yüksek çözünürlük
          3. [İsteğe bağlı] Patch çıktısını global referansa histogram matching ile eşleştir

        use_histogram_matching=False ise Adım 1 ve 3 atlanır,
        sadece patch inference çıktısı döndürülür.
        """
        from src.image_preprocessing import unpad_image as _unpad

        ref_ms = 0.0

        if use_histogram_matching:
            # ── Adım 1: Global referans ──────────────────────────────────
            self.logger.info(f"    [GLOBAL REF] Running {ref_size}x{ref_size} reference pass...")
            images_6ch_orig = result['images_6ch_orig']
            ref_inputs = []
            for inp in images_6ch_orig:
                ref_ch_arr = np.zeros((ref_size, ref_size, 6), dtype=np.float32)
                for ch in range(6):
                    ch_pil   = Image.fromarray(inp[:, :, ch], mode='F')
                    ch_small = ch_pil.resize((ref_size, ref_size), Image.Resampling.LANCZOS)
                    ref_ch_arr[:, :, ch] = np.array(ch_small, dtype=np.float32)
                ref_inputs.append(ref_ch_arr)
            global_ref, ref_ms = self.run_forward(model, device, ref_inputs)
            self.logger.info(f"    [GLOBAL REF] Done in {ref_ms:.1f} ms  "
                             f"range: [{global_ref.min():.3f}, {global_ref.max():.3f}]")
        else:
            self.logger.info(f"    [GLOBAL REF] Skipped (histogram_matching=false)")

        # ── Adım 2: Patch inference ──────────────────────────────────
        pred_padded, patch_ms = self.run_forward_patches(model, device, result)
        pred_unpadded = _unpad(pred_padded, result['pad_info'])
        self.logger.info(f"    [PATCH OUT]  range: [{pred_unpadded.min():.3f}, {pred_unpadded.max():.3f}]")

        if use_histogram_matching:
            # ── Adım 3: Histogram matching ───────────────────────────────
            pred_matched = self.histogram_match(pred_unpadded, global_ref)
            self.logger.info(f"    [MATCHED]    After matching:  "
                             f"range: [{pred_matched.min():.3f}, {pred_matched.max():.3f}]")
            return pred_matched, ref_ms + patch_ms

        return pred_unpadded, patch_ms

    # ── Model yükleme ─────────────────────────────────────────────────
    def load_model(self, model_name):
        model_info = self.model_registry['models'].get(model_name)
        if not model_info:
            self.logger.info(f"  [ERROR] '{model_name}' registry'de bulunamadi")
            return None, None

        model_config    = model_info.get('config', {})
        pytorch_info    = model_info.get('variants', {}).get('pytorch', {})
        checkpoint_path = pytorch_info.get('checkpoint', '')
        arch_info       = pytorch_info.get('architecture', {})
        arch_file       = arch_info.get('file', '')
        arch_name       = arch_info.get('name', '')

        if not os.path.exists(checkpoint_path):
            self.logger.info(f"  [ERROR] Checkpoint bulunamadi: {checkpoint_path}")
            return None, None
        if not os.path.exists(arch_file):
            self.logger.info(f"  [ERROR] Architecture dosyasi bulunamadi: {arch_file}")
            return None, None

        device_str = self.benchmark_config.get('inference', {}).get('device', 'cpu')
        device = torch.device(device_str)
        try:
            spec        = importlib.util.spec_from_file_location(arch_name, arch_file)
            arch_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(arch_module)
            model = arch_module.HDRTransformer(
                embed_dim = model_config.get('embed_dim', 60),
                depths    = model_config.get('depths', [6, 6, 6]),
                num_heads = model_config.get('num_heads', [6, 6, 6]),
                mlp_ratio = model_config.get('mlp_ratio', 4),
                in_chans  = model_config.get('in_chans', 6),
            )
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint.get('state_dict', checkpoint)
            state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            self.logger.info(f"  [✓] Model yuklendi: {model_name} ({device_str.upper()})")
            return model, device
        except Exception as e:
            self.logger.info(f"  [ERROR] Model yukleme basarisiz ({model_name}): {e}")
            return None, None

    # ── ONNX Model yükleme ────────────────────────────────────────────
    def load_model_onnx(self, model_name, variant_key='onnx'):
        """ONNX / ONNX_INT8 checkpoint'ini onnxruntime ile yükle.

        Args:
            model_name:  registry'deki model anahtarı
            variant_key: 'onnx' veya 'onnx_int8'

        Returns:
            (session, device) — hata durumunda (None, None)
        """
        try:
            import onnxruntime as ort
        except ImportError:
            self.logger.info("  [ERROR] onnxruntime kurulu değil (pip install onnxruntime)")
            return None, None

        model_info = self.model_registry['models'].get(model_name)
        if not model_info:
            self.logger.info(f"  [ERROR] '{model_name}' registry'de bulunamadi")
            return None, None

        variant_info    = model_info.get('variants', {}).get(variant_key, {})
        checkpoint_path = variant_info.get('checkpoint', '')

        if not checkpoint_path:
            self.logger.info(f"  [ERROR] {model_name}/{variant_key}: checkpoint tanımlı değil")
            return None, None
        if not os.path.exists(checkpoint_path):
            self.logger.info(f"  [ERROR] {model_name}/{variant_key}: checkpoint bulunamadı ({checkpoint_path})")
            return None, None

        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # CPU provider — GPU istenirse 'CUDAExecutionProvider' eklenebilir
            providers = ['CPUExecutionProvider']
            session   = ort.InferenceSession(checkpoint_path, sess_options=sess_opts, providers=providers)
            device    = torch.device('cpu')
            self.logger.info(
                f"  [✓] ONNX model yuklendi: {model_name} [{variant_key.upper()}]  "
                f"({checkpoint_path})"
            )
            return session, device
        except Exception as e:
            self.logger.info(f"  [ERROR] ONNX yukleme basarisiz ({model_name}/{variant_key}): {e}")
            return None, None


# ======================================================================
def run_inference_test(logger, format_configs, benchmark_config, model_registry, get_exposure_values):

    INFERENCE_METHOD      = 'both'
    PATCH_SIZES           = [256]
    PATCH_OVERLAP         = 32
    SAVE_RESULTS          = True
    USE_HISTOGRAM_MATCHING = benchmark_config.get('inference', {}).get('histogram_matching', True)

    # Tone-mapping ayarları
    _tm_cfg   = benchmark_config.get('tonemapping', {})
    SAVE_JPG  = _tm_cfg.get('enabled',  False)
    TM_GAMMA  = float(_tm_cfg.get('gamma',    2.2))
    TM_EXPO   = float(_tm_cfg.get('exposure', 1.0))
    TM_QUAL   = int(_tm_cfg.get('quality',   95))

    # Hangi modlar çalışacak?
    run_single = INFERENCE_METHOD in ('single', 'both')
    run_patch  = INFERENCE_METHOD in ('patch',  'both')

    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 4: Testing Model Inference")
    logger.info(f"=====================================================\n")
    logger.info(f"[INFO] Inference Method    : {INFERENCE_METHOD.upper()}")
    if run_patch:
        logger.info(f"[INFO] Patch Sizes         : {PATCH_SIZES}  Overlap: {PATCH_OVERLAP}px")
        logger.info(f"[INFO] Histogram Matching  : {'ENABLED' if USE_HISTOGRAM_MATCHING else 'DISABLED'}")
    _tm_status = f"ENABLED (gamma={TM_GAMMA}, exp={TM_EXPO})" if SAVE_JPG else "DISABLED"
    logger.info(f"[INFO] Tonemapped JPG      : {_tm_status}")

    try:
        # ── 4.1 Tüm geçerli dataset'leri topla ───────────────────────
        dataset_base  = benchmark_config['run_config']['dataset_base']
        valid_datasets = []   # [(format_name, image_set_dir, image_files, exp_values, exp_source)]

        for format_name in format_configs['formats']:
            format_dir = os.path.join(dataset_base, format_name)
            if not os.path.exists(format_dir):
                continue
            for image_set in sorted(d for d in os.listdir(format_dir)
                                    if os.path.isdir(os.path.join(format_dir, d))):
                image_set_dir = os.path.join(format_dir, image_set)
                extensions    = format_configs['formats'][format_name].get('extensions', [])
                image_files   = [f for f in os.listdir(image_set_dir)
                                 if os.path.isfile(os.path.join(image_set_dir, f))
                                 and any(f.lower().endswith(ext) for ext in extensions)]
                exp_txt_path  = os.path.join(image_set_dir, 'input_exp.txt')
                exp_values, exp_source, exp_count = get_exposure_values(
                    image_set_dir, exp_txt_path, image_files
                )
                if len(image_files) == 3 and exp_count == 3 and exp_source is not None:
                    valid_datasets.append(
                        (format_name, image_set_dir, image_files, exp_values, exp_source)
                    )

        if not valid_datasets:
            logger.info("[WARNING] Gecerli test dataset'i bulunamadi")
            return

        logger.info(f"[INFO] {len(valid_datasets)} gecerli dataset bulundu\n")

        # ── Hedef modeller (bir kez belirlenir) ───────────────────────
        target_models = [
            name for name, info in model_registry.get('models', {}).items()
            if info.get('is_used', False)
        ]
        if not target_models:
            logger.info("  [WARNING] is_used:true olan model bulunamadi, inference atlandi")
            return

        engine = InferenceEngine(logger, format_configs, benchmark_config, model_registry)

        # ── 4.2–4.5  Her dataset için döngü ───────────────────────────
        for format_name, image_set_dir, image_files, exp_values, exp_source in valid_datasets:
            set_name = os.path.basename(image_set_dir)
            logger.info(f"\n{'='*54}")
            logger.info(f"[DATASET] {format_name}/{set_name}")
            logger.info(f"{'='*54}")

            extensions    = format_configs['formats'][format_name].get('extensions', [])
            sorted_files  = sorted(f for f in image_files
                                   if any(f.lower().endswith(ext) for ext in extensions))
            ordered_files, ordered_exps = engine.order_images_by_exposure(sorted_files, exp_values)

            logger.info(f"  [LOAD] Loading images...")
            loaded_images, original_size, file_ext = engine.load_and_prepare_images(
                ordered_files, image_set_dir
            )

            # Preprocessing (tüm gerekli prep'ler önceden hazırlanır)
            single_prep = engine.method_full_single(loaded_images, ordered_exps) if run_single else None

            patch_preps = {}
            if run_patch:
                for ps in PATCH_SIZES:
                    logger.info(f"")
                    patch_preps[ps] = engine.method_full_patches(
                        loaded_images, ordered_exps, ps, PATCH_OVERLAP
                    )

            saved_files = []

            # ── Her model ve variantları ────────────────────────────
            for model_name in target_models:
                model_info_reg = model_registry.get('models', {}).get(model_name, {})
                variants_cfg   = model_info_reg.get('variants', {})

                variants_to_run = []   # [(variant_key, result_suffix)]
                if 'pytorch' in variants_cfg:
                    variants_to_run.append(('pytorch', model_name))
                if 'onnx' in variants_cfg:
                    _oc = variants_cfg['onnx'].get('checkpoint', '')
                    if os.path.exists(_oc):
                        variants_to_run.append(('onnx', f"{model_name}_onnx"))
                    else:
                        logger.info(f"  [SKIP] {model_name}/onnx: checkpoint yok ({_oc})")
                if 'onnx_int8' in variants_cfg:
                    _ic = variants_cfg['onnx_int8'].get('checkpoint', '')
                    if os.path.exists(_ic):
                        variants_to_run.append(('onnx_int8', f"{model_name}_onnx_int8"))
                    else:
                        logger.info(f"  [SKIP] {model_name}/onnx_int8: checkpoint yok ({_ic})")

                for variant_key, result_suffix in variants_to_run:
                    logger.info(f"\n  [MODEL] {model_name}  [{variant_key.upper()}]")
                    if variant_key == 'pytorch':
                        model, device = engine.load_model(model_name)
                    else:
                        model, device = engine.load_model_onnx(model_name, variant_key)
                    if model is None:
                        continue

                    result_dir = os.path.join("result", format_name, set_name, result_suffix)
                    if SAVE_RESULTS:
                        os.makedirs(result_dir, exist_ok=True)

                    timing   = {}
                    ram_data = {}   # output_type → {'ram_mb': float, 'estimated': bool}

                    orig_pixels = loaded_images[0].shape[0] * loaded_images[0].shape[1]
                    orig_mp     = orig_pixels / 1_000_000
                    max_single_mp = benchmark_config.get('inference', {}).get('max_single_mp', None)
                    model_cfg_now = model_registry.get('models', {}).get(model_name, {}).get('config', {})

                    # Single pass
                    if run_single:
                        # ── RAM limit kontrolü ────────────────────────────
                        if max_single_mp is not None and orig_mp > max_single_mp:
                            est_mb = estimate_ram_mb(
                                loaded_images[0].shape[0], loaded_images[0].shape[1], model_cfg_now
                            )
                            logger.info(
                                f"  [SKIP] SINGLE mod atlandı: {orig_mp:.1f} MP > "
                                f"{max_single_mp} MP limit  "
                                f"(tahmini RAM: {est_mb:.0f} MB)"
                            )
                            timing['output_single']   = None       # limit aşıldı
                            ram_data['output_single'] = {'ram_mb': est_mb, 'estimated': True,
                                                         'limit_exceeded': True}
                        else:
                            logger.info(f"  [FORWARD: SINGLE]")
                            # ── E2E zamanlayıcı: yükleme sonrası, 6ch+pad+forward+unpad dahil ──
                            _e2e_t0 = time.perf_counter()
                            _imgs_6ch_s = engine._make_6ch_inputs(loaded_images, ordered_exps)
                            _pad_h_s = ((loaded_images[0].shape[0] + MODEL_WINDOW_SIZE - 1) // MODEL_WINDOW_SIZE) * MODEL_WINDOW_SIZE
                            _pad_w_s = ((loaded_images[0].shape[1] + MODEL_WINDOW_SIZE - 1) // MODEL_WINDOW_SIZE) * MODEL_WINDOW_SIZE
                            from src.image_preprocessing import pad_image as _pad_fn
                            _padded_s, _pad_info_s = [], None
                            for _inp in _imgs_6ch_s:
                                _p, _info = _pad_fn(_inp, _pad_h_s, _pad_w_s, pad_mode='constant', pad_value=0.0)
                                _padded_s.append(_p)
                                if _pad_info_s is None: _pad_info_s = _info
                            def _run_single():
                                pred_padded_, ms_ = engine.run_forward(model, device, _padded_s)
                                pred_np_ = unpad_image(pred_padded_, _pad_info_s)
                                return pred_np_, ms_
                            (pred_np, ms), peak_mb = _measure_peak_ram_mb(_run_single)
                            e2e_ms_single = (time.perf_counter() - _e2e_t0) * 1000
                            out_h, out_w = pred_np.shape[:2]
                            logger.info(
                                f"  [✓] single  {out_w}x{out_h}  "
                                f"range: [{pred_np.min():.3f}, {pred_np.max():.3f}]  "
                                f"(forward: {ms:.0f} ms | e2e: {e2e_ms_single:.0f} ms)  "
                                f"RAM: {peak_mb if peak_mb is not None else '?'} MB"
                            )
                            timing['output_single']       = round(ms, 1)
                            timing['output_single_e2e']   = round(e2e_ms_single, 1)
                            ram_data['output_single'] = {
                                'ram_mb':        peak_mb if peak_mb is not None
                                                 else estimate_ram_mb(out_h, out_w, model_cfg_now),
                                'estimated':     peak_mb is None,
                                'limit_exceeded': False,
                            }
                            if SAVE_RESULTS:
                                path = os.path.join(result_dir, "output_single.hdr")
                                save_hdr(path, pred_np)
                                logger.info(f"  [SAVED] {path}")
                                if SAVE_JPG:
                                    jpg = save_tonemapped_jpg(path, pred_np, TM_GAMMA, TM_EXPO, TM_QUAL)
                                    logger.info(f"  [SAVED] {jpg} (tonemapped)")
                                logger.info("")
                                saved_files.append(path)

                    # Patch pass (her size için)
                    if run_patch:
                        for ps in PATCH_SIZES:
                            logger.info(f"  [FORWARD: PATCH {ps}x{ps}]")
                            # ── E2E zamanlayıcı: 6ch+pad+patch oluşturma+forward+stitch+unpad+histogram dahil ──
                            _e2e_t0_p = time.perf_counter()
                            _imgs_6ch_p = engine._make_6ch_inputs(loaded_images, ordered_exps)
                            _pad_h_p = ((loaded_images[0].shape[0] + ps - 1) // ps) * ps
                            _pad_w_p = ((loaded_images[0].shape[1] + ps - 1) // ps) * ps
                            from src.image_preprocessing import pad_image as _pad_fn2, create_patches as _cp
                            _padded_p, _pad_info_p = [], None
                            for _inp in _imgs_6ch_p:
                                _pp, _pinfo = _pad_fn2(_inp, _pad_h_p, _pad_w_p, pad_mode='reflect')
                                _padded_p.append(_pp)
                                if _pad_info_p is None: _pad_info_p = _pinfo
                            _patches_p = [_cp(img, ps, PATCH_OVERLAP) for img in _padded_p]
                            _e2e_prep_ms = (time.perf_counter() - _e2e_t0_p) * 1000
                            _patch_result = {
                                'type': 'patch',
                                'patches_per_image': _patches_p,
                                'images_6ch_orig':   _imgs_6ch_p,
                                'pad_info':          _pad_info_p,
                                'padded_size':       (_pad_h_p, _pad_w_p),
                                'patch_size':        ps,
                                'overlap':           PATCH_OVERLAP,
                                'original_size':     (loaded_images[0].shape[1], loaded_images[0].shape[0]),
                            }
                            def _run_patch(ps_=ps, _pr=_patch_result):
                                return engine.run_forward_patches_with_global_ref(
                                    model, device, _pr, ref_size=256,
                                    use_histogram_matching=USE_HISTOGRAM_MATCHING
                                )
                            (pred_np, ms), peak_mb = _measure_peak_ram_mb(_run_patch)
                            e2e_ms_patch = _e2e_prep_ms + ms   # prep + forward+stitch+histogram
                            out_h, out_w = pred_np.shape[:2]
                            logger.info(
                                f"  [✓] patch{ps}  {out_w}x{out_h}  "
                                f"range: [{pred_np.min():.3f}, {pred_np.max():.3f}]  "
                                f"(forward: {ms:.0f} ms | e2e: {e2e_ms_patch:.0f} ms)  "
                                f"RAM: {peak_mb if peak_mb is not None else '?'} MB"
                            )
                            timing[f'output_patch{ps}']         = round(ms, 1)
                            timing[f'output_patch{ps}_e2e']     = round(e2e_ms_patch, 1)
                            ram_data[f'output_patch{ps}'] = {
                                'ram_mb':        peak_mb if peak_mb is not None
                                                 else estimate_ram_mb(out_h, out_w, model_cfg_now),
                                'estimated':     peak_mb is None,
                                'limit_exceeded': False,
                            }
                            if SAVE_RESULTS:
                                path = os.path.join(result_dir, f"output_patch{ps}.hdr")
                                save_hdr(path, pred_np)
                                logger.info(f"  [SAVED] {path}")
                                if SAVE_JPG:
                                    jpg = save_tonemapped_jpg(path, pred_np, TM_GAMMA, TM_EXPO, TM_QUAL)
                                    logger.info(f"  [SAVED] {jpg} (tonemapped)")
                                logger.info("")
                                saved_files.append(path)

                    # timing.json + ram.json kaydet
                    if SAVE_RESULTS and timing:
                        with open(os.path.join(result_dir, "timing.json"), 'w') as _tf:
                            json.dump(timing, _tf, indent=2)
                    if SAVE_RESULTS and ram_data:
                        with open(os.path.join(result_dir, "ram.json"), 'w') as _rf:
                            json.dump(ram_data, _rf, indent=2)

                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

            # Metadata (dataset başına)
            if SAVE_RESULTS:
                meta = {
                    'method':          INFERENCE_METHOD,
                    'patch_sizes':     PATCH_SIZES if run_patch else [],
                    'patch_overlap':   PATCH_OVERLAP if run_patch else None,
                    'original_size':   list(original_size),
                    'file_format':     file_ext,
                    'exposure_source': exp_source,
                    'exposures':       ordered_exps,
                    'models_tested':   target_models,
                    'saved_files':     saved_files,
                }
                metadata_path = os.path.join(image_set_dir, 'inference_metadata.json')
                with open(metadata_path, 'w') as f:
                    json.dump(meta, f, indent=2)
                logger.info(f"\n  [METADATA] Original: {original_size[0]}x{original_size[1]}  "
                            f"Exposures: {ordered_exps} (from {exp_source})")
                logger.info(f"  [SAVED] Metadata -> {metadata_path}")

    except Exception as e:
        logger.info(f"[ERROR] Inference test failed: {str(e)}")
        import traceback
        logger.info(traceback.format_exc())





