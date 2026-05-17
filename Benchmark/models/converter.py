"""
ONNX Converter — HDR Transformer Model Registry
================================================
Kullanım:
    python models/converter.py                        # tüm modeller (FP32 + INT8)
    python models/converter.py --model baseline       # tek model
    python models/converter.py --no-quantize          # sadece FP32 ONNX
    python models/converter.py --input-size 256       # özel giriş boyutu
    python models/converter.py --opset 17             # ONNX opset
    python models/converter.py --force                # mevcut .onnx üzerine yaz
    python models/converter.py --no-verify            # export sonrası doğrulama yapma

Registry'den okunan bilgiler:
    variants.pytorch.checkpoint   → yüklenecek .pth dosyası
    variants.pytorch.architecture → mimari dosyası ve sınıf adı
    variants.onnx.checkpoint      → çıktı FP32 .onnx yolu
    variants.onnx_int8.checkpoint → çıktı INT8 .onnx yolu (yoksa FP32 yolundan türetilir)
    config.*                      → model parametreleri (embed_dim, depths, ...)
"""

import os
import sys
import argparse
import importlib.util
import time

# Proje kökünü path'e ekle (models/ altından çalıştırılıyorsa)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Yardımcı fonksiyonlar
# ──────────────────────────────────────────────────────────────────────────────

def _col(text: str, code: str) -> str:
    """ANSI renkli terminal çıktısı."""
    codes = {
        'green':  '\033[92m',
        'red':    '\033[91m',
        'yellow': '\033[93m',
        'cyan':   '\033[96m',
        'bold':   '\033[1m',
        'reset':  '\033[0m',
    }
    return f"{codes.get(code, '')}{text}{codes['reset']}"


def _ok(msg: str):   print(f"  {_col('✓', 'green')}  {msg}")
def _err(msg: str):  print(f"  {_col('✗', 'red')}  {msg}")
def _warn(msg: str): print(f"  {_col('!', 'yellow')}  {msg}")
def _info(msg: str): print(f"  {_col('·', 'cyan')}  {msg}")


def _load_registry(registry_path: str) -> dict:
    with open(registry_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _load_model(model_key: str, model_info: dict, device: torch.device) -> torch.nn.Module:
    """
    Registry bilgisiyle modeli yükle.
    Her model kendi mimari dosyasına ve config'ine sahip olabilir.
    """
    cfg          = model_info.get('config', {})
    pytorch_info = model_info.get('variants', {}).get('pytorch', {})
    arch_info    = pytorch_info.get('architecture', {})
    arch_file    = arch_info.get('file', '')
    arch_name    = arch_info.get('name', model_key)
    ckpt_path    = pytorch_info.get('checkpoint', '')

    # Mutlak yola çevir (proje kökünden göreceli)
    arch_file = os.path.join(_PROJECT_ROOT, arch_file.lstrip('./'))
    ckpt_path = os.path.join(_PROJECT_ROOT, ckpt_path.lstrip('./'))

    if not os.path.exists(arch_file):
        raise FileNotFoundError(f"Mimari dosyası bulunamadı: {arch_file}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint bulunamadı: {ckpt_path}")

    # Mimariyi dinamik olarak yükle
    spec   = importlib.util.spec_from_file_location(arch_name, arch_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.HDRTransformer(
        embed_dim = cfg.get('embed_dim', 60),
        depths    = cfg.get('depths',    [6, 6, 6]),
        num_heads = cfg.get('num_heads', [6, 6, 6]),
        mlp_ratio = cfg.get('mlp_ratio', 4),
        in_chans  = cfg.get('in_chans',  6),
    )

    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _quantize_int8(fp32_path: str, int8_path: str) -> bool:
    """
    FP32 ONNX modelini dynamic quantization ile dönüştürür.
    onnxruntime.quantization.quantize_dynamic kullanır:
      - weight_type=QUInt8 → QLinearConv operatörü (CPU provider destekler)
      - QInt8 KULLANILMAZ: ConvInteger üretir, ORT CPU provider desteklemez
      - reduce_range=True  → Intel/ARM uyumluluğunu artırır
    Başarılıysa True, hatalıysa False döner.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        _err("onnxruntime.quantization bulunamadı  (pip install onnxruntime)")
        return False

    try:
        t0 = time.perf_counter()
        quantize_dynamic(
            model_input  = fp32_path,
            model_output = int8_path,
            weight_type  = QuantType.QUInt8,   # QLinearConv → CPU provider destekler
            reduce_range = True,               # Intel/ARM uyumluluğu için
        )
        quant_ms  = (time.perf_counter() - t0) * 1000
        size_fp32 = os.path.getsize(fp32_path) / (1024 ** 2)
        size_int8 = os.path.getsize(int8_path) / (1024 ** 2)
        ratio     = size_int8 / size_fp32 * 100
        _ok(
            f"INT8 (QUInt8/QLinearConv) quantization tamamlandı  ({quant_ms:.0f} ms)  "
            f"{size_fp32:.1f} MB → {size_int8:.1f} MB  ({ratio:.0f}%)"
        )
        return True
    except Exception as e:
        _err(f"INT8 quantization başarısız: {e}")
        return False


def _convert_one(
    model_key:   str,
    model_info:  dict,
    out_dir:     str,
    input_size:  int,
    opset:       int,
    force:       bool,
    verify:      bool,
    quantize:    bool,
    device:      torch.device,
) -> dict:
    """
    Tek bir modeli FP32 ONNX'e, ardından (quantize=True ise) INT8 ONNX'e çevirir.
    Döndürür: {'fp32': 'ok'|'failed'|'skipped', 'int8': 'ok'|'failed'|'skipped'|'n/a'}
    """
    result = {'fp32': 'skipped', 'int8': 'n/a'}

    variants     = model_info.get('variants', {})
    pytorch_info = variants.get('pytorch', {})
    onnx_info    = variants.get('onnx', {})
    int8_info    = variants.get('onnx_int8', {})

    registry_onnx_path = onnx_info.get('checkpoint', '')
    if not registry_onnx_path:
        _warn(f"[{model_key}] ONNX çıktı yolu registry'de tanımlı değil — atlanıyor")
        return result

    # ── FP32 çıktı yolu ──────────────────────────────────────────────
    onnx_filename = os.path.basename(registry_onnx_path)
    onnx_path     = os.path.join(out_dir, onnx_filename)

    # ── INT8 çıktı yolu ──────────────────────────────────────────────
    if int8_info.get('checkpoint'):
        int8_filename = os.path.basename(int8_info['checkpoint'])
    else:
        # Registry'de tanımlı değilse FP32 yolundan türet: foo.onnx → foo_int8.onnx
        stem          = onnx_filename.replace('.onnx', '')
        int8_filename = f"{stem}_int8.onnx"
    int8_path = os.path.join(out_dir, int8_filename)

    cfg      = model_info.get('config', {})
    in_chans = cfg.get('in_chans', 6)

    print()
    print(_col(f"  [{model_key}]", 'bold'))
    _info(f"Mimari : {pytorch_info.get('architecture', {}).get('file', '?')}")
    _info(f"Config : embed_dim={cfg.get('embed_dim')}  depths={cfg.get('depths')}  "
          f"num_heads={cfg.get('num_heads')}  mlp_ratio={cfg.get('mlp_ratio')}")
    _info(f"FP32   : {os.path.relpath(onnx_path, _PROJECT_ROOT)}")
    if quantize:
        _info(f"INT8   : {os.path.relpath(int8_path, _PROJECT_ROOT)}")
    _info(f"Giriş  : 3 × [{in_chans} × {input_size} × {input_size}]   opset={opset}")

    # ── FP32 zaten mevcutsa ve --force yoksa model yüklemeyi atla ──
    need_fp32_export = not os.path.exists(onnx_path) or force
    need_int8_export = quantize and (not os.path.exists(int8_path) or force)

    if not need_fp32_export and not need_int8_export:
        _warn(f"[{model_key}] Her iki ONNX dosyası da mevcut, atlanıyor  "
              f"(üzerine yazmak için --force kullanın)")
        result['fp32'] = 'skipped'
        result['int8'] = 'skipped' if quantize else 'n/a'
        return result

    # ── Model yükle (export veya quantize için gerekli) ──────────────
    model = None
    if need_fp32_export:
        try:
            t0    = time.perf_counter()
            model = _load_model(model_key, model_info, device)
            _ok(f"Model yüklendi  ({(time.perf_counter()-t0)*1000:.0f} ms)")
        except Exception as e:
            _err(f"Model yüklenemedi: {e}")
            result['fp32'] = 'failed'
            return result

        # Dummy input
        dummy = torch.zeros(1, in_chans, input_size, input_size, device=device)

        # Forward test
        try:
            with torch.no_grad():
                out = model(dummy, dummy, dummy)
            _ok(f"Forward test başarılı — çıktı: {list(out.shape)}")
        except Exception as e:
            _err(f"Forward testi başarısız: {e}")
            result['fp32'] = 'failed'
            return result

        # ── FP32 ONNX export ─────────────────────────────────────────
        os.makedirs(out_dir, exist_ok=True)
        try:
            import warnings
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(
                    model,
                    (dummy, dummy, dummy),
                    onnx_path,
                    opset_version       = opset,
                    input_names         = ['x1', 'x2', 'x3'],
                    output_names        = ['hdr_out'],
                    dynamic_axes        = {
                        'x1':      {0: 'batch', 2: 'height', 3: 'width'},
                        'x2':      {0: 'batch', 2: 'height', 3: 'width'},
                        'x3':      {0: 'batch', 2: 'height', 3: 'width'},
                        'hdr_out': {0: 'batch', 2: 'height', 3: 'width'},
                    },
                    do_constant_folding = True,
                    export_params       = True,
                    verbose             = False,
                    dynamo              = False,   # TorchScript exporter — dynamic_axes destekler
                )
            export_ms = (time.perf_counter() - t0) * 1000
            size_mb   = os.path.getsize(onnx_path) / (1024 ** 2)
            _ok(f"FP32 ONNX export tamamlandı  ({export_ms:.0f} ms, {size_mb:.1f} MB)")
            result['fp32'] = 'ok'
        except Exception as e:
            _err(f"FP32 ONNX export başarısız: {e}")
            result['fp32'] = 'failed'
            return result

        # ── FP32 doğrulama ───────────────────────────────────────────
        if verify:
            try:
                import onnx
                m = onnx.load(onnx_path)
                onnx.checker.check_model(m)
                _ok("FP32 ONNX model doğrulandı (onnx.checker)")
            except ImportError:
                _warn("onnx paketi yok, doğrulama atlandı  (pip install onnx)")
            except Exception as e:
                _err(f"FP32 ONNX doğrulama hatası: {e}")
                result['fp32'] = 'failed'
                return result
    else:
        _warn(f"FP32 zaten mevcut, atlanıyor: {os.path.relpath(onnx_path, _PROJECT_ROOT)}")
        result['fp32'] = 'skipped'

    # ── INT8 quantization ────────────────────────────────────────────
    if quantize:
        if need_int8_export:
            _info(f"INT8 dynamic quantization başlatılıyor...")
            ok = _quantize_int8(onnx_path, int8_path)
            result['int8'] = 'ok' if ok else 'failed'
        else:
            _warn(f"INT8 zaten mevcut, atlanıyor: {os.path.relpath(int8_path, _PROJECT_ROOT)}")
            result['int8'] = 'skipped'
    else:
        result['int8'] = 'n/a'

    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='HDR Transformer → ONNX Converter (FP32 + INT8)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        '--registry',
        default=os.path.join(_PROJECT_ROOT, 'config', 'model_registry.yaml'),
        help='model_registry.yaml yolu  (varsayılan: config/model_registry.yaml)',
    )
    p.add_argument(
        '--model', '-m',
        default=None,
        metavar='KEY',
        help='Sadece bu model anahtarını dönüştür (örn: baseline). '
             'Belirtilmezse is_used:true olan tüm modeller dönüştürülür.',
    )
    p.add_argument(
        '--all',
        action='store_true',
        help='is_used değerine bakılmaksızın kayıttaki tüm modelleri dönüştür',
    )
    p.add_argument(
        '--input-size', '-s',
        type=int,
        default=256,
        metavar='N',
        help='Export için kullanılacak dummy giriş boyutu HxW  (varsayılan: 256)',
    )
    p.add_argument(
        '--opset',
        type=int,
        default=17,
        help='ONNX opset versiyonu  (varsayılan: 17)',
    )
    p.add_argument(
        '--force', '-f',
        action='store_true',
        help='Mevcut .onnx dosyalarının üzerine yaz',
    )
    p.add_argument(
        '--no-verify',
        action='store_true',
        help='Export sonrası onnx.checker doğrulamasını atla',
    )
    p.add_argument(
        '--device',
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Export için kullanılacak cihaz  (varsayılan: cpu)',
    )
    quant_group = p.add_mutually_exclusive_group()
    quant_group.add_argument(
        '--quantize',
        action='store_true',
        default=True,
        help='FP32 ONNX export sonrası INT8 dynamic quantization uygula  (varsayılan: açık)',
    )
    quant_group.add_argument(
        '--no-quantize',
        action='store_true',
        help='INT8 quantization adımını atla, sadece FP32 ONNX üret',
    )
    return p.parse_args()


def main():
    args     = _parse_args()
    device   = torch.device(args.device)
    quantize = not args.no_quantize   # --no-quantize verilmişse False

    # ── Registry yükle ───────────────────────────────────────────────
    if not os.path.exists(args.registry):
        print(_col(f"Hata: Registry dosyası bulunamadı: {args.registry}", 'red'))
        sys.exit(1)

    registry = _load_registry(args.registry)
    all_models: dict = registry.get('models', {})

    # ── Hedef modelleri belirle ───────────────────────────────────────
    if args.model:
        if args.model not in all_models:
            print(_col(f"Hata: '{args.model}' registry'de bulunamadı.", 'red'))
            print(f"Mevcut modeller: {', '.join(all_models.keys())}")
            sys.exit(1)
        target = {args.model: all_models[args.model]}
    elif args.all:
        target = all_models
    else:
        # Sadece is_used: true olanlar
        target = {k: v for k, v in all_models.items() if v.get('is_used', False)}

    if not target:
        print(_col("Dönüştürülecek model bulunamadı.", 'yellow'))
        sys.exit(0)

    # ── Çıktı klasörü ────────────────────────────────────────────────
    out_dir = os.path.join(_SCRIPT_DIR, 'onnx')

    # ── Başlık ────────────────────────────────────────────────────────
    print()
    print(_col("═" * 62, 'bold'))
    print(_col("  HDR Transformer → ONNX Converter (FP32 + INT8)", 'bold'))
    print(_col("═" * 62, 'bold'))
    print(f"  Registry     : {os.path.relpath(args.registry, _PROJECT_ROOT)}")
    print(f"  Çıktı        : models/onnx/")
    print(f"  Modeller     : {', '.join(target.keys())}")
    print(f"  Giriş boyutu : {args.input_size}×{args.input_size}")
    print(f"  Opset        : {args.opset}  |  Cihaz: {args.device.upper()}")
    print(f"  Üzerine yaz  : {'Evet' if args.force else 'Hayır'}")
    print(f"  INT8 Quant   : {'Evet (dynamic)' if quantize else 'Hayır'}")
    print(_col("═" * 62, 'bold'))

    # ── Dönüşüm döngüsü ──────────────────────────────────────────────
    results  = {}
    t_total  = time.perf_counter()

    for model_key, model_info in target.items():
        # ONNX tanımı yoksa atla
        if 'onnx' not in model_info.get('variants', {}):
            print()
            _warn(f"[{model_key}] 'onnx' variant tanımlı değil — atlanıyor")
            results[model_key] = {'fp32': 'skipped', 'int8': 'n/a'}
            continue

        results[model_key] = _convert_one(
            model_key  = model_key,
            model_info = model_info,
            out_dir    = out_dir,
            input_size = args.input_size,
            opset      = args.opset,
            force      = args.force,
            verify     = not args.no_verify,
            quantize   = quantize,
            device     = device,
        )

    # ── Özet ─────────────────────────────────────────────────────────
    total_sec = time.perf_counter() - t_total

    print()
    print(_col("─" * 62, 'bold'))
    print(_col("  ÖZET", 'bold'))
    print(_col("─" * 62, 'bold'))

    STATUS_ICON  = {'ok': _col('✓', 'green'), 'failed': _col('✗', 'red'),
                    'skipped': _col('·', 'yellow'), 'n/a': _col('-', 'cyan')}
    STATUS_LABEL = {'ok': 'Dönüştürüldü', 'failed': 'Başarısız',
                    'skipped': 'Atlandı', 'n/a': 'Uygulanmadı'}

    fp32_ok = fp32_fail = int8_ok = int8_fail = 0
    for key, res in results.items():
        fp32_s = res.get('fp32', 'skipped')
        int8_s = res.get('int8', 'n/a')
        fp32_icon  = STATUS_ICON.get(fp32_s, '?')
        int8_icon  = STATUS_ICON.get(int8_s, '?')
        fp32_label = STATUS_LABEL.get(fp32_s, fp32_s)
        int8_label = STATUS_LABEL.get(int8_s, int8_s)
        print(f"  {fp32_icon}  {key:<42}  FP32: {fp32_label:<14}  INT8: {int8_icon} {int8_label}")
        if fp32_s == 'ok':    fp32_ok   += 1
        if fp32_s == 'failed': fp32_fail += 1
        if int8_s == 'ok':    int8_ok   += 1
        if int8_s == 'failed': int8_fail += 1

    print(_col("─" * 62, 'bold'))
    summary_parts = []
    if fp32_ok:   summary_parts.append(_col(f"FP32: {fp32_ok} başarılı", 'green'))
    if fp32_fail: summary_parts.append(_col(f"FP32: {fp32_fail} başarısız", 'red'))
    if int8_ok:   summary_parts.append(_col(f"INT8: {int8_ok} başarılı", 'green'))
    if int8_fail: summary_parts.append(_col(f"INT8: {int8_fail} başarısız", 'red'))
    print(f"  {' · '.join(summary_parts)}  ({total_sec:.1f}s)")
    print()

    sys.exit(0 if (fp32_fail + int8_fail) == 0 else 1)


if __name__ == '__main__':
    main()
