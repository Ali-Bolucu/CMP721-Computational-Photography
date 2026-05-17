"""
Step 5: Metrik hesaplama  — run_calculations()
Step 6: Sonuç çıktısı     — run_export()

Ground truth : dataset/{format}/{set_name}/gt.hdr
Kolonlar     : model | architecture | config_diff | process_type | psnr_l | psnr_mu | ssim_l | ssim_mu | time_ms
Gruplama     : model bazında — her model başında ayırıcı satır

process_type dönüşümü:
  output_single   → single
  output_patch128 → patch-128
  output_patch256 → patch-256
  output_patch512 → patch-512
"""

import os
import json
import csv
import numpy as np
from math import log10
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# ======================================================================
# HDR Yükleme
# ======================================================================

def _load_hdr(path: str) -> Optional[np.ndarray]:
    """Radiance RGBE (.hdr) → [H, W, 3] float32"""
    try:
        with open(path, 'rb') as f:
            data = f.read()
        lines, i = [], 0
        while i < len(data):
            end = data.index(b'\n', i)
            line = data[i:end].decode('ascii', errors='ignore').strip()
            i = end + 1
            lines.append(line)
            if line.startswith('-Y'):
                break
        parts = lines[-1].split()
        H, W = int(parts[1]), int(parts[3])
        rgbe  = np.frombuffer(data[i:], dtype=np.uint8).reshape(H, W, 4).astype(np.float32)
        exp   = rgbe[:, :, 3]
        scale = np.zeros_like(exp)
        valid = exp > 0
        scale[valid] = np.power(2.0, exp[valid] - 128.0 - 8.0)
        return (rgbe[:, :, :3] * scale[:, :, np.newaxis]).astype(np.float32)
    except Exception:
        return None


# ======================================================================
# Metrik Fonksiyonları
# ======================================================================

def _mu_law(x: np.ndarray, mu: float = 5000.0) -> np.ndarray:
    return np.log1p(mu * np.clip(x, 0, None)) / np.log1p(mu)

def _psnr(pred: np.ndarray, ref: np.ndarray) -> float:
    mse = np.mean((pred.astype(np.float64) - ref.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10 * log10((max(ref.max(), 1e-8) ** 2) / mse))

def _ssim_ch(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    top = max(a.max(), b.max(), 1e-8)
    C1, C2 = (0.01 * top) ** 2, (0.03 * top) ** 2
    win = np.outer(cv2.getGaussianKernel(11, 1.5), cv2.getGaussianKernel(11, 1.5)).astype(np.float64)
    a, b = a.astype(np.float64), b.astype(np.float64)
    mu1 = cv2.filter2D(a, -1, win)[5:-5, 5:-5]
    mu2 = cv2.filter2D(b, -1, win)[5:-5, 5:-5]
    s1  = cv2.filter2D(a**2, -1, win)[5:-5, 5:-5] - mu1**2
    s2  = cv2.filter2D(b**2, -1, win)[5:-5, 5:-5] - mu2**2
    s12 = cv2.filter2D(a*b,  -1, win)[5:-5, 5:-5] - mu1*mu2
    return float(np.mean(((2*mu1*mu2+C1)*(2*s12+C2)) / ((mu1**2+mu2**2+C1)*(s1+s2+C2)+1e-10)))

def _ssim(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean([_ssim_ch(pred[:,:,c], ref[:,:,c]) for c in range(3)]))

def _compute_metrics(pred: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    pm, rm = _mu_law(pred), _mu_law(ref)
    return {
        'psnr_l':  round(_psnr(pred, ref),  4),
        'psnr_mu': round(_psnr(pm,   rm),   4),
        'ssim_l':  round(_ssim(pred, ref),  4),
        'ssim_mu': round(_ssim(pm,   rm),   4),
    }


# ======================================================================
# Yardımcılar
# ======================================================================

def _output_type_to_process(output_type: str) -> str:
    """output_single → single,  output_patch256 → patch-256"""
    if output_type == 'output_single':
        return 'single'
    if output_type.startswith('output_patch'):
        size = output_type.replace('output_patch', '')
        return f'patch-{size}'
    return output_type

def _config_diff(model_cfg: dict, baseline_cfg: dict) -> str:
    """Baseline config'e göre değişen alanları kısa string olarak döndür."""
    diffs = []
    for k, v in model_cfg.items():
        bv = baseline_cfg.get(k)
        if v != bv:
            diffs.append(f"{k}={v}")
    return ', '.join(diffs) if diffs else '(same as baseline)'


# ======================================================================
# Step 5: Hesaplama
# ======================================================================

def run_calculations(logger, benchmark_config, model_registry) -> List[Dict]:
    """
    Step 5: result/ klasöründeki tüm HDR çıktıları için metrik hesapla.

    Ground truth = dataset/{format}/{set_name}/gt.hdr (her image set için)
    model_registry: config/architecture bilgisi + config diff için

    Döndürür: zenginleştirilmiş satır listesi (Step 6'ya geçirilir)
    """
    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 5: Calculating Metrics")
    logger.info(f"=====================================================\n")

    RESULT_BASE  = "result"
    DATASET_BASE = benchmark_config.get('run_config', {}).get('dataset_base', 'dataset')
    GT_FILENAME  = "gt.hdr"

    # Baseline config (diff hesabı için referans)
    models_cfg   = model_registry.get('models', {})
    baseline_cfg = models_cfg.get('baseline', {}).get('config', {})

    all_rows: List[Dict] = []

    if not os.path.exists(RESULT_BASE):
        logger.info(f"[WARNING] '{RESULT_BASE}/' klasörü bulunamadı")
        return all_rows

    for fmt in sorted(os.listdir(RESULT_BASE)):
        fmt_dir = os.path.join(RESULT_BASE, fmt)
        if not os.path.isdir(fmt_dir):
            continue

        for set_name in sorted(os.listdir(fmt_dir)):
            set_dir = os.path.join(fmt_dir, set_name)
            if not os.path.isdir(set_dir):
                continue

            logger.info(f"[IMAGE SET] {fmt}/{set_name}")

            # Ground truth: dataset/{fmt}/{set_name}/gt.hdr
            gt_path = os.path.join(DATASET_BASE, fmt, set_name, GT_FILENAME)
            if not os.path.exists(gt_path):
                logger.info(f"  [WARNING] Ground truth bulunamadı: {gt_path}")
                continue
            gt = _load_hdr(gt_path)
            if gt is None:
                logger.info(f"  [WARNING] Ground truth okunamadı: {gt_path}")
                continue
            logger.info(f"  [GT] {gt_path}  shape={gt.shape}  "
                        f"range=[{gt.min():.3f}, {gt.max():.3f}]")


            for model_name in sorted(os.listdir(set_dir)):
                model_dir = os.path.join(set_dir, model_name)
                if not os.path.isdir(model_dir):
                    continue

                # model_registry bilgisi — _onnx / _onnx_int8 suffix'ini soy
                _base_name = model_name
                if model_name.endswith('_onnx_int8'):
                    _base_name = model_name[:-len('_onnx_int8')]
                elif model_name.endswith('_onnx'):
                    _base_name = model_name[:-len('_onnx')]
                reg_info  = models_cfg.get(_base_name, models_cfg.get(model_name, {}))
                model_cfg = reg_info.get('config', {})
                arch_name = (reg_info.get('variants', {})
                                     .get('pytorch', {})
                                     .get('architecture', {})
                                     .get('name', 'unknown'))
                cfg_diff  = _config_diff(model_cfg, baseline_cfg)

                # timing.json + ram.json oku
                timing: Dict[str, float] = {}
                timing_path = os.path.join(model_dir, 'timing.json')
                if os.path.exists(timing_path):
                    try:
                        with open(timing_path) as tf:
                            timing = json.load(tf)
                    except Exception:
                        pass

                ram_data: Dict = {}
                ram_path = os.path.join(model_dir, 'ram.json')
                if os.path.exists(ram_path):
                    try:
                        with open(ram_path) as rf:
                            ram_data = json.load(rf)
                    except Exception:
                        pass

                # metrics.json için toplanacak veri
                metrics_to_save: Dict[str, Dict] = {}

                # ── Limit aşılan satırları ekle (HDR dosyası yoktur) ──
                for output_type, rinfo in ram_data.items():
                    if not rinfo.get('limit_exceeded', False):
                        continue
                    process_type = _output_type_to_process(output_type)
                    est_mb = rinfo.get('ram_mb')
                    logger.info(
                        f"  [{model_name}/{process_type}]  LIMIT EXCEEDED  "
                        f"est. RAM={est_mb:.0f} MB"
                    )
                    all_rows.append({
                        'format':          fmt,
                        'image_set':       set_name,
                        'model':           model_name,
                        'architecture':    arch_name,
                        'config_diff':     cfg_diff,
                        'process_type':    process_type,
                        'psnr_l':          None,
                        'psnr_mu':         None,
                        'ssim_l':          None,
                        'ssim_mu':         None,
                        'time_ms':         None,
                        'ram_mb':          est_mb,
                        'ram_estimated':   True,
                        'limit_exceeded':  True,
                    })
                    metrics_to_save[output_type] = {
                        'psnr_l':         None,
                        'psnr_mu':        None,
                        'ssim_l':         None,
                        'ssim_mu':        None,
                        'limit_exceeded': True,
                    }

                for hdr_file in sorted(f for f in os.listdir(model_dir) if f.endswith('.hdr')):
                    output_type  = hdr_file.replace('.hdr', '')
                    process_type = _output_type_to_process(output_type)

                    pred = _load_hdr(os.path.join(model_dir, hdr_file))
                    if pred is None:
                        logger.info(f"  [WARNING] Okunamadı: {model_name}/{hdr_file}")
                        continue
                    if pred.shape != gt.shape:
                        logger.info(f"  [WARNING] Boyut uyumsuzluğu {model_name}/{output_type} "
                                    f"pred={pred.shape} gt={gt.shape} — atlanıyor")
                        continue

                    metrics  = _compute_metrics(pred, gt)
                    time_ms  = timing.get(output_type)
                    e2e_ms   = timing.get(output_type + '_e2e')
                    rinfo    = ram_data.get(output_type, {})
                    ram_mb   = rinfo.get('ram_mb')
                    ram_est  = rinfo.get('estimated', False)

                    logger.info(
                        f"  [{model_name}/{process_type}]  "
                        f"PSNR-L={metrics['psnr_l']:.2f}  PSNR-μ={metrics['psnr_mu']:.2f}  "
                        f"SSIM-L={metrics['ssim_l']:.4f}  SSIM-μ={metrics['ssim_mu']:.4f}"
                        + (f"  forward={time_ms:.0f}ms" if time_ms else "")
                        + (f"  e2e={e2e_ms:.0f}ms" if e2e_ms else "")
                        + (f"  RAM={ram_mb:.0f}{'(est)' if ram_est else ''} MB" if ram_mb is not None else "")
                    )

                    all_rows.append({
                        'format':         fmt,
                        'image_set':      set_name,
                        'model':          model_name,
                        'architecture':   arch_name,
                        'config_diff':    cfg_diff,
                        'process_type':   process_type,
                        **metrics,
                        'time_ms':        time_ms,
                        'e2e_ms':         e2e_ms,
                        'ram_mb':         ram_mb,
                        'ram_estimated':  ram_est,
                        'limit_exceeded': False,
                    })

                    # metrics.json için kayıt
                    metrics_to_save[output_type] = {
                        **metrics,
                        'limit_exceeded': False,
                    }

                # ── metrics.json yaz ──────────────────────────────────────
                if metrics_to_save:
                    metrics_json_path = os.path.join(model_dir, 'metrics.json')
                    try:
                        with open(metrics_json_path, 'w') as mf:
                            json.dump({
                                'model':        model_name,
                                'image_set':    set_name,
                                'format':       fmt,
                                'ground_truth': os.path.join(DATASET_BASE, fmt, set_name, GT_FILENAME),
                                'metrics':      metrics_to_save,
                            }, mf, indent=2)
                        logger.info(f"  [SAVED] metrics.json → {metrics_json_path}")
                    except Exception as _me:
                        logger.info(f"  [WARNING] metrics.json yazılamadı: {_me}")

    logger.info(f"\n  Toplam karşılaştırma: {len(all_rows)}")
    return all_rows


# ======================================================================
# Step 6: Çıktı
# ======================================================================

def _fmt_val(v) -> str:
    if v is None:
        return '-'
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)

def _fmt_ram(row: dict) -> str:
    v = row.get('ram_mb')
    if v is None:
        return '-'
    suffix = '(est)' if row.get('ram_estimated') else ''
    return f"{v:.0f}{suffix}"


def _print_grouped_table(logger, rows: List[Dict]):
    """Model bazında gruplu konsol tablosu."""
    if not rows:
        return

    COLS    = ['image_set', 'model', 'architecture', 'config_diff', 'process_type',
               'psnr_l', 'psnr_mu', 'ssim_l', 'ssim_mu', 'time_ms', 'e2e_ms', '_ram']
    HEADERS = ['Image Set', 'Model', 'Architecture', 'Config diff', 'Process',
               'PSNR-L', 'PSNR-μ', 'SSIM-L', 'SSIM-μ', 'Fwd(ms)', 'E2E(ms)', 'RAM(MB)']

    def _cell(row, c):
        if c == '_ram':
            return _fmt_ram(row)
        if row.get('limit_exceeded') and c not in ('model', 'architecture', 'config_diff', 'process_type'):
            return 'LIMIT EXCEEDED' if c == 'psnr_l' else ''
        return _fmt_val(row.get(c))

    widths = {c: max(len(h), max(len(_cell(r, c)) for r in rows))
              for c, h in zip(COLS, HEADERS)}

    sep    = "  ".join("-" * widths[c] for c in COLS)
    header = "  ".join(h.ljust(widths[c]) for c, h in zip(COLS, HEADERS))

    logger.info(f"\n  SONUÇ TABLOSU (GT: dataset/.../gt.hdr)")
    logger.info(f"  {sep}")
    logger.info(f"  {header}")
    logger.info(f"  {sep}")

    prev_model = None
    for row in rows:
        if prev_model and row['model'] != prev_model:
            logger.info(f"  {sep}")
        logger.info("  " + "  ".join(_cell(row, c).ljust(widths[c]) for c in COLS))
        prev_model = row['model']

    logger.info(f"  {sep}")


def _build_html(rows: List[Dict], timestamp: str) -> str:
    """Gruplu, renkli HTML raporu üret."""
    COLS    = ['image_set', 'model', 'architecture', 'config_diff', 'process_type',
               'psnr_l', 'psnr_mu', 'ssim_l', 'ssim_mu', 'time_ms', 'e2e_ms', '_ram']
    HEADERS = ['Image Set', 'Model', 'Architecture', 'Config Diff', 'Process',
               'PSNR-L ↑', 'PSNR-μ ↑', 'SSIM-L ↑', 'SSIM-μ ↑', 'Fwd (ms) ↓', 'E2E (ms) ↓', 'RAM (MB)']

    metric_cols = ['psnr_l', 'psnr_mu', 'ssim_l', 'ssim_mu']
    valid_rows  = [r for r in rows if not r.get('limit_exceeded')]
    best_max    = {m: max((r[m] for r in valid_rows if r.get(m) is not None), default=None)
                   for m in metric_cols}
    best_time   = min((r['time_ms'] for r in valid_rows if r.get('time_ms') is not None), default=None)
    best_e2e    = min((r['e2e_ms']  for r in valid_rows if r.get('e2e_ms')  is not None), default=None)

    all_models  = list(dict.fromkeys(r['model'] for r in rows))
    palette     = ['#1e3a5f', '#3b1e5f', '#1e5f3a', '#5f3b1e', '#1e4f5f']
    model_color = {m: palette[i % len(palette)] for i, m in enumerate(all_models)}

    rows_html = []
    prev_model = None
    colspan = len(COLS)
    for row in rows:
        if prev_model and row['model'] != prev_model:
            rows_html.append(f'<tr class="group-sep"><td colspan="{colspan}"></td></tr>')

        is_exceeded = row.get('limit_exceeded', False)
        cells = []
        for c in COLS:
            if c == '_ram':
                cell_val = _fmt_ram(row)
                cls = 'num ram-col'
                cells.append(f'<td class="{cls}">{cell_val}</td>')
                continue

            v = row.get(c)
            cell_val = _fmt_val(v)
            cls = 'num'

            if is_exceeded and c not in ('model', 'architecture', 'config_diff', 'process_type'):
                if c == 'psnr_l':
                    cells.append('<td class="limit-exceeded" colspan="5">LIMIT EXCEEDED</td>')
                # skip the other metric+time cols (already spanned)
                continue

            if c in metric_cols and v is not None and best_max.get(c) is not None:
                if v == best_max[c]:
                    cls = 'best'
            elif c == 'time_ms' and v is not None and best_time is not None:
                if v == best_time:
                    cls = 'best-time'
            elif c == 'e2e_ms' and v is not None and best_e2e is not None:
                if v == best_e2e:
                    cls = 'best-time'

            if c == 'model':
                color = model_color.get(v, '#333')
                cells.append(f'<td class="model-name" style="border-left:4px solid {color}">{cell_val}</td>')
            else:
                cells.append(f'<td class="{cls}">{cell_val}</td>')

        rows_html.append(f"<tr>{''.join(cells)}</tr>")
        prev_model = row['model']

    header_cells = ''.join(f'<th>{h}</th>' for h in HEADERS)

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>HDR Benchmark Results — {timestamp}</title>
<style>
  body {{
    font-family: 'Segoe UI', Arial, sans-serif;
    background: #0f0f1a;
    color: #e0e0e0;
    margin: 32px;
  }}
  h1 {{ color: #7eb8f7; margin-bottom: 4px; }}
  .meta {{ color: #888; font-size: 0.85em; margin-bottom: 24px; }}
  table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 0.9em;
  }}
  th {{
    background: #1a2744;
    color: #7eb8f7;
    padding: 10px 14px;
    text-align: left;
    border-bottom: 2px solid #2a3a6a;
    white-space: nowrap;
  }}
  td {{
    padding: 8px 14px;
    border-bottom: 1px solid #1e1e2e;
    white-space: nowrap;
  }}
  tr:hover td {{ background: #1a1a2e; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .best {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: #4ade80;
    font-weight: bold;
  }}
  .best-time {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: #facc15;
    font-weight: bold;
  }}
  .ram-col {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: #a78bfa;
  }}
  .limit-exceeded {{
    text-align: center;
    color: #f87171;
    font-style: italic;
    font-weight: 600;
    letter-spacing: 0.05em;
  }}
  .model-name {{ font-weight: 600; color: #c0d8ff; }}
  .group-sep td {{
    padding: 4px 0;
    background: #1a2744;
    border: none;
  }}
  .legend {{
    margin-top: 16px;
    font-size: 0.8em;
    color: #888;
  }}
  .legend span {{ margin-right: 16px; }}
  .green {{ color: #4ade80; }}
  .yellow {{ color: #facc15; }}
  .purple {{ color: #a78bfa; }}
</style>
</head>
<body>
<h1>HDR Transformer — Benchmark Results</h1>
<p class="meta">
  Generated: {timestamp} &nbsp;|&nbsp;
  Ground Truth: <code>dataset / &lt;format&gt; / &lt;set&gt; / gt.hdr</code> &nbsp;|&nbsp;
  Total rows: {len(rows)}
</p>
<table>
<thead><tr>{header_cells}</tr></thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>
<p class="legend">
  <span class="green">■ Green</span> = best value in column (higher is better for PSNR/SSIM) &nbsp;
  <span class="yellow">■ Yellow</span> = fastest inference time &nbsp;
  <span class="purple">■ Purple</span> = RAM usage (measured or estimated) &nbsp;
  <span style="color:#f87171">■ Red italic</span> = limit exceeded (not run)
</p>
</body>
</html>"""


def run_export(logger, all_rows: List[Dict]):
    """
    Step 6: Hesaplama sonuçlarını log tablosu + CSV + JSON + HTML olarak çıkar.
    Girdi: run_calculations()'ın döndürdüğü satır listesi
    """
    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 6: Exporting Results")
    logger.info(f"=====================================================\n")

    if not all_rows:
        logger.info("  [WARNING] Kaydedilecek sonuç yok")
        return

    OUTPUT_DIR = "output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Gruplu log tablosu ────────────────────────────────────────────
    _print_grouped_table(logger, all_rows)

    # ── CSV ───────────────────────────────────────────────────────────
    csv_cols = ['format', 'image_set', 'model', 'architecture', 'config_diff',
                'process_type', 'psnr_l', 'psnr_mu', 'ssim_l', 'ssim_mu', 'time_ms', 'e2e_ms',
                'ram_mb', 'ram_estimated', 'limit_exceeded']
    csv_path = os.path.join(OUTPUT_DIR, f"results_{ts}.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(all_rows)
    logger.info(f"  [SAVED] CSV  → {csv_path}")

    # ── JSON ──────────────────────────────────────────────────────────
    json_path = os.path.join(OUTPUT_DIR, f"results_{ts}.json")
    with open(json_path, 'w') as f:
        json.dump({
            'metadata': {
                'timestamp':    datetime.now().isoformat(),
                'ground_truth': 'dataset/<format>/<set>/gt.hdr',
                'total_rows':   len(all_rows),
            },
            'results': all_rows,
        }, f, indent=2)
    logger.info(f"  [SAVED] JSON → {json_path}")

    # ── HTML ──────────────────────────────────────────────────────────
    html_path = os.path.join(OUTPUT_DIR, f"results_{ts}.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(_build_html(all_rows, ts))
    logger.info(f"  [SAVED] HTML → {html_path}")

    logger.info(f"\n  Toplam: {len(all_rows)} karşılaştırma kaydedildi")
