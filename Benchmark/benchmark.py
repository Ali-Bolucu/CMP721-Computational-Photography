import os
import sys
import yaml
import torch # type: ignore
from src.logger import setup_logger
from src.image_metadata import get_exposure_values
from src.image_preprocessing import (
    get_max_dimensions, pad_image, unpad_image, 
    create_patches, stitch_patches
)
from src.inference import run_inference_test
from src.metrics import run_calculations, run_export
import importlib


def run():
    logger = setup_logger()
    logger.info("[INFO] Running Benchmark...")

# ============================================================
# 1. ÖN AŞAMA
# ============================================================
    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 1: Preprocessing")
    logger.info(f"===================================================== \n")

    # 1.1 YAML Konfigürasyonlarını Yükle
    # ------------------------------------------------------------
    config_dir = "config"
    configs = {}
    
    for yaml_file in os.listdir(config_dir):
        if yaml_file.endswith('.yaml'):
            with open(os.path.join(config_dir, yaml_file), 'r') as f:
                configs[yaml_file] = yaml.safe_load(f)
            logger.info(f"[INFO] Loaded {yaml_file}")

    benchmark_config = configs['benchmark_config.yaml']
    model_registry = configs['model_registry.yaml']
    format_configs = configs['format_config.yaml']



# ============================================================
# 2. MODELLERİN YÜKLENMESİ
# ============================================================
    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 2: Loading Models")
    logger.info(f"=====================================================\n")
    
    # 2.1 Model Kontrolü - Registry'deki modellerin varlığını kontrol et
    # ------------------------------------------------------------
    missing_variants = []
    found_count = 0
    
    for model_name, model_info in model_registry['models'].items():
        variants = model_info.get('variants', {})
        variant_list = list(variants.items())
        
        logger.info(f"{model_name}")
        
        for idx, (variant_name, variant_info) in enumerate(variant_list):
            model_path = variant_info['checkpoint']
            format_name = variant_info['format']
            
            # Ağaç formatı için son variant'mı kontrol et
            is_last = (idx == len(variant_list) - 1)
            prefix = "└─" if is_last else "├─"
            
            # Checkpoint kontrolü
            checkpoint_exists = os.path.exists(model_path)
            status = "[✓]" if checkpoint_exists else "[✗]"
            
            # PyTorch ise architecture dosyasını da kontrol et
            if format_name == "PyTorch":
                arch_info = variant_info.get('architecture', {})
                arch_file = arch_info.get('file', '')
                arch_exists = os.path.exists(arch_file) if arch_file else False
                
                if checkpoint_exists and arch_exists:
                    logger.info(f"  {prefix} {format_name:10} [✓] checkpoint + architecture")
                    found_count += 1
                else:
                    msg = []
                    if not checkpoint_exists:
                        msg.append("checkpoint missing")
                    if not arch_exists:
                        msg.append("architecture missing")
                    logger.info(f"  {prefix} {format_name:10} [✗] {', '.join(msg)}")
                    missing_variants.append((model_name, variant_name, ', '.join(msg)))
            else:
                # ONNX için sadece checkpoint yeterli
                if checkpoint_exists:
                    logger.info(f"  {prefix} {format_name:10} [✓]")
                    found_count += 1
                else:
                    logger.info(f"  {prefix} {format_name:10} [✗] checkpoint missing")
                    missing_variants.append((model_name, variant_name, "checkpoint missing"))
    
    if missing_variants:
        logger.info(f"\n[WARNING] {len(missing_variants)} variant(s) with issue(s):")
        for model_name, variant_name, issue in missing_variants:
            logger.info(f"  - {model_name}/{variant_name}: {issue}")
    else:
        logger.info(f"\n[INFO] All {found_count} variant(s) ready!")


    # 2.2 Model Yükleme - Yüklenen modelleri yükle
    # ------------------------------------------------------------
    ENABLE_MODEL_LOADING = True  # Set to False to skip loading
    
    if ENABLE_MODEL_LOADING:
        logger.info("\n[INFO] Testing Model Loading...")
        
        for model_name, model_info in model_registry['models'].items():
            model_config = model_info.get('config', {})
            variants = model_info.get('variants', {})
            
            # PyTorch variant'ı test et
            if 'pytorch' in variants:
                pytorch_info = variants['pytorch']
                checkpoint_path = pytorch_info['checkpoint']
                arch_info = pytorch_info.get('architecture', {})
                arch_file = arch_info.get('file', '')
                arch_name = arch_info.get('name', '')
                
                if os.path.exists(checkpoint_path) and os.path.exists(arch_file):
                    try:
                        # Architecture modülünü yükle
                        sys.path.insert(0, os.path.dirname(arch_file))
                        import importlib.util
                        spec = importlib.util.spec_from_file_location(arch_name, arch_file)
                        arch_module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(arch_module)
                        
                        # Model sınıfını al
                        model_class = getattr(arch_module, 'HDRTransformer')
                        
                        # Config'den parametreleri al
                        model_params = {
                            'embed_dim': model_config.get('embed_dim', 60),
                            'depths': model_config.get('depths', [6, 6, 6]),
                            'num_heads': model_config.get('num_heads', [6, 6, 6]),
                            'mlp_ratio': model_config.get('mlp_ratio', 4),
                            'in_chans': model_config.get('in_chans', 6)
                        }
                        
                        # Model oluştur
                        model = model_class(**model_params)
                        
                        # Checkpoint yükle
                        checkpoint = torch.load(checkpoint_path, map_location='cpu')
                        
                        # Wrapper structure varsa state_dict'i çıkar
                        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                            state_dict = checkpoint['state_dict']
                        else:
                            state_dict = checkpoint
                        
                        # Remove "module." prefix if present (from nn.DataParallel training)
                        new_state_dict = {}
                        for k, v in state_dict.items():
                            if k.startswith('module.'):
                                new_state_dict[k[7:]] = v  # Remove "module." prefix
                            else:
                                new_state_dict[k] = v
                        state_dict = new_state_dict
                        
                        model.load_state_dict(state_dict)
                        
                        logger.info(f"[DEBUG] [✓] {model_name} (PyTorch): Model loaded successfully")
                    except Exception as e:
                        logger.info(f"[DEBUG] [✗] {model_name} (PyTorch): Loading failed - {str(e)}")
                else:
                    logger.info(f"[DEBUG] [✗] {model_name} (PyTorch): Files missing")
    else:
        logger.info("\n[INFO] Model loading is disabled (ENABLE_MODEL_LOADING = False)")



# ============================================================
# 3. DATASET YÜKLEME
# ============================================================
    logger.info(f"\n======================================================")
    logger.info(f"[INFO] Step 3: Loading Dataset")
    logger.info(f"=====================================================\n")
    
    # 3.1 Dataset Yapısını Kontrol Et
    # ------------------------------------------------------------
    ENABLE_DATASET_VALIDATION = True
    
    if ENABLE_DATASET_VALIDATION:
        logger.info("[INFO] Validating Dataset Structure...")
        
        dataset_base = benchmark_config['run_config']['dataset_base']
        dataset_issues = []
        valid_count = 0
        
        # Format listesini al
        formats_to_check = format_configs['formats'].keys()
        
        for format_name in formats_to_check:
            format_dir = os.path.join(dataset_base, format_name)
            
            # Format klasörü var mı kontrol et
            if not os.path.exists(format_dir):
                logger.info(f"{format_name.upper()} - [✗] klasör yok")
                continue
            
            logger.info(f"\n{format_name.upper()}")
            
            # Format içindeki image set klasörlerini listele
            image_sets = sorted([d for d in os.listdir(format_dir) if os.path.isdir(os.path.join(format_dir, d))])
            
            if not image_sets:
                logger.info(f"  └─ [✗] Image set klasörü bulunamadı")
                continue
            
            for idx, image_set in enumerate(image_sets):
                is_last = (idx == len(image_sets) - 1)
                prefix = "└─" if is_last else "├─"
                
                image_set_dir = os.path.join(format_dir, image_set)
                
                # Image dosyalarını bul
                extensions = format_configs['formats'][format_name].get('extensions', [])
                image_files = [f for f in os.listdir(image_set_dir) 
                              if os.path.isfile(os.path.join(image_set_dir, f)) 
                              and any(f.lower().endswith(ext) for ext in extensions)]
                
                # Exposure değerlerini al
                exp_txt_path = os.path.join(image_set_dir, 'input_exp.txt')
                exp_values, exp_source, exp_count = get_exposure_values(image_set_dir, exp_txt_path, image_files)
                
                # Doğrulama şartları
                image_count_ok = len(image_files) == 3
                exp_count_ok = exp_count == 3
                has_exp_data = exp_source is not None
                
                if image_count_ok and has_exp_data and exp_count_ok:
                    status = "✓"
                    valid_count += 1
                    exp_info = f"({exp_source})"
                else:
                    status = "✗"
                    exp_info = ""
                    issues = []
                    if not image_count_ok:
                        issues.append(f"image count {len(image_files)}/3")
                    if not has_exp_data:
                        issues.append("exposure data missing")
                    elif not exp_count_ok:
                        issues.append(f"exposure count {exp_count}/3 ({exp_source})")
                    dataset_issues.append((format_name, image_set, ", ".join(issues)))
                
                if exp_source:
                    # Exposure değerlerini sayıya convert et ve format et
                    try:
                        exp_values_float = [float(val) if isinstance(val, str) else val for val in exp_values]
                        exp_values_str = str(exp_values_float).replace('.0', '')  # 1.0 -> 1
                    except:
                        exp_values_str = str(exp_values)
                    exp_display = f"[src: {exp_source}] {exp_values_str}"
                else:
                    exp_display = "missing"
                
                # Status işaretleri
                img_status = "✓" if image_count_ok else "✗"
                exp_status = "✓" if (has_exp_data and exp_count_ok) else "✗"
                
                logger.info(f"  {prefix} [{status}] {image_set.upper():20} | ({img_status}) images: {len(image_files)} | ({exp_status}) exposure: {exp_display}")
        
        if dataset_issues:
            logger.info(f"\n[WARNING] {len(dataset_issues)} dataset issue(s) found:")
            for fmt, img_set, issue in dataset_issues:
                logger.info(f"  - {fmt}/{img_set}: {issue}")
        else:
            logger.info(f"\n[INFO] Dataset validation passed! ✓")
    else:
        logger.info("[INFO] Dataset validation is disabled (ENABLE_DATASET_VALIDATION = False)")



# ============================================================
# 4. MODEL INFERENCE TEST - Patch-based vs Simple Resize
# ============================================================
    # Run inference test with protection mechanisms
    run_inference_test(
        logger=logger,
        format_configs=format_configs,
        benchmark_config=benchmark_config,
        model_registry=model_registry,
        get_exposure_values=get_exposure_values
    )

# ============================================================
# 5. METRIK HESAPLAMA
# ============================================================
    results = run_calculations(
        logger=logger,
        benchmark_config=benchmark_config,
        model_registry=model_registry,
    )

# ============================================================
# 6. KARŞILAŞTIRMA ÇIKTISI
# ============================================================
    run_export(
        logger=logger,
        all_rows=results,
    )


if __name__ == "__main__":
    logger = setup_logger()
    run()
    logger.info("[INFO] Benchmark Completed!")
