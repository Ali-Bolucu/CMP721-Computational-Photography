import base64
import importlib.util
import io
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image


app = FastAPI(title="HDR Transformer PyTorch Remote Inference Server")

SERVER_DIR = Path(__file__).resolve().parent
WINDOW_MULTIPLE = 8

MODEL_CACHE: Dict[str, torch.nn.Module] = {}


def find_model_root() -> Path:
    """
    Finds the model bundle root.

    Preferred self-contained layout:
        host_server/
          config/model_registry.yaml
          architecture/*.py
          models/main/*.pth

    Optional override:
        HDR_MODEL_ROOT=/path/to/model/root
        or
        BENCHMARK_ROOT=/path/to/BENCHMARK
    """
    env_root = os.environ.get("HDR_MODEL_ROOT") or os.environ.get("BENCHMARK_ROOT")

    if env_root:
        root = Path(env_root).expanduser().resolve()
        registry = root / "config" / "model_registry.yaml"

        if registry.exists():
            return root

        raise FileNotFoundError(
            f"Model root was set to '{root}', but config/model_registry.yaml was not found."
        )

    candidates = [
        SERVER_DIR,
        SERVER_DIR / "BENCHMARK",
        SERVER_DIR.parent / "BENCHMARK",
        SERVER_DIR.parent.parent / "BENCHMARK",
        Path.cwd(),
        Path.cwd() / "BENCHMARK",
        Path.cwd().parent / "BENCHMARK",
    ]

    for root in candidates:
        root = root.resolve()
        registry = root / "config" / "model_registry.yaml"

        if registry.exists():
            return root

    raise FileNotFoundError(
        "Could not find config/model_registry.yaml. Expected either:\n"
        "  1. self-contained host_server/config/model_registry.yaml\n"
        "  2. HDR_MODEL_ROOT=/path/to/model/root\n"
        "  3. BENCHMARK_ROOT=/path/to/BENCHMARK"
    )


MODEL_ROOT = find_model_root()
REGISTRY_PATH = MODEL_ROOT / "config" / "model_registry.yaml"

# Make model root importable in case architecture files use local imports.
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Override if needed:
#   TORCH_NUM_THREADS=8 python -m uvicorn server_torch:app --host 0.0.0.0 --port 5000
torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))


ANDROID_TO_REGISTRY_KEY = {
    # Android asset filenames / internal names
    "baseline": "baseline",
    "baseline.onnx": "baseline",

    "depths444": "depths444",
    "depths444.onnx": "depths444",

    "depths333_embed30": "depths333_embed30",
    "depths333_embed30.onnx": "depths333_embed30",

    "mobile_d333_e30_h222": "mobile_depths333_embed30_numhead222",
    "mobile_d333_e30_h222.onnx": "mobile_depths333_embed30_numhead222",

    "mobile_d333_e48_h333": "mobile_depths333_embed48_numhead333",
    "mobile_d333_e48_h333.onnx": "mobile_depths333_embed48_numhead333",

    "mobile_d444_e48": "mobile_depths444_embed48",
    "mobile_d444_e48.onnx": "mobile_depths444_embed48",

    # Android display labels, in case the app still sends displayName
    "Base Model": "baseline",
    "Depth444": "depths444",
    "Depths444": "depths444",
    "Depth333-E30": "depths333_embed30",
    "Depths333-E30": "depths333_embed30",

    "Mobile D333-E30-H2": "mobile_depths333_embed30_numhead222",
    "Mobile D333-E48-H3": "mobile_depths333_embed48_numhead333",
    "Mobile D444-E48": "mobile_depths444_embed48",

    # BENCHMARK registry keys
    "mobile_depths333_embed30_numhead222": "mobile_depths333_embed30_numhead222",
    "mobile_depths333_embed48_numhead333": "mobile_depths333_embed48_numhead333",
    "mobile_depths444_embed48": "mobile_depths444_embed48",
}


def load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(f"Registry not found: {REGISTRY_PATH}")

    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_name(name: str) -> str:
    return (
        str(name)
        .lower()
        .replace(".onnx", "")
        .replace(".pth", "")
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )


def resolve_model_info(model_name: str) -> Tuple[str, dict]:
    registry = load_registry()
    models = registry.get("models", {})

    if not model_name:
        model_name = "mobile_d333_e30_h222.onnx"

    # Exact Android alias
    if model_name in ANDROID_TO_REGISTRY_KEY:
        key = ANDROID_TO_REGISTRY_KEY[model_name]
        if key in models:
            return key, models[key]

    # Normalized Android alias
    requested_norm = normalize_name(model_name)

    for alias, key in ANDROID_TO_REGISTRY_KEY.items():
        if normalize_name(alias) == requested_norm and key in models:
            return key, models[key]

    # Registry key / checkpoint filename / ONNX filename matching
    for key, info in models.items():
        pytorch_info = info.get("variants", {}).get("pytorch", {})
        onnx_info = info.get("variants", {}).get("onnx", {})

        ckpt_path = pytorch_info.get("checkpoint", "")
        onnx_path = onnx_info.get("checkpoint", "")

        candidates = [
            key,
            Path(ckpt_path).name,
            Path(ckpt_path).stem,
            Path(onnx_path).name,
            Path(onnx_path).stem,
        ]

        for candidate in candidates:
            if normalize_name(candidate) == requested_norm:
                return key, info

    available = []

    for key, info in models.items():
        pytorch_info = info.get("variants", {}).get("pytorch", {})
        onnx_info = info.get("variants", {}).get("onnx", {})

        available.append(
            {
                "key": key,
                "pth": Path(pytorch_info.get("checkpoint", "")).name,
                "onnx": Path(onnx_info.get("checkpoint", "")).name,
            }
        )

    raise FileNotFoundError(
        f"Could not resolve model_name='{model_name}'. Available models: {available}"
    )


def load_model(model_name: str) -> torch.nn.Module:
    model_key, model_info = resolve_model_info(model_name)

    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    cfg = model_info.get("config", {})
    pytorch_info = model_info.get("variants", {}).get("pytorch", {})
    arch_info = pytorch_info.get("architecture", {})

    arch_file = arch_info.get("file", "")
    checkpoint_file = pytorch_info.get("checkpoint", "")

    arch_path = (MODEL_ROOT / arch_file.lstrip("./")).resolve()
    checkpoint_path = (MODEL_ROOT / checkpoint_file.lstrip("./")).resolve()

    if not arch_path.exists():
        raise FileNotFoundError(f"Architecture file not found: {arch_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print("[INFO] Loading PyTorch model")
    print(f"[INFO]   model_key:    {model_key}")
    print(f"[INFO]   architecture: {arch_path}")
    print(f"[INFO]   checkpoint:   {checkpoint_path}")
    print(f"[INFO]   config:       {cfg}")
    print(f"[INFO]   device:       {DEVICE}")

    module_name = f"hdr_arch_{model_key}"
    spec = importlib.util.spec_from_file_location(module_name, str(arch_path))

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import architecture file: {arch_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "HDRTransformer"):
        raise AttributeError(f"{arch_path} does not define HDRTransformer")

    model_class = module.HDRTransformer

    model = model_class(
        embed_dim=cfg.get("embed_dim", 60),
        depths=cfg.get("depths", [6, 6, 6]),
        num_heads=cfg.get("num_heads", [6, 6, 6]),
        mlp_ratio=cfg.get("mlp_ratio", 2),
        in_chans=cfg.get("in_chans", 6),
    )

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    state_dict = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    MODEL_CACHE[model_key] = model
    return model


def read_image_as_bgr_float(upload: UploadFile) -> np.ndarray:
    """
    PIL loads RGB. BENCHMARK converts RGB -> BGR.
    Returns:
        H, W, 3 float32 BGR in [0, 1]
    """
    data = upload.file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")

    arr_rgb = np.asarray(img, dtype=np.float32) / 255.0
    arr_bgr = arr_rgb[:, :, ::-1].copy()

    return np.clip(arr_bgr, 0.0, 1.0).astype(np.float32)


def resize_to_match(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Ensures all 3 images have the same dimensions.

    The Android side should ideally resize to 512 before upload.
    This function only makes mismatched triplets consistent.
    """
    h, w = img.shape[:2]

    if h == target_h and w == target_w:
        return img

    rgb = img[:, :, ::-1]
    pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    pil = pil.resize((target_w, target_h), Image.BICUBIC)

    resized_rgb = np.asarray(pil, dtype=np.float32) / 255.0
    resized_bgr = resized_rgb[:, :, ::-1].copy()

    return np.clip(resized_bgr, 0.0, 1.0).astype(np.float32)


def make_6ch_input_benchmark(img_bgr: np.ndarray, exp_log2: float) -> torch.Tensor:
    """
    BENCHMARK preprocessing.

    Exposure values are log2 / EV:
        actual_exposure = 2 ** exp_log2

    Channel order:
        [HDR_like, LDR]

    Color order:
        BGR

    Output:
        [1, 6, H, W]
    """
    gamma = 2.2

    img = np.clip(img_bgr.astype(np.float32), 0.0, 1.0)

    exp_actual = 2.0 ** float(exp_log2)

    hdr_like = np.power(img, gamma) / (exp_actual + 1e-8)
    hdr_like = np.clip(hdr_like, 0.0, 1.0)

    input_6ch = np.concatenate([hdr_like, img], axis=2).astype(np.float32)

    tensor = torch.from_numpy(input_6ch)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).float()

    return tensor


def pad_to_multiple_torch(x: torch.Tensor, multiple: int = WINDOW_MULTIPLE):
    """
    Single-pass BENCHMARK-style padding:
        center/symmetric pad to multiple of 8
        constant zero padding

    Input:
        [1, C, H, W]
    """
    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    pad_info = (pad_top, pad_bottom, pad_left, pad_right)

    if pad_h == 0 and pad_w == 0:
        return x, pad_info

    # PyTorch pad order: left, right, top, bottom
    padded = torch.nn.functional.pad(
        x,
        (pad_left, pad_right, pad_top, pad_bottom),
        mode="constant",
        value=0.0,
    )

    return padded, pad_info


def unpad_hwc(x: np.ndarray, pad_info):
    """
    Removes padding from HWC array.
    """
    pad_top, pad_bottom, pad_left, pad_right = pad_info

    h, w = x.shape[:2]

    y0 = pad_top
    y1 = h - pad_bottom if pad_bottom > 0 else h

    x0 = pad_left
    x1 = w - pad_right if pad_right > 0 else w

    return x[y0:y1, x0:x1, :]


def encode_rgb_float32_base64(rgb: np.ndarray) -> str:
    """
    Android RemoteInferenceEngine expects:
        RGB HWC little-endian float32 base64
    """
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    rgb = np.ascontiguousarray(rgb.astype("<f4"))

    return base64.b64encode(rgb.tobytes()).decode("utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": "pytorch",
        "model_root": str(MODEL_ROOT),
        "registry_path": str(REGISTRY_PATH),
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
    }


@app.get("/models")
def models():
    try:
        registry = load_registry()
        result = []

        for key, info in registry.get("models", {}).items():
            pytorch_info = info.get("variants", {}).get("pytorch", {})
            onnx_info = info.get("variants", {}).get("onnx", {})

            result.append(
                {
                    "key": key,
                    "pth": Path(pytorch_info.get("checkpoint", "")).name,
                    "onnx": Path(onnx_info.get("checkpoint", "")).name,
                    "config": info.get("config", {}),
                }
            )

        return {
            "status": "ok",
            "backend": "pytorch",
            "models": result,
        }

    except Exception as exc:
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "backend": "pytorch",
                "error": str(exc),
            },
        )


@app.post("/infer")
def infer(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    image3: UploadFile = File(...),
    exp1: float = Form(...),
    exp2: float = Form(...),
    exp3: float = Form(...),
    model_name: str = Form("mobile_d333_e30_h222.onnx"),
):
    t0 = time.time()

    try:
        print("[REQUEST] /infer")
        print(f"[REQUEST] model_name: {model_name}")
        print(f"[REQUEST] exposures: {exp1}, {exp2}, {exp3}")

        model = load_model(model_name)

        imgs = [
            read_image_as_bgr_float(image1),
            read_image_as_bgr_float(image2),
            read_image_as_bgr_float(image3),
        ]

        exps = [float(exp1), float(exp2), float(exp3)]

        # BENCHMARK sorts input triplet by exposure ascending.
        pairs = sorted(zip(exps, imgs), key=lambda pair: pair[0])

        exps_sorted = [pair[0] for pair in pairs]
        imgs_sorted = [pair[1] for pair in pairs]

        # Use first sorted image size as target.
        target_h, target_w = imgs_sorted[0].shape[:2]

        imgs_sorted = [
            resize_to_match(img, target_h, target_w)
            for img in imgs_sorted
        ]

        x1 = make_6ch_input_benchmark(imgs_sorted[0], exps_sorted[0])
        x2 = make_6ch_input_benchmark(imgs_sorted[1], exps_sorted[1])
        x3 = make_6ch_input_benchmark(imgs_sorted[2], exps_sorted[2])

        x1, pad_info = pad_to_multiple_torch(x1)
        x2, _ = pad_to_multiple_torch(x2)
        x3, _ = pad_to_multiple_torch(x3)

        x1 = x1.to(DEVICE)
        x2 = x2.to(DEVICE)
        x3 = x3.to(DEVICE)

        print(f"[DEBUG] sorted exposures: {exps_sorted}")
        print(f"[DEBUG] input size after pad: {tuple(x1.shape)}")
        print(f"[DEBUG] device: {DEVICE}")

        with torch.no_grad():
            output = model(x1, x2, x3)

        # Model already applies sigmoid internally.
        # Output shape:
        #   [1, 3, H, W]
        # Output color:
        #   BGR
        out_bgr = (
            output.squeeze(0)
            .permute(1, 2, 0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        out_bgr = unpad_hwc(out_bgr, pad_info)

        # Android expects RGB.
        out_rgb = out_bgr[:, :, ::-1].copy().astype(np.float32)

        hdr_base64 = encode_rgb_float32_base64(out_rgb)

        elapsed_ms = int((time.time() - t0) * 1000)

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[INFO] Success in {elapsed_ms} ms")

        return {
            "status": "success",
            "backend": "pytorch",
            "device": str(DEVICE),
            "processing_time_ms": elapsed_ms,
            "height": int(out_rgb.shape[0]),
            "width": int(out_rgb.shape[1]),
            "hdr_output": hdr_base64,
        }

    except Exception as exc:
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "backend": "pytorch",
                "error": str(exc),
            },
        )
