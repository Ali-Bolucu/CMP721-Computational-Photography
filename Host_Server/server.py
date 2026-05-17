import base64
import io
import os
import traceback
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image


app = FastAPI(title="HDR Transformer Remote Inference Server")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models")).resolve()
SESSION_CACHE = {}

WINDOW_MULTIPLE = 8


def resolve_model_path(model_name: str) -> Path:
    aliases = {
        # Real internal names
        "baseline": "baseline.onnx",
        "baseline.onnx": "baseline.onnx",

        "depths333_embed30": "depths333_embed30.onnx",
        "depths333_embed30.onnx": "depths333_embed30.onnx",

        "depths444": "depths444.onnx",
        "depths444.onnx": "depths444.onnx",

        "mobile_d333_e30_h222": "mobile_d333_e30_h222.onnx",
        "mobile_d333_e30_h222.onnx": "mobile_d333_e30_h222.onnx",

        "mobile_d333_e48_h333": "mobile_d333_e48_h333.onnx",
        "mobile_d333_e48_h333.onnx": "mobile_d333_e48_h333.onnx",

        "mobile_d444_e48": "mobile_d444_e48.onnx",
        "mobile_d444_e48.onnx": "mobile_d444_e48.onnx",

        # Android UI/display labels
        "Base Model": "baseline.onnx",
        "Depths333 Embed30": "depths333_embed30.onnx",
        "Depths 333 Embed 30": "depths333_embed30.onnx",
        "Depths444": "depths444.onnx",
        "Depths 444": "depths444.onnx",

        "Mobile D333-E30-H2": "mobile_d333_e30_h222.onnx",
        "Mobile D333 E30 H222": "mobile_d333_e30_h222.onnx",

        "Mobile D333-E48-H3": "mobile_d333_e48_h333.onnx",
        "Mobile D333 E48 H333": "mobile_d333_e48_h333.onnx",

        "Mobile D444-E48": "mobile_d444_e48.onnx",
        "Mobile D444 E48": "mobile_d444_e48.onnx",
    }

    if not model_name:
        model_name = "depths444"

    safe_name = Path(model_name).name
    filename = aliases.get(safe_name, safe_name)

    if not filename.endswith(".onnx"):
        filename += ".onnx"

    model_path = (MODEL_DIR / filename).resolve()

    if not str(model_path).startswith(str(MODEL_DIR)):
        raise ValueError("Invalid model path")

    if not model_path.exists():
        available = [p.name for p in MODEL_DIR.glob("*.onnx")]
        raise FileNotFoundError(
            f"Model not found: {model_path}. Available models: {available}"
        )

    return model_path


def get_session(model_name: str) -> ort.InferenceSession:
    model_path = resolve_model_path(model_name)
    key = str(model_path)

    if key in SESSION_CACHE:
        return SESSION_CACHE[key]

    providers = ["CPUExecutionProvider"]

    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    print(f"[INFO] Loading model: {model_path}")
    print(f"[INFO] Providers: {providers}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_options.intra_op_num_threads = 8 #MAX CORES
    sess_options.inter_op_num_threads = 1
    sess_options.enable_cpu_mem_arena = False
    sess_options.enable_mem_pattern = False

    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=providers,
    )

    SESSION_CACHE[key] = session
    return session


def read_image_as_bgr_float(upload: UploadFile) -> np.ndarray:
    """
    Reads uploaded image as:
      BGR float32 [0, 1]
      shape: [H, W, 3]
    """
    data = upload.file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr_rgb = np.asarray(img, dtype=np.float32) / 255.0
    arr_bgr = arr_rgb[:, :, ::-1]
    return np.clip(arr_bgr, 0.0, 1.0).astype(np.float32)


def resize_to_match(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Ensures all three images have the same size.
    Uses RGB PIL only for resizing, then converts back to BGR float.
    """
    h, w = img.shape[:2]

    if h == target_h and w == target_w:
        return img

    rgb = img[:, :, ::-1]
    pil = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    pil = pil.resize((target_w, target_h), Image.BICUBIC)

    resized_rgb = np.asarray(pil, dtype=np.float32) / 255.0
    resized_bgr = resized_rgb[:, :, ::-1]

    return resized_bgr.astype(np.float32)


def make_6ch_input_benchmark(img_bgr: np.ndarray, exp_log2: float) -> np.ndarray:
    """
    BENCHMARK-style preprocessing.

    exposure file stores log2 exposure.
    actual exposure = 2 ** exp_log2

    input_6ch = [HDR_like, LDR]
    both in BGR order.

    Output:
      [1, 6, H, W]
    """
    gamma = 2.2

    img = np.clip(img_bgr.astype(np.float32), 0.0, 1.0)
    exp_actual = 2.0 ** float(exp_log2)

    hdr_like = np.power(img, gamma) / (exp_actual + 1e-8)
    hdr_like = np.clip(hdr_like, 0.0, 1.0)

    input_6ch = np.concatenate([hdr_like, img], axis=2)  # H, W, 6, BGR

    tensor = np.transpose(input_6ch, (2, 0, 1))          # 6, H, W
    tensor = np.expand_dims(tensor, axis=0)              # 1, 6, H, W

    return np.ascontiguousarray(tensor.astype(np.float32))


def pad_to_multiple(x: np.ndarray, multiple: int = WINDOW_MULTIPLE):
    """
    Pads [1, C, H, W] to multiple of 8 using reflect padding.
    """
    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)

    padded = np.pad(
        x,
        pad_width=(
            (0, 0),                  # batch
            (0, 0),                  # channels
            (pad_top, pad_bottom),   # height
            (pad_left, pad_right),   # width
        ),
        mode="reflect",
    )

    return np.ascontiguousarray(padded.astype(np.float32)), (
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    )


def unpad_hwc(x: np.ndarray, pad):
    """
    Removes padding from [H, W, C].
    """
    pad_top, pad_bottom, pad_left, pad_right = pad

    h, w = x.shape[:2]

    y0 = pad_top
    y1 = h - pad_bottom if pad_bottom > 0 else h

    x0 = pad_left
    x1 = w - pad_right if pad_right > 0 else w

    return x[y0:y1, x0:x1, :]


def parse_model_output(output: np.ndarray) -> np.ndarray:
    """
    Converts ONNX output to BGR HWC float32.

    Expected:
      [1, 3, H, W]
    """
    out = output

    if out.ndim == 4 and out.shape[1] == 3:
        out = out[0]                       # 3, H, W
        out = np.transpose(out, (1, 2, 0)) # H, W, 3
    elif out.ndim == 4 and out.shape[-1] == 3:
        out = out[0]
    else:
        raise RuntimeError(f"Unsupported output shape: {output.shape}")

    return np.asarray(out, dtype=np.float32)


def encode_rgb_float32_base64(rgb: np.ndarray) -> str:
    """
    Android expects RGB HWC little-endian float32.
    """
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb = np.ascontiguousarray(rgb.astype("<f4"))
    return base64.b64encode(rgb.tobytes()).decode("utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_dir": str(MODEL_DIR),
        "models": [p.name for p in MODEL_DIR.glob("*.onnx")],
        "providers": ort.get_available_providers(),
    }


@app.get("/models")
def models():
    return {
        "models": [p.name for p in MODEL_DIR.glob("*.onnx")]
    }


@app.post("/infer")
def infer(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    image3: UploadFile = File(...),
    exp1: float = Form(...),
    exp2: float = Form(...),
    exp3: float = Form(...),
    model_name: str = Form("depths444"),
):
    t0 = time.time()

    try:
        session = get_session(model_name)

        imgs = [
            read_image_as_bgr_float(image1),
            read_image_as_bgr_float(image2),
            read_image_as_bgr_float(image3),
        ]

        exps = [float(exp1), float(exp2), float(exp3)]

        # Sort by ascending log2 exposure:
        # image1/x1 = low exposure
        # image2/x2 = middle exposure
        # image3/x3 = high exposure
        pairs = sorted(zip(exps, imgs), key=lambda p: p[0])
        exps_sorted = [p[0] for p in pairs]
        imgs_sorted = [p[1] for p in pairs]

        # Force all images to same size as the first sorted image.
        target_h, target_w = imgs_sorted[0].shape[:2]
        imgs_sorted = [
            resize_to_match(img, target_h, target_w)
            for img in imgs_sorted
        ]

        x1 = make_6ch_input_benchmark(imgs_sorted[0], exps_sorted[0])
        x2 = make_6ch_input_benchmark(imgs_sorted[1], exps_sorted[1])
        x3 = make_6ch_input_benchmark(imgs_sorted[2], exps_sorted[2])

        x1, pad = pad_to_multiple(x1)
        x2, _ = pad_to_multiple(x2)
        x3, _ = pad_to_multiple(x3)

        inputs = session.get_inputs()

        if len(inputs) != 3:
            raise RuntimeError(f"Expected 3 ONNX inputs, got {len(inputs)}")

        feed = {
            inputs[0].name: x1,
            inputs[1].name: x2,
            inputs[2].name: x3,
        }

        outputs = session.run(None, feed)

        # ONNX output is already sigmoid-normalized because model.forward has sigmoid.
        out_bgr = parse_model_output(outputs[0])

        out_bgr = unpad_hwc(out_bgr, pad)

        # BENCHMARK output is BGR, Android wants RGB.
        out_rgb = out_bgr[:, :, ::-1].astype(np.float32)

        hdr_base64 = encode_rgb_float32_base64(out_rgb)

        elapsed_ms = int((time.time() - t0) * 1000)

        return {
            "status": "success",
            "processing_time_ms": elapsed_ms,
            "hdr_output": hdr_base64,
        }

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": str(e),
            },
        )
