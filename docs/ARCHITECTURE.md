# Technical Architecture: System Design & Deep Dive

This document provides a comprehensive technical overview of the HDR Transformer system architecture, data flow, component interactions, model variants, and underlying design patterns.

## Table of Contents

1. [System Overview](#system-overview)
2. [Data Flow & Processing Pipeline](#data-flow--processing-pipeline)
3. [Component Details](#component-details)
4. [Model Variants & Registry](#model-variants--registry)
5. [Key Architectural Patterns](#key-architectural-patterns)
6. [Configuration Management](#configuration-management)
7. [Technical Deep-Dive: Benchmark Pipeline](#technical-deep-dive-benchmark-pipeline)

---

## System Overview

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT: 3 Exposure-Bracketed Images        │
│                    + Log2 Exposure Values (EV)                   │
└───────────────────────────────────────────────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
        ┌───────────▼──────────┐    ┌──────────▼─────────────┐
        │  BENCHMARK PIPELINE  │    │  ANDROID MOBILE APP    │
        │  (Evaluation & QA)    │    │  (On-Device Inference) │
        └───────────┬──────────┘    └──────────┬─────────────┘
                    │                           │
                    │         ┌────────────┐    │
                    └────────▶│ HOST SERVER│◀───┘
                              │ (ONNX/PyTorch)
                              └────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
        ┌───────────▼──────────┐    ┌──────────────▼────────┐
        │  HDR Output (RGBE)   │    │  Metrics + Reports    │
        │ + Result Metadata    │    │  (CSV/JSON/HTML)      │
        └──────────────────────┘    └───────────────────────┘
```

### Key Characteristics

| Aspect | Details |
|--------|---------|
| **Input** | 3 LDR images (low, mid, high exposure) + EV values (log2) |
| **Processing** | 6-channel encoding + exposure correction + transformer inference |
| **Output** | Radiance RGBE HDR (Benchmark), base64 RGB (Network), Room DB (Android) |
| **Models** | 6 variants: PyTorch (.pth) → ONNX (.onnx) → INT8 quantized (.onnx) |
| **Device Support** | CUDA GPU (primary), CPU fallback, ARM mobile (ONNX Runtime) |
| **Inference Modes** | Single-pass (fast) or patch-based (memory-efficient) |

---

## Data Flow & Processing Pipeline

### Step 1: Input Standardization

**Input Format**:
- **3 images**: Exposure-bracketed LDR images (sorted: low, mid, high)
- **Exposure values**: Log2 format (e.g., `-1.0, 0.0, +1.0` for 1-stop brackets)
- **Resolution**: Any size, automatically padded to multiple of 8

**Naming Convention**:
```
image_ev-1.0_low.jpg       # Low exposure (dark)
image_ev0.0_mid.jpg        # Mid exposure (reference)
image_ev+1.0_high.jpg      # High exposure (bright)
```

### Step 2: Preprocessing

#### 2a. Image Sorting

```python
# Exposure values extracted from filenames
images_sorted = sorted(images, key=lambda x: x.exposure_value)
# Result: [low_exposure_image, mid_exposure_image, high_exposure_image]
```

#### 2b. Padding to Transformer Multiple

```python
# Transformers require input dimensions divisible by window/patch size
original_h, original_w = image.shape[:2]
padded_h = ((original_h + 7) // 8) * 8
padded_w = ((original_w + 7) // 8) * 8

# Reflect padding (avoids black borders)
padded_image = np.pad(image, ((0, padded_h - original_h), (0, padded_w - original_w)), mode='reflect')
```

#### 2c. 6-Channel Encoding (Critical)

This is the **key insight** of the architecture:

```python
# Channel 0-2: Exposure-corrected  "HDR-like" representation
# Gamma correction: γ = 2.2 (standard sRGB)
gamma = 2.2
exposure_actual = 2 ** exposure_value  # Convert log2 to linear

hdr_like = np.power(image, gamma) / exposure_actual  # Normalize by exposure
hdr_like = np.clip(hdr_like, 0.0, 1.0)  # Clamp to [0, 1]

# Channel 3-5: Original LDR image (intact)
ldr_original = image

# Concatenate into 6-channel input
input_6ch = np.concatenate([hdr_like, ldr_original], axis=2)  # Shape: (H, W, 6)
```

**Why 6 channels?**
- Channels 0-2 give model exposure-corrected signal (learns tone-mapping)
- Channels 3-5 give raw LDR signal (preserves color/detail)
- Model learns optimal blend of both representations

**Normalization**:
```python
# All channels normalized independently to [0, 1]
output_rgb = output_rgb.astype(np.float32)
output_rgb = np.clip(output_rgb, 0.0, 1.0)
```

### Step 3: Inference

#### Single-Pass Mode (Default)

```python
# Entire image through model in one pass
with torch.no_grad():
    input_tensor = torch.from_numpy(input_6ch).unsqueeze(0).float()  # (1, H, W, 6)
    output = model(input_tensor)  # (1, H, W, 3) RGB
    result = output.squeeze(0).numpy()
```

**Advantages**: Fast, maintains global context
**Disadvantages**: Requires GPU memory proportional to image size

#### Patch-Based Mode (Optional)

For images > 4 megapixels, use patch-based inference:

```python
# Divide into 512x512 patches with 64-pixel overlap
patch_size = 512
overlap = 64
stride = patch_size - overlap

patches = []
for i in range(0, H - patch_size, stride):
    for j in range(0, W - patch_size, stride):
        patch = input_6ch[i:i+patch_size, j:j+patch_size, :]
        patches.append(patch)

# Run each patch through model independently
results = [model(patch) for patch in patches]

# Stitch back together (blend overlap regions)
output = stitch_patches(results, overlap)  # Applies Gaussian blend at seams
```

**Advantages**: Memory-efficient, handles large images
**Disadvantages**: Slightly slower, may show patch boundaries if overlap is small

### Step 4: Output Preparation

#### Benchmark (File Output)

```python
# Radiance RGBE format (OpenEXR-compatible)
# Preserves full dynamic range for evaluation
from imageio import imwrite
imwrite('result.hdr', output_rgb, format='HDR')
```

#### Network Transfer (Android App)

```python
# Base64 encoding for JSON compatibility
import base64

def encode_rgb_float32_base64(rgb_array):
    """Encode (H, W, 3) float32 to base64 string"""
    # Little-endian float32 binary format
    binary = rgb_array.astype('<f4').tobytes()  # '<f4' = little-endian float32
    b64_str = base64.b64encode(binary).decode('utf-8')
    return b64_str

def decode_rgb_float32_base64(b64_str):
    """Decode base64 string back to (H, W, 3) float32"""
    binary = base64.b64decode(b64_str)
    h, w = metadata['height'], metadata['width']
    rgb_array = np.frombuffer(binary, dtype='<f4').reshape(h, w, 3)
    return rgb_array
```

---

## Component Details

### 1. Benchmark Pipeline

**Location**: `Benchmark/`

**Purpose**: Comprehensive evaluation of all 6 model variants on test dataset.

#### 6-Step Orchestration

```python
# benchmark.py main flow

def main():
    # Step 1: Load Configuration
    config = load_yaml('config/benchmark_config.yaml')
    model_registry = load_yaml('config/model_registry.yaml')
    
    # Step 2: Verify Model Files Exist
    for model_name in config['models_to_benchmark']:
        model_config = model_registry['models'][model_name]
        verify_checkpoint_exists(model_config)
    
    # Step 3: Preprocessing
    dataset = load_images_from_dataset(config['dataset_path'])
    preprocessed = [preprocess(img) for img in dataset]  # Pad, encode 6ch
    
    # Step 4: Inference
    results = []
    for model_name in config['models_to_benchmark']:
        model = load_model(model_registry[model_name], device=config['device'])
        for image in preprocessed:
            hdr_out = model.infer(image)  # (H, W, 3) float32
            results.append({'model': model_name, 'output': hdr_out})
    
    # Step 5: Metrics Computation
    metrics = compute_metrics(results, ground_truth)  # PSNR-L/μ, SSIM-L/μ
    
    # Step 6: Export Results
    export_csv(metrics, 'output/results_TIMESTAMP.csv')
    export_json(metrics, 'output/results_TIMESTAMP.json')
    export_html(metrics, 'output/results_TIMESTAMP.html')  # Visual report
```

#### Key Python Modules

**inference.py**: Model loading and execution
```python
class HDRInference:
    def __init__(self, model_config, device='cuda'):
        self.device = device
        self.model = self.load_model(model_config)
        self.model.eval()
    
    def infer(self, image_6ch, patch_mode=False):
        """Run inference, optionally with patching"""
        if patch_mode:
            return self.infer_patches(image_6ch)
        else:
            return self.infer_single_pass(image_6ch)
    
    def infer_single_pass(self, image_6ch):
        """Single-pass inference (fast, GPU-heavy)"""
        h, w = image_6ch.shape[:2]
        
        # Estimate RAM usage
        est_gb = (h * w * 6 * 4) / (1e9)  # Rough estimate
        if est_gb > self.available_gpu_memory:
            raise MemoryError(f"Estimated {est_gb}GB > available")
        
        with torch.no_grad():
            x = torch.from_numpy(image_6ch).unsqueeze(0).float().to(self.device)
            y = self.model(x)  # (1, H, W, 3)
            return y[0].cpu().numpy()
```

**metrics.py**: Quality metrics
```python
def compute_psnr_linear(result, ground_truth):
    """PSNR in linear domain (standard)"""
    mse = np.mean((result - ground_truth) ** 2)
    psnr = 10 * np.log10(1.0 / mse)  # Peak = 1.0 for normalized [0, 1]
    return psnr

def compute_psnr_mulaw(result, ground_truth, mu=255.0):
    """PSNR in μ-law compressed domain (perception-aware)"""
    # μ-law compression (mimics human perception of brightness)
    compressed_result = mulaw_compress(result, mu)
    compressed_gt = mulaw_compress(ground_truth, mu)
    
    mse = np.mean((compressed_result - compressed_gt) ** 2)
    psnr_mu = 10 * np.log10(1.0 / mse)
    return psnr_mu

def compute_ssim(result, ground_truth):
    """Structural Similarity Index (indicates perceptual quality)"""
    ssim = skimage.metrics.structural_similarity(result, ground_truth, channel_axis=2)
    return ssim
```

**image_preprocessing.py**: Image handling
```python
def pad_to_multiple(image, multiple=8, mode='reflect'):
    """Pad image to be divisible by multiple (e.g., 8 for transformers)"""
    h, w = image.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    
    pad_h = new_h - h
    pad_w = new_w - w
    
    return np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)

def extract_patches(image, patch_size=512, overlap=64):
    """Extract overlapping patches for memory-efficient processing"""
    h, w = image.shape[:2]
    stride = patch_size - overlap
    
    patches = []
    positions = []
    
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            patch = image[i:i+patch_size, j:j+patch_size, :]
            patches.append(patch)
            positions.append((i, j))
    
    return patches, positions
```

#### Output Format: CSV Example

```csv
Model,Image,PSNR-L,PSNR-μ,SSIM-L,SSIM-μ,Runtime-s,RAM-Peak-GB
baseline,test_001.jpg,32.45,35.12,0.876,0.912,2.34,8.5
depths444,test_001.jpg,31.89,34.67,0.871,0.905,1.89,6.2
mobile_d333_e30_h222,test_001.jpg,29.34,32.11,0.821,0.867,0.45,2.1
baseline,test_002.jpg,33.12,35.89,0.892,0.925,2.41,8.6
...
```

---

### 2. Host Server (FastAPI)

**Location**: `Host_Server/`

**Purpose**: Serve ONNX models via HTTP API for remote inference (used by Android app).

#### API Endpoints

##### GET `/health`

Returns server status and available models.

**Response**:
```json
{
  "status": "healthy",
  "device": "cuda",
  "models": ["baseline", "depths444", "depths333_embed30", "mobile_d333_e30_h222", "mobile_d333_e48_h333", "mobile_d444_e48"],
  "uptime_seconds": 3600
}
```

##### GET `/models`

List all loaded ONNX models.

**Response**:
```json
{
  "models": [
    {
      "name": "baseline",
      "format": "ONNX",
      "input_channels": 6,
      "output_channels": 3
    },
    {
      "name": "mobile_d333_e30_h222",
      "format": "ONNX (INT8 quantized)",
      "input_channels": 6,
      "output_channels": 3
    }
  ]
}
```

##### POST `/infer`

**Request** (multipart/form-data):
```json
{
  "image_low_base64": "[base64-encoded float32 array]",
  "image_mid_base64": "[base64-encoded float32 array]",
  "image_high_base64": "[base64-encoded float32 array]",
  "exposure_low": -1.0,
  "exposure_mid": 0.0,
  "exposure_high": 1.0,
  "model": "mobile_d333_e30_h222"
}
```

**Response**:
```json
{
  "success": true,
  "hdr_output": "[base64-encoded float32 RGB result]",
  "height": 1080,
  "width": 1920,
  "runtime_ms": 450,
  "device": "cuda"
}
```

#### Server Implementation

**server.py** (Production ONNX):
```python
from fastapi import FastAPI
import onnxruntime as ort

app = FastAPI(title="HDR Transformer Remote Inference Server")

# Load ONNX models on startup
sessions = {}
for model_name in MODEL_REGISTRY:
    onnx_path = f"models/{model_name}.onnx"
    # Use GPU provider if available
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    sessions[model_name] = ort.InferenceSession(onnx_path, providers=providers)

@app.post("/infer")
async def infer(request: InferenceRequest):
    """Single inference call"""
    # Decode base64
    img_low = decode_rgb_float32_base64(request.image_low_base64)
    img_mid = decode_rgb_float32_base64(request.image_mid_base64)
    img_high = decode_rgb_float32_base64(request.image_high_base64)
    
    # Prepare 6-channel input
    input_6ch = prepare_input_6ch([img_low, img_mid, img_high],
                                   [request.exposure_low, request.exposure_mid, request.exposure_high])
    
    # Inference
    session = sessions[request.model]
    output = session.run(['output'], {'input': input_6ch})[0]
    
    # Encode output
    hdr_b64 = encode_rgb_float32_base64(output)
    
    return {
        "hdr_output": hdr_b64,
        "height": output.shape[0],
        "width": output.shape[1]
    }
```

**server_torch.py** (Alternative PyTorch):
```python
# Uses PyTorch models directly (more flexible, slower)
# Useful for debugging or testing new architectures
# But 2-3x slower than ONNX

model = load_checkpoint(model_path)  # Load .pth
model.eval()

with torch.no_grad():
    output = model(input_6ch_tensor)
```

#### Model Aliasing

**Issue**: Android UI uses user-friendly names, backend uses registry names.

**Solution**: Alias mapping in server.py

```python
MODEL_ALIASES = {
    "baseline_large": "baseline",
    "balanced": "depths444",
    "lightweight": "depths333_embed30",
    "mobile_small": "mobile_d333_e30_h222",
    "mobile_medium": "mobile_d333_e48_h333",
    "mobile_large": "mobile_d444_e48"
}

# When request comes with "mobile_small", map to actual "mobile_d333_e30_h222"
```

---

### 3. Android App

**Location**: `Android_App/`

**Purpose**: Mobile UI for HDR capture and processing.

#### Architecture

**UI Framework**: Jetpack Compose (modern declarative UI)
**Persistence**: Room Database + DataStore
**Networking**: Retrofit + OkHttp (HTTP client)
**ML Inference**: ONNX Runtime (on-device, optional)

#### 8 UI Screens

| Screen | Purpose |
|--------|---------|
| **Splash** | App initialization (logo, loading state) |
| **Home** | Model variant selection, app navigation |
| **Capture/Preview** | Camera preview, select 3 exposure-bracketed images |
| **ExposureInput** | Input log2 exposure values for each image |
| **Processing** | Show inference progress (status from `/infer`) |
| **Result** | Display generated HDR image, save options |
| **History** | Browse previous results from Room database |
| **Settings** | Configure API endpoint (Tailscale IP), timeout, retry |

#### Data Persistence

**Room Database Schema**:
```kotlin
@Entity
data class HDRResult(
    @PrimaryKey val id: String,          // UUID
    val timestamp: Long,                  // Creation time
    val model_name: String,              // Model used
    val image_low_path: String,          // Local file paths
    val image_mid_path: String,
    val image_high_path: String,
    val exposure_low: Float,             // Exposure values
    val exposure_mid: Float,
    val exposure_high: Float,
    val hdr_output_path: String,         // Saved HDR
    val thumbnail_path: String,          // PNG preview
    val metrics: String                  // JSON metadata
)
```

**DataStore** (for settings):
```kotlin
// Stores user preferences
- api_endpoint: String         // "http://100.123.45.67:5000"
- selected_model: String       // Last used model
- request_timeout_ms: Int     // Default: 30000
- enable_local_inference: Boolean  // Use on-device ONNX
```

#### API Integration

```kotlin
// Retrofit interface
interface HDRService {
    @POST("/infer")
    suspend fun infer(
        @Part("image_low_base64") imageLow: String,
        @Part("image_mid_base64") imageMid: String,
        @Part("image_high_base64") imageHigh: String,
        @Part("exposure_low") exposureLow: Float,
        @Part("exposure_mid") exposureMid: Float,
        @Part("exposure_high") exposureHigh: Float,
        @Part("model") model: String
    ): InferenceResponse
    
    @GET("/health")
    suspend fun health(): HealthResponse
}

// Usage in ViewModel
viewModelScope.launch {
    try {
        val response = hdrService.infer(...)  // Call server
        val hdrArray = decodeBase64ToArray(response.hdr_output)
        displayResult(hdrArray)
    } catch (e: Exception) {
        showError(e.message)
    }
}
```

#### Supported ABIs

- **arm64-v8a** (Primary, 64-bit ARM) — Most modern phones
- **armeabi-v7a** (Fallback, 32-bit ARM) — Older devices

**Minimum API**: 24 (Android 7.0)
**Target API**: 34 (Android 14)

---

### 4. Model Architecture

**File**: `Benchmark/architecture/hdr_transformer_base.py`

#### HDRTransformer Architecture

```python
class HDRTransformer(nn.Module):
    """
    Transformer-based HDR synthesis model.
    
    Input:  (B, 6, H, W) — [3x exposure-corrected + 3x LDR]
    Output: (B, 3, H, W) — RGB float32
    """
    
    def __init__(self, embed_dim=60, depths=[6,6,6], num_heads=[6,6,6]):
        super().__init__()
        
        # Input projection: 6 channels -> embed_dim features
        self.input_proj = nn.Conv2d(6, embed_dim, kernel_size=3, padding=1)
        
        # 3 transformer blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(embed_dim, depths[i], num_heads[i])
            for i in range(3)
        ])
        
        # Output projection: embed_dim features -> 3 channels (RGB)
        self.output_proj = nn.Conv2d(embed_dim, 3, kernel_size=3, padding=1)
    
    def forward(self, x):
        # x: (B, 6, H, W)
        
        # Project input
        x = self.input_proj(x)  # -> (B, embed_dim, H, W)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)  # Self-attention + MLPs
        
        # Project to output
        out = self.output_proj(x)  # -> (B, 3, H, W)
        
        # Clamp to [0, 1]
        out = torch.clamp(out, 0.0, 1.0)
        
        return out
```

#### Key Components

**SwinTransformerBlock**:
- Window-based multi-head self-attention (efficient)
- Feed-forward network (MLP)
- LayerNorm + residual connections
- Depth-wise separable convolutions for efficiency

**Relative Position Bias**:
- Learned position embeddings (relative, not absolute)
- Allows generalization to different image sizes

**Patch Merging**:
- Optional dimension reduction after blocks
- Transitions between different scales

#### Model Variants Explanation

| Variant | Parameters | Use Case | Trade-offs |
|---------|-----------|----------|-----------|
| **baseline** | ~190M | Reference/best quality | Largest, slowest (2-3s per image) |
| **depths444** | ~150M | Balanced | Good quality/speed ratio |
| **depths333_embed30** | ~50M | Lightweight | Mobile research |
| **mobile_d333_e30_h222** | ~40M | Mobile deployment | Smallest, fastest (0.4s on phone) |
| **mobile_d333_e48_h333** | ~55M | Mobile balanced | Medium size/speed |
| **mobile_d444_e48** | ~70M | Mobile complex | Larger variant for powerful phones |

**Scaling Strategy**:
- `embed_dim` ↓ → Fewer features (1/4 parameters per dim reduction)
- `depths` ↓ → Fewer transformer blocks (linear reduction)
- `num_heads` ↓ → Fewer attention heads (linear reduction)

---

## Key Architectural Patterns

### Pattern 1: Registry-Driven Design

**Principle**: Single source of truth for model configuration.

**Implementation**:
```yaml
# model_registry.yaml
models:
  baseline:
    architecture: "hdr_transformer_base"
    embed_dim: 60
    depths: [6, 6, 6]
    num_heads: [6, 6, 6]
    checkpoint:
      pytorch: "models/main/base_arc_model.pth"
      onnx: "models/onnx/baseline.onnx"
      onnx_int8: "models/onnx/baseline_int8.onnx"
```

**Benefits**:
- Configuration separate from code
- Easy model discovery
- Consistent across components (Benchmark ↔ Host_Server)
- New models added without code changes

**Caveat**: Must manually sync Benchmark/ and Host_Server/ registries

---

### Pattern 2: Multi-Variant Deployment

**Principle**: Single source code, multiple model formats for different use cases.

**Flow**:
```
Research (PyTorch .pth)
    ↓
Training with experiments
    ↓
Export to ONNX (.onnx)
    ↓
Optimize: Quantize to INT8 (.onnx) + Prune + Export
    ↓
Deploy: {Benchmark (ONNX), Host_Server (ONNX), Android (ONNX)}
```

**Runtime Selection**:
```python
# Benchmark: Use PyTorch for maximum flexibility
model = torch.load("baseline.pth")

# Host_Server: Use ONNX for speed
session = ort.InferenceSession("baseline.onnx")

# Android: Use Android NDK + ONNX Runtime
// Native C++ with JNI bindings
```

---

### Pattern 3: Exposure-Bracket Standardization

**Principle**: Always 3 images in log2 exposure space.

**Standard**:
```
Exposure bracket: [-1.0, 0.0, +1.0] (1-stop apart)
Typical range: [-2.0 to +2.0] (4 stops)

Images MUST be:
1. Sorted by exposure value
2. Encoded as log2 (not linear)
3. Normalized to [0, 1] after exposure correction
```

**Ensures**:
- Consistent preprocessing
- Model always sees same input format
- Easy extension to multi-bracket scenarios

---

### Pattern 4: 6-Channel Input Encoding

**Principle**: Dual representation for exposure and color.

```
Channels 0-2: Exposure-corrected HDR-like (γ^2.2 / 2^EV)
    └─ Allows model to learn tone-mapping function
Channels 3-5: Original LDR image (unchanged)
    └─ Provides color information + baseline signal
```

**Why dual?**
- **Exposure-corrected**: Mitigates dynamic range gap (model learns "what to do when underexposed")
- **Original LDR**: Preserves color details that might be lost in correction

**Formula**:
$$\text{hdr\_like}[i] = \text{clip}\left(\frac{\text{ldr}[i]^{\gamma}}{2^{\text{EV}}}, 0, 1\right), \quad \gamma = 2.2$$

---

### Pattern 5: Window-Based Inference

**Principle**: Transformer efficiency requires specific input dimensions.

**Padding Strategy**:
```python
# Pad to multiple of 8 (transformer window size)
new_h = ((original_h + 7) // 8) * 8
new_w = ((original_w + 7) // 8) * 8

# Reflect padding (avoids black borders)
padded = np.pad(image, mode='reflect')
```

**Why multiple of 8?**
- Transformers use local attention over 8×8 or 16×16 windows
- Ensures no remainder patches
- Standard in most vision transformers (Swin, DeiT, ViT)

**Inference Modes**:
- **Single-pass**: Entire image at once (fast, GPU-heavy)
- **Patch-based**: 512×512 with 64-pixel overlap (memory-efficient, slower)

---

### Pattern 6: Base64 Network Transfer

**Principle**: JSON-compatible transfer of float32 arrays.

**Encoding**:
```python
# Raw float32 binary (little-endian)
binary = array.astype('<f4').tobytes()  # '<f4' = LE float32

# Encode to base64 (ASCII-safe)
b64_str = base64.b64encode(binary).decode('utf-8')

# Size: (H × W × 4 bytes × 4/3) = 1.33× original
```

**Decoding** (Android):
```kotlin
val binary = Base64.getDecoder().decode(b64String)
val buffer = ByteBuffer.wrap(binary).order(ByteOrder.LITTLE_ENDIAN)
val floatArray = FloatArray(h * w * 3)
buffer.asFloatBuffer().get(floatArray)
val result = floatArray.reshape(h, w, 3)
```

**Advantages**:
- JSON-compatible (all strings)
- Standard protocol (no custom binary format)
- Compatible with HTTP + REST

---

### Pattern 7: Metric-Driven Evaluation

**Principle**: Comprehensive quality assessment via multiple metrics.

**Metrics**:

1. **PSNR-L** (Peak Signal-to-Noise Ratio, Linear):
$$\text{PSNR} = 10 \log_{10}\left(\frac{1}{\text{MSE}}\right)$$
where MSE is over [0, 1] normalized values.

2. **PSNR-μ** (μ-law Compressed):
$$\text{PSNR}_\mu = 10 \log_{10}\left(\frac{1}{\text{MSE}(\mu\text{-compress}(I_1), \mu\text{-compress}(I_2))}\right)$$
μ-law mimics human perception of brightness (nonlinear).

3. **SSIM-L** (Structural Similarity, Linear):
$$\text{SSIM} = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
Measures structural similarity (luminance + contrast + structure).

4. **SSIM-μ** (Structural Similarity, μ-law):
Same as SSIM-L but on μ-law compressed domain.

**Why multiple metrics?**
- **PSNR-L**: Standard for benchmarking
- **PSNR-μ**: Perception-aware (better correlates with human vision)
- **SSIM**: Captures structure (not just pixel differences)
- Multiple formats ensure robustness

---

## Configuration Management

### YAML Configuration Hierarchy

```
Benchmark/config/
├── benchmark_config.yaml         # Inference settings (device, tone-mapping)
├── model_registry.yaml           # All model definitions
└── format_config.yaml            # Image format specs

Host_Server/config/
└── model_registry.yaml          # MUST MATCH Benchmark version
```

### Configuration Sync

**Critical Point**: Model registry must be identical in both locations.

```bash
# Check if they match
diff Benchmark/config/model_registry.yaml \
     Host_Server/config/model_registry.yaml

# If different, sync:
cp Benchmark/config/model_registry.yaml \
   Host_Server/config/model_registry.yaml

# Restart Host_Server for changes to take effect
```

### Configuration Loading

```python
import yaml

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

# Usage
config = load_config('config/benchmark_config.yaml')
model_registry = load_config('config/model_registry.yaml')

# Validate
assert config['inference']['device'] in ['cuda', 'cpu']
assert config['output']['format'] in [['csv', 'json', 'html']]
```

---

## Technical Deep-Dive: Benchmark Pipeline

### Detailed Execution Flow

```
START: benchmark.py
  │
  ├─ 1. LOAD CONFIG
  │  └─ Load YAML files (benchmark_config, model_registry, format_config)
  │     └─ Validate: Check device availability (cuda/cpu)
  │
  ├─ 2. VERIFY MODELS
  │  └─ For each model in registry:
  │     ├─ Check PyTorch checkpoint exists
  │     ├─ Check ONNX checkpoint exists
  │     └─ Check INT8 checkpoint exists (optional)
  │     └─ Log: "✓ Model baseline ready",  if missing: raise error
  │
  ├─ 3. PREPROCESSING
  │  └─ For each image set in dataset:
  │     ├─ Load 3 exposure-bracketed images
  │     ├─ Sort by exposure value (EV)
  │     ├─ Pad to multiple of 8 (reflect mode)
  │     ├─ Encode 6-channel (exposure-corrected + LDR)
  │     └─ Store in memory / Cache on disk
  │
  ├─ 4. INFERENCE
  │  └─ For each model variant:
  │     └─ For each preprocessed image set:
  │        ├─ Load model (PyTorch .pth)
  │        ├─ Run inference (single-pass or patch-based)
  │        ├─ Profile RAM usage (psutil)
  │        ├─ Profile runtime (time module)
  │        ├─ Save output (Radiance RGBE format)
  │        └─ Store: output_hdr[model][image] = (H, W, 3) array
  │
  ├─ 5. METRICS
  │  └─ For each model variant:
  │     └─ For each inference result:
  │        ├─ Load ground truth HDR (if available)
  │        ├─ Compute PSNR-L: 10 * log10(1 / MSE)
  │        ├─ Compute PSNR-μ: 10 * log10(1 / MSE(μ-compress(...)))
  │        ├─ Compute SSIM-L: structural_similarity(...)
  │        ├─ Compute SSIM-μ: structural_similarity(μ-compress(...))
  │        └─ Store: metrics[model][image] = {psnr_l, psnr_mu, ...}
  │
  ├─ 6. EXPORT
  │  ├─ CSV: Rows=models, Columns=metrics (one per image)
  │  ├─ JSON: Detailed results {model: {image: {metrics}}}
  │  ├─ HTML: Visual report with charts + image galleries
  │  └─ All files: output/results_TIMESTAMP.{csv,json,html}
  │
  └─ END: Print summary statistics
     └─ "Evaluated 6 models on 10 images: baseline=32.45 PSNR-L"
```

### Error Handling & Fallbacks

```python
def safe_inference():
    try:
        # Attempt inference
        output = model(input_6ch)
    except RuntimeError as e:
        if "out of memory" in str(e):
            # CUDA OOM fallback
            torch.cuda.empty_cache()
            move_to_cpu_inference()
        elif "model not found" in str(e):
            # Model loading failure
            log_error(f"Model {model_name} not found at {path}")
            skip_model()
    except Exception as e:
        # Unknown error
        log_error(f"Unexpected error: {e}")
        retry_count += 1
        if retry_count < max_retries:
            sleep(backoff_seconds)
            safe_inference()  # Retry
```

---

## Performance Considerations

### Runtime Estimation

For single-pass inference on image of size H × W:

| Model | GPU  | CPU | CPU |
|-------|------------------|----------------|---------------|
| baseline | 2.0s | 4.5s | 45s |
| depths444 | 1.5s | 3.2s | 32s |
| depths333 _embed30 | 0.8s | 1.8s | 18s |
| mobile_d333_e30 _h222 | 0.4s | 0.9s | 10s |

### Memory Requirements

Peak memory usage during inference:

| Model | GPU Memory | CPU Memory |
|-------|-----------|-----------|
| baseline | 8.5 GB | 12 GB |
| depths333_embed30 | 2.1 GB | 3.5 GB |
| mobile_d333_e30_h222 | 1.2 GB | 2.0 GB |

### Optimization Tips

1. **Use ONNX** instead of PyTorch (2-3× faster)
2. **Enable GPU** (50-100× faster than CPU)
4. **Patch-based inference** (for images > 4 MP)
5. **Batch processing** (if multiple images available)

---

## Summary

This HDR Transformer system demonstrates production-ready architecture for:
- **Research**: Comprehensive benchmarking, multi-variant evaluation
- **Serving**: FastAPI remote inference with ONNX optimization
- **Deployment**: Mobile-first Android app with local/remote options

**Key Strengths**:
- Modular design (components work independently)
- Standardized data flow (6-channel encoding, log2 exposure)
- Scalable variants (research → production → mobile)
- Clean configuration management (YAML registry)

**Key Considerations**:
- Configuration sync critical (must match across components)
- GPU recommended (CPU inference very slow)
- Tailscale required for remote Android access
- Model files must be copied manually (not auto-downloaded)

For setup instructions, see [SETUP.md](SETUP.md).
