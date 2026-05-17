# Setup Guide: Installation & Operations

Complete step-by-step instructions for setting up the HDR Transformer project across all components: Benchmark pipeline, Host Server, and Android app.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Environment Setup](#environment-setup)
3. [Component Installation](#component-installation)
4. [Running Each Component](#running-each-component)
5. [Configuration Reference](#configuration-reference)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

- **OS**: Linux or Windows with WSL2 (macOS should work but untested)
- **Python**: 3.9 or higher
- **GPU** (optional): NVIDIA GPU with CUDA 11.8+ for accelerated inference (will fallback to CPU)
- **RAM**: Minimum 8GB (16GB+ recommended for full models)
- **Disk**: 50GB+ for models, datasets, and intermediate outputs

### Software Requirements

| Component | Required | Version |
|-----------|----------|---------|
| **conda** | Yes | Latest (Miniconda/Anaconda) |
| **Python** | Yes | 3.9+ |
| **CUDA** | Optional | 11.8+ |
| **Android Studio** | Android only | Latest |
| **Android NDK** | Android only | r25c or later |
| **git** | Optional | Latest |

### Verify Installations

```bash
# Check conda
conda --version

# Check Python
python --version

# Check CUDA (if installed)
nvidia-smi  # NVIDIA GPUs
```

---

## Environment Setup

### Step 1: Create Conda Environment

The conda environment is provided by the **[original paper's GitHub repository](https://github.com/liuzhen03/HDR-Transformer-PyTorch)**. Follow these steps:

#### Use the Original Paper's Environment (Recommended)

1. Clone or download the original paper's repository:
   ```bash
   git clone [ORIGINAL_PAPER_GITHUB_URL]
   cd [REPO_NAME]
   ```

2. Create conda environment from the provided `environment.yml`:
   ```bash
   conda env create -f environment.yml
   ```

3. Activate the environment:
   ```bash
   conda activate [ENV_NAME]  # e.g., conda activate hdr-transformer
   ```

4. Verify installation:
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}')"
   python -c "import onnxruntime; print(f'ONNX Runtime: {onnxruntime.__version__}')"
   ```


### Step 2: Activate Environment for Project Work

Navigate to this project and activate:

```bash
cd /path/to/CMP721-Computational-Photography
conda activate hdr-transformer  # or your environment name
```

---

## Component Installation

### A. Benchmark Pipeline

**Location**: `Benchmark/`

#### Installation

```bash
cd Benchmark

# Install Benchmark-specific dependencies
# (most are already in the conda environment, but verify:)
pip list | grep -E "torch|onnx|opencv|pyyaml|scipy"

# If missing any, install separately:
pip install pillow scikit-image imageio numpy pytorch-lightning timm
```

#### Verify Installation

```bash
python -c "from src.inference import HDRInference; print('✓ Inference module loaded')"
python -c "from src.metrics import compute_psnr, compute_ssim; print('✓ Metrics module loaded')"
```

### B. Host Server

**Location**: `Host_Server/`

#### Installation

```bash
cd Host_Server

# Install from requirements.txt
pip install -r requirements.txt

# Verify FastAPI installation
python -c "import fastapi; print(f'✓ FastAPI {fastapi.__version__} installed')"
python -c "import uvicorn; print(f'✓ uvicorn installed')"
```

#### Model Files Setup

1. **ONNX Models**: Copy ONNX model files to `Host_Server/models/`:
   ```bash
   # Example: from Benchmark repository
   cp Benchmark/models/onnx/*.onnx Host_Server/models/
   ```

2. **Verify model_registry.yaml**: Ensure both `Benchmark/config/model_registry.yaml` and `Host_Server/config/model_registry.yaml` contain matching model paths and configs.
   - This is **critical** for server to find models

3. **Check model availability**:
   ```bash
   ls -la models/                    # ONNX models
   cat config/model_registry.yaml   # Should list all variants
   ```

### C. Android App

**Location**: `Android_App/`

#### Prerequisites

1. **Android Studio**: Download and install from [developer.android.com](https://developer.android.com/studio)
2. **Android NDK**: In Android Studio:
   - File → Settings → Appearance & Behavior → System Settings → Android SDK
   - SDK Tools tab → Check "NDK (Side by side)" and install
3. **API Level**: Target API 31+ (tested on API 31-34)

#### Build

1. Open `Android_App/` folder in Android Studio
2. Android Studio will auto-download Gradle dependencies
3. Build APK:
   ```
   Build → Build Bundle(s)/APK(s) → Build APK(s)
   ```

4. Install on device/emulator:
   ```bash
   # Via Android Studio: Run → Run 'app'
   # Or via terminal (requires device connected):
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```

#### Configuration

1. **API Endpoint**: In app settings, configure:
   - Server URL: `http://[TAILSCALE_IP]:5000`
   - Model variant selection: Home screen dropdown
   - Exposure value input: ExposureInput screen

2. **Permissions**: App requires:
   - Camera (for photo capture)
   - Read/Write Storage (for image access)
   - Network (for API calls)
   - These are declared in `AndroidManifest.xml` and requested at runtime

---

## Running Each Component

### Benchmark Pipeline

**Purpose**: Evaluate models on test dataset, generate metrics CSV/JSON/HTML reports.

#### Before Running

1. **Prepare dataset**:
   ```
   Benchmark/dataset/
   ├── dng/    # DNG files (optional)
   ├── jpeg/   # JPEG bracket sets
   └── tif/    # TIFF files
       └── 1/  # Example: exposure bracket images
   ```

2. **Verify config**:
   ```bash
   cat Benchmark/config/benchmark_config.yaml
   # Check:
   # - inference.device: "cuda" or "cpu"
   # - inference.histogram_matching: true/false
   ```

3. **Activate conda environment**:
   ```bash
   conda activate hdr-transformer
   ```

#### Run

```bash
cd Benchmark
python benchmark.py

# Expected output:
# [INFO] 1. Loading configuration...
# [INFO] 2. Verifying model files...
# [INFO] 3. Preprocessing images...
# [INFO] 4. Running inference...
# [INFO] 5. Computing metrics...
# [INFO] 6. Exporting results...
# [INFO] Results saved to output/results_TIMESTAMP.{csv,json,html}
```

#### Outputs

Results are created in `Benchmark/output/`:
- `results_TIMESTAMP.csv` — Per-model metrics table (PSNR-L, PSNR-μ, SSIM-L, SSIM-μ)
- `results_TIMESTAMP.json` — Detailed results (per-image, per-metric)
- `results_TIMESTAMP.html` — Visual report with charts and images
- `Benchmark/result/tif/` — Generated HDR outputs (Radiance RGBE format)

#### Configuration Reference

**Benchmark/config/benchmark_config.yaml**:
```yaml
inference:
  device: "cuda"              # "cuda" or "cpu"
  max_single_mp: 4.0         # Skip if image > 4 megapixels
  histogram_matching: true    # Patch-mode feature
  use_patch_mode: false       # Single-pass (false) vs patch-based (true)

models_to_benchmark:          # Which models to evaluate
  - "baseline"
  - "depths333_embed30"
  # ... add more variants

output:
  format: ["csv", "json", "html"]  # Export formats
  tone_mapping_enabled: true
  tone_mapping_gamma: 2.2
```

---

### Host Server (Remote Inference)

**Purpose**: Run FastAPI server for remote model inference (used by Android app).

#### Prerequisites

- ONNX models in `Host_Server/models/`
- `model_registry.yaml` properly configured
- Tailscale VPN (for Android app connectivity from outside network)

#### Setup Tailscale (for Android Connectivity)

1. **Install Tailscale**:
   ```bash
   # Ubuntu/Debian
   curl -fsSL https://tailscale.com/install.sh | sh
   
   # macOS
   brew install tailscale
   
   # Start daemon
   sudo tailscale up
   ```

2. **Get Tailscale IP**:
   ```bash
   tailscale ip -4
   # Output: e.g., 100.123.45.67
   ```

3. **Configure Android app**: Use this IP in app settings

#### Run ONNX Server (Production)

```bash
cd Host_Server

# Set thread count for inference performance
export TORCH_NUM_THREADS=4

# Start server
python -m uvicorn server.py --host 0.0.0.0 --port 5000

# Expected output:
# INFO:     Uvicorn running on http://0.0.0.0:5000
# INFO:     Application startup complete
```

**Server endpoints**:
- `GET /health` — Server status & available models
- `GET /models` — List ONNX models
- `POST /infer` — Inference request

**Test server health**:
```bash
curl http://localhost:5000/health
# Response: {"status": "healthy", "models": [...]}
```

#### Alternative: Run PyTorch Server (Flexible, Slower)

```bash
cd Host_Server
export HDR_MODEL_ROOT=/path/to/model/directory

python -m uvicorn server_torch.py --host 0.0.0.0 --port 5000
```

**Advantages of PyTorch server**:
- Works with `.pth` checkpoints directly
- More flexible for debugging
- Slower than ONNX

**Disadvantages**:
- Larger memory footprint
- Slower inference (2-3x slower than ONNX)

---

### Android App

#### Build & Install

1. **Via Android Studio**:
   - Open `Android_App/` folder
   - Create emulator or connect device
   - Run → Run 'app'

2. **Via terminal (device required)**:
   ```bash
   cd Android_App
   ./gradlew build
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```

#### Configure

1. **API Endpoint**:
   - Open app → Settings
   - Enter server URL: `http://[TAILSCALE_IP]:5000`
   - Save

2. **Usage Workflow**:
   - Home screen: Select model variant (e.g., "mobile_d333_e30_h222")
   - Capture or select 3 exposure-bracketed images
   - ExposureInput screen: Enter log2 exposure values
   - Preview screen: Confirm images and settings
   - Processing screen: Wait for inference (status updates from /infer)
   - Result screen: View generated HDR image
   - History screen: Browse previous results

#### Database

- Models are persisted in **Room database** (`HdrDatabase`)
- Schemas are stored in `app/schemas/`
- Results history saved automatically

---

## Configuration Reference

### Benchmark/config/model_registry.yaml

Centralized registry of all 6 model variants.

**Example structure**:
```yaml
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
  
  mobile_d333_e30_h222:
    architecture: "hdr_transformer_mobile"
    embed_dim: 30
    depths: [3, 3, 3]
    num_heads: [2, 2, 2]
    checkpoint:
      pytorch: "models/main/mobile_d333_e30_h222.pth"
      onnx: "models/onnx/mobile_d333_e30_h222.onnx"
      onnx_int8: "models/onnx/mobile_d333_e30_h222_int8.onnx"
  
  # ... (4 more variants)
```

**Critical**: This must match in both:
- `Benchmark/config/model_registry.yaml`
- `Host_Server/config/model_registry.yaml`

### Benchmark/config/benchmark_config.yaml

Inference settings and evaluation configuration.

```yaml
inference:
  device: "cuda"              # or "cpu"
  max_single_mp: 4.0
  histogram_matching: true
  use_patch_mode: false

models_to_benchmark:
  - "baseline"
  - "depths444"
  - "depths333_embed30"
  - "mobile_d333_e30_h222"
  - "mobile_d333_e48_h333"
  - "mobile_d444_e48"

output:
  format: ["csv", "json", "html"]
  tone_mapping_enabled: true
  tone_mapping_gamma: 2.2
  tone_mapping_exposure: 1.0
```

### Benchmark/config/format_config.yaml

Image format specifications (DNG, JPEG, TIFF).

```yaml
formats:
  dng:
    extension: ".dng"
    bit_depth: 16
    color_space: "linear"
    compression: "none"
  
  jpeg:
    extension: ".jpg"
    bit_depth: 8
    color_space: "srgb"
    quality: 95
  
  tif:
    extension: ".tif"
    bit_depth: 32
    color_space: "linear"
    compression: "none"
```