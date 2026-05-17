# CMP721-Computational-Photography: HDR Synthesis with Transformer-based Deep Learning

A comprehensive end-to-end pipeline for **High Dynamic Range (HDR) image synthesis** from multi-exposure bracketed LDR images using transformer-based deep learning models. This project includes ML benchmarking tools, a remote inference server, and a production-ready Android application.

## 🎯 Project Overview

This project implements **HDR synthesis** by combining three exposure-bracketed images (low, mid, high exposure) into a single high-quality HDR output. It leverages transformer-based architectures with multiple complexity/accuracy trade-offs suited for both research and mobile deployment.

### Key Features

- **6 Model Variants**: From baseline (60GB researcher-friendly) to mobile-optimized (30-48 embed dims)
- **Multi-Format Support**: PyTorch (.pth), ONNX (.onnx), and INT8 quantized formats
- **Comprehensive Benchmarking**: PSNR-L/μ, SSIM-L/μ metrics with automatic result export (CSV, JSON, HTML)
- **Remote Inference Server**: FastAPI-based HDR service with ONNX Runtime backend
- **Mobile-First Android App**: Kotlin + Jetpack Compose with on-device ONNX inference
- **Production-Ready**: Modular architecture, centralized configuration (YAML registry), base64 network protocol

### Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **ML Framework** | PyTorch → ONNX Runtime | Model training, optimization, inference |
| **Server** | FastAPI + uvicorn | Remote inference API |
| **Mobile** | Kotlin + Jetpack Compose | Android UI & on-device inference |
| **Data Transfer** | Base64 + JSON | Network protocol for float32 arrays |
| **Formats** | DNG, JPEG, TIFF, Radiance RGBE | Image storage and processing |

## 📂 Project Structure

```
CMP721-Computational-Photography/
├── README.md                          # This file
├── docs/
│   ├── SETUP.md                       # Installation & operations guide
│   └── ARCHITECTURE.md                # Technical architecture deep-dive
│
├── Benchmark/                         # ML benchmarking pipeline
│   ├── benchmark.py                   # 6-step orchestrator
│   ├── config/
│   │   ├── benchmark_config.yaml      # Inference settings (device, tone-mapping)
│   │   ├── model_registry.yaml        # 6 model variants registry
│   │   └── format_config.yaml         # Image format specifications
│   ├── models/
│   │   ├── main/                      # PyTorch checkpoints (.pth)
│   │   └── onnx/                      # ONNX models (.onnx, .onnx.int8)
│   ├── dataset/
│   │   ├── dng/, jpeg/, tif/          # Input images (DNG/JPEG/TIFF)
│   ├── src/
│   │   ├── inference.py               # Model inference + RAM profiling
│   │   ├── metrics.py                 # PSNR/SSIM calculation
│   │   ├── image_preprocessing.py     # Padding, patching, stitching
│   │   └── ...
│   ├── output/                        # Benchmark results (CSV/JSON/HTML)
│   └── result/                        # Generated HDR outputs
│
├── Host_Server/                       # FastAPI remote inference server
│   ├── server.py                      # Production ONNX-based server
│   ├── server_torch.py                # Alternative PyTorch server (flexible)
│   ├── requirements.txt               # Python dependencies
│   ├── config/
│   │   └── model_registry.yaml        # Server-side model registry (sync with Benchmark/)
│   ├── models/
│   │   ├── main/                      # PyTorch checkpoints (optional)
│   │   └── *.onnx                     # ONNX models for serving
│   ├── architecture/
│   │   ├── hdr_transformer_base.py    # Base transformer architecture
│   │   └── hdr_transformer_mobile.py  # Mobile-optimized transformer
│   └── tailscale/                     # VPN configuration folder
│
├── Android_App/                       # Kotlin Compose mobile application
│   ├── app/
│   │   ├── src/main/java/com/example/hdr/
│   │   │   ├── MainActivity.kt        # Entry point
│   │   │   ├── ui/screen/             # 8 UI screens (Home, Preview, Processing, etc.)
│   │   │   ├── data/
│   │   │   │   ├── repository/        # Database + API client
│   │   │   │   └── db/                # Room database schema
│   │   │   ├── model/                 # Data classes
│   │   │   └── ...
│   │   ├── build.gradle.kts           # Dependencies
│   │   └── ...
│   └── ...
│
└── Latex_Report/                      # Course documentation (PDF only)
    ├── CMP721-Report.pdf              # Compiled project report
    └── CMP721-Report.zip              # Source archive
```

## 🚀 Quick Start

### 1. Environment Setup
Refer to **[docs/SETUP.md](docs/SETUP.md)** for detailed installation instructions, including:
- Python dependencies with conda environment
- Per-component setup (Benchmark, Host_Server, Android)
- Running each component

### 2. Core Components

#### Benchmark Pipeline (Evaluation)
```bash
cd Benchmark && python benchmark.py
# Outputs: results_TIMESTAMP.{csv,json,html} in output/
```

#### Host Server (Remote Inference)
```bash
cd Host_Server
TORCH_NUM_THREADS=4 python -m uvicorn server.py --host 0.0.0.0 --port 5000
# Requires Tailscale VPN for Android connectivity
```

#### Android App (Mobile Client)
- Build in Android Studio: `Android_App/` folder
- Target API 24+, supports arm64-v8a & armeabi-v7a
- Configure API endpoint in settings

## 📋 Model Variants

| Model Name | embed_dim | depths | num_heads | Use Case |
|-----------|-----------|--------|-----------|----------|
| `baseline` | 60 | [6,6,6] | [6,6,6] | Reference (largest) |
| `depths444` | 60 | [4,4,4] | [6,6,6] | Balanced |
| `depths333_embed30` | 30 | [3,3,3] | [6,6,6] | Lightweight |
| `mobile_d333_e30_h222` | 30 | [3,3,3] | [2,2,2] | Mobile (smallest) |
| `mobile_d333_e48_h333` | 48 | [3,3,3] | [3,3,3] | Mobile balanced |
| `mobile_d444_e48` | 48 | [4,4,4] | [6,6,6] | Mobile complex |

Each variant available in **3 formats**: PyTorch (.pth), ONNX (.onnx), ONNX INT8 quantized.

## 🔧 Key Concepts

### Input Format
- **3 exposure-bracketed images** (in log2 exposure space)
- **6-channel encoding**:
  - Channels 0-2: Exposure-corrected HDR-like representation
  - Channels 3-5: Original LDR images
  - Gamma correction: γ = 2.2
  - Normalized to [0, 1]

### Metrics
- **PSNR-L**: Peak signal-to-noise ratio (linear domain)
- **PSNR-μ**: PSNR in μ-law compressed domain (perception-aware)
- **SSIM-L & SSIM-μ**: Structural similarity metrics
- Calculated per model variant

### Data Flow
```
Input: 3 images + exposure values
        ↓
  [Benchmark] or [Android]
        ↓
  Preprocessing (sort, pad to multiple of 8, encode 6-channel)
        ↓
  Inference (single-pass or patch-based)
        ↓
  Output: Radiance RGBE (Benchmark) or base64 (Network)
        ↓
  [Benchmark]: Metrics + CSV/JSON/HTML export
  [Android]: UI display + Room database history
```

## 📚 Documentation

- **[docs/SETUP.md](docs/SETUP.md)** — Complete setup guide, installation, running each component, configuration reference, troubleshooting
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Technical deep-dive: system overview, data flow, component details, model variants, key patterns

## 🔗 References

- **Original Paper GitHub**: See docs/SETUP.md for conda environment setup (reference the paper's repository)
- **Project Report**: See `Latex_Report/CMP721-Report.pdf` for detailed methodology and results

## 📋 Project Information

- **Course**: CMP721 - Computational Photography
- **Framework**: PyTorch (research) → ONNX Runtime (production) → Mobile (Kotlin)
- **Supported Platforms**: Linux/Windows (server), Android 7.0+ (mobile)
- **Main Dependencies**: PyTorch, ONNX Runtime, FastAPI, Kotlin Compose

## ⚙️ Configuration

All configurations are **YAML-based** and centralized:
- `Benchmark/config/benchmark_config.yaml` — Inference device, tone-mapping, model selection
- `Benchmark/config/model_registry.yaml` — All 6 model variants with paths and specs (must sync with Host_Server)
- `Benchmark/config/format_config.yaml` — Image format specifications

For details, see **[docs/SETUP.md](docs/SETUP.md) → Configuration Reference**.

---

**For detailed information, visit:**
- **Setup & Operations**: [docs/SETUP.md](docs/SETUP.md)
- **Technical Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)