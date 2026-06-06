# ROCm Setup Automator

One-command AMD GPU environment setup for AI/ML workloads.

**Live Site**: https://daffafirmansyah508-boop.github.io/rocm-setup-automator/

Automatically detects your AMD GPU, installs ROCm drivers, configures Docker with GPU support, and sets up PyTorch — all in a single command.

## Why?

Setting up ROCm on AMD GPUs is notoriously painful. Different distros need different steps, kernel modules need manual loading, Docker needs special runtime configuration, and PyTorch needs the right ROCm version. This tool does it all.

## Quick Start

```bash
# Clone and install
git clone https://github.com/daffafirmansyah508-boop/rocm-setup-automator.git
cd rocm-setup-automator
pip install -e .

# Full setup (detect → install → docker → pytorch → validate)
sudo rocm-setup full

# Or step by step
sudo rocm-setup detect      # See what GPUs you have
sudo rocm-setup install     # Install ROCm
sudo rocm-setup docker      # Setup Docker with GPU support
sudo rocm-setup pytorch     # Install PyTorch with ROCm
sudo rocm-setup validate    # Verify everything works
```

## Commands

| Command | Description |
|---------|-------------|
| `rocm-setup detect` | Detect AMD GPUs and system info |
| `rocm-setup install` | Install ROCm drivers and toolkit |
| `rocm-setup docker` | Configure Docker with ROCm GPU runtime |
| `rocm-setup pytorch` | Install PyTorch with ROCm support |
| `rocm-setup validate` | Validate the entire ROCm environment |
| `rocm-setup info` | Show cloud provider and instance info |
| `rocm-setup full` | Run complete setup pipeline |

### Options

```bash
# Install specific ROCm version
sudo rocm-setup install -v 5.7

# Install PyTorch nightly
rocm-setup pytorch --nightly

# Validate with verbose output
rocm-setup validate -v

# Output as JSON
rocm-setup detect --json
```

## Supported Hardware

### AMD GPUs
- **Data Center**: MI300X, MI300A, MI250X, MI250, MI210, MI100, MI50/MI60
- **Consumer**: RX 7900 XTX, RX 7900 XT, RX 7900 GRE, RX 7600
- **Previous Gen**: RX 6900 XT, RX 6800 XT, RX 6800, RX 6700 XT

### Cloud Providers
- DigitalOcean (GPU Droplets with MI300X)
- AWS (EC2 P4d/P5 instances)
- GCP (A2/A3 instances)
- Lambda Labs
- Vast.ai
- RunPod
- Oracle Cloud
- Hetzner

### Operating Systems
- Ubuntu 24.04, 22.04, 20.04
- Debian 12
- RHEL 9, 8
- CentOS 9

## What It Does

### 1. GPU Detection
- Detects AMD GPUs via `lspci`, `rocm-smi`, `amd-smi`, `lshw`
- Identifies GPU architecture (gfx90a, gfx942, gfx1100, etc.)
- Recommends ROCm version based on GPU model

### 2. ROCm Installation
- Adds official AMD ROCm repository
- Installs ROCm HIP SDK, runtime, and dev tools
- Configures kernel modules (`amdgpu`, `kfd`)
- Sets up device permissions and udev rules
- Adds user to `video` and `render` groups

### 3. Docker Setup
- Installs Docker (if not present)
- Configures ROCm GPU runtime for Docker
- Sets up device passthrough (`/dev/kfd`, `/dev/dri`)
- Tests with `rocm/rocm-terminal` and `rocm/pytorch` images

### 4. PyTorch Setup
- Installs PyTorch with ROCm support (auto-selects best version)
- Installs torchvision and torchaudio
- Installs common ML packages (transformers, datasets, accelerate, etc.)
- Verifies GPU access and compute capability

### 5. Validation
- Checks ROCm installation and version
- Verifies kernel modules loaded
- Tests HIP runtime
- Tests PyTorch GPU access
- Runs compute test (matrix multiplication)
- Generates detailed report with fix hints

## Cloud Provider Notes

### DigitalOcean GPU Droplets
```bash
# On a DigitalOcean GPU Droplet with MI300X
sudo rocm-setup full
# Cost: ~$1.99/hr for 1x MI300X 192GB
```

### Vast.ai
```bash
# Search for MI300X templates
sudo rocm-setup detect
sudo rocm-setup install
```

### Manual Install (any cloud)
```bash
# Just run the full setup
sudo rocm-setup full
```

## Requirements

- Linux (x86_64)
- Root access (or sudo)
- Internet connection
- AMD GPU (for GPU-specific setup)
- 10GB+ free disk space

## Contributing

Contributions welcome! Please open an issue or PR.

## License

MIT
