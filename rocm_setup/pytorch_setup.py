"""PyTorch ROCm setup module — installs PyTorch with AMD GPU support."""

import subprocess
import re
from dataclasses import dataclass
from typing import Optional

from .gpu_detect import run_cmd


@dataclass
class PyTorchSetupResult:
    step: str
    success: bool
    message: str
    version: Optional[str] = None


# PyTorch ROCm wheel index URLs
PYTORCH_ROCM_INDEX = {
    "6.2": "https://download.pytorch.org/whl/rocm6.2",
    "6.1": "https://download.pytorch.org/whl/rocm6.1",
    "5.7": "https://download.pytorch.org/whl/rocm5.7",
    "nightly": "https://download.pytorch.org/whl/nightly/rocm6.2",
}


def get_rocm_version() -> Optional[str]:
    """Get installed ROCm version."""
    rc, output = run_cmd("/opt/rocm/bin/rocm-smi --version 2>/dev/null")
    if rc == 0:
        match = re.search(r"(\d+\.\d+\.\d+)", output)
        if match:
            return match.group(1)

    rc, output = run_cmd("cat /opt/.info/version 2>/dev/null")
    if rc == 0:
        return output.strip()

    return None


def get_best_pytorch_index(rocm_version: str) -> str:
    """Find best PyTorch wheel index for installed ROCm version."""
    major_minor = ".".join(rocm_version.split(".")[:2])

    # Direct match
    if major_minor in PYTORCH_ROCM_INDEX:
        return PYTORCH_ROCM_INDEX[major_minor]

    # Find closest lower version
    available = sorted(PYTORCH_ROCM_INDEX.keys(), key=lambda v: [int(x) for x in v.split(".")])
    for ver in reversed(available):
        if ver <= major_minor:
            return PYTORCH_ROCM_INDEX[ver]

    # Default to latest
    return PYTORCH_ROCM_INDEX["6.2"]


def install_pytorch_rocm(rocm_version: Optional[str] = None,
                          nightly: bool = False) -> PyTorchSetupResult:
    """Install PyTorch with ROCm support."""
    if rocm_version is None:
        rocm_version = get_rocm_version()
        if rocm_version is None:
            return PyTorchSetupResult(
                "pytorch_install", False,
                "Cannot determine ROCm version. Install ROCm first."
            )

    if nightly:
        index_url = PYTORCH_ROCM_INDEX["nightly"]
        pkg = "torch --pre"
    else:
        index_url = get_best_pytorch_index(rocm_version)
        pkg = "torch"

    # Install PyTorch
    cmd = (
        f"pip3 install {pkg} "
        f"--index-url {index_url} "
        f"--extra-index-url https://pypi.org/simple/ "
        f"-U"
    )
    rc, output = run_cmd(cmd, timeout=600)
    if rc != 0:
        return PyTorchSetupResult(
            "pytorch_install", False,
            f"Installation failed: {output[:300]}"
        )

    # Verify installation
    rc, output = run_cmd(
        'python3 -c "import torch; print(torch.__version__)"'
    )
    if rc == 0:
        return PyTorchSetupResult(
            "pytorch_install", True,
            f"PyTorch {output.strip()} installed with ROCm support",
            version=output.strip()
        )
    return PyTorchSetupResult(
        "pytorch_install", False,
        "PyTorch installed but import failed"
    )


def install_torchvision(rocm_version: Optional[str] = None) -> PyTorchSetupResult:
    """Install torchvision with ROCm support."""
    if rocm_version is None:
        rocm_version = get_rocm_version()

    index_url = get_best_pytorch_index(rocm_version) if rocm_version else PYTORCH_ROCM_INDEX["6.2"]

    cmd = (
        f"pip3 install torchvision "
        f"--index-url {index_url} "
        f"--extra-index-url https://pypi.org/simple/"
    )
    rc, output = run_cmd(cmd, timeout=300)
    if rc == 0:
        return PyTorchSetupResult("torchvision_install", True, "torchvision installed")
    return PyTorchSetupResult("torchvision_install", False, f"Failed: {output[:200]}")


def install_torchaudio(rocm_version: Optional[str] = None) -> PyTorchSetupResult:
    """Install torchaudio with ROCm support."""
    if rocm_version is None:
        rocm_version = get_rocm_version()

    index_url = get_best_pytorch_index(rocm_version) if rocm_version else PYTORCH_ROCM_INDEX["6.2"]

    cmd = (
        f"pip3 install torchaudio "
        f"--index-url {index_url} "
        f"--extra-index-url https://pypi.org/simple/"
    )
    rc, output = run_cmd(cmd, timeout=300)
    if rc == 0:
        return PyTorchSetupResult("torchaudio_install", True, "torchaudio installed")
    return PyTorchSetupResult("torchaudio_install", False, f"Failed: {output[:200]}")


def verify_pytorch_gpu() -> PyTorchSetupResult:
    """Verify PyTorch can access AMD GPU."""
    test_code = """
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'    Memory: {props.total_mem / 1024**3:.1f} GB')
        print(f'    Compute: {props.major}.{props.minor}')

    # Quick compute test
    device = torch.device('cuda:0')
    a = torch.randn(100, 100, device=device)
    b = torch.randn(100, 100, device=device)
    c = torch.matmul(a, b)
    print(f'Compute test: OK (result shape: {c.shape})')
else:
    print('No CUDA device available')
"""
    rc, output = run_cmd(f'python3 -c "{test_code}"')
    if rc == 0 and "CUDA available: True" in output:
        return PyTorchSetupResult("pytorch_verify", True,
            "PyTorch ROCm working correctly", version=output.strip()[:100])
    return PyTorchSetupResult("pytorch_verify", False,
        f"Verification failed: {output[:300]}")


def install_common_ml_packages() -> list[PyTorchSetupResult]:
    """Install common ML packages that work with ROCm."""
    results = []

    packages = [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("scikit-learn", "scikit-learn"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("bitsandbytes", "bitsandbytes"),
        ("wandb", "wandb"),
        ("tqdm", "tqdm"),
    ]

    for name, pip_name in packages:
        rc, output = run_cmd(f"pip3 install {pip_name} -q", timeout=120)
        if rc == 0:
            results.append(PyTorchSetupResult(f"install_{name}", True, f"{name} installed"))
        else:
            results.append(PyTorchSetupResult(f"install_{name}", False,
                f"{name} failed: {output[:100]}"))

    return results


def full_pytorch_setup(rocm_version: Optional[str] = None,
                        nightly: bool = False) -> list[PyTorchSetupResult]:
    """Run full PyTorch ROCm setup pipeline."""
    results = []

    results.append(install_pytorch_rocm(rocm_version, nightly))
    results.append(verify_pytorch_gpu())
    results.extend(install_common_ml_packages())

    return results
