"""GPU detection module — identifies AMD GPUs and recommends ROCm version."""

import subprocess
import json
import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUInfo:
    """Detected GPU information."""
    index: int
    name: str
    vendor: str
    pci_id: str
    vram_mb: int
    driver: str
    rocm_compatible: bool
    recommended_rocm: Optional[str]
    arch: Optional[str]


# AMD GPU architecture mapping (PCI ID prefix → arch)
AMD_ARCH_MAP = {
    "0x74a": ("gfx942", "MI300X", "6.2+"),
    "0x74b": ("gfx942", "MI300A", "6.2+"),
    "0x740": ("gfx940", "MI300", "6.0+"),
    "0x738": ("gfx90a", "MI250X", "5.5+"),
    "0x739": ("gfx90a", "MI250", "5.5+"),
    "0x74c": ("gfx90a", "MI210", "5.5+"),
    "0x73a": ("gfx908", "MI100", "4.5+"),
    "0x73b": ("gfx906", "MI50/MI60", "3.5+"),
    "0x744": ("gfx1103", "Radeon 780M", "6.0+"),
    "0x748": ("gfx1100", "RX 7900 XTX", "5.7+"),
    "0x749": ("gfx1100", "RX 7900 XT", "5.7+"),
    "0x74a": ("gfx1100", "RX 7900 GRE", "5.7+"),
    "0x73f": ("gfx1030", "RX 6900 XT", "5.0+"),
    "0x73c": ("gfx1030", "RX 6800 XT", "5.0+"),
    "0x73d": ("gfx1030", "RX 6800", "5.0+"),
    "0x73e": ("gfx1030", "RX 6700 XT", "5.0+"),
    "0x742": ("gfx1036", "RX 7600", "5.7+"),
}

# Latest stable ROCm versions per distro
LATEST_ROCM = {
    "ubuntu-24.04": "6.3.1",
    "ubuntu-22.04": "6.3.1",
    "ubuntu-20.04": "5.7.1",
    "debian-12": "6.3.1",
    "rhel-9": "6.3.1",
    "rhel-8": "6.3.1",
    "centos-9": "6.3.1",
}


def run_cmd(cmd: str, timeout: int = 30) -> tuple[int, str]:
    """Run shell command, return (exit_code, output)."""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout
        )
        return result.returncode, result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return -1, "timeout"
    except Exception as e:
        return -1, str(e)


def detect_via_lspci() -> list[GPUInfo]:
    """Detect GPUs via lspci."""
    rc, output = run_cmd("lspci -nn | grep -iE 'VGA|Display|3D'")
    if rc != 0:
        return []

    gpus = []
    for i, line in enumerate(output.strip().split("\n")):
        if not line.strip():
            continue

        # Parse: 00:02.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Device [1002:74a1] (rev c8)
        pci_match = re.search(r"(\d{2}:\d{2}\.\d)", line)
        vendor_match = re.search(r"\[(\w+):(\w+)\]", line)
        name_match = re.search(r"]\s*(.+?)(?:\s*\[|$)", line)

        pci_id = pci_match.group(1) if pci_match else "unknown"
        vendor = "AMD" if "AMD" in line or "ATI" in line else "NVIDIA" if "NVIDIA" in line else "Other"
        device_id = vendor_match.group(2) if vendor_match else ""
        name = name_match.group(1).strip() if name_match else "Unknown GPU"

        # Check if AMD and find architecture
        rocm_compatible = vendor == "AMD"
        arch = None
        recommended_rocm = None

        if rocm_compatible and device_id:
            for prefix, (gfx, gpu_name, rocm_ver) in AMD_ARCH_MAP.items():
                if device_id.lower().startswith(prefix.lower()):
                    arch = gfx
                    recommended_rocm = rocm_ver
                    name = gpu_name
                    break

        gpus.append(GPUInfo(
            index=i,
            name=name,
            vendor=vendor,
            pci_id=pci_id,
            vram_mb=0,  # Will be filled by other methods
            driver="unknown",
            rocm_compatible=rocm_compatible,
            recommended_rocm=recommended_rocm,
            arch=arch,
        ))

    return gpus


def detect_via_rocm_smi() -> list[GPUInfo]:
    """Detect GPUs via rocm-smi (if ROCm already installed)."""
    rc, output = run_cmd("rocm-smi --showproductname --showmeminfo vram --showvbios --json")
    if rc != 0:
        return []

    try:
        data = json.loads(output)
        gpus = []
        for i, (gpu_id, info) in enumerate(data.items()):
            if not gpu_id.startswith("card"):
                continue
            name = info.get("Card series", info.get("Card model", "Unknown"))
            vram = int(info.get("VRAM Total Memory (B)", 0)) // (1024 * 1024)
            gpus.append(GPUInfo(
                index=i,
                name=name,
                vendor="AMD",
                pci_id="",
                vram_mb=vram,
                driver="rocm",
                rocm_compatible=True,
                recommended_rocm=None,
                arch=None,
            ))
        return gpus
    except (json.JSONDecodeError, KeyError):
        return []


def detect_via_amdsmi() -> list[GPUInfo]:
    """Detect GPUs via amd-smi (newer ROCm tool)."""
    rc, output = run_cmd("amd-smi list --json")
    if rc != 0:
        return []

    try:
        data = json.loads(output)
        gpus = []
        for i, device in enumerate(data if isinstance(data, list) else data.get("devices", [])):
            name = device.get("name", device.get("market_name", "Unknown"))
            vram = int(device.get("vram_total", device.get("memory_total", 0))) // (1024 * 1024)
            gpus.append(GPUInfo(
                index=i,
                name=name,
                vendor="AMD",
                pci_id="",
                vram_mb=vram,
                driver="amdgpu",
                rocm_compatible=True,
                recommended_rocm=None,
                arch=None,
            ))
        return gpus
    except (json.JSONDecodeError, KeyError):
        return []


def detect_via_lshw() -> list[GPUInfo]:
    """Detect GPUs via lshw (fallback)."""
    rc, output = run_cmd("lshw -C display -json 2>/dev/null")
    if rc != 0:
        return []

    try:
        data = json.loads(output)
        if isinstance(data, dict):
            data = [data]
        gpus = []
        for i, device in enumerate(data):
            product = device.get("product", "Unknown")
            vendor = device.get("vendor", "Unknown")
            bus = device.get("businfo", "")
            mem = device.get("size", 0)
            if isinstance(mem, str):
                mem = 0

            is_amd = "AMD" in vendor or "ATI" in vendor or "Advanced Micro" in vendor
            gpus.append(GPUInfo(
                index=i,
                name=product,
                vendor="AMD" if is_amd else vendor,
                pci_id=bus,
                vram_mb=mem // (1024 * 1024) if mem else 0,
                driver="unknown",
                rocm_compatible=is_amd,
                recommended_rocm=None,
                arch=None,
            ))
        return gpus
    except (json.JSONDecodeError, KeyError):
        return []


def detect_gpus() -> list[GPUInfo]:
    """Detect all AMD GPUs. Tries multiple methods, returns best result."""
    # Try rocm-smi first (most info if ROCm installed)
    gpus = detect_via_rocm_smi()
    if gpus:
        return gpus

    # Try amd-smi
    gpus = detect_via_amdsmi()
    if gpus:
        return gpus

    # Try lspci (works without ROCm)
    gpus = detect_via_lspci()
    if gpus:
        return gpus

    # Fallback to lshw
    return detect_via_lshw()


def get_distro_info() -> tuple[str, str]:
    """Detect Linux distribution. Returns (name, version)."""
    try:
        with open("/etc/os-release") as f:
            info = dict(line.strip().split("=", 1) for line in f if "=" in line)
            name = info.get("ID", "unknown").strip('"')
            version = info.get("VERSION_ID", "unknown").strip('"')
            return name, version
    except FileNotFoundError:
        return "unknown", "unknown"


def get_kernel_version() -> str:
    """Get kernel version."""
    rc, output = run_cmd("uname -r")
    return output.strip() if rc == 0 else "unknown"


def get_docker_version() -> Optional[str]:
    """Get Docker version if installed."""
    rc, output = run_cmd("docker --version")
    if rc == 0:
        match = re.search(r"(\d+\.\d+\.\d+)", output)
        return match.group(1) if match else "installed"
    return None


def recommend_rocm_version(gpus: list[GPUInfo], distro: str, version: str) -> str:
    """Recommend ROCm version based on GPU and distro."""
    distro_key = f"{distro}-{version}"

    # Get minimum ROCm version from GPU requirements
    min_rocm = "0.0"
    for gpu in gpus:
        if gpu.recommended_rocm:
            ver = gpu.recommended_rocm.rstrip("+")
            if ver > min_rocm:
                min_rocm = ver

    # Get latest available for distro
    latest = LATEST_ROCM.get(distro_key, "6.3.1")

    # Return the higher of minimum required and latest
    if min_rocm > latest:
        return min_rocm
    return latest


def full_report() -> dict:
    """Generate full GPU and system detection report."""
    gpus = detect_gpus()
    distro, version = get_distro_info()
    kernel = get_kernel_version()
    docker = get_docker_version()
    rocm_ver = recommend_rocm_version(gpus, distro, version) if gpus else None

    return {
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "vendor": g.vendor,
                "pci_id": g.pci_id,
                "vram_mb": g.vram_mb,
                "driver": g.driver,
                "rocm_compatible": g.rocm_compatible,
                "recommended_rocm": g.recommended_rocm,
                "arch": g.arch,
            }
            for g in gpus
        ],
        "distro": distro,
        "distro_version": version,
        "kernel": kernel,
        "docker_version": docker,
        "recommended_rocm": rocm_ver,
        "amd_gpu_count": sum(1 for g in gpus if g.rocm_compatible),
        "total_gpu_count": len(gpus),
    }
