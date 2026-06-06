"""Validation module — verifies ROCm environment is working correctly."""

import subprocess
import json
from dataclasses import dataclass, field
from typing import Optional

from .gpu_detect import run_cmd


@dataclass
class ValidationResult:
    """Result of a validation check."""
    check: str
    passed: bool
    message: str
    details: Optional[str] = None
    fix_hint: Optional[str] = None


@dataclass
class ValidationReport:
    """Full validation report."""
    checks: list[ValidationResult] = field(default_factory=list)
    gpu_count: int = 0
    rocm_version: Optional[str] = None
    pytorch_version: Optional[str] = None
    overall_status: str = "unknown"

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if not c.passed)

    @property
    def success_rate(self) -> float:
        total = len(self.checks)
        return self.passed / total if total > 0 else 0


def validate_rocm_installed() -> ValidationResult:
    """Check if ROCm is installed."""
    rc, output = run_cmd("/opt/rocm/bin/rocm_agent_enumerator -t GPU")
    if rc == 0 and output.strip():
        devices = [d for d in output.strip().split("\n") if d.strip()]
        return ValidationResult(
            "rocm_installed", True,
            f"ROCm installed, {len(devices)} GPU(s) detected",
            details=output.strip()
        )
    return ValidationResult(
        "rocm_installed", False,
        "ROCm not found or no GPUs detected",
        fix_hint="Run: rocm-setup install"
    )


def validate_rocm_version() -> ValidationResult:
    """Check ROCm version."""
    rc, output = run_cmd("/opt/rocm/bin/rocm-smi --version 2>/dev/null")
    if rc == 0:
        version = output.strip().split("\n")[0]
        return ValidationResult(
            "rocm_version", True,
            f"ROCm version: {version}",
            details=version
        )

    # Alternative check
    rc, output = run_cmd("cat /opt/.info/version 2>/dev/null")
    if rc == 0:
        return ValidationResult(
            "rocm_version", True,
            f"ROCm version: {output.strip()}",
            details=output.strip()
        )
    return ValidationResult(
        "rocm_version", False,
        "Cannot determine ROCm version",
        fix_hint="Run: rocm-setup install"
    )


def validate_kernel_modules() -> ValidationResult:
    """Check if AMD GPU kernel modules are loaded."""
    rc, output = run_cmd("lsmod | grep -E 'amdgpu|kfd'")
    if rc == 0 and output.strip():
        modules = [line.split()[0] for line in output.strip().split("\n")]
        return ValidationResult(
            "kernel_modules", True,
            f"Kernel modules loaded: {', '.join(modules)}",
            details=output.strip()
        )
    return ValidationResult(
        "kernel_modules", False,
        "AMD GPU kernel modules not loaded",
        fix_hint="Run: modprobe amdgpu && modprobe kfd"
    )


def validate_device_files() -> ValidationResult:
    """Check if GPU device files exist."""
    rc, output = run_cmd("ls -la /dev/kfd /dev/dri/renderD* 2>/dev/null")
    if rc == 0 and output.strip():
        devices = output.strip().split("\n")
        return ValidationResult(
            "device_files", True,
            f"Device files found: {len(devices)}",
            details=output.strip()
        )
    return ValidationResult(
        "device_files", False,
        "GPU device files not found (/dev/kfd, /dev/dri/renderD*)",
        fix_hint="Check kernel modules and udev rules"
    )


def validate_rocm_smi() -> ValidationResult:
    """Check if rocm-smi works and shows GPUs."""
    rc, output = run_cmd("rocm-smi --showid --showtemp --showmeminfo vram --csv")
    if rc == 0 and output.strip():
        lines = output.strip().split("\n")
        gpu_count = max(0, len(lines) - 1)  # Subtract header
        return ValidationResult(
            "rocm_smi", True,
            f"rocm-smi working, {gpu_count} GPU(s)",
            details=output.strip()[:500]
        )
    return ValidationResult(
        "rocm_smi", False,
        "rocm-smi not working",
        fix_hint="Run: rocm-setup install"
    )


def validate_hip() -> ValidationResult:
    """Check if HIP runtime works."""
    rc, output = run_cmd("/opt/rocm/bin/hipconfig --version")
    if rc == 0:
        return ValidationResult(
            "hip_runtime", True,
            f"HIP version: {output.strip()}",
            details=output.strip()
        )
    return ValidationResult(
        "hip_runtime", False,
        "HIP runtime not found",
        fix_hint="Run: rocm-setup install"
    )


def validate_pytorch() -> ValidationResult:
    """Check if PyTorch with ROCm is available."""
    rc, output = run_cmd(
        'python3 -c "import torch; print(f\'{torch.__version__} '
        'CUDA:{torch.cuda.is_available()}\')"'
    )
    if rc == 0:
        parts = output.strip().split()
        version = parts[0] if parts else "unknown"
        cuda_avail = "True" in output
        if cuda_avail:
            return ValidationResult(
                "pytorch_rocm", True,
                f"PyTorch {version} with ROCm support",
                details=output.strip()
            )
        return ValidationResult(
            "pytorch_rocm", False,
            f"PyTorch {version} installed but CUDA not available",
            fix_hint="Install PyTorch with ROCm: pip install torch --index-url https://download.pytorch.org/whl/rocm6.2"
        )
    return ValidationResult(
        "pytorch_rocm", False,
        "PyTorch not installed",
        fix_hint="Run: rocm-setup pytorch"
    )


def validate_gpu_memory() -> ValidationResult:
    """Check GPU memory via PyTorch."""
    rc, output = run_cmd(
        'python3 -c "'
        "import torch; "
        "if torch.cuda.is_available(): "
        "  for i in range(torch.cuda.device_count()): "
        "    total = torch.cuda.get_device_properties(i).total_mem / 1024**3; "
        "    print(f'GPU {i}: {total:.1f} GB'); "
        "else: "
        "  print('No CUDA device')"
        '"'
    )
    if rc == 0 and "No CUDA" not in output:
        return ValidationResult(
            "gpu_memory", True,
            "GPU memory accessible",
            details=output.strip()
        )
    return ValidationResult(
        "gpu_memory", False,
        "Cannot access GPU memory",
        fix_hint="Check PyTorch ROCm installation"
    )


def validate_gpu_compute() -> ValidationResult:
    """Run a simple GPU compute test."""
    test_code = """
import torch
if torch.cuda.is_available():
    device = torch.device('cuda:0')
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)
    c = torch.matmul(a, b)
    print(f'Compute OK: {c.shape}, device={c.device}')
else:
    print('FAIL: No CUDA device')
"""
    rc, output = run_cmd(f'python3 -c "{test_code}"')
    if rc == 0 and "Compute OK" in output:
        return ValidationResult(
            "gpu_compute", True,
            "GPU compute test passed",
            details=output.strip()
        )
    return ValidationResult(
        "gpu_compute", False,
        "GPU compute test failed",
        fix_hint="Check PyTorch ROCm and GPU drivers"
    )


ALL_VALIDATORS = [
    validate_rocm_installed,
    validate_rocm_version,
    validate_kernel_modules,
    validate_device_files,
    validate_rocm_smi,
    validate_hip,
    validate_pytorch,
    validate_gpu_memory,
    validate_gpu_compute,
]


def run_all_validations() -> ValidationReport:
    """Run all validation checks and generate report."""
    report = ValidationReport()

    for validator in ALL_VALIDATORS:
        try:
            result = validator()
            report.checks.append(result)
        except Exception as e:
            report.checks.append(ValidationResult(
                validator.__name__, False,
                f"Check crashed: {str(e)}"
            ))

    # Determine overall status
    if report.failed == 0:
        report.overall_status = "PASS"
    elif report.passed >= 5:
        report.overall_status = "PARTIAL"
    else:
        report.overall_status = "FAIL"

    # Extract versions
    for check in report.checks:
        if check.check == "rocm_version" and check.passed and check.details:
            report.rocm_version = check.details
        if check.check == "pytorch_rocm" and check.passed and check.details:
            report.pytorch_version = check.details

    return report


def format_report(report: ValidationReport, verbose: bool = False) -> str:
    """Format validation report as readable text."""
    lines = []
    lines.append(f"=== ROCm Environment Validation ===")
    lines.append(f"Status: {report.overall_status}")
    lines.append(f"Passed: {report.passed}/{len(report.checks)}")
    lines.append("")

    for check in report.checks:
        icon = "PASS" if check.passed else "FAIL"
        lines.append(f"[{icon}] {check.check}: {check.message}")
        if not check.passed and check.fix_hint:
            lines.append(f"  Fix: {check.fix_hint}")
        if verbose and check.details:
            lines.append(f"  Details: {check.details[:200]}")
        lines.append("")

    return "\n".join(lines)
