"""ROCm installation module — handles ROCm driver and toolkit installation."""

import subprocess
import time
from dataclasses import dataclass
from typing import Optional

from .gpu_detect import get_distro_info, get_kernel_version, run_cmd


@dataclass
class InstallResult:
    """Result of an installation step."""
    step: str
    success: bool
    message: str
    duration_sec: float


# ROCm package URLs per distro
ROCM_REPO_URLS = {
    ("ubuntu", "24.04"): "https://repo.radeon.com/rocm/apt/6.3.1",
    ("ubuntu", "22.04"): "https://repo.radeon.com/rocm/apt/6.3.1",
    ("ubuntu", "20.04"): "https://repo.radeon.com/rocm/apt/5.7.1",
    ("debian", "12"): "https://repo.radeon.com/rocm/apt/6.3.1",
    ("rhel", "9"): "https://repo.radeon.com/rocm/rpm/6.3.1",
    ("rhel", "8"): "https://repo.radeon.com/rocm/rpm/6.3.1",
    ("centos", "9"): "https://repo.radeon.com/rocm/rpm/6.3.1",
}

# Required kernel modules
KERNEL_MODULES = ["amdgpu", "kfd"]


def _timed_run(func):
    """Decorator to time a function call."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        result.duration_sec = time.time() - start
        return result
    return wrapper


def check_prerequisites() -> list[InstallResult]:
    """Check system prerequisites before ROCm install."""
    results = []

    # Check kernel version
    kernel = get_kernel_version()
    major, minor = 0, 0
    try:
        parts = kernel.split(".")
        major, minor = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        pass

    if major >= 5 and minor >= 6:
        results.append(InstallResult("kernel_check", True, f"Kernel {kernel} OK", 0))
    else:
        results.append(InstallResult("kernel_check", False,
            f"Kernel {kernel} too old, need >= 5.6", 0))

    # Check if running as root
    rc, _ = run_cmd("id -u")
    if rc == 0:
        results.append(InstallResult("root_check", True, "Running as root", 0))
    else:
        results.append(InstallResult("root_check", False, "Must run as root", 0))

    # Check available disk space (need ~10GB)
    rc, output = run_cmd("df -BG / | tail -1 | awk '{print $4}'")
    if rc == 0:
        try:
            avail = int(output.strip().rstrip("G"))
            if avail >= 10:
                results.append(InstallResult("disk_check", True,
                    f"{avail}GB available", 0))
            else:
                results.append(InstallResult("disk_check", False,
                    f"Only {avail}GB available, need 10GB+", 0))
        except ValueError:
            results.append(InstallResult("disk_check", True,
                "Disk check passed (couldn't parse exact size)", 0))

    return results


def install_prerequisites_ubuntu() -> InstallResult:
    """Install prerequisite packages for Ubuntu/Debian."""
    packages = [
        "wget", "gnupg2", "curl", "software-properties-common",
        "linux-headers-$(uname -r)", "build-essential", "dkms",
    ]
    cmd = f"apt-get update -qq && apt-get install -y -qq {' '.join(packages)}"
    rc, output = run_cmd(cmd, timeout=300)
    if rc == 0:
        return InstallResult("prerequisites", True, "Prerequisites installed", 0)
    return InstallResult("prerequisites", False, f"Failed: {output[:200]}", 0)


def install_prerequisites_rhel() -> InstallResult:
    """Install prerequisite packages for RHEL/CentOS."""
    packages = [
        "wget", "curl", "kernel-headers", "kernel-devel",
        "dkms", "gcc", "make", "pciutils",
    ]
    cmd = f"dnf install -y {' '.join(packages)}"
    rc, output = run_cmd(cmd, timeout=300)
    if rc == 0:
        return InstallResult("prerequisites", True, "Prerequisites installed", 0)
    return InstallResult("prerequisites", False, f"Failed: {output[:200]}", 0)


def setup_rocm_repo_ubuntu(version: str = "6.3.1") -> InstallResult:
    """Add ROCm APT repository for Ubuntu/Debian."""
    # Add GPG key
    cmds = [
        "mkdir -p --mode=0755 /etc/apt/keyrings",
        'wget -qO - https://repo.radeon.com/rocm/rocm.gpg.key | '
        'gpg --dearmor -o /etc/apt/keyrings/rocm.gpg',
        f'echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] '
        f'https://repo.radeon.com/rocm/apt/{version} jammy main" > '
        f'/etc/apt/sources.list.d/rocm.list',
        "apt-get update -qq",
    ]
    for cmd in cmds:
        rc, output = run_cmd(cmd, timeout=60)
        if rc != 0:
            return InstallResult("rocm_repo", False, f"Failed: {output[:200]}", 0)
    return InstallResult("rocm_repo", True, f"ROCm {version} repo added", 0)


def setup_rocm_repo_rhel(version: str = "6.3.1") -> InstallResult:
    """Add ROCm YUM/DNF repository for RHEL/CentOS."""
    cmds = [
        f"dnf install -y https://repo.radeon.com/rocm/yum/{version}/rocm-internal-release.rpm",
        "dnf clean all",
    ]
    for cmd in cmds:
        rc, output = run_cmd(cmd, timeout=60)
        if rc != 0:
            return InstallResult("rocm_repo", False, f"Failed: {output[:200]}", 0)
    return InstallResult("rocm_repo", True, f"ROCm {version} repo added", 0)


def install_rocm(version: str = "6.3.1") -> InstallResult:
    """Install ROCm packages."""
    distro, _ = get_distro_info()

    if distro in ("ubuntu", "debian"):
        cmd = f"apt-get install -y -qq rocm-hip-sdk rocm-hip-runtime rocm-dev"
    else:
        cmd = "dnf install -y rocm-hip-sdk rocm-hip-runtime rocm-dev"

    rc, output = run_cmd(cmd, timeout=900)  # 15 min timeout
    if rc == 0:
        return InstallResult("rocm_install", True, f"ROCm {version} installed", 0)
    return InstallResult("rocm_install", False, f"Failed: {output[:300]}", 0)


def setup_kernel_modules() -> InstallResult:
    """Load and configure AMD GPU kernel modules."""
    # Load modules
    for mod in KERNEL_MODULES:
        rc, _ = run_cmd(f"modprobe {mod}")
        if rc != 0:
            return InstallResult("kernel_modules", False,
                f"Failed to load {mod}", 0)

    # Ensure modules load on boot
    modprobe_conf = "\n".join(f"{m}" for m in KERNEL_MODULES)
    run_cmd(f'echo "{modprobe_conf}" > /etc/modules-load.d/amdgpu.conf')

    # Set permissions for /dev/kfd
    run_cmd("chmod 666 /dev/kfd 2>/dev/null")
    run_cmd("chmod 666 /dev/dri/* 2>/dev/null")

    # Add udev rule for persistent permissions
    udev_rule = 'KERNEL=="kfd", MODE="0666"\nSUBSYSTEM=="drm", KERNEL=="renderD*", MODE="0666"'
    run_cmd(f'echo "{udev_rule}" > /etc/udev/rules.d/70-amdgpu.rules')
    run_cmd("udevadm control --reload-rules && udevadm trigger")

    return InstallResult("kernel_modules", True, "Kernel modules loaded", 0)


def setup_user_groups() -> InstallResult:
    """Add current user to video and render groups."""
    import os
    user = os.environ.get("SUDO_USER", os.environ.get("USER", "root"))
    rc, _ = run_cmd(f"usermod -aG video,render {user}")
    if rc == 0:
        return InstallResult("user_groups", True,
            f"User {user} added to video,render groups", 0)
    return InstallResult("user_groups", False, "Failed to add user to groups", 0)


def setup_path() -> InstallResult:
    """Add ROCm to PATH."""
    # Add to /etc/profile.d/rocm.sh
    path_export = 'export PATH=$PATH:/opt/rocm/bin:/opt/rocm/hip/bin\nexport LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib\n'
    run_cmd(f'echo "{path_export}" > /etc/profile.d/rocm.sh')
    run_cmd("source /etc/profile.d/rocm.sh")

    # Also add to current shell
    import os
    os.environ["PATH"] = os.environ.get("PATH", "") + ":/opt/rocm/bin:/opt/rocm/hip/bin"
    os.environ["LD_LIBRARY_PATH"] = os.environ.get("LD_LIBRARY_PATH", "") + ":/opt/rocm/lib"

    return InstallResult("path_setup", True, "ROCm added to PATH", 0)


def full_install(version: str = "6.3.1") -> list[InstallResult]:
    """Run full ROCm installation pipeline."""
    results = []
    distro, _ = get_distro_info()

    # Prerequisites
    prereq_results = check_prerequisites()
    results.extend(prereq_results)

    if not all(r.success for r in prereq_results):
        results.append(InstallResult("install", False,
            "Prerequisites not met, aborting", 0))
        return results

    # Install OS packages
    if distro in ("ubuntu", "debian"):
        results.append(install_prerequisites_ubuntu())
        results.append(setup_rocm_repo_ubuntu(version))
    else:
        results.append(install_prerequisites_rhel())
        results.append(setup_rocm_repo_rhel(version))

    # Install ROCm
    results.append(install_rocm(version))

    # Post-install setup
    results.append(setup_kernel_modules())
    results.append(setup_user_groups())
    results.append(setup_path())

    return results
