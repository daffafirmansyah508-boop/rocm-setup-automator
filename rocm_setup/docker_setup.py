"""Docker setup module — configures Docker with ROCm GPU support."""

import subprocess
import time
from dataclasses import dataclass
from typing import Optional

from .gpu_detect import run_cmd, get_docker_version


@dataclass
class DockerSetupResult:
    step: str
    success: bool
    message: str


def install_docker() -> DockerSetupResult:
    """Install Docker using official convenience script."""
    rc, _ = run_cmd("docker --version")
    if rc == 0:
        return DockerSetupResult("docker_install", True, "Docker already installed")

    # Install via convenience script
    cmds = [
        "curl -fsSL https://get.docker.com -o /tmp/get-docker.sh",
        "sh /tmp/get-docker.sh",
        "systemctl enable docker",
        "systemctl start docker",
    ]
    for cmd in cmds:
        rc, output = run_cmd(cmd, timeout=300)
        if rc != 0:
            return DockerSetupResult("docker_install", False,
                f"Docker install failed: {output[:200]}")

    return DockerSetupResult("docker_install", True, "Docker installed")


def install_docker_compose() -> DockerSetupResult:
    """Install Docker Compose plugin."""
    rc, _ = run_cmd("docker compose version")
    if rc == 0:
        return DockerSetupResult("compose_install", True,
            "Docker Compose already installed")

    rc, output = run_cmd(
        "apt-get install -y -qq docker-compose-plugin 2>/dev/null || "
        "dnf install -y docker-compose-plugin 2>/dev/null",
        timeout=120
    )
    if rc == 0:
        return DockerSetupResult("compose_install", True,
            "Docker Compose installed")
    return DockerSetupResult("compose_install", False,
        f"Failed: {output[:200]}")


def setup_rocm_docker_runtime() -> DockerSetupResult:
    """Configure Docker to use ROCm GPU runtime."""
    import json

    # Check if Docker daemon config exists
    daemon_json_path = "/etc/docker/daemon.json"
    try:
        with open(daemon_json_path) as f:
            config = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        config = {}

    # Add ROCm runtime configuration
    if "runtimes" not in config:
        config["runtimes"] = {}

    config["runtimes"]["rocm"] = {
        "path": "/usr/bin/runc",
        "runtimeArgs": []
    }

    # Write config
    try:
        with open(daemon_json_path, "w") as f:
            json.dump(config, f, indent=2)
    except PermissionError:
        return DockerSetupResult("rocm_runtime", False,
            "Permission denied writing daemon.json")

    # Restart Docker
    rc, output = run_cmd("systemctl restart docker")
    if rc != 0:
        return DockerSetupResult("rocm_runtime", False,
            f"Docker restart failed: {output[:200]}")

    return DockerSetupResult("rocm_runtime", True,
        "ROCm Docker runtime configured")


def setup_docker_group() -> DockerSetupResult:
    """Add current user to docker group."""
    import os
    user = os.environ.get("SUDO_USER", os.environ.get("USER", "root"))
    rc, _ = run_cmd(f"usermod -aG docker {user}")
    if rc == 0:
        return DockerSetupResult("docker_group", True,
            f"User {user} added to docker group")
    return DockerSetupResult("docker_group", False,
        "Failed to add user to docker group")


def test_rocm_docker() -> DockerSetupResult:
    """Test ROCm Docker by running a simple HIP test."""
    cmd = (
        "docker run --rm --device=/dev/kfd --device=/dev/dri "
        "--group-add video "
        "rocm/rocm-terminal "
        "hipconfig --version"
    )
    rc, output = run_cmd(cmd, timeout=120)
    if rc == 0:
        version = output.strip()
        return DockerSetupResult("docker_test", True,
            f"ROCm Docker works! Version: {version}")
    return DockerSetupResult("docker_test", False,
        f"ROCm Docker test failed: {output[:200]}")


def test_pytorch_docker() -> DockerSetupResult:
    """Test PyTorch ROCm in Docker."""
    cmd = (
        "docker run --rm --device=/dev/kfd --device=/dev/dri "
        "--group-add video "
        "rocm/pytorch:latest "
        "python3 -c \"import torch; print(f'PyTorch {torch.__version__}, "
        "CUDA available: {torch.cuda.is_available()}, "
        "Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\\"N/A\\\"}')\""
    )
    rc, output = run_cmd(cmd, timeout=300)
    if rc == 0:
        return DockerSetupResult("pytorch_test", True,
            f"PyTorch ROCm works! {output.strip()}")
    return DockerSetupResult("pytorch_test", False,
        f"PyTorch test failed: {output[:200]}")


def full_docker_setup() -> list[DockerSetupResult]:
    """Run full Docker + ROCm setup pipeline."""
    results = []

    results.append(install_docker())
    results.append(install_docker_compose())
    results.append(setup_rocm_docker_runtime())
    results.append(setup_docker_group())

    return results


def full_docker_test() -> list[DockerSetupResult]:
    """Run full Docker + ROCm test suite."""
    results = []
    results.append(test_rocm_docker())
    results.append(test_pytorch_docker())
    return results
