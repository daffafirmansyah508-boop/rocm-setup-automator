"""Cloud provider detection — identifies hosting environment and GPU availability."""

import subprocess
import json
import re
from dataclasses import dataclass
from typing import Optional

from .gpu_detect import run_cmd


@dataclass
class CloudInfo:
    """Detected cloud provider information."""
    provider: str
    instance_type: Optional[str]
    gpu_type: Optional[str]
    gpu_count: int
    region: Optional[str]
    hourly_cost: Optional[float]
    notes: Optional[str]


# Known GPU instance types and their specs
GPU_INSTANCES = {
    # DigitalOcean
    "g1-v120-16": {"provider": "digitalocean", "gpu": "MI300X 192GB", "gpus": 1, "cost": 1.99},
    "gd-2v10-16": {"provider": "digitalocean", "gpu": "MI300X 192GB", "gpus": 2, "cost": 3.98},
    "gd-4v10-32": {"provider": "digitalocean", "gpu": "MI300X 192GB", "gpus": 4, "cost": 7.96},

    # AWS
    "p4d.24xlarge": {"provider": "aws", "gpu": "A100 40GB", "gpus": 8, "cost": 32.77},
    "p5.48xlarge": {"provider": "aws", "gpu": "H100 80GB", "gpus": 8, "cost": 98.32},
    "g5.xlarge": {"provider": "aws", "gpu": "A10G 24GB", "gpus": 1, "cost": 1.01},

    # GCP
    "a2-highgpu-1g": {"provider": "gcp", "gpu": "A100 40GB", "gpus": 1, "cost": 3.67},
    "a3-highgpu-8g": {"provider": "gcp", "gpu": "H100 80GB", "gpus": 8, "cost": 89.57},

    # Lambda Labs
    "gpu_1x_a100_sxm4": {"provider": "lambda", "gpu": "A100 80GB", "gpus": 1, "cost": 1.10},
    "gpu_8x_a100_80gb_sxm4": {"provider": "lambda", "gpu": "A100 80GB", "gpus": 8, "cost": 8.80},
    "gpu_1x_h100_sxm5": {"provider": "lambda", "gpu": "H100 80GB", "gpus": 1, "cost": 2.49},

    # Vast.ai (approximate)
    "vast_a100": {"provider": "vast", "gpu": "A100 80GB", "gpus": 1, "cost": 1.20},
    "vast_h100": {"provider": "vast", "gpu": "H100 80GB", "gpus": 1, "cost": 3.50},

    # RunPod
    "runpod_a100": {"provider": "runpod", "gpu": "A100 80GB", "gpus": 1, "cost": 1.64},
    "runpod_h100": {"provider": "runpod", "gpu": "H100 80GB", "gpus": 1, "cost": 3.89},

    # Oracle Cloud
    "VM.Standard.A1.Flex": {"provider": "oracle", "gpu": "None (ARM)", "gpus": 0, "cost": 0.0},
}


def detect_cloud_provider() -> CloudInfo:
    """Detect which cloud provider this instance is running on."""
    # Check DigitalOcean
    rc, output = run_cmd("curl -s --max-time 5 http://169.254.169.254/metadata/v1.json")
    if rc == 0:
        try:
            data = json.loads(output)
            if "droplet" in data:
                return CloudInfo(
                    provider="digitalocean",
                    instance_type=data["droplet"].get("size", {}).get("slug"),
                    gpu_type=None,
                    gpu_count=0,
                    region=data["droplet"].get("region", {}).get("slug"),
                    hourly_cost=None,
                    notes="DigitalOcean droplet detected"
                )
        except json.JSONDecodeError:
            pass

    # Check AWS
    rc, output = run_cmd("curl -s --max-time 5 http://169.254.169.254/latest/meta-data/instance-type")
    if rc == 0 and output.strip():
        instance_type = output.strip()
        info = GPU_INSTANCES.get(instance_type, {})
        return CloudInfo(
            provider="aws",
            instance_type=instance_type,
            gpu_type=info.get("gpu"),
            gpu_count=info.get("gpus", 0),
            region=None,
            hourly_cost=info.get("cost"),
            notes="AWS EC2 instance detected"
        )

    # Check GCP
    rc, output = run_cmd(
        'curl -s --max-time 5 -H "Metadata-Flavor: Google" '
        'http://metadata.google.internal/computeMetadata/v1/instance/machine-type'
    )
    if rc == 0 and output.strip():
        machine_type = output.strip().split("/")[-1]
        return CloudInfo(
            provider="gcp",
            instance_type=machine_type,
            gpu_type=None,
            gpu_count=0,
            region=None,
            hourly_cost=None,
            notes="Google Cloud instance detected"
        )

    # Check Oracle Cloud
    rc, output = run_cmd("curl -s --max-time 5 http://169.254.169.254/opc/v1/instance/")
    if rc == 0:
        try:
            data = json.loads(output)
            return CloudInfo(
                provider="oracle",
                instance_type=data.get("shape", "unknown"),
                gpu_type=None,
                gpu_count=0,
                region=data.get("region"),
                hourly_cost=None,
                notes="Oracle Cloud instance detected"
            )
        except json.JSONDecodeError:
            pass

    # Check Hetzner
    rc, output = run_cmd("curl -s --max-time 5 http://169.254.169.254/hetzner/v1/metadata")
    if rc == 0:
        try:
            data = json.loads(output)
            return CloudInfo(
                provider="hetzner",
                instance_type=data.get("instance", {}).get("type"),
                gpu_type=None,
                gpu_count=0,
                region=data.get("location"),
                hourly_cost=None,
                notes="Hetzner Cloud instance detected"
            )
        except json.JSONDecodeError:
            pass

    # Check via systemd-detect-virt
    rc, output = run_cmd("systemd-detect-virt 2>/dev/null")
    if rc == 0 and output.strip() not in ("none", "kvm"):
        return CloudInfo(
            provider=output.strip(),
            instance_type=None,
            gpu_type=None,
            gpu_count=0,
            region=None,
            hourly_cost=None,
            notes=f"Virtualization: {output.strip()}"
        )

    # Check /sys/class/dmi for cloud hints
    rc, output = run_cmd("cat /sys/class/dmi/id/product_name 2>/dev/null")
    product = output.strip().lower() if rc == 0 else ""
    if "droplet" in product:
        return CloudInfo(provider="digitalocean", instance_type=None,
            gpu_type=None, gpu_count=0, region=None, hourly_cost=None,
            notes="Detected via DMI product name")
    if "openstack" in product:
        return CloudInfo(provider="openstack", instance_type=None,
            gpu_type=None, gpu_count=0, region=None, hourly_cost=None,
            notes="OpenStack instance detected")

    return CloudInfo(
        provider="unknown",
        instance_type=None,
        gpu_type=None,
        gpu_count=0,
        region=None,
        hourly_cost=None,
        notes="Could not detect cloud provider"
    )


def get_cloud_recommendations(cloud: CloudInfo, amd_gpu_needed: bool = True) -> list[str]:
    """Get recommendations based on cloud provider."""
    recs = []

    if amd_gpu_needed:
        if cloud.provider == "digitalocean":
            recs.append("DigitalOcean has MI300X droplets ($1.99/hr). "
                       "Use 'GPU Droplets' in the control panel.")
        elif cloud.provider == "vast":
            recs.append("Vast.ai has AMD MI300X instances. "
                       "Search for 'MI300X' in the template browser.")
        elif cloud.provider not in ("digitalocean", "vast"):
            recs.append(f"Provider '{cloud.provider}' may not have AMD GPU instances. "
                       "Consider DigitalOcean or Vast.ai for MI300X access.")

    if cloud.provider == "unknown":
        recs.append("Could not detect cloud provider. "
                   "If using a VPS, check if metadata service is enabled.")

    return recs
