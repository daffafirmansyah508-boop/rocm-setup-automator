"""CLI interface for ROCm Setup Automator."""

import argparse
import json
import sys
import os

from .gpu_detect import full_report, detect_gpus
from .rocm_install import full_install, check_prerequisites
from .docker_setup import full_docker_setup, full_docker_test
from .pytorch_setup import full_pytorch_setup, verify_pytorch_gpu
from .validate import run_all_validations, format_report
from .cloud_detect import detect_cloud_provider, get_cloud_recommendations


def cmd_detect(args):
    """Detect GPUs and system info."""
    report = full_report()

    if args.json:
        print(json.dumps(report, indent=2))
        return

    print("=== System Detection ===")
    print(f"Distro: {report['distro']} {report['distro_version']}")
    print(f"Kernel: {report['kernel']}")
    print(f"Docker: {report['docker_version'] or 'not installed'}")
    print(f"AMD GPUs: {report['amd_gpu_count']}")
    print(f"Recommended ROCm: {report['recommended_rocm'] or 'N/A'}")
    print()

    if not report['gpus']:
        print("No GPUs detected. If you have an AMD GPU, try:")
        print("  - Install lspci: apt install pciutils")
        print("  - Check if GPU is properly seated")
        return

    print("=== Detected GPUs ===")
    for gpu in report['gpus']:
        status = "AMD" if gpu['rocm_compatible'] else gpu['vendor']
        arch = f" ({gpu['arch']})" if gpu['arch'] else ""
        vram = f" {gpu['vram_mb']}MB" if gpu['vram_mb'] else ""
        print(f"  [{gpu['index']}] {gpu['name']} — {status}{arch}{vram}")

    if report['amd_gpu_count'] > 0:
        print(f"\nReady for ROCm {report['recommended_rocm']}!")


def cmd_install(args):
    """Install ROCm."""
    version = args.version or "6.3.1"
    print(f"Installing ROCm {version}...")
    print()

    # Check prerequisites first
    prereqs = check_prerequisites()
    for p in prereqs:
        icon = "OK" if p.success else "FAIL"
        print(f"  [{icon}] {p.step}: {p.message}")
        if not p.success:
            print(f"\nPrerequisites not met. Fix the above issues and retry.")
            return 1

    print()

    # Run full install
    results = full_install(version)
    for r in results:
        icon = "OK" if r.success else "FAIL"
        duration = f" ({r.duration_sec:.1f}s)" if r.duration_sec > 0 else ""
        print(f"  [{icon}] {r.step}: {r.message}{duration}")
        if not r.success:
            print(f"\nInstallation failed at step: {r.step}")
            return 1

    print(f"\nROCm {version} installed successfully!")
    print("Run 'rocm-setup validate' to verify the installation.")
    return 0


def cmd_docker(args):
    """Setup Docker with ROCm support."""
    print("Setting up Docker with ROCm support...")
    print()

    results = full_docker_setup()
    for r in results:
        icon = "OK" if r.success else "FAIL"
        print(f"  [{icon}] {r.step}: {r.message}")

    if all(r.success for r in results):
        print("\nDocker setup complete!")
        if args.test:
            print("\nRunning Docker tests...")
            test_results = full_docker_test()
            for t in test_results:
                icon = "OK" if t.success else "FAIL"
                print(f"  [{icon}] {t.step}: {t.message}")
    else:
        print("\nDocker setup had errors. Check the output above.")
        return 1

    return 0


def cmd_pytorch(args):
    """Install PyTorch with ROCm support."""
    print("Installing PyTorch with ROCm support...")
    print()

    results = full_pytorch_setup(
        rocm_version=args.rocm_version,
        nightly=args.nightly
    )

    for r in results:
        icon = "OK" if r.success else "FAIL"
        version = f" (v{r.version})" if r.version else ""
        print(f"  [{icon}] {r.step}: {r.message}{version}")

    if all(r.success for r in results):
        print("\nPyTorch ROCm setup complete!")
    else:
        print("\nSome packages failed. Check the output above.")
        return 1

    return 0


def cmd_validate(args):
    """Validate ROCm environment."""
    print("Validating ROCm environment...")
    print()

    report = run_all_validations()
    output = format_report(report, verbose=args.verbose)
    print(output)

    if args.json:
        json_data = {
            "status": report.overall_status,
            "passed": report.passed,
            "failed": report.failed,
            "checks": [
                {
                    "check": c.check,
                    "passed": c.passed,
                    "message": c.message,
                    "details": c.details,
                    "fix_hint": c.fix_hint,
                }
                for c in report.checks
            ],
        }
        print("\n" + json.dumps(json_data, indent=2))

    return 0 if report.overall_status == "PASS" else 1


def cmd_info(args):
    """Show system and cloud provider info."""
    cloud = detect_cloud_provider()

    print("=== Cloud Provider ===")
    print(f"Provider: {cloud.provider}")
    if cloud.instance_type:
        print(f"Instance: {cloud.instance_type}")
    if cloud.region:
        print(f"Region: {cloud.region}")
    if cloud.notes:
        print(f"Notes: {cloud.notes}")
    print()

    # Get recommendations
    recs = get_cloud_recommendations(cloud)
    if recs:
        print("=== Recommendations ===")
        for r in recs:
            print(f"  - {r}")

    return 0


def cmd_full(args):
    """Run full setup: detect → install → docker → pytorch → validate."""
    print("=" * 50)
    print("  ROCm Setup Automator — Full Setup")
    print("=" * 50)
    print()

    # Step 1: Detect
    print("Step 1/5: Detecting GPUs...")
    cmd_detect(args)
    print()

    # Step 2: Install ROCm
    print("Step 2/5: Installing ROCm...")
    rc = cmd_install(args)
    if rc != 0:
        return rc
    print()

    # Step 3: Docker
    print("Step 3/5: Setting up Docker...")
    args.test = True
    rc = cmd_docker(args)
    if rc != 0:
        return rc
    print()

    # Step 4: PyTorch
    print("Step 4/5: Installing PyTorch...")
    args.nightly = False
    args.rocm_version = None
    rc = cmd_pytorch(args)
    if rc != 0:
        return rc
    print()

    # Step 5: Validate
    print("Step 5/5: Validating environment...")
    args.verbose = True
    args.json = False
    rc = cmd_validate(args)

    print()
    print("=" * 50)
    if rc == 0:
        print("  Setup complete! ROCm environment is ready.")
    else:
        print("  Setup completed with issues. Check output above.")
    print("=" * 50)

    return rc


def main():
    parser = argparse.ArgumentParser(
        prog="rocm-setup",
        description="ROCm Setup Automator — One-command AMD GPU environment setup",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  rocm-setup detect          # Detect GPUs and system info
  rocm-setup install         # Install ROCm 6.3.1
  rocm-setup install -v 5.7  # Install specific ROCm version
  rocm-setup docker          # Setup Docker with ROCm
  rocm-setup pytorch         # Install PyTorch with ROCm
  rocm-setup validate        # Validate environment
  rocm-setup full            # Run complete setup pipeline
  rocm-setup info            # Show cloud provider info
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # detect
    p_detect = subparsers.add_parser("detect", help="Detect GPUs and system info")
    p_detect.add_argument("--json", action="store_true", help="Output as JSON")
    p_detect.set_defaults(func=cmd_detect)

    # install
    p_install = subparsers.add_parser("install", help="Install ROCm")
    p_install.add_argument("-v", "--version", help="ROCm version (default: 6.3.1)")
    p_install.set_defaults(func=cmd_install)

    # docker
    p_docker = subparsers.add_parser("docker", help="Setup Docker with ROCm")
    p_docker.add_argument("--test", action="store_true", help="Run Docker tests after setup")
    p_docker.set_defaults(func=cmd_docker)

    # pytorch
    p_pytorch = subparsers.add_parser("pytorch", help="Install PyTorch with ROCm")
    p_pytorch.add_argument("--rocm-version", help="ROCm version to target")
    p_pytorch.add_argument("--nightly", action="store_true", help="Install nightly build")
    p_pytorch.set_defaults(func=cmd_pytorch)

    # validate
    p_validate = subparsers.add_parser("validate", help="Validate ROCm environment")
    p_validate.add_argument("-v", "--verbose", action="store_true", help="Show details")
    p_validate.add_argument("--json", action="store_true", help="Output as JSON")
    p_validate.set_defaults(func=cmd_validate)

    # info
    p_info = subparsers.add_parser("info", help="Show cloud provider info")
    p_info.set_defaults(func=cmd_info)

    # full
    p_full = subparsers.add_parser("full", help="Run full setup pipeline")
    p_full.add_argument("--json", action="store_true", help="Output as JSON")
    p_full.set_defaults(func=cmd_full)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
