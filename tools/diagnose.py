#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
vLLM Diagnostic Tool

This script runs comprehensive diagnostic checks for vLLM installation,
helping identify common issues with dependencies, GPU availability, and configuration.

Usage:
    python tools/diagnose.py
    or
    make diagnose
"""

import os
import platform
import subprocess
import sys
from typing import List, Tuple, Optional

# ANSI color codes
GREEN = "\033[0;32m"
YELLOW = "\033[0;33m"
RED = "\033[0;31m"
BLUE = "\033[0;34m"
NC = "\033[0m"  # No Color


def print_header(text: str) -> None:
    """Print a formatted header."""
    print(f"\n{BLUE}{'=' * 70}{NC}")
    print(f"{BLUE}{text:^70}{NC}")
    print(f"{BLUE}{'=' * 70}{NC}\n")


def print_success(text: str) -> None:
    """Print success message."""
    print(f"{GREEN}✓ {text}{NC}")


def print_warning(text: str) -> None:
    """Print warning message."""
    print(f"{YELLOW}⚠ {text}{NC}")


def print_error(text: str) -> None:
    """Print error message."""
    print(f"{RED}✗ {text}{NC}")


def run_command(cmd: List[str], capture_output: bool = True) -> Tuple[bool, str]:
    """Run a shell command and return success status and output."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture_output,
            text=True,
            timeout=30,
        )
        return result.returncode == 0, result.stdout.strip()
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except FileNotFoundError:
        return False, f"Command not found: {cmd[0]}"
    except Exception as e:
        return False, str(e)


def check_python_version() -> bool:
    """Check if Python version is compatible."""
    print_header("Python Environment")

    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    print(f"Python Version: {version_str}")
    print(f"Python Path: {sys.executable}")

    if version.major == 3 and version.minor >= 10 and version.minor < 14:
        print_success(f"Python {version_str} is supported")
        return True
    else:
        print_error(f"Python {version_str} is not supported. vLLM requires Python 3.10-3.13")
        return False


def check_vllm_installation() -> bool:
    """Check if vLLM is installed."""
    print_header("vLLM Installation")

    try:
        import vllm
        print(f"vLLM Version: {vllm.__version__}")
        print(f"vLLM Path: {vllm.__file__}")
        print_success("vLLM is installed")
        return True
    except ImportError:
        print_error("vLLM is not installed")
        print(f"{YELLOW}Run: pip install -e .{NC}")
        return False


def check_pytorch() -> bool:
    """Check PyTorch installation."""
    print_header("PyTorch")

    try:
        import torch
        print(f"PyTorch Version: {torch.__version__}")
        print(f"PyTorch Path: {torch.__file__}")

        # Check CUDA availability
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            print(f"CUDA Available: Yes")
            print(f"CUDA Version (PyTorch): {torch.version.cuda}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")

            # List all GPUs
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {props.name}")
                print(f"    Compute Capability: {props.major}.{props.minor}")
                print(f"    Total Memory: {props.total_memory / 1024**3:.2f} GB")

            print_success("PyTorch with CUDA is properly configured")
            return True
        else:
            print_warning("CUDA is not available in PyTorch")
            print(f"  This may be expected if you're using CPU-only or ROCm")
            return True

    except ImportError:
        print_error("PyTorch is not installed")
        print(f"{YELLOW}Run: pip install torch{NC}")
        return False


def check_cuda_toolkit() -> bool:
    """Check CUDA toolkit installation."""
    print_header("CUDA Toolkit")

    # Check nvcc
    success, output = run_command(["nvcc", "--version"])
    if success:
        # Extract version from nvcc output
        for line in output.split('\n'):
            if 'release' in line.lower():
                print(f"NVCC: {line.strip()}")
        print_success("CUDA toolkit is installed")
    else:
        print_warning("NVCC not found - CUDA toolkit may not be installed")
        print(f"  This is OK if you're using ROCm, CPU-only, or pre-built wheels")

    # Check nvidia-smi
    success, output = run_command(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv"])
    if success:
        print("\nGPU Information (nvidia-smi):")
        for line in output.split('\n'):
            print(f"  {line}")
        print_success("NVIDIA driver is installed")
        return True
    else:
        print_warning("nvidia-smi not available")
        print(f"  This is OK if you're using ROCm, CPU-only, or other accelerators")
        return False


def check_dependencies() -> bool:
    """Check critical dependencies."""
    print_header("Critical Dependencies")

    dependencies = [
        ("transformers", "Hugging Face Transformers"),
        ("numpy", "NumPy"),
        ("psutil", "Process utilities"),
        ("ray", "Ray (for distributed inference)"),
    ]

    all_good = True
    for module, name in dependencies:
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            print_success(f"{name}: {version}")
        except ImportError:
            print_error(f"{name} is not installed")
            all_good = False

    return all_good


def check_system_info() -> bool:
    """Display system information."""
    print_header("System Information")

    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")
    print(f"Machine: {platform.machine()}")

    # Check available memory
    try:
        import psutil
        mem = psutil.virtual_memory()
        print(f"Total RAM: {mem.total / 1024**3:.2f} GB")
        print(f"Available RAM: {mem.available / 1024**3:.2f} GB")
    except ImportError:
        print_warning("psutil not available, cannot check memory")

    return True


def check_environment_variables() -> bool:
    """Check important environment variables."""
    print_header("Environment Variables")

    important_vars = [
        "CUDA_VISIBLE_DEVICES",
        "VLLM_USE_PRECOMPILED",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
    ]

    found_any = False
    for var in important_vars:
        value = os.environ.get(var)
        if value:
            print(f"{var}={value}")
            found_any = True

    if not found_any:
        print("No vLLM-specific environment variables set")

    return True


def check_build_configuration() -> bool:
    """Check if C++/CUDA extensions are properly built."""
    print_header("Build Configuration")

    try:
        import vllm._C
        print_success("C++ extensions are loaded")

        # Try to check for specific ops
        if hasattr(vllm._C, "cache_ops"):
            print_success("Cache operations available")
        if hasattr(vllm._C, "attention_ops"):
            print_success("Attention operations available")

        return True
    except ImportError as e:
        print_error(f"C++ extensions not available: {e}")
        print(f"{YELLOW}You may need to rebuild: python setup.py build_ext --inplace{NC}")
        return False
    except AttributeError:
        print_warning("Some C++ extensions may not be available")
        return True


def run_quick_test() -> bool:
    """Run a quick functional test."""
    print_header("Quick Functional Test")

    try:
        from vllm import LLM, SamplingParams

        print("Attempting to initialize vLLM with a tiny model...")
        print("(This may download a small model on first run)")

        # Use a very small model for quick testing
        model_name = "facebook/opt-125m"

        try:
            llm = LLM(model=model_name, max_num_seqs=1, enforce_eager=True)
            print_success(f"Successfully loaded {model_name}")

            # Try a simple generation
            prompts = ["Hello, my name is"]
            sampling_params = SamplingParams(temperature=0.0, max_tokens=5)

            outputs = llm.generate(prompts, sampling_params)
            print_success("Successfully generated text")

            for output in outputs:
                print(f"  Prompt: {output.prompt}")
                print(f"  Generated: {output.outputs[0].text}")

            return True

        except Exception as e:
            print_error(f"Failed to run inference: {e}")
            return False

    except ImportError as e:
        print_error(f"Cannot import vLLM components: {e}")
        return False


def main():
    """Run all diagnostic checks."""
    print(f"{BLUE}")
    print("╔════════════════════════════════════════════════════════════════════╗")
    print("║              vLLM Diagnostic Tool                                  ║")
    print("╚════════════════════════════════════════════════════════════════════╝")
    print(f"{NC}")

    checks = [
        ("Python Version", check_python_version),
        ("System Information", check_system_info),
        ("Environment Variables", check_environment_variables),
        ("vLLM Installation", check_vllm_installation),
        ("PyTorch", check_pytorch),
        ("CUDA Toolkit", check_cuda_toolkit),
        ("Dependencies", check_dependencies),
        ("Build Configuration", check_build_configuration),
    ]

    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print_error(f"Check '{name}' failed with exception: {e}")
            results[name] = False

    # Optional: Run functional test
    print(f"\n{YELLOW}Run quick functional test? This will attempt to load a small model.")
    print(f"This may take a few minutes on first run. [y/N]{NC} ", end='')

    response = input().strip().lower()
    if response in ['y', 'yes']:
        results["Functional Test"] = run_quick_test()

    # Summary
    print_header("Diagnostic Summary")

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, result in results.items():
        if result:
            print_success(name)
        else:
            print_error(name)

    print(f"\n{BLUE}Results: {passed}/{total} checks passed{NC}\n")

    if passed == total:
        print_success("All checks passed! Your vLLM installation looks good.")
    elif passed >= total * 0.7:
        print_warning("Most checks passed. Review warnings above.")
    else:
        print_error("Several checks failed. Please review errors above.")
        print(f"\n{YELLOW}Common fixes:{NC}")
        print("  1. Install vLLM: pip install -e .")
        print("  2. Install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121")
        print("  3. Rebuild extensions: python setup.py build_ext --inplace")
        print("  4. Check GPU drivers: nvidia-smi")
        print(f"\n{YELLOW}For more help, visit: https://docs.vllm.ai{NC}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
