# vLLM Development Makefile
# Simplifies common development tasks

.PHONY: help dev-setup install install-dev clean test test-quick lint format type-check \
        benchmark docker-dev docker-build docker-run pre-commit docs serve-docs \
        check-gpu check-cuda verify diagnose coverage build-ext

# Default target
.DEFAULT_GOAL := help

# Colors for output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m # No Color

# Python settings
PYTHON := python3
PIP := $(PYTHON) -m pip
PYTEST := $(PYTHON) -m pytest

# Help target
help:
	@echo "$(BLUE)vLLM Development Commands$(NC)"
	@echo ""
	@echo "$(GREEN)Setup Commands:$(NC)"
	@echo "  make dev-setup        - Complete development environment setup"
	@echo "  make install          - Install vLLM in editable mode"
	@echo "  make install-dev      - Install with development dependencies"
	@echo "  make build-ext        - Build C++/CUDA extensions only"
	@echo ""
	@echo "$(GREEN)Testing Commands:$(NC)"
	@echo "  make test             - Run all tests"
	@echo "  make test-quick       - Run quick tests (no slow tests)"
	@echo "  make test-unit        - Run unit tests only"
	@echo "  make test-distributed - Run distributed tests"
	@echo "  make test-models      - Run model tests"
	@echo "  make coverage         - Run tests with coverage report"
	@echo ""
	@echo "$(GREEN)Code Quality Commands:$(NC)"
	@echo "  make lint             - Run all linters (ruff, mypy, etc.)"
	@echo "  make format           - Format code with ruff and clang-format"
	@echo "  make type-check       - Run mypy type checking"
	@echo "  make pre-commit       - Run pre-commit hooks on all files"
	@echo "  make check-gpu        - Check GPU availability and info"
	@echo "  make check-cuda       - Check CUDA installation"
	@echo ""
	@echo "$(GREEN)Benchmarking Commands:$(NC)"
	@echo "  make benchmark        - Run performance benchmarks"
	@echo "  make benchmark-latency - Run latency benchmarks"
	@echo "  make benchmark-throughput - Run throughput benchmarks"
	@echo ""
	@echo "$(GREEN)Documentation Commands:$(NC)"
	@echo "  make docs             - Build documentation"
	@echo "  make serve-docs       - Serve documentation locally"
	@echo "  make docs-clean       - Clean documentation build"
	@echo ""
	@echo "$(GREEN)Docker Commands:$(NC)"
	@echo "  make docker-dev       - Start development container"
	@echo "  make docker-build     - Build Docker image"
	@echo "  make docker-run       - Run Docker container"
	@echo ""
	@echo "$(GREEN)Utility Commands:$(NC)"
	@echo "  make clean            - Clean build artifacts"
	@echo "  make verify           - Verify installation"
	@echo "  make diagnose         - Run diagnostic checks"
	@echo "  make update-deps      - Update dependencies"

# Setup commands
dev-setup: install-dev pre-commit
	@echo "$(GREEN)✓ Development environment ready!$(NC)"
	@echo "$(YELLOW)Run 'make verify' to check your setup$(NC)"

install:
	@echo "$(BLUE)Installing vLLM...$(NC)"
	$(PIP) install -e .
	@echo "$(GREEN)✓ Installation complete$(NC)"

install-dev:
	@echo "$(BLUE)Installing vLLM with development dependencies...$(NC)"
	$(PIP) install -e ".[dev,test]"
	$(PIP) install -r requirements/test.txt
	@echo "$(GREEN)✓ Development dependencies installed$(NC)"

build-ext:
	@echo "$(BLUE)Building C++/CUDA extensions...$(NC)"
	$(PYTHON) setup.py build_ext --inplace
	@echo "$(GREEN)✓ Extensions built$(NC)"

# Testing commands
test:
	@echo "$(BLUE)Running all tests...$(NC)"
	$(PYTEST) tests/ -v

test-quick:
	@echo "$(BLUE)Running quick tests...$(NC)"
	$(PYTEST) tests/ -v -m "not slow_test" --timeout=300

test-unit:
	@echo "$(BLUE)Running unit tests...$(NC)"
	$(PYTEST) tests/ -v -k "not distributed and not models" -m "not slow_test"

test-distributed:
	@echo "$(BLUE)Running distributed tests...$(NC)"
	$(PYTEST) tests/distributed/ -v

test-models:
	@echo "$(BLUE)Running model tests (core models only)...$(NC)"
	$(PYTEST) tests/models/ -v -m "core_model"

coverage:
	@echo "$(BLUE)Running tests with coverage...$(NC)"
	$(PYTEST) tests/ --cov=vllm --cov-report=html --cov-report=term
	@echo "$(GREEN)✓ Coverage report generated in htmlcov/$(NC)"

# Code quality commands
lint:
	@echo "$(BLUE)Running linters...$(NC)"
	@echo "$(YELLOW)Running ruff check...$(NC)"
	ruff check .
	@echo "$(YELLOW)Running ruff format check...$(NC)"
	ruff format --check .
	@echo "$(YELLOW)Running typos check...$(NC)"
	typos --force-exclude
	@echo "$(GREEN)✓ All linters passed$(NC)"

format:
	@echo "$(BLUE)Formatting code...$(NC)"
	@echo "$(YELLOW)Running ruff format...$(NC)"
	ruff format .
	@echo "$(YELLOW)Running ruff fix...$(NC)"
	ruff check --fix .
	@echo "$(YELLOW)Running clang-format on C++/CUDA files...$(NC)"
	find csrc -name "*.cu" -o -name "*.cuh" -o -name "*.cpp" -o -name "*.h" -o -name "*.hpp" | \
		grep -v "csrc/quantization/gguf/" | xargs clang-format -i --style=file
	@echo "$(GREEN)✓ Code formatted$(NC)"

type-check:
	@echo "$(BLUE)Running mypy type checking...$(NC)"
	$(PYTHON) tools/pre_commit/mypy.py 0 "3.10"
	@echo "$(GREEN)✓ Type checking passed$(NC)"

pre-commit:
	@echo "$(BLUE)Setting up pre-commit hooks...$(NC)"
	pre-commit install --install-hooks
	@echo "$(GREEN)✓ Pre-commit hooks installed$(NC)"

pre-commit-all:
	@echo "$(BLUE)Running pre-commit on all files...$(NC)"
	pre-commit run --all-files

# Benchmarking commands
benchmark:
	@echo "$(BLUE)Running performance benchmarks...$(NC)"
	@echo "$(YELLOW)This may take a while...$(NC)"
	vllm bench throughput --help
	@echo "$(YELLOW)Use 'make benchmark-latency' or 'make benchmark-throughput' for specific benchmarks$(NC)"

benchmark-latency:
	@echo "$(BLUE)Running latency benchmarks...$(NC)"
	vllm bench latency --model facebook/opt-125m --num-prompts 10

benchmark-throughput:
	@echo "$(BLUE)Running throughput benchmarks...$(NC)"
	vllm bench throughput --model facebook/opt-125m --num-prompts 100

# Documentation commands
docs:
	@echo "$(BLUE)Building documentation...$(NC)"
	cd docs && $(PYTHON) -m mkdocs build
	@echo "$(GREEN)✓ Documentation built in docs/site/$(NC)"

serve-docs:
	@echo "$(BLUE)Serving documentation at http://127.0.0.1:8000$(NC)"
	cd docs && $(PYTHON) -m mkdocs serve

docs-clean:
	@echo "$(BLUE)Cleaning documentation build...$(NC)"
	rm -rf docs/site/
	@echo "$(GREEN)✓ Documentation cleaned$(NC)"

# Docker commands
docker-dev:
	@echo "$(BLUE)Starting development container...$(NC)"
	docker run -it --rm --gpus all \
		-v $(PWD):/workspace \
		-w /workspace \
		vllm/vllm-openai:latest \
		/bin/bash

docker-build:
	@echo "$(BLUE)Building Docker image...$(NC)"
	docker build -f Dockerfile -t vllm-dev .

docker-run:
	@echo "$(BLUE)Running Docker container...$(NC)"
	docker run -it --rm --gpus all vllm-dev

# Utility commands
clean:
	@echo "$(BLUE)Cleaning build artifacts...$(NC)"
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .eggs/ .pytest_cache/ .mypy_cache/ .ruff_cache/
	rm -rf htmlcov/ .coverage
	@echo "$(GREEN)✓ Cleaned build artifacts$(NC)"

verify:
	@echo "$(BLUE)Verifying installation...$(NC)"
	@echo "$(YELLOW)Python version:$(NC)"
	@$(PYTHON) --version
	@echo ""
	@echo "$(YELLOW)vLLM version:$(NC)"
	@$(PYTHON) -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "$(RED)vLLM not installed$(NC)"
	@echo ""
	@echo "$(YELLOW)PyTorch version:$(NC)"
	@$(PYTHON) -c "import torch; print(torch.__version__)" 2>/dev/null || echo "$(RED)PyTorch not installed$(NC)"
	@echo ""
	@echo "$(YELLOW)CUDA available:$(NC)"
	@$(PYTHON) -c "import torch; print('Yes' if torch.cuda.is_available() else 'No')" 2>/dev/null || echo "Unknown"
	@echo ""
	@$(MAKE) check-gpu

check-gpu:
	@echo "$(YELLOW)GPU Information:$(NC)"
	@nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv 2>/dev/null || echo "$(RED)nvidia-smi not available$(NC)"

check-cuda:
	@echo "$(YELLOW)CUDA Information:$(NC)"
	@nvcc --version 2>/dev/null || echo "$(RED)CUDA not installed$(NC)"

diagnose:
	@echo "$(BLUE)Running diagnostic checks...$(NC)"
	@if [ -f tools/diagnose.py ]; then \
		$(PYTHON) tools/diagnose.py; \
	else \
		echo "$(YELLOW)Diagnostic script not found. Run 'make verify' instead.$(NC)"; \
		$(MAKE) verify; \
	fi

update-deps:
	@echo "$(BLUE)Updating dependencies...$(NC)"
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install --upgrade -r requirements/test.txt
	@echo "$(GREEN)✓ Dependencies updated$(NC)"

# Advanced commands
.PHONY: test-models-all test-cpu benchmark-full

test-models-all:
	@echo "$(BLUE)Running ALL model tests (this will take a long time)...$(NC)"
	$(PYTEST) tests/models/ -v

test-cpu:
	@echo "$(BLUE)Running CPU tests...$(NC)"
	$(PYTEST) tests/ -v -m "cpu_test"

benchmark-full:
	@echo "$(BLUE)Running comprehensive benchmarks...$(NC)"
	@echo "$(RED)Warning: This will take several hours$(NC)"
	@read -p "Continue? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		cd benchmarks && $(PYTHON) benchmark_serving.py; \
	fi
