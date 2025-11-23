# vLLM Troubleshooting Guide

This guide helps you diagnose and fix common issues with vLLM.

## Quick Diagnostic

Run the automated diagnostic tool first:

```bash
make diagnose
# or
python tools/diagnose.py
```

## Common Issues

### Installation Issues

#### Issue: "No module named 'vllm'"

**Cause**: vLLM is not installed or not in Python path.

**Solutions**:
```bash
# Install in development mode
pip install -e .

# Or install from PyPI
pip install vllm

# Verify installation
python -c "import vllm; print(vllm.__version__)"
```

#### Issue: "ImportError: cannot import name '_C'"

**Cause**: C++/CUDA extensions not built properly.

**Solutions**:
```bash
# Rebuild extensions
python setup.py build_ext --inplace

# Or clean and reinstall
make clean
pip install -e .

# Check if extensions loaded
python -c "import vllm._C; print('Extensions OK')"
```

#### Issue: "CUDA out of memory"

**Cause**: GPU doesn't have enough memory for the model.

**Solutions**:
```python
# Reduce GPU memory utilization
llm = LLM(model="...", gpu_memory_utilization=0.8)  # Default is 0.9

# Use quantization
llm = LLM(model="...", quantization="awq")  # or "gptq", "fp8"

# Reduce max sequence length
llm = LLM(model="...", max_model_len=2048)

# Enable CPU offloading (if supported)
llm = LLM(model="...", cpu_offload_gb=4)
```

### GPU Issues

#### Issue: "CUDA not available" or "No CUDA GPUs are available"

**Diagnostic**:
```bash
# Check GPU visibility
nvidia-smi

# Check CUDA in PyTorch
python -c "import torch; print(torch.cuda.is_available())"

# Check CUDA device count
python -c "import torch; print(torch.cuda.device_count())"
```

**Solutions**:
```bash
# Install CUDA-enabled PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Check CUDA_VISIBLE_DEVICES
echo $CUDA_VISIBLE_DEVICES

# Set specific GPUs
export CUDA_VISIBLE_DEVICES=0,1

# Verify GPU access
make check-gpu
```

#### Issue: "CUDA error: invalid device ordinal"

**Cause**: Trying to use GPU that doesn't exist.

**Solutions**:
```bash
# Check available GPUs
nvidia-smi -L

# Use correct GPU indices
export CUDA_VISIBLE_DEVICES=0  # Use first GPU only

# Or in Python
llm = LLM(model="...", tensor_parallel_size=1)
```

### Model Loading Issues

#### Issue: "Model not found" or "Repository not found"

**Cause**: Model doesn't exist or requires authentication.

**Solutions**:
```bash
# Login to Hugging Face
huggingface-cli login

# Or use token
export HF_TOKEN=your_token_here

# Download model first
huggingface-cli download MODEL_NAME

# Specify local path
llm = LLM(model="/path/to/local/model")
```

#### Issue: "Tokenizer not found"

**Cause**: Tokenizer configuration missing.

**Solutions**:
```python
# Explicitly specify tokenizer
llm = LLM(
    model="model_name",
    tokenizer="tokenizer_name",  # Can be different
)

# Use local tokenizer
llm = LLM(
    model="model_name",
    tokenizer="/path/to/tokenizer",
)
```

#### Issue: "Model architecture not supported"

**Cause**: Model type not yet implemented in vLLM.

**Solutions**:
```bash
# Check supported models
python -c "from vllm import ModelRegistry; ModelRegistry.get_supported_archs()"

# Or check documentation
# https://docs.vllm.ai/en/latest/models/supported_models.html

# Consider contributing the model implementation
# https://docs.vllm.ai/en/latest/contributing/model/
```

### Performance Issues

#### Issue: "Inference is slow"

**Diagnostic**:
```bash
# Run benchmarks
make benchmark-latency
make benchmark-throughput

# Check GPU utilization
nvidia-smi dmon -i 0
```

**Solutions**:
```python
# Enable CUDA graphs (usually auto-enabled)
llm = LLM(model="...", enforce_eager=False)

# Use appropriate data type
llm = LLM(model="...", dtype="float16")  # or "bfloat16"

# Enable prefix caching for repeated prefixes
llm = LLM(model="...", enable_prefix_caching=True)

# Use quantization
llm = LLM(model="...", quantization="fp8")

# Adjust batch size
sampling_params = SamplingParams(...)
outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
```

#### Issue: "High memory usage"

**Solutions**:
```python
# Reduce KV cache memory
llm = LLM(model="...", kv_cache_dtype="fp8")

# Reduce block size
llm = LLM(model="...", block_size=8)  # Default is 16

# Use chunked prefill
llm = LLM(model="...", enable_chunked_prefill=True)
```

### Distributed Inference Issues

#### Issue: "Tensor parallel initialization failed"

**Solutions**:
```bash
# Ensure Ray is installed
pip install ray

# Check GPU count matches tensor_parallel_size
nvidia-smi -L | wc -l

# Initialize Ray cluster first
python -c "import ray; ray.init()"

# Use correct tensor parallel size
llm = LLM(
    model="...",
    tensor_parallel_size=2,  # Must match GPU count
)
```

#### Issue: "NCCL errors in distributed mode"

**Solutions**:
```bash
# Set NCCL debug mode
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL

# Use correct network interface
export NCCL_SOCKET_IFNAME=eth0  # or your network interface

# Increase NCCL timeout
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT_MS=600000
```

### API Server Issues

#### Issue: "OpenAI API server won't start"

**Diagnostic**:
```bash
# Check port availability
lsof -i :8000

# Check logs
vllm serve MODEL_NAME --port 8000 2>&1 | tee vllm.log
```

**Solutions**:
```bash
# Use different port
vllm serve MODEL_NAME --port 8080

# Specify host
vllm serve MODEL_NAME --host 0.0.0.0 --port 8000

# Check firewall
sudo ufw status
```

#### Issue: "API requests timing out"

**Solutions**:
```bash
# Increase timeout
vllm serve MODEL_NAME --timeout 120

# Increase max sequences
vllm serve MODEL_NAME --max-num-seqs 128

# Monitor server
watch -n 1 nvidia-smi
```

### Build/Compilation Issues

#### Issue: "CMake errors during installation"

**Solutions**:
```bash
# Install build dependencies
sudo apt-get install cmake ninja-build

# Or on macOS
brew install cmake ninja

# Upgrade CMake
pip install --upgrade cmake

# Clean and rebuild
make clean
pip install -e . --no-build-isolation
```

#### Issue: "NVCC compiler errors"

**Solutions**:
```bash
# Check CUDA installation
nvcc --version

# Install CUDA toolkit
# https://developer.nvidia.com/cuda-downloads

# Set CUDA path
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH

# Rebuild
make build-ext
```

## Platform-Specific Issues

### NVIDIA GPUs (CUDA)

**Requirements**:
- CUDA 11.8 or 12.1+
- NVIDIA driver 450.80.02+
- Compute capability 7.0+ (Volta, Turing, Ampere, Ada, Hopper)

**Common fixes**:
```bash
# Update NVIDIA drivers
# https://www.nvidia.com/Download/index.aspx

# Install CUDA toolkit
# https://developer.nvidia.com/cuda-downloads

# Install cuDNN
# https://developer.nvidia.com/cudnn
```

### AMD GPUs (ROCm)

**Requirements**:
- ROCm 5.7+
- Supported GPUs: MI200, MI300

**Common fixes**:
```bash
# Install ROCm
# https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html

# Build vLLM for ROCm
pip install vllm --extra-index-url https://download.pytorch.org/whl/rocm5.7

# Check ROCm
rocm-smi
```

### Intel GPUs

**Requirements**:
- Intel Data Center GPU Max Series
- Intel Extension for PyTorch

**Common fixes**:
```bash
# Install Intel PyTorch extension
pip install intel-extension-for-pytorch

# Check Intel GPU
xpu-smi
```

### CPU-only

**Solutions**:
```bash
# Install CPU version
pip install vllm-cpu-only

# Or use CPU backend explicitly
llm = LLM(model="...", device="cpu")
```

## Debugging Tips

### Enable Debug Logging

```bash
# Set log level
export VLLM_LOGGING_LEVEL=DEBUG

# Or in Python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Profile Performance

```bash
# Use PyTorch profiler
export VLLM_PROFILE=1

# Or use nsys
nsys profile -o vllm_profile python your_script.py
```

### Check Configuration

```python
from vllm import LLM

llm = LLM(model="...")

# Print configuration
print(llm.llm_engine.model_config)
print(llm.llm_engine.cache_config)
print(llm.llm_engine.parallel_config)
```

## Getting Help

If you're still stuck:

1. **Run diagnostics**: `make diagnose`
2. **Check documentation**: https://docs.vllm.ai
3. **Search issues**: https://github.com/vllm-project/vllm/issues
4. **Join Slack**: https://slack.vllm.ai
5. **Ask in discussions**: https://discuss.vllm.ai

## Reporting Bugs

When reporting bugs, include:

1. **Environment**: Output of `make verify`
2. **Error message**: Full traceback
3. **Minimal reproduction**: Simplest code to reproduce
4. **Model used**: Model name and configuration
5. **vLLM version**: `python -c "import vllm; print(vllm.__version__)"`

```bash
# Generate diagnostic report
make diagnose > diagnostic_report.txt
```

## Known Limitations

### Current Limitations
- Some models require specific GPU architectures
- Multi-modal models may have limited support
- Some quantization methods require specific GPUs
- Windows support is experimental

### Workarounds
- Check model compatibility: https://docs.vllm.ai/en/latest/models/supported_models.html
- Use Docker for consistent environment
- Consider using cloud instances with known-good configurations

## Additional Resources

- **Documentation**: https://docs.vllm.ai
- **GitHub**: https://github.com/vllm-project/vllm
- **Blog**: https://blog.vllm.ai
- **Paper**: https://arxiv.org/abs/2309.06180
- **Slack Community**: https://slack.vllm.ai
