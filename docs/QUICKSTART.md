# vLLM Quick Start Guide

Get up and running with vLLM in 5 minutes!

## Prerequisites

- Python 3.10 - 3.13
- GPU with CUDA support (Compute Capability 7.0+) or CPU
- 8GB+ RAM (16GB+ recommended)

## Installation

### Option 1: Install from PyPI (Recommended)

```bash
pip install vllm
```

### Option 2: Install with specific CUDA version

```bash
# For CUDA 12.1
pip install vllm

# For CUDA 11.8
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu118
```

### Option 3: Install from source

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
```

### Verify Installation

```bash
# Quick verification
python -c "import vllm; print(vllm.__version__)"

# Comprehensive diagnostics
make diagnose
# or
python tools/diagnose.py
```

## Quick Examples

### Example 1: Simple Text Generation

```python
from vllm import LLM, SamplingParams

# Initialize the model
llm = LLM(model="facebook/opt-125m")

# Define prompts
prompts = [
    "Hello, my name is",
    "The capital of France is",
    "The future of AI is",
]

# Configure generation
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=50)

# Generate
outputs = llm.generate(prompts, sampling_params)

# Print results
for output in outputs:
    print(f"Prompt: {output.prompt}")
    print(f"Generated: {output.outputs[0].text}")
    print("-" * 80)
```

### Example 2: Chat Completion

```python
from vllm import LLM, SamplingParams

# Use a chat model
llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct")

# Chat format
prompts = [
    "Hello! Can you help me with Python programming?",
    "What is the difference between a list and a tuple?",
]

sampling_params = SamplingParams(temperature=0.7, max_tokens=256)

outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(output.outputs[0].text)
```

### Example 3: OpenAI-Compatible API Server

Start the server:

```bash
# Basic usage
vllm serve facebook/opt-125m --port 8000

# With more options
vllm serve meta-llama/Llama-3.2-3B-Instruct \
    --port 8000 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.9
```

Use with OpenAI Python client:

```python
from openai import OpenAI

# Configure client
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # vLLM doesn't require API key by default
)

# Chat completion
response = client.chat.completions.create(
    model="meta-llama/Llama-3.2-3B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in simple terms."}
    ],
    temperature=0.7,
    max_tokens=256,
)

print(response.choices[0].message.content)
```

### Example 4: Streaming Responses

```python
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m")

# Enable streaming via API
# (Offline inference doesn't stream, but API server does)
```

For streaming with API server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="facebook/opt-125m",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
    max_tokens=200,
)

for chunk in stream:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end='', flush=True)
```

### Example 5: Using Quantization

```python
from vllm import LLM, SamplingParams

# FP8 quantization
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    quantization="fp8",
)

# AWQ quantization (requires AWQ model)
llm = LLM(
    model="TheBloke/Llama-2-7B-AWQ",
    quantization="awq",
)

# GPTQ quantization (requires GPTQ model)
llm = LLM(
    model="TheBloke/Llama-2-7B-GPTQ",
    quantization="gptq",
)

prompts = ["Once upon a time"]
outputs = llm.generate(prompts, SamplingParams(max_tokens=100))
print(outputs[0].outputs[0].text)
```

### Example 6: Multi-GPU Inference

```python
from vllm import LLM, SamplingParams

# Tensor parallelism across 4 GPUs
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,  # Number of GPUs
)

# Pipeline parallelism
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    pipeline_parallel_size=2,
    tensor_parallel_size=2,  # Total: 4 GPUs
)

prompts = ["Explain the theory of relativity"]
outputs = llm.generate(prompts, SamplingParams(max_tokens=200))
print(outputs[0].outputs[0].text)
```

### Example 7: Multi-Modal Models (Vision)

```python
from vllm import LLM, SamplingParams
from vllm.assets.image import ImageAsset

# Load a vision-language model
llm = LLM(model="llava-hf/llava-1.5-7b-hf")

# Create prompt with image
image = ImageAsset("cherry_blossom").pil_image

prompt = {
    "prompt": "USER: <image>\nWhat is in this image?\nASSISTANT:",
    "multi_modal_data": {"image": image},
}

outputs = llm.generate([prompt], SamplingParams(max_tokens=100))
print(outputs[0].outputs[0].text)
```

### Example 8: Prefix Caching

```python
from vllm import LLM, SamplingParams

# Enable prefix caching
llm = LLM(
    model="facebook/opt-125m",
    enable_prefix_caching=True,
)

# Common prefix will be cached
common_prefix = "You are a helpful AI assistant. Please answer the following question: "

prompts = [
    common_prefix + "What is machine learning?",
    common_prefix + "What is deep learning?",
    common_prefix + "What is neural network?",
]

outputs = llm.generate(prompts, SamplingParams(max_tokens=100))

# The common prefix is computed only once and reused!
for output in outputs:
    print(output.outputs[0].text)
```

## Common Use Cases

### Use Case 1: Batch Inference

Process many prompts efficiently:

```python
from vllm import LLM, SamplingParams

llm = LLM(model="facebook/opt-125m")

# Large batch of prompts
prompts = [f"Question {i}: What is AI?" for i in range(100)]

sampling_params = SamplingParams(max_tokens=50)

# vLLM will automatically batch these for optimal throughput
outputs = llm.generate(prompts, sampling_params)

print(f"Processed {len(outputs)} prompts")
```

### Use Case 2: Production API Server

```bash
# Production configuration
vllm serve meta-llama/Llama-3.2-3B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 256 \
    --enable-prefix-caching \
    --disable-log-requests
```

### Use Case 3: Memory-Constrained Environment

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="facebook/opt-125m",
    gpu_memory_utilization=0.7,  # Use only 70% of GPU memory
    max_model_len=512,           # Limit sequence length
)

outputs = llm.generate(["Hello world"], SamplingParams(max_tokens=50))
```

## Performance Tuning

### Quick Tuning Tips

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="your-model",

    # Memory tuning
    gpu_memory_utilization=0.9,  # Adjust between 0.7-0.95
    max_model_len=2048,          # Reduce if OOM

    # Performance tuning
    enforce_eager=False,         # Enable CUDA graphs (default)
    dtype="float16",             # or "bfloat16", "auto"

    # Advanced
    enable_prefix_caching=True,  # For repeated prefixes
    enable_chunked_prefill=True, # For long contexts
)
```

## Troubleshooting Quick Reference

### Issue: CUDA Out of Memory

```python
# Solution 1: Reduce memory usage
llm = LLM(model="...", gpu_memory_utilization=0.7)

# Solution 2: Use quantization
llm = LLM(model="...", quantization="fp8")

# Solution 3: Reduce sequence length
llm = LLM(model="...", max_model_len=1024)
```

### Issue: Slow Performance

```python
# Enable CUDA graphs
llm = LLM(model="...", enforce_eager=False)

# Use appropriate dtype
llm = LLM(model="...", dtype="float16")

# Enable prefix caching
llm = LLM(model="...", enable_prefix_caching=True)
```

### Issue: Model Not Found

```bash
# Login to Hugging Face
huggingface-cli login

# Or use token
export HF_TOKEN=your_token
```

### Issue: Installation Problems

```bash
# Run diagnostics
make diagnose

# Clean rebuild
make clean
pip install -e .
```

## Next Steps

Now that you're up and running:

1. **Read Full Documentation**: https://docs.vllm.ai
2. **Explore Models**: https://docs.vllm.ai/en/latest/models/supported_models.html
3. **Performance Optimization**: https://docs.vllm.ai/en/latest/configuration/optimization.html
4. **Deployment Guide**: https://docs.vllm.ai/en/latest/deployment/
5. **Troubleshooting**: [docs/TROUBLESHOOTING.md](TROUBLESHOOTING.md)

## Getting Help

- 📖 **Documentation**: https://docs.vllm.ai
- 💬 **Forum**: https://discuss.vllm.ai
- 💻 **Slack**: https://slack.vllm.ai
- 🐛 **Issues**: https://github.com/vllm-project/vllm/issues
- 🔍 **Diagnostics**: `make diagnose`

## Common Commands Reference

```bash
# Development
make dev-setup        # Setup development environment
make test-quick       # Run quick tests
make format           # Format code
make lint             # Run linters

# Diagnostics
make verify           # Verify installation
make diagnose         # Run full diagnostics
make check-gpu        # Check GPU info

# Benchmarking
make benchmark-latency     # Latency benchmarks
make benchmark-throughput  # Throughput benchmarks

# Documentation
make docs             # Build documentation
make serve-docs       # Serve docs locally
```

## Tips & Best Practices

### 1. Model Selection
- Start with small models (opt-125m, gpt2) for testing
- Use quantized models for production (FP8, AWQ, GPTQ)
- Check model compatibility: https://docs.vllm.ai/en/latest/models/supported_models.html

### 2. Memory Management
- Monitor with: `watch -n 1 nvidia-smi`
- Start conservative: `gpu_memory_utilization=0.8`
- Increase gradually if stable

### 3. Performance
- Always enable CUDA graphs: `enforce_eager=False`
- Use prefix caching for repeated prefixes
- Batch requests when possible
- Use tensor parallelism for large models

### 4. Production Deployment
- Use Docker for consistency
- Monitor with Prometheus/Grafana
- Set up health checks
- Use load balancer for multiple replicas
- Enable request logging for debugging

## Frequently Asked Questions

**Q: Can I use vLLM with CPU only?**
A: Yes, but it's primarily optimized for GPUs. Performance will be slower.

**Q: Does vLLM support Windows?**
A: Windows support is experimental. Linux is recommended for production.

**Q: How do I update vLLM?**
A: `pip install --upgrade vllm`

**Q: Can I fine-tune models with vLLM?**
A: No, vLLM is for inference only. Use tools like Axolotl or HuggingFace for training.

**Q: Does vLLM support LoRA?**
A: Yes, vLLM supports Multi-LoRA inference.

---

**Ready to dive deeper?** Check out the [full documentation](https://docs.vllm.ai) or join our [Slack community](https://slack.vllm.ai)!
