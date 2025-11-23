# <!-- markdownlint-disable MD001 MD041 -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Servicio de LLM fácil, rápido y económico para todos
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentación</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>Foro de Usuarios</b></a> | <a href="https://slack.vllm.ai"><b>Slack para Desarrolladores</b></a> |
</p>

<p align="center">
📖 <a href="README.md"><b>English</b></a> | <b>Español</b>
</p>

---

## Acerca de vLLM

vLLM es una biblioteca rápida y fácil de usar para inferencia y servicio de LLM (Modelos de Lenguaje Grande).

Desarrollado originalmente en el [Sky Computing Lab](https://sky.cs.berkeley.edu) de UC Berkeley, vLLM ha evolucionado en un proyecto impulsado por la comunidad con contribuciones tanto del ámbito académico como industrial.

### vLLM es rápido con:

- **Throughput de servicio estado del arte**
- **Gestión eficiente de memoria** de claves y valores de atención con [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- **Batching continuo** de solicitudes entrantes
- **Ejecución rápida de modelos** con gráficos CUDA/HIP
- **Cuantización**: [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [AutoRound](https://arxiv.org/abs/2309.05516), INT4, INT8 y FP8
- **Kernels CUDA optimizados**, incluyendo integración con FlashAttention y FlashInfer
- **Decodificación especulativa**
- **Chunked prefill** (prellenado fragmentado)

### vLLM es flexible y fácil de usar con:

- **Integración perfecta** con modelos populares de Hugging Face
- **Servicio de alto rendimiento** con varios algoritmos de decodificación, incluyendo *muestreo paralelo*, *búsqueda de haz*, y más
- **Soporte para paralelismo** de tensor, pipeline, datos y expertos para inferencia distribuida
- **Salidas en streaming**
- **Servidor API compatible con OpenAI**
- **Soporte multiplataforma**: GPUs NVIDIA, CPUs y GPUs AMD, CPUs y GPUs Intel, CPUs PowerPC, CPUs Arm y TPU. Además, soporte para diversos plugins de hardware como Intel Gaudi, IBM Spyre y Huawei Ascend
- **Soporte para caché de prefijos**
- **Soporte Multi-LoRA**

### Modelos Soportados

vLLM soporta sin problemas la mayoría de modelos open-source populares en HuggingFace, incluyendo:

- **LLMs tipo Transformer** (ej. Llama, Mistral, Qwen)
- **LLMs Mixture-of-Expert** (ej. Mixtral, Deepseek-V2 y V3)
- **Modelos de Embeddings** (ej. E5-Mistral)
- **LLMs Multi-modales** (ej. LLaVA, Qwen2-VL)

Encuentra la lista completa de modelos soportados [aquí](https://docs.vllm.ai/en/latest/models/supported_models.html).

---

## 🚀 Inicio Rápido

### Instalación

Instala vLLM con `pip` o [desde el código fuente](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html#build-wheel-from-source):

```bash
pip install vllm
```

**Requisitos**:
- Python 3.10 - 3.13
- GPU con Compute Capability 7.0+ (Volta, Turing, Ampere, Ada, Hopper)
- CUDA 11.8 o 12.1+

### Ejemplo Básico: Inferencia Offline

```python
from vllm import LLM, SamplingParams

# Definir los prompts y parámetros de muestreo
prompts = [
    "Hola, mi nombre es",
    "La capital de Francia es",
    "La tecnología más emocionante del futuro es",
]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# Inicializar el motor vLLM
llm = LLM(model="facebook/opt-125m")

# Generar textos
outputs = llm.generate(prompts, sampling_params)

# Imprimir resultados
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generado: {generated_text!r}")
```

### Ejemplo: Servidor API Compatible con OpenAI

Inicia un servidor API compatible con OpenAI:

```bash
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

Consulta el servidor usando la biblioteca de OpenAI:

```python
from openai import OpenAI

# Configurar el cliente para apuntar a vLLM
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-abc123",  # token ficticio
)

# Realizar una solicitud de chat
response = client.chat.completions.create(
    model="meta-llama/Llama-3.2-3B-Instruct",
    messages=[
        {"role": "user", "content": "¿Cuál es la capital de España?"}
    ]
)

print(response.choices[0].message.content)
```

### Ejemplo: Inferencia Distribuida con Paralelismo de Tensor

```python
from vllm import LLM, SamplingParams

# Usar 4 GPUs con paralelismo de tensor
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,  # Número de GPUs
)

sampling_params = SamplingParams(temperature=0.7, max_tokens=100)

prompts = ["Escribe un poema sobre inteligencia artificial"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(output.outputs[0].text)
```

---

## 📚 Documentación

Visita nuestra [documentación completa](https://docs.vllm.ai/en/latest/) para aprender más:

- [**Instalación**](https://docs.vllm.ai/en/latest/getting_started/installation.html) - Guías de instalación para diferentes plataformas
- [**Inicio Rápido**](https://docs.vllm.ai/en/latest/getting_started/quickstart.html) - Tutoriales y ejemplos
- [**Modelos Soportados**](https://docs.vllm.ai/en/latest/models/supported_models.html) - Lista completa de modelos
- [**Configuración**](https://docs.vllm.ai/en/latest/configuration/) - Optimización y ajuste de rendimiento
- [**Servidor API**](https://docs.vllm.ai/en/latest/serving/) - Servicio en producción
- [**Solución de Problemas**](docs/TROUBLESHOOTING.md) - Guía para resolver problemas comunes

### Recursos Adicionales

- 📖 [**Blog de vLLM**](https://blog.vllm.ai/) - Actualizaciones y artículos técnicos
- 📄 [**Paper de PagedAttention**](https://arxiv.org/abs/2309.06180) - Paper académico original
- 💬 [**Foro de Discusión**](https://discuss.vllm.ai) - Comunidad de usuarios
- 💻 [**Slack de Desarrolladores**](https://slack.vllm.ai) - Para contribuidores
- 🐦 [**Twitter/X**](https://x.com/vllm_project) - Noticias y actualizaciones

---

## 🛠️ Herramientas de Desarrollo

vLLM incluye herramientas para facilitar el desarrollo:

```bash
# Configuración completa del entorno de desarrollo
make dev-setup

# Ejecutar pruebas rápidas
make test-quick

# Formatear código
make format

# Ejecutar linters
make lint

# Construir documentación
make docs

# Ejecutar benchmarks
make benchmark

# Diagnóstico del sistema
make diagnose
```

Consulta el `Makefile` para ver todos los comandos disponibles.

---

## 🤝 Contribuir

¡Damos la bienvenida y valoramos cualquier contribución y colaboración!

Por favor consulta [Contribuir a vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) para saber cómo involucrarte.

### Áreas donde Puedes Contribuir

- 🐛 **Reportar bugs** y solicitar características
- 📝 **Mejorar documentación** y tutoriales
- 🔧 **Agregar soporte** para nuevos modelos
- ⚡ **Optimizar rendimiento** y kernels CUDA
- 🧪 **Escribir tests** y mejorar cobertura
- 🌍 **Traducir documentación** a otros idiomas

### Guías de Contribución

- [**Guía General de Contribución**](https://docs.vllm.ai/en/latest/contributing/index.html)
- [**Agregar un Nuevo Modelo**](https://docs.vllm.ai/en/latest/contributing/model/README.html)
- [**Ejecutar Benchmarks**](https://docs.vllm.ai/en/latest/contributing/benchmarks.html)
- [**Política de Deprecación**](https://docs.vllm.ai/en/latest/contributing/deprecation_policy.html)

---

## 💰 Patrocinadores

vLLM es un proyecto comunitario. Nuestros recursos de cómputo para desarrollo y pruebas son apoyados por las siguientes organizaciones. ¡Gracias por su apoyo!

### Donaciones en Efectivo:
- a16z
- Dropbox
- Sequoia Capital
- Skywork AI
- ZhenFund

### Recursos de Cómputo:
- Alibaba Cloud
- AMD
- Anyscale
- AWS
- Crusoe Cloud
- Databricks
- DeepInfra
- Google Cloud
- Intel
- Lambda Lab
- Nebius
- Novita AI
- NVIDIA
- Replicate
- Roblox
- RunPod
- Trainy
- UC Berkeley
- UC San Diego
- Volcengine

**Patrocinador de Slack**: Anyscale

También tenemos un medio oficial de recaudación de fondos a través de [OpenCollective](https://opencollective.com/vllm). Planeamos usar los fondos para apoyar el desarrollo, mantenimiento y adopción de vLLM.

---

## 📊 Rendimiento

vLLM ofrece rendimiento superior en throughput y latencia:

| Métrica | vLLM | Alternativas |
|---------|------|--------------|
| **Throughput** | 14x - 24x más rápido | Baselines |
| **Latencia** | Hasta 2.2x más rápido | Baselines |
| **Uso de Memoria** | 50% menos con PagedAttention | Baselines |

*Benchmarks basados en el paper original de vLLM. Los resultados pueden variar según el modelo y hardware.*

### Características de Rendimiento

- ✅ **PagedAttention**: Gestión eficiente de memoria KV cache
- ✅ **Batching Continuo**: Procesamiento dinámico de solicitudes
- ✅ **Gráficos CUDA**: Ejecución ultra-rápida
- ✅ **Kernels Optimizados**: FlashAttention, FlashInfer
- ✅ **Cuantización**: FP8, INT8, INT4, GPTQ, AWQ
- ✅ **Prefix Caching**: Reutilización de computación de prefijos
- ✅ **Decodificación Especulativa**: Aceleración de generación

---

## 🌟 Noticias Recientes

- **[2025/11]** Primera reunión de vLLM Europe en Zurich - [Slides](https://docs.google.com/presentation/d/1UC9PTLCHYXQpOmJDSFg6Sljra3iVXzc09DeEI7dnxMc/edit?usp=sharing)
- **[2025/05]** vLLM es ahora un proyecto alojado bajo PyTorch Foundation - [Anuncio](https://pytorch.org/blog/pytorch-foundation-welcomes-vllm/)
- **[2025/01]** Release alpha de vLLM V1: Mejora arquitectónica con 1.7x de speedup - [Blog Post](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)
- **[2024/12]** vLLM se une al ecosistema PyTorch - [Anuncio](https://pytorch.org/blog/vllm-joins-pytorch)

Ver todas las noticias en [README.md](README.md)

---

## 📖 Citar vLLM

Si usas vLLM para tu investigación, por favor cita nuestro [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

---

## 📞 Contacto

- **Preguntas técnicas y solicitudes de características**: GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- **Discusiones con otros usuarios**: [Foro de vLLM](https://discuss.vllm.ai)
- **Coordinación de contribuciones y desarrollo**: [Slack](https://slack.vllm.ai)
- **Divulgación de seguridad**: [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) de GitHub
- **Colaboraciones y asociaciones**: [vllm-questions@lists.berkeley.edu](mailto:vllm-questions@lists.berkeley.edu)

---

## 📄 Licencia

vLLM está licenciado bajo [Apache License 2.0](LICENSE).

---

## 🙏 Agradecimientos

vLLM no sería posible sin el apoyo de:

- **UC Berkeley Sky Computing Lab** - Investigación e innovación inicial
- **Comunidad Open Source** - Contribuciones y feedback
- **Patrocinadores Corporativos** - Recursos de cómputo y financiamiento
- **PyTorch Foundation** - Alojamiento del proyecto y governance

¡Gracias a todos los contribuidores que han ayudado a hacer de vLLM una realidad! 🎉

---

<p align="center">
  <b>vLLM: Haciendo que el servicio de LLM sea fácil, rápido y económico para todos</b>
</p>
