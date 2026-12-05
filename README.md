# polyollama

Run multiple Ollama servers, with optional NVIDIA MPS support.

## Install

```bash
pip install polyollama
```

Requires Python ≥ 3.12 and [Ollama](https://ollama.com).

## Usage

```python
from polyollama import OllamaPool

with OllamaPool(ports=[11435, 11436], num_parallel=2) as pool:
    print(pool.urls)  # use with any Ollama client
```

For faster async startup, use `await pool.start_async()` and `pool.stop()`.

## NVIDIA MPS

Lets the servers share a GPU concurrently. Requires `nvidia-cuda-mps-control` in PATH. Start servers **inside** the context:

```python
from polyollama import MPSContext, OllamaPool

with MPSContext(gpu_id=0):
    with OllamaPool(ports=[11435, 11436], num_ctx=2048) as pool:
        print(pool.urls)
```

Lower `num_ctx` if you run out of VRAM.
