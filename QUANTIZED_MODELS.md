# Quantized Models for Ollama

## Issue
When trying to pull quantized models, you got:
```
ollama pull llama3.2:1b-q4_0
Error: pull model manifest: file does not exist
```

## Solution

Ollama doesn't use the `-q4_0` suffix format. Instead, quantized models are typically:
1. **Automatically quantized** when you pull the base model
2. **Available as separate model tags** (if the model creator provides them)

## How to Check Available Models

```bash
# List all available llama3.2 models
ollama list | grep llama3.2

# Or check online at: https://ollama.com/library/llama3.2
```

## Available Quantization Options

For `llama3.2:1b`, Ollama typically provides:
- `llama3.2:1b` - Base model (may already be quantized)
- `llama3.2:1b-instruct` - Instruction-tuned version

## How to Use Quantized Models

### Option 1: Check if your model is already quantized
```bash
# Check model details
ollama show llama3.2:1b

# The model might already be using quantization internally
```

### Option 2: Use a smaller model variant
```bash
# Try pulling the base model (it might be quantized by default)
ollama pull llama3.2:1b

# Or try the instruct version
ollama pull llama3.2:1b-instruct
```

### Option 3: Use Modelfile to create a quantized version
```bash
# Create a Modelfile
cat > Modelfile << EOF
FROM llama3.2:1b
PARAMETER quantization Q4_0
EOF

# Create the quantized model
ollama create llama3.2:1b-q4 -f Modelfile
```

### Option 4: Use a different smaller model
```bash
# Try even smaller models
ollama pull phi3:mini      # Microsoft's small model
ollama pull tinyllama      # Very small model
ollama pull qwen2:0.5b     # Alibaba's tiny model
```

## Update Your Code

If you create a quantized model, update `src/models.py`:

```python
DEFAULT_LOCAL_MODEL = "qwen2:0.5b"  # Or your quantized model name
```

## Performance Tips

1. **Check current model size**: `ollama show llama3.2:1b` shows the model size
2. **Monitor memory usage**: Quantized models use less RAM
3. **Test speed**: Compare response times between models

## Recommended Approach

1. First, check if `llama3.2:1b` is already optimized
2. If still slow, try creating a Q4 quantized version using Modelfile
3. Consider using an even smaller model like `tinyllama` for fastest responses

