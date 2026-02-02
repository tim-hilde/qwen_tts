# Qwen3-TTS Configuration Guide

## Available Models

This application uses the **1.7B parameter models** exclusively for highest quality output.

### Model Types:
1. **VoiceDesign** - Create voices from text descriptions
2. **Base** - Voice cloning from reference audio
3. **CustomVoice** - Predefined speakers with style control

### Models Used:

| Model Type | Size | HuggingFace Repo |
|------------|------|------------------|
| VoiceDesign | 1.7B | Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign |
| Base | 1.7B | Qwen/Qwen3-TTS-12Hz-1.7B-Base |
| CustomVoice | 1.7B | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice |

**Note**: Only 1.7B models are used to ensure consistent high-quality output across all modes.

## Memory Usage Estimates

### Per Model (1.7B with float16):
- **1.7B model**: ~3.4-4 GB RAM per model

### Total when loading all models:
- All 3 models (VoiceDesign + Base + CustomVoice): ~10-12 GB RAM

## Hardware Requirements

- **Required**: Apple Silicon Mac (M1/M2/M3/M4)
- **Required**: macOS 12.3 or later (for MPS support)
- **Minimum RAM**: 16 GB (may experience slowdowns)
- **Recommended RAM**: 32 GB or more

## Lazy Loading Implementation

If you want to reduce memory usage, you can modify `app.py` to load models on-demand instead of at startup. This will reduce idle memory usage but add a delay when first using each feature.

Here's the concept:

```python
# Instead of loading all models at startup, set them to None
voice_design_model = None
base_model = None
custom_voice_model = None

# Then in each generate function, check and load if needed:
def generate_voice_design(text, language, voice_description):
    global voice_design_model
    if voice_design_model is None:
        print("Loading VoiceDesign model...")
        voice_design_model = load_model(
            get_model_path("VoiceDesign", "1.7B"),
            DEVICE,
            DTYPE
        )
    # ... rest of function
```

Apply this same pattern to `generate_voice_clone` and `generate_custom_voice` functions.

## Performance Tips

1. **Ensure MPS is working** - Check startup messages confirm "Using MPS (Apple Silicon GPU)"
2. **Close other applications** to free up RAM and GPU resources
3. **First generation is slower** - Models need to be transferred to GPU memory
4. **Monitor Activity Monitor** - Check memory pressure and GPU usage

## Advanced Configuration

### Custom Model Paths
If you want to use custom model paths or locally saved models, modify the `get_model_path()` function:

```python
def get_model_path(model_type: str, model_size: str) -> str:
    # For local models:
    return f"/path/to/local/models/Qwen3-TTS-12Hz-{model_size}-{model_type}"
    
    # For HuggingFace with custom cache:
    return snapshot_download(
        f"Qwen/Qwen3-TTS-12Hz-{model_size}-{model_type}",
        cache_dir="/custom/cache/path",
        token=HF_TOKEN
    )
```

### Gradio Server Options

Modify the launch parameters in `app.py`:

```python
demo.launch(
    share=False,              # Set to True to create public link
    server_name="127.0.0.1",  # Change to "0.0.0.0" for network access
    server_port=7860,         # Change port if needed
    auth=("user", "pass"),    # Add authentication
    ssl_certfile=None,        # Add SSL certificate
    ssl_keyfile=None,         # Add SSL key
)
```

## Environment Variables

Available environment variables (in `.env` file):

```bash
# Required
HF_TOKEN=your_token_here

# Optional (can be added if needed)
GRADIO_SERVER_PORT=7860
GRADIO_SERVER_NAME=127.0.0.1
MODEL_CACHE_DIR=/path/to/cache
```
