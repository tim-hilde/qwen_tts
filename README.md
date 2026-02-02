# Qwen3-TTS Local Demo for Apple Silicon Mac

This project adapts the [Qwen3-TTS HuggingFace Space](https://huggingface.co/spaces/Qwen/Qwen3-TTS) to run locally on Apple Silicon Macs (M1, M2, M3, M4) using MPS (Metal Performance Shaders) acceleration.

## Features

Three powerful TTS modes using 1.7B parameter models:
- **Voice Design**: Create custom voices using natural language descriptions
- **Voice Clone (Base)**: Clone any voice from a reference audio sample
- **TTS (CustomVoice)**: Generate speech with predefined speakers and optional style instructions

## Model

This application uses the **1.7B parameter models** exclusively for highest quality output:
- VoiceDesign 1.7B
- Base 1.7B
- CustomVoice 1.7B

## Requirements

- **macOS with Apple Silicon (M1/M2/M3/M4)** - Required for MPS acceleration
- **macOS 12.3 or later** - Required for MPS support
- Python 3.10 or higher
- `uv` package manager
- HuggingFace account and token (for model downloads)

**Note**: This application specifically requires Apple Silicon and will not run on Intel Macs or other platforms.

## Installation

### 1. Install `uv` (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone or navigate to this repository

```bash
cd qwen_tts
```

### 3. Create a `.env` file with your HuggingFace token

```bash
cp .env.example .env
```

Edit `.env` and add your HuggingFace token:
```
HF_TOKEN=your_actual_token_here
```

Get your token from: https://huggingface.co/settings/tokens

### 4. Install dependencies using `uv`

```bash
# Create virtual environment and install dependencies
uv sync

# Or if you prefer to install manually:
uv venv
source .venv/bin/activate  # On macOS/Linux
uv pip install -e .
```

## Usage

### Running the Application

```bash
# Activate the virtual environment (if not already activated)
source .venv/bin/activate

# Run the application
python app.py
```

The Gradio interface will launch and be accessible at: http://127.0.0.1:7860

### First Run

On the first run, the application will download all 1.7B model weights (~10-12 GB total). This may take some time depending on your internet connection. Models are cached locally, so subsequent runs will be much faster.

### Apple Silicon (MPS) Acceleration

The application is configured to use Apple's Metal Performance Shaders (MPS) for GPU acceleration. If MPS is not available, the application will exit with an error message. Ensure you have:
- An Apple Silicon Mac (M1/M2/M3/M4)
- macOS 12.3 or later
- PyTorch with MPS support installed

## Memory Requirements

All three 1.7B models loaded simultaneously require approximately:
- **Minimum**: 16 GB RAM (may swap to disk, slower performance)
- **Recommended**: 32 GB RAM or more
- **Total model memory**: ~10-12 GB when loaded

If you have limited RAM, you may want to modify `app.py` to implement lazy loading (load models only when needed).

## Apple Silicon Optimizations

The application is optimized for Apple Silicon:
- **Requires MPS** (Metal Performance Shaders) for GPU acceleration
- Uses float16 dtype for optimal MPS performance
- Automatically handles attention mechanism fallbacks
- Will not run on non-Apple Silicon hardware

## Supported Languages

- Auto-detect
- Chinese
- English
- Japanese
- Korean
- French
- German
- Spanish
- Portuguese
- Russian

## Predefined Speakers (CustomVoice mode)

- Aiden
- Dylan
- Eric
- Ono_anna
- Ryan
- Serena
- Sohee
- Uncle_fu
- Vivian

## Troubleshooting

### Models fail to download
- Ensure your HuggingFace token has read access
- Check your internet connection
- Some models may be gated - you may need to accept terms on HuggingFace

### Out of memory errors
- Try closing other applications
- Restart your Mac to free up RAM
- Consider modifying the code to load models on-demand (lazy loading)

### Slow generation
- First generation may be slower while models are loading to GPU
- Typical generation time: 5-15 seconds for short texts on Apple Silicon
- Ensure MPS is being used (check startup messages)

### MPS not detected / Application exits immediately
- Ensure you have an Apple Silicon Mac (M1/M2/M3/M4), not Intel
- Ensure macOS 12.3 or later
- Update PyTorch: `uv pip install --upgrade torch torchaudio`
- Verify MPS support in Python: `python -c "import torch; print(torch.backends.mps.is_available())"`

## Project Structure

```
qwen_tts/
├── app.py              # Main application
├── pyproject.toml      # Project configuration and dependencies
├── .env                # Environment variables (not in git)
├── .env.example        # Example environment file
├── .gitignore          # Git ignore patterns
└── README.md           # This file
```

## Credits

- Original model and HuggingFace Space by [Alibaba Qwen Team](https://github.com/QwenLM/Qwen3-TTS)
- Adapted for local Apple Silicon execution

## License

This project follows the same license as the original Qwen3-TTS model. Please refer to the [official repository](https://github.com/QwenLM/Qwen3-TTS) for license details.
