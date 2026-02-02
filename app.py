# coding=utf-8
# Qwen3-TTS Demo for Apple Silicon Mac
# Adapted from HuggingFace Spaces version
# Supports: Voice Design, Voice Clone (Base), TTS (CustomVoice)

import os
import subprocess
import tempfile

import gradio as gr
import numpy as np
import scipy.io.wavfile as wavfile
import torch
from dotenv import load_dotenv
from huggingface_hub import login, snapshot_download
from qwen_tts import Qwen3TTSModel

# Load environment variables
load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    login(token=HF_TOKEN)
else:
    print(
        "Warning: HF_TOKEN not found. You may need to login manually if models are gated."
    )


# Device and dtype configuration for Apple Silicon
def get_device_and_dtype():
    """Determine the best device and dtype for Apple Silicon."""
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS (Metal Performance Shaders) is not available on this system.\n"
            "This application requires Apple Silicon Mac with macOS 12.3 or later.\n"
            "Please ensure you have:\n"
            "  1. An Apple Silicon Mac (M1/M2/M3/M4)\n"
            "  2. macOS 12.3 or later\n"
            "  3. PyTorch with MPS support: pip install torch>=2.0.0"
        )

    device = "mps"
    # MPS has limited bfloat16 support, use float16
    dtype = torch.float16
    print("Using MPS (Apple Silicon GPU) with float16")
    return device, dtype


DEVICE, DTYPE = get_device_and_dtype()

# Check if yap is installed for voice cloning
def check_yap_installed():
    """Check if yap is installed on the system."""
    try:
        result = subprocess.run(
            ["which", "yap"], capture_output=True, text=True, check=False
        )
        return result.returncode == 0
    except Exception:
        return False

print("\nChecking for yap (transcription tool)...")
if check_yap_installed():
    print("✓ yap is installed and ready for voice cloning")
else:
    print("✗ yap is not installed")
    print("  Voice cloning will not work without it.")
    print("  Install with: brew install finnvoor/tools/yap")

# Model size - using only 1.7B for best quality
MODEL_SIZE = "1.7B"

# Speaker and language choices for CustomVoice model
SPEAKERS = [
    "Aiden",
    "Dylan",
    "Eric",
    "Ono_anna",
    "Ryan",
    "Serena",
    "Sohee",
    "Uncle_fu",
    "Vivian",
]
LANGUAGES = [
    "Auto",
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
    "Portuguese",
    "Russian",
]


def get_model_path(model_type: str, model_size: str) -> str:
    """Get model path based on type and size."""
    return snapshot_download(
        f"Qwen/Qwen3-TTS-12Hz-{model_size}-{model_type}", token=HF_TOKEN
    )


def load_model(model_path: str, device: str, dtype: torch.dtype):
    """Load a model with appropriate settings for the device."""
    try:
        # Try to load with flash-attn if available (likely not on Mac)
        model = Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
            token=HF_TOKEN,
            attn_implementation="flash_attention_2",
        )
        print(f"Loaded model with flash_attention_2")
    except Exception as e:
        print(f"Flash attention not available, using default attention: {e}")
        # Fallback to default attention
        model = Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
            token=HF_TOKEN,
        )
        print(f"Loaded model with default attention")
    return model


# ============================================================================
# GLOBAL MODEL LOADING - Load 1.7B models only
# ============================================================================
print("Loading models...")
print(f"Device: {DEVICE}, Dtype: {DTYPE}")

# Voice Design model (1.7B)
print("\nLoading VoiceDesign 1.7B model...")
try:
    voice_design_model = load_model(
        get_model_path("VoiceDesign", "1.7B"), DEVICE, DTYPE
    )
    print("✓ VoiceDesign 1.7B loaded successfully")
except Exception as e:
    print(f"✗ Failed to load VoiceDesign 1.7B: {e}")
    voice_design_model = None

# Base (Voice Clone) model - 1.7B
print("\nLoading Base 1.7B model...")
try:
    base_model = load_model(get_model_path("Base", "1.7B"), DEVICE, DTYPE)
    print("✓ Base 1.7B loaded successfully")
except Exception as e:
    print(f"✗ Failed to load Base 1.7B: {e}")
    base_model = None

# CustomVoice model - 1.7B
print("\nLoading CustomVoice 1.7B model...")
try:
    custom_voice_model = load_model(
        get_model_path("CustomVoice", "1.7B"), DEVICE, DTYPE
    )
    print("✓ CustomVoice 1.7B loaded successfully")
except Exception as e:
    print(f"✗ Failed to load CustomVoice 1.7B: {e}")
    custom_voice_model = None

print("\n" + "=" * 60)
print("Model loading complete!")
print("=" * 60 + "\n")

# ============================================================================


def _normalize_audio(wav, eps=1e-12, clip=True):
    """Normalize audio to float32 in [-1, 1] range."""
    x = np.asarray(wav)

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min < 0:
            y = x.astype(np.float32) / max(abs(info.min), info.max)
        else:
            mid = (info.max + 1) / 2.0
            y = (x.astype(np.float32) - mid) / mid
    elif np.issubdtype(x.dtype, np.floating):
        y = x.astype(np.float32)
        m = np.max(np.abs(y)) if y.size else 0.0
        if m > 1.0 + 1e-6:
            y = y / (m + eps)
    else:
        raise TypeError(f"Unsupported dtype: {x.dtype}")

    if clip:
        y = np.clip(y, -1.0, 1.0)

    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)

    return y


def _audio_to_tuple(audio):
    """Convert Gradio audio input to (wav, sr) tuple."""
    if audio is None:
        return None

    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], int):
        sr, wav = audio
        wav = _normalize_audio(wav)
        return wav, int(sr)

    if isinstance(audio, dict) and "sampling_rate" in audio and "data" in audio:
        sr = int(audio["sampling_rate"])
        wav = _normalize_audio(audio["data"])
        return wav, sr

    return None


def generate_voice_design(
    text, language, voice_description, progress=gr.Progress(track_tqdm=True)
):
    """Generate speech using Voice Design model (1.7B only)."""
    if voice_design_model is None:
        return None, "Error: Voice Design model not loaded."

    if not text or not text.strip():
        return None, "Error: Text is required."
    if not voice_description or not voice_description.strip():
        return None, "Error: Voice description is required."

    try:
        wavs, sr = voice_design_model.generate_voice_design(
            text=text.strip(),
            language=language,
            instruct=voice_description.strip(),
            non_streaming_mode=True,
            max_new_tokens=2048,
        )
        return (sr, wavs[0]), "Voice design generation completed successfully!"
    except Exception as e:
        return None, f"Error: {type(e).__name__}: {e}"


def map_language_to_locale(language):
    """
    Map Gradio language selection to yap locale format.
    
    Args:
        language: Language string from Gradio dropdown
        
    Returns:
        str: Locale code for yap (e.g., 'en-US', 'zh-CN') or None if Auto
    """
    language_map = {
        "Chinese": "zh-CN",
        "English": "en-US",
        "Japanese": "ja-JP",
        "Korean": "ko-KR",
        "French": "fr-FR",
        "German": "de-DE",
        "Spanish": "es-ES",
        "Portuguese": "pt-PT",
        "Russian": "ru-RU",
    }
    return language_map.get(language)


def transcribe_audio_with_yap(audio_tuple, language):
    """
    Transcribe audio using yap CLI tool.

    Args:
        audio_tuple: (wav_data, sample_rate) tuple
        language: Language for transcription (required, cannot be "Auto")

    Returns:
        str: Transcribed text or error message
    """
    if not check_yap_installed():
        return (
            None,
            "yap is not installed. Install it with: brew install finnvoor/tools/yap",
        )

    # Get locale from language
    locale = map_language_to_locale(language)
    if not locale:
        return (
            None,
            'Please select a specific language. "Auto" is not supported for voice cloning (yap requires a locale).',
        )

    wav_data, sr = audio_tuple

    # Create a temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_path = tmp_file.name

    try:
        # Save audio to temporary file
        import scipy.io.wavfile as wavfile

        # Convert float32 to int16 for WAV file
        wav_int16 = (wav_data * 32767).astype(np.int16)
        wavfile.write(tmp_path, sr, wav_int16)

        # Build yap command with locale
        yap_cmd = ["yap", tmp_path, "--locale", locale]
        print(f"Transcribing with locale: {locale}")

        # Run yap transcription
        result = subprocess.run(
            yap_cmd, capture_output=True, text=True, check=True, timeout=60
        )

        transcript = result.stdout.strip()
        return transcript, None

    except subprocess.TimeoutExpired:
        return None, "Transcription timed out after 60 seconds"
    except subprocess.CalledProcessError as e:
        return None, f"yap transcription failed: {e.stderr}"
    except Exception as e:
        return None, f"Error during transcription: {str(e)}"
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def generate_voice_clone(
    ref_audio,
    target_text,
    language,
    progress=gr.Progress(track_tqdm=True),
):
    """Generate speech using Base (Voice Clone) model - 1.7B."""
    if base_model is None:
        return None, "Error: Base 1.7B model not loaded."

    if not target_text or not target_text.strip():
        return None, "Error: Target text is required."

    audio_tuple = _audio_to_tuple(ref_audio)
    if audio_tuple is None:
        return None, "Error: Reference audio is required."

    # Auto-transcribe the reference audio with language hint
    transcript, error = transcribe_audio_with_yap(audio_tuple, language)
    if error:
        return None, f"Error: {error}"
    ref_text = transcript
    print(f"Auto-transcribed reference text: {ref_text}")

    try:
        wavs, sr = base_model.generate_voice_clone(
            text=target_text.strip(),
            language=language,
            ref_audio=audio_tuple,
            ref_text=ref_text,
            max_new_tokens=2048,
        )

        return (sr, wavs[0]), "Voice clone generation completed successfully!"
    except Exception as e:
        return None, f"Error: {type(e).__name__}: {e}"


def generate_custom_voice(
    text, language, speaker, instruct, progress=gr.Progress(track_tqdm=True)
):
    """Generate speech using CustomVoice model - 1.7B."""
    if custom_voice_model is None:
        return None, "Error: CustomVoice 1.7B model not loaded."

    if not text or not text.strip():
        return None, "Error: Text is required."
    if not speaker:
        return None, "Error: Speaker is required."

    try:
        wavs, sr = custom_voice_model.generate_custom_voice(
            text=text.strip(),
            language=language,
            speaker=speaker.lower().replace(" ", "_"),
            instruct=instruct.strip() if instruct else None,
            non_streaming_mode=True,
            max_new_tokens=2048,
        )
        return (sr, wavs[0]), "Generation completed successfully!"
    except Exception as e:
        return None, f"Error: {type(e).__name__}: {e}"


# Build Gradio UI
def build_ui():
    theme = gr.themes.Soft(
        font=[gr.themes.GoogleFont("Source Sans Pro"), "Arial", "sans-serif"],
    )

    css = """
    .gradio-container {max-width: none !important;}
    .tab-content {padding: 20px;}
    """

    with gr.Blocks(theme=theme, css=css, title="Qwen3-TTS Demo") as demo:
        gr.Markdown(
            f"""
# Qwen3-TTS Demo
A unified Text-to-Speech demo featuring three powerful modes:
- **Voice Design**: Create custom voices using natural language descriptions
- **Voice Clone (Base)**: Clone any voice from a reference audio
- **TTS (CustomVoice)**: Generate speech with predefined speakers and optional style instructions

Built with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by Alibaba Qwen Team.

**Running on**: {DEVICE.upper()} with {DTYPE}
"""
        )

        with gr.Tabs():
            # Tab 1: Voice Design (Default, 1.7B only)
            with gr.Tab("Voice Design"):
                gr.Markdown("### Create Custom Voice with Natural Language")
                with gr.Row():
                    with gr.Column(scale=2):
                        design_text = gr.Textbox(
                            label="Text to Synthesize",
                            lines=4,
                            placeholder="Enter the text you want to convert to speech...",
                            value="It's in the top drawer... wait, it's empty? No way, that's impossible! I'm sure I put it there!",
                        )
                        design_language = gr.Dropdown(
                            label="Language",
                            choices=LANGUAGES,
                            value="Auto",
                            interactive=True,
                        )
                        design_instruct = gr.Textbox(
                            label="Voice Description",
                            lines=3,
                            placeholder="Describe the voice characteristics you want...",
                            value="Speak in an incredulous tone, but with a hint of panic beginning to creep into your voice.",
                        )
                        design_btn = gr.Button(
                            "Generate with Custom Voice", variant="primary"
                        )

                    with gr.Column(scale=2):
                        design_audio_out = gr.Audio(
                            label="Generated Audio", type="numpy"
                        )
                        design_status = gr.Textbox(
                            label="Status", lines=2, interactive=False
                        )

                design_btn.click(
                    generate_voice_design,
                    inputs=[design_text, design_language, design_instruct],
                    outputs=[design_audio_out, design_status],
                )

                # Tab 2: Voice Clone (Base)
            with gr.Tab("Voice Clone (Base)"):
                gr.Markdown(
                    """### Clone Voice from Reference Audio
                    
            The reference audio will be automatically transcribed using `yap`.
            No manual transcript needed!"""
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        clone_ref_audio = gr.Audio(
                            label="Reference Audio (Upload a voice sample to clone)",
                            type="numpy",
                        )
                        clone_target_text = gr.Textbox(
                            label="Target Text (Text to synthesize with cloned voice)",
                            lines=4,
                            placeholder="Enter the text you want the cloned voice to speak...",
                        )

                    with gr.Column(scale=2):
                        clone_language = gr.Dropdown(
                            label="Language (Required for transcription)",
                            choices=LANGUAGES,
                            value="English",
                            interactive=True,
                            info='Select the language of the reference audio. "Auto" is not supported.',
                        )
                        clone_btn = gr.Button("Clone & Generate", variant="primary")
                        clone_audio_out = gr.Audio(
                            label="Generated Audio", type="numpy"
                        )

                with gr.Row():
                    clone_status = gr.Textbox(
                        label="Status", lines=4, interactive=False
                    )

                clone_btn.click(
                    generate_voice_clone,
                    inputs=[
                        clone_ref_audio,
                        clone_target_text,
                        clone_language,
                    ],
                    outputs=[clone_audio_out, clone_status],
                )

            # Tab 3: TTS (CustomVoice)
            with gr.Tab("TTS (CustomVoice)"):
                gr.Markdown("### Text-to-Speech with Predefined Speakers")
                with gr.Row():
                    with gr.Column(scale=2):
                        tts_text = gr.Textbox(
                            label="Text to Synthesize",
                            lines=4,
                            placeholder="Enter the text you want to convert to speech...",
                            value="Hello! Welcome to Text-to-Speech system. This is a demo of our TTS capabilities.",
                        )
                        with gr.Row():
                            tts_language = gr.Dropdown(
                                label="Language",
                                choices=LANGUAGES,
                                value="English",
                                interactive=True,
                            )
                            tts_speaker = gr.Dropdown(
                                label="Speaker",
                                choices=SPEAKERS,
                                value="Ryan",
                                interactive=True,
                            )
                        tts_instruct = gr.Textbox(
                            label="Style Instruction (Optional)",
                            lines=2,
                            placeholder="e.g., Speak in a cheerful and energetic tone",
                        )
                        tts_btn = gr.Button("Generate Speech", variant="primary")

                    with gr.Column(scale=2):
                        tts_audio_out = gr.Audio(label="Generated Audio", type="numpy")
                        tts_status = gr.Textbox(
                            label="Status", lines=2, interactive=False
                        )

                tts_btn.click(
                    generate_custom_voice,
                    inputs=[
                        tts_text,
                        tts_language,
                        tts_speaker,
                        tts_instruct,
                    ],
                    outputs=[tts_audio_out, tts_status],
                )

        gr.Markdown(
            """
---
**Note**: This is running locally on your Mac. Generation time depends on your hardware.
For longer texts, please split them into smaller segments.
"""
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)
