# Whisper-large-v3 Chinese Transcription → English Speech

A Streamlit research demo that transcribes whispered Chinese audio with **OpenAI Whisper-large-v3**, optionally applies conservative local Qwen3 correction, translates the transcript into English, and generates English speech with Edge TTS.

**Active application:** `app.py`  
**Repository:** https://github.com/pradeep14012004/whisper-speech-conversion

> The active ASR model is the full Whisper-large-v3 checkpoint. Earlier Whisper-small LoRA and audio-visual adapter experiments remain in the repository for reproducibility but are not loaded by the active app. Video is optional and used only for preview.

## Pipeline overview

```mermaid
flowchart TD
    A["Chinese audio upload"] --> B["Mono mix + resample to 16 kHz"]
    B --> C["Overlapping 30-second windows"]
    C --> D["OpenAI Whisper-large-v3"]
    D --> E["Mandarin transcript"]
    E --> F["Optional conservative Qwen3 correction"]
    F --> G["NLLB-200 Chinese → English"]
    G --> H["Edge TTS"]
    H --> I["English MP3"]
    V["Optional matching video"] --> P["OpenCV preview frames only"]
```

### Active transcription configuration

The application loads `openai/whisper-large-v3` using Hugging Face Transformers (`WhisperProcessor` and `WhisperForConditionalGeneration`). The default model can be overridden with the `WHISPER_MODEL` environment variable.

- Mandarin transcription: `language="chinese"`, `task="transcribe"`.
- Beam search: `num_beams=5`.
- Maximum generated tokens per window: 448.
- Long audio: sequential 30-second windows with a 5-second overlap; matching text is merged at chunk boundaries.
- Maximum accepted audio duration: 120 seconds.
- Device selection: CUDA, Apple MPS, then CPU.
- Model weights use FP16 on CUDA/MPS and FP32 on CPU; input features are cast to the model dtype.

Whisper's model card describes a 30-second receptive field and recommends 30-second chunks with a small overlap for chunked long-form transcription. The app uses a straightforward sliding-window implementation because it keeps memory use bounded and works with the existing Transformers model API. See the [Whisper-large-v3 model card](https://huggingface.co/openai/whisper-large-v3).

### Video behavior

Video is optional. When a matching video is supplied, OpenCV extracts representative grayscale frames for visual preview. Those frames are **not** passed into Whisper-large-v3. An audio-only upload is sufficient to run transcription, translation and speech generation.

### Translation and speech

After ASR, the application runs a conservative Mandarin correction step with local Ollama `qwen3:4b`. If Ollama is unavailable or its correction is invalid, the app retains the Whisper transcript. The final Mandarin text is translated to English using the app's NLLB-200 600M translator, then synthesized with Edge TTS using `en-US-AriaNeural`.

This pipeline creates English speech from translated text; it does not restore normal-sounding Chinese from whispers or clone the original speaker's voice.

## Models and components

| Component | Model / path | Purpose |
|---|---|---|
| **Active ASR** | `openai/whisper-large-v3` | Mandarin audio transcription |
| ASR library | Hugging Face Transformers | Loads Whisper processor and model |
| Model override | `WHISPER_MODEL` | Optional model identifier override |
| Optional correction | Ollama `qwen3:4b` | Conservative Mandarin text correction |
| Translation | `facebook/nllb-200-distilled-600M` | Chinese-to-English translation |
| Speech generation | Edge TTS, `en-US-AriaNeural` | English text-to-speech |
| Video preview | OpenCV | Optional video decoding and frame display |
| Audio | Librosa, SoundFile | Audio loading, mono conversion and resampling |
| Interface | Streamlit | Uploads, results, playback, downloads and analytics |

### Legacy research artifacts

The following experiments are retained in the repository but are not loaded by the active `app.py`:

- `outputs/whisper_lora_small/` — PEFT adapter trained for Whisper-small.
- `outputs/whisper_lora_aishell6_2k/` — earlier Whisper-small audio-only LoRA experiment.
- `outputs/av_transcription_full.pt` — earlier audio-visual residual adapter checkpoint.
- The small-model training and AV/fusion evaluation scripts.

These artifacts are architecture-specific to Whisper-small and are not compatible with Whisper-large-v3 as drop-in adapters.

## Checkpoint requirements

The active large-v3 application does **not** require a repository-local ASR LoRA adapter or AV checkpoint. The base Whisper-large-v3 weights and processor are downloaded from Hugging Face on first use and cached locally.

Only the legacy Whisper-small experiments require their old files under `outputs/`, together with their relevant datasets/manifests and checkpoints.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/pradeep14012004/whisper-speech-conversion.git
cd whisper-speech-conversion
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch and project requirements

Install a PyTorch build suitable for your operating system and hardware using the [official PyTorch selector](https://pytorch.org/get-started/locally/). Then install the project requirements:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The application uses Transformers and Accelerate for model loading. The first model load downloads the large-v3 checkpoint, so ensure you have sufficient disk space, memory and network access.

### 4. Optional webcam dependencies

The uploaded audio workflow does not require WebRTC. To enable the optional live webcam/microphone preview and capture:

```bash
python -m pip install streamlit-webrtc av
```

## Run the application

From the repository root:

```bash
python -m streamlit run app.py
```

Streamlit normally prints a local URL such as `http://localhost:8501`.

## Inputs and application behavior

| Input | Accepted formats |
|---|---|
| Audio | WAV, MP3, FLAC, OGG, M4A, AAC |
| Optional video | AVI, MP4, MOV, MKV, WEBM, MPEG, MPG |

Typical workflow:

1. Start the Streamlit app.
2. Upload an audio file. A matching video is optional.
3. Click **Run complete pipeline**.
4. Review the Whisper-large-v3 Mandarin transcript and the conservative Qwen3 correction status.
5. Review the English translation.
6. Play or download the generated English MP3.

The app automatically selects CUDA, Apple MPS or CPU. Whisper-large-v3 is substantially larger and more memory-intensive than Whisper-small. A GPU or Apple Silicon device with adequate available memory is recommended; CPU inference may be slow. On a 16 GB Apple Silicon machine, close other memory-heavy applications before loading the model.

## Training and evaluation

The repository retains its previous Whisper-small research workflow. Those scripts are not part of the active large-v3 inference path and require the corresponding datasets, manifests, adapters and checkpoints.

Examples:

```bash
python scripts/training/train_whisper_lora.py
python scripts/training/train_av_transcription_full.py
python finetune_whisper_lora_2k.py
python scripts/evaluation/score_official_predictions.py
```

Inspect the relevant script and its required paths before running a legacy training or evaluation job.

## Recorded ASR results

The repository contains saved predictions for 3,289 official-test clips. The recorded corpus character error rates (CER; lower is better) are:

| ASR model / saved predictions | Clips | Corpus CER | Exact matches |
|---|---:|---:|---:|
| Whisper-small base | 3,289 | 42.27% | 81 (2.46%) |
| Whisper-small + project LoRA | 3,289 | 40.45% | 92 (2.80%) |
| Whisper-large-v3 base comparison | 3,289 | 18.81% | 798 (24.26%) |

The saved comparison motivated making large-v3 the active ASR model. These are results from the repository's recorded predictions, not a guarantee of performance on every new recording. The historical AV pilot results use a different checkpoint and incomplete visual coverage; they should not be attributed to the active large-v3 app.

See [docs/EVALUATION_RESULTS.md](docs/EVALUATION_RESULTS.md) and [FINAL_RESULTS.txt](FINAL_RESULTS.txt) for details and evaluation caveats.

## Known limitations

- Large-v3 has substantial memory requirements. CPU inference can be slow.
- The app's current ASR path is audio-only; video frames are preview material and do not contribute to recognition.
- Long clips are transcribed as overlapping windows. Text matching at chunk boundaries is approximate; inspect the transcript for repetitions or missing words.
- Translation and English TTS have not been quantitatively evaluated in the committed results.
- Edge TTS requires network access.
- Full datasets, manifests and intermediate video features are not all included. Obtain data separately and follow their licenses.
- The generated English audio is not voice conversion and does not preserve the original speaker's identity or voice.

## Repository layout

```text
whisper-speech-conversion/
├── app.py
├── requirements.txt
├── requirements-server-lock.txt
├── ARCHITECTURE.md
├── FINAL_RESULTS.txt
├── modules/
├── scripts/
│   ├── data_preparation/
│   ├── training/
│   ├── evaluation/
│   ├── translation/
│   └── tts/
├── docs/
│   ├── EVALUATION_RESULTS.md
│   ├── PROJECT_STRUCTURE.md
│   └── architecture.mmd
├── outputs/
└── archive/
```

## Acknowledgements

The application uses OpenAI Whisper, Hugging Face Transformers, PyTorch, Ollama/Qwen3, Meta NLLB-200, Edge TTS, OpenCV, Librosa, SoundFile and Streamlit. PEFT is retained for the legacy Whisper-small training workflows. Review the relevant model, software and dataset licenses before redistributing weights or data.
