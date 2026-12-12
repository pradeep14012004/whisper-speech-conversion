# Project Architecture

## 1. Purpose and scope

The active Streamlit app in `app.py` transcribes whispered Mandarin audio with **OpenAI Whisper-large-v3**, optionally applies conservative local Qwen3 correction, translates the selected Chinese transcript into English, and synthesizes English speech.

Video is optional and is used only for frame preview. The active ASR path is audio-only. The application does not restore normal-sounding Chinese from whispers and does not clone or preserve the original speaker's voice.

## 2. Active data flow

```mermaid
flowchart TD
    A["Chinese audio upload"] --> B["Mono mix + resample to 16 kHz"]
    B --> C["Overlapping 30-second windows"]
    C --> D["OpenAI Whisper-large-v3"]
    D --> E["Mandarin transcript"]
    E --> F["Optional conservative Qwen3 correction"]
    F --> G["NLLB-200 Chinese → English"]
    G --> H["Edge TTS · en-US-AriaNeural"]
    H --> I["English MP3"]
    V["Optional matching video"] --> P["OpenCV frame preview only"]
```

The app accepts audio clips up to 120 seconds, converts them to mono 16 kHz, and transcribes them using sequential 30-second windows with a 5-second overlap. The overlapping text is merged at segment boundaries. Model generation uses Mandarin transcription, beam search (`num_beams=5`) and up to 420 new tokens per window.

The optional video is decoded by OpenCV and sampled for preview; those frames are not fed into the active Whisper-large-v3 model.

## 3. Models and components

| Component | Model/configuration | Role |
|---|---|---|
| **Active ASR** | `openai/whisper-large-v3` | Full Mandarin audio transcription |
| ASR library | Hugging Face Transformers | Whisper processor and conditional generation model |
| Model override | `WHISPER_MODEL` | Optional model identifier override; defaults to large-v3 |
| Optional correction | Ollama `qwen3:4b` | Conservative Mandarin transcript correction |
| Translation | `facebook/nllb-200-distilled-600M` | Chinese-to-English translation |
| Speech generation | Edge TTS `en-US-AriaNeural` | Synthesizes English speech |
| Video preview | OpenCV | Optional video decoding and frame display |
| Audio | Librosa, SoundFile | Audio loading and preprocessing |
| UI | Streamlit | Uploads, transcription, translation, playback and downloads |

### Legacy Whisper-small experiments

The repository retains earlier experiments using:

- `openai/whisper-small` with a PEFT LoRA adapter;
- a second Whisper-small audio-only LoRA adapter;
- `AVResidualAdapter` and the saved AV checkpoint;
- token-level fusion and historical training/evaluation scripts.

These components remain for reproducibility but are **not loaded by the active `app.py`**. Their adapter and AV weights were trained for Whisper-small and cannot be attached to Whisper-large-v3 as drop-in modules.

## 4. Checkpoints and runtime loading

The active app does not require a repository-local ASR adapter or AV checkpoint. It downloads `openai/whisper-large-v3` and its processor from Hugging Face on first use and caches them through Streamlit's `st.cache_resource`.

The model loads with FP16 weights on CUDA or Apple MPS and FP32 weights on CPU. Input features are cast to the loaded model's dtype. CUDA is preferred when available, followed by Apple MPS and CPU.

Whisper-large-v3 is substantially more memory-intensive than Whisper-small. A supported GPU or Apple Silicon device with adequate available memory is recommended; CPU inference may be slow.

## 5. How to run

Install PyTorch for the local platform, install the project dependencies, and start Streamlit:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The local browser URL is typically `http://localhost:8501`. The initial model load downloads the large-v3 weights and processor.

## 6. Dataset and legacy training dependencies

The interactive large-v3 app does not require the old training data or adapters. Legacy Whisper-small training and AV evaluation scripts may require datasets, manifests, video features and checkpoints that are not included in the repository. Check each script's paths and hardware requirements before running it.

## 7. Evaluation status

The repository records an official-test comparison over 3,289 clips: Whisper-small base CER 42.27%, Whisper-small plus project LoRA CER 40.45%, and Whisper-large-v3 CER 18.81%. These are saved historical predictions and do not guarantee the same performance on new input recordings.

Historical AV pilot scores refer to a separate checkpoint and incomplete visual coverage. They must not be attributed to the active Whisper-large-v3 app. Translation and generated speech have not been quantitatively evaluated in the committed results.
