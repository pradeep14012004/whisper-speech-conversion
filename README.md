# Chinese Whisper Transcription → English Speech

A Streamlit research demo that takes **whispered Chinese audio and an optional matching video**, transcribes the audio with **OpenAI Whisper-large-v3**, translates the Chinese transcript into English, and synthesizes English speech. The active application uses the full large-v3 checkpoint; earlier Whisper-small LoRA and audio-visual adapter experiments remain in the repository for research and evaluation.

**Active application:** `app.py`  
**Repository:** https://github.com/pradeep14012004/whisper-speech-conversion

> **Current scope:** Chinese ASR → English text translation → English text-to-speech. This application does **not** convert whispered Chinese into normal-sounding Chinese speech and does not clone the original speaker's voice.

---

## Table of contents

- [Pipeline overview](#pipeline-overview)
- [Models and components](#models-and-components)
- [Checkpoint requirements](#checkpoint-requirements)
- [Installation](#installation)
- [Run the application](#run-the-application)
- [Inputs and application behavior](#inputs-and-application-behavior)
- [Training and evaluation](#training-and-evaluation)
- [Recorded ASR results](#recorded-asr-results)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Integrations not currently in main](#integrations-not-currently-in-main)

---

## Pipeline overview

The active `app.py` uses one local `openai/whisper-large-v3` model for audio transcription. The older Whisper-small LoRA, AV adapter and token-fusion experiments are retained in the repository for reproducibility, but are not loaded by the active app. Groq is **not** part of the committed application on the `main` branch.

~~~mermaid
flowchart TD
    A["Whispered Chinese audio"] --> B["Mono audio, resample to 16 kHz"]
    B --> C["Whisper-large-v3"]
    C --> D["Chinese transcript"]
    D --> E["Selected translation backend"]
    E --> F["English translation"]
    F --> G["Edge TTS"]
    G --> H["English speech"]
    V["Optional matching video"] --> I["OpenCV frame preview"]
~~~

### Active transcription path

The active app loads `openai/whisper-large-v3` through Hugging Face Transformers and runs Mandarin transcription directly from the 16 kHz audio input. It uses beam search (`num_beams=5`) and a 128-token generation limit. The model is selected through the `WHISPER_MODEL` environment variable, which defaults to `openai/whisper-large-v3`.

The full large-v3 model replaces the old active small-model inference path. The Whisper-small LoRA adapters and AV residual checkpoint were trained for the small model's architecture and are therefore **not combined with large-v3**. They remain available for the historical training/evaluation scripts. The uploaded video is still decoded and representative frames are displayed in the UI, but the active large-v3 transcription is audio-only.

### Audio and video preprocessing

- Audio is read, mixed to mono when multichannel, and resampled to 16 kHz.
- Audio longer than **120 seconds** is rejected.
- Optional video is decoded by OpenCV and representative grayscale frames are displayed for inspection.
- Video frames are **not** fed into the active Whisper-large-v3 model.

### Qwen3 as the primary local translator

The app uses the local Ollama `qwen3:4b` model as the default English translation backend for the final Mandarin transcript. An optional local NLLB translation path remains available for comparison and fallback use.

Behavior:

- uses the local Ollama server (`http://127.0.0.1:11434` by default),
- runs only when the selected translation backend is `Qwen3 4B (Recommended)`,
- keeps the original large-v3 transcript unless Qwen3 correction is accepted and enabled,
- translates only the final selected Mandarin transcript,
- falls back safely to the original transcript if Ollama is unavailable or the model returns invalid output.

### Optional NLLB translation backend

Meta's `facebook/nllb-200-distilled-600M` remains available as an alternative backend for Chinese-to-English translation. It uses the source language code `zho_Hans` and the target language code `eng_Latn`, with the model and tokenizer loaded lazily and cached locally.

The app does not trigger both translation backends automatically; the selected translation model is the only one that executes for a given run.

### Translation and speech generation

The final selected Mandarin transcript is passed to the selected English translation backend. The English text is then synthesized with Edge TTS using the voice `en-US-AriaNeural`.

The Qwen3 translation path runs locally through Ollama without requiring paid APIs. The NLLB path remains local and CPU/MPS-compatible, and it is only used when the user selects it in the Streamlit translation picker.

Translation and TTS operate on text; they do not modify the Whisper model or improve the acoustic transcription weights.

---

## Models and components

| Component | Model / path | Purpose |
|---|---|---|
| **Active ASR** | `openai/whisper-large-v3` | Full Mandarin audio transcription model used by `app.py` |
| Legacy ASR baseline | `openai/whisper-small` | Earlier small-model research baseline |
| Legacy ASR adapter | `outputs/whisper_lora_small/` | PEFT LoRA adaptation for Whisper-small; not loaded by active app |
| Legacy AV adapter | `outputs/av_transcription_full.pt` | Historical small-model visual encoder and gated residual fusion |
| Legacy 2k audio adapter | `outputs/whisper_lora_aishell6_2k/` | Earlier Whisper-small audio-only LoRA experiment |
| Translation | `qwen3:4b` (Ollama) or `facebook/nllb-200-distilled-600M` | Chinese-to-English text translation |
| Speech generation | Edge TTS, `en-US-AriaNeural` | English text-to-speech |
| Deep learning | PyTorch, Transformers | Model loading and inference |
| Video | OpenCV | Optional video decoding and frame preview |
| Audio | Librosa, SoundFile | Audio reading and resampling |
| Interface | Streamlit | Uploads, webcam preview/capture, predictions, playback and downloads |

The AV adapter and LoRA checkpoints are retained for historical experiments only. They are not part of the active large-v3 inference path.

---

irectory and will raise a missing-adapter error until the 2k adapter is supplied locally.

The root-level script `finetune_whisper_lora_2k.py` is configured to create `outputs/whisper_lora_aishell6_2k/`. It requires:
- `data/aishell6_lora_2k/manifest.csv` with train/valid rows, audio paths and transcripts.
- An initial adapter at `outputs/whisper_lora_aishell6_pilot/`.

Those inputs and the generated 2k adapter are not included in the tracked `main` branch directory listing. Obtain or generate them separately before running the active app.

The base Whisper, translation and tokenizer assets are downloaded from Hugging Face on first use and cached locally.

---

## Installation

### 1. Clone the repository

~~~bash
git clone https://github.com/pradeep14012004/whisper-speech-conversion.git
cd whisper-speech-conversion
~~~

### 2. Create and activate an environment

~~~bash
python -m venv .venv
~~~

macOS / Linux:

~~~bash
source .venv/bin/activate
~~~

Windows PowerShell:

~~~powershell
.venv\Scripts\Activate.ps1
~~~

### 3. Install PyTorch and project requirements

Install a PyTorch build compatible with your machine first. See the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The application selects CUDA when available, otherwise Apple MPS when available, and otherwise CPU.

Then install the repository requirements:

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

The requirements file is a minimal, unpinned runtime list; install a PyTorch version compatible with your Python and hardware. For a production or reproducible experiment, use a tested lock file and record the exact software versions.

### 4. Optional live webcam dependencies

The standard file-upload workflow does not require WebRTC. To enable the optional live webcam/microphone interface, install:

~~~bash
python -m pip install streamlit-webrtc av
~~~

If these optional packages are unavailable, the app can still be used with uploaded audio and video.

---

## Run the application

From the repository root:

~~~bash
python -m streamlit run app.py
~~~

Open the local URL printed by Streamlit, usually:

~~~text
http://localhost:8501
~~~

The first run may download the Whisper-large-v3 checkpoint and the selected translation model. Ensure there is sufficient disk space and network access. Large-v3 is substantially larger and more memory-intensive than Whisper-small.

---

## Inputs and application behavior

### Supported uploaded files

| Input | Formats accepted by the app |
|---|---|
| Audio | WAV, MP3, FLAC, OGG, M4A, AAC |
| Video | AVI, MP4, MOV, MKV, WEBM, MPEG, MPG |

Video is optional in the active large-v3 pipeline. When supplied, it is used for preview only; transcription is performed from audio.

### Typical workflow

1. Launch the Streamlit app.
2. Upload whispered Chinese audio and its matching video, or use the optional webcam capture when the WebRTC dependencies are installed.
3. Click **Run complete pipeline**.
4. Review the Whisper-large-v3 Chinese transcript.
5. Review the selected Chinese text.
6. Review the English translation.
7. Play or download the generated English MP3.

The app can optionally detect local sample files named `hf_test_sample.wav` and `sample_video.mp4` in the repository root. These are not required; the normal workflow is to upload a matching pair.

The application automatically chooses the inference device:
- CUDA, if available.
- Apple MPS, if available.
- CPU otherwise.

Training scripts may have stricter hardware requirements than inference scripts; inspect the relevant script before running it.

---

## Training and evaluation

Run scripts from the repository root. Training and offline evaluation require the corresponding datasets, manifests, video features and checkpoints, which are not all included in the repository.

### Train the original Whisper LoRA

~~~bash
python scripts/training/train_whisper_lora.py
~~~

The script reads `outputs/training_manifest.csv` and writes the adapter to `outputs/whisper_lora_small/`. Review the script's sampling and training settings before using it for a full experiment.

### Train the full AV adapter

~~~bash
python scripts/training/train_av_transcription_full.py
~~~

This script expects CUDA and prepared training manifests/video features. It uses the original Whisper LoRA adapter and writes `outputs/av_transcription_full.pt`. Confirm the input paths and training configuration in the script before starting.

### Fine-tune the 2k audio LoRA

~~~bash
python finetune_whisper_lora_2k.py
~~~

This script requires the AISHELL-6 2k manifest and the initial pilot adapter described in [Checkpoint requirements](#checkpoint-requirements). It writes `outputs/whisper_lora_aishell6_2k/`, the second adapter expected by the active app.

### Recompute official-test ASR metrics

~~~bash
python scripts/evaluation/score_official_predictions.py
~~~

The scorer uses the tracked official-test prediction CSVs, checks the clip/reference alignment, and reports CER, exact matches, empty outputs and per-speaker CER.

A legacy scorer is also available:

~~~bash
python score_test.py
~~~

The legacy scorer may apply OpenCC Traditional-to-Simplified normalization. Do not mix its scores with the NFKC/alphanumeric-normalized scores below.

---

## Recorded ASR results

The repository contains three saved official-test prediction CSVs, each with **3,289 clips** and **65,134 normalized reference characters**. The reported figures were recomputed using:
1. Unicode NFKC normalization.
2. Lowercasing.
3. Retaining Unicode letters and numbers while removing punctuation, whitespace and symbols.
4. Corpus CER = total character edit distance divided by total normalized reference characters.

| ASR model / saved predictions | Test clips | Corpus CER ↓ | Exact matches |
|---|---:|---:|---:|
| Whisper-small base | 3,289 | 42.27% | 81 (2.46%) |
| Whisper-small + project LoRA | 3,289 | 40.45% | 92 (2.80%) |
| Whisper-large-v3 base comparison | 3,289 | 18.81% | 798 (24.26%) |

On these saved predictions, the small LoRA improves corpus CER by about 1.82 percentage points compared with unadapted Whisper-small. Whisper-large-v3 performs best in this saved comparison, and it is now the model loaded by the active Streamlit application.

### Per-speaker corpus CER range

| Model | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Whisper-small base | 28.80% | 39.24% | 80.34% |
| Whisper-small + LoRA | 27.57% | 38.93% | 70.07% |
| Whisper-large-v3 | 5.60% | 17.02% | 46.64% |

These values show variation across 28 speaker groups. They do not, by themselves, establish generalization to unseen speakers.

### Historical AV pilot results — separate checkpoint

The historical AV pilot report records the following results for `outputs/av_transcription_pilot.pt`, **not** the active app checkpoint `outputs/av_transcription_full.pt`:

| Split | Audio-only CER | AV CER | Coverage |
|---|---:|---:|---:|
| Validation | 34.3943% | 28.1161% | 2,239 clips |
| Official-test matched subset | 40.6707% | 35.5825% | 2,274 / 3,289 clips (69.14%) |

The pilot report records a 6.2782 percentage-point validation CER reduction (18.25% relative) and an approximately 5.0882 percentage-point reduction on the matched official-test subset (approximately 12.51% relative).

**Do not attribute these pilot scores to `outputs/av_transcription_full.pt`.** The matched official-test AV result excludes examples without available visual features and may have selection bias. A dedicated benchmark for the active full AV checkpoint is still needed.

See [docs/EVALUATION_RESULTS.md](docs/EVALUATION_RESULTS.md) and [FINAL_RESULTS.txt](FINAL_RESULTS.txt) for additional details and caveats.

### Translation and TTS evaluation status

The repository does not currently provide validated BLEU, chrF, COMET, human translation scores, MOS/listener study results, objective speech-quality scores, or a completed end-to-end benchmark for transcription → translation → speech. ASR CER does not measure translation accuracy or generated-speech quality.

---

## Repository layout

~~~text
whisper-speech-conversion/
├── app.py
├── app_audio_only.py
├── app_av_2k_test.py
├── requirements.txt
├── requirements-server-lock.txt
├── ARCHITECTURE.md
├── FINAL_RESULTS.txt
├── av_fusion.py
├── finetune_whisper_lora_2k.py
├── train_av_aishell6_2k.py
├── transcribe.py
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
│   ├── whisper_lora_small/
│   ├── av_transcription_full.pt
│   └── evaluation/
└── archive/
    └── conversion_experiments/
~~~

Other root-level scripts are retained as experiment entry points or compatibility launchers. The repository also contains `train_macbert_asr_corrector.py` as a separate/legacy experiment; the active `app.py` does not load MacBERT.

---

## Known limitations

- Whisper-large-v3 requires substantially more memory than Whisper-small. A supported GPU is recommended for responsive inference; CPU inference may be slow.
- The active full AV checkpoint has not yet been benchmarked in a committed, dedicated evaluation.
- The historical AV pilot results use a different checkpoint and incomplete official-test visual coverage.
- Whole-frame grayscale inputs are a coarse visual representation; the current app does not detect or crop the mouth region.
- The fusion weights (0.35 AV / 0.65 audio-only) are experimental and have not been established as optimal.
- Different models can disagree. A nonempty output is not necessarily a correct transcript; review predictions against the source audio.
- Translation and English TTS quality have not been quantitatively evaluated in the committed results.
- Edge TTS requires network access.
- The base Whisper-large-v3 and selected translation model may need to be downloaded on first use.
- Full datasets, manifests and intermediate video features are not all included. Obtain data separately and follow dataset licenses.
- The app's English speech is synthesized from translated text; it is not voice conversion and does not preserve the original speaker's identity or voice.

---

## Integrations not currently in main

The committed `app.py` and `requirements.txt` inspected for this README do **not** include Groq API calls, Groq Whisper transcription, or Groq text correction. No `GROQ_API_KEY` is required by the current committed app.

If you have a separate local Option A/Groq-enabled version, commit and push that implementation and its dependency changes before documenting Groq as an active repository feature.

---

## Acknowledgements and model usage

This project uses OpenAI Whisper, Hugging Face Transformers and PEFT, PyTorch, OpenCV, Librosa, SoundFile, Streamlit, Meta NLLB-200 and Edge TTS.

Review each model's license, usage terms and the training dataset's license before redistributing weights or data.## Checkpoint requirements

The active application does **not** require a repository-local ASR adapter or AV checkpoint. The `openai/whisper-large-v3` base model and processor are downloaded from Hugging Face on first use and cached locally.

The following artifacts are only needed to reproduce the older Whisper-small training and audio-visual experiments:

~~~text
outputs/
├── whisper_lora_small/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer / processor files
├── whisper_lora_aishell6_2k/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer / processor files
└── av_transcription_full.pt
~~~

Those historical checkpoints were trained for Whisper-small and are intentionally not attached to Whisper-large-v3.

## Installation

### 1. Clone the repository

~~~bash
git clone https://github.com/pradeep14012004/whisper-speech-conversion.git
cd whisper-speech-conversion
~~~

### 2. Create and activate an environment

~~~bash
python -m venv .venv
~~~

macOS / Linux:

~~~bash
source .venv/bin/activate
~~~

Windows PowerShell:

~~~powershell
.venv\Scripts\Activate.ps1
~~~

### 3. Install PyTorch and project requirements

Install a PyTorch build compatible with your machine first. See the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). The application selects CUDA when available, otherwise Apple MPS when available, and otherwise CPU.

Then install the repository requirements:

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

The requirements file is a minimal, unpinned runtime list; install a PyTorch version compatible with your Python and hardware. For a production or reproducible experiment, use a tested lock file and record the exact software versions.

### 4. Optional live webcam dependencies

The standard file-upload workflow does not require WebRTC. To enable the optional live webcam/microphone interface, install:

~~~bash
python -m pip install streamlit-webrtc av
~~~

If these optional packages are unavailable, the app can still be used with uploaded audio and video.

---

## Run the application

From the repository root:

~~~bash
python -m streamlit run app.py
~~~

Open the local URL printed by Streamlit, usually:

~~~text
http://localhost:8501
~~~

The first run may download the Whisper-large-v3 checkpoint and the selected translation model. Ensure there is sufficient disk space and network access for these downloads.

---

## Inputs and application behavior

### Supported uploaded files

| Input | Formats accepted by the app |
|---|---|
| Audio | WAV, MP3, FLAC, OGG, M4A, AAC |
| Video | AVI, MP4, MOV, MKV, WEBM, MPEG, MPG |

The audio and video should be a matching pair from the same utterance. Unrelated or poorly synchronized video can provide misleading visual information.

### Typical workflow

1. Launch the Streamlit app.
2. Upload whispered Chinese audio and its matching video, or use the optional webcam capture when the WebRTC dependencies are installed.
3. Click **Run complete pipeline**.
4. Inspect the original AV transcript, new 2k audio-only transcript, and experimental fused transcript.
5. Review the selected Chinese text.
6. Review the English translation.
7. Play or download the generated English MP3.

The app can optionally detect local sample files named `hf_test_sample.wav` and `sample_video.mp4` in the repository root. These are not required; the normal workflow is to upload a matching pair.

The application automatically chooses the inference device:
- CUDA, if available.
- Apple MPS, if available.
- CPU otherwise.

Training scripts may have stricter hardware requirements than inference scripts; inspect the relevant script before running it.

---

## Training and evaluation

Run scripts from the repository root. Training and offline evaluation require the corresponding datasets, manifests, video features and checkpoints, which are not all included in the repository.

### Train the original Whisper LoRA

~~~bash
python scripts/training/train_whisper_lora.py
~~~

The script reads `outputs/training_manifest.csv` and writes the adapter to `outputs/whisper_lora_small/`. Review the script's sampling and training settings before using it for a full experiment.

### Train the full AV adapter

~~~bash
python scripts/training/train_av_transcription_full.py
~~~

This script expects CUDA and prepared training manifests/video features. It uses the original Whisper LoRA adapter and writes `outputs/av_transcription_full.pt`. Confirm the input paths and training configuration in the script before starting.

### Fine-tune the 2k audio LoRA

~~~bash
python finetune_whisper_lora_2k.py
~~~

This script requires the AISHELL-6 2k manifest and the initial pilot adapter described in [Checkpoint requirements](#checkpoint-requirements). It writes `outputs/whisper_lora_aishell6_2k/`, the second adapter expected by the active app.

### Recompute official-test ASR metrics

~~~bash
python scripts/evaluation/score_official_predictions.py
~~~

The scorer uses the tracked official-test prediction CSVs, checks the clip/reference alignment, and reports CER, exact matches, empty outputs and per-speaker CER.

A legacy scorer is also available:

~~~bash
python score_test.py
~~~

The legacy scorer may apply OpenCC Traditional-to-Simplified normalization. Do not mix its scores with the NFKC/alphanumeric-normalized scores below.

---

## Recorded ASR results

The repository contains three saved official-test prediction CSVs, each with **3,289 clips** and **65,134 normalized reference characters**. The reported figures were recomputed using:
1. Unicode NFKC normalization.
2. Lowercasing.
3. Retaining Unicode letters and numbers while removing punctuation, whitespace and symbols.
4. Corpus CER = total character edit distance divided by total normalized reference characters.

| ASR model / saved predictions | Test clips | Corpus CER ↓ | Exact matches |
|---|---:|---:|---:|
| Whisper-small base | 3,289 | 42.27% | 81 (2.46%) |
| Whisper-small + project LoRA | 3,289 | 40.45% | 92 (2.80%) |
| Whisper-large-v3 base comparison | 3,289 | 18.81% | 798 (24.26%) |

On these saved predictions, the small LoRA improves corpus CER by about 1.82 percentage points compared with unadapted Whisper-small. Whisper-large-v3 performs best in this saved comparison, but it is an **offline comparison model**, not the model loaded by the active Streamlit application.

### Per-speaker corpus CER range

| Model | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Whisper-small base | 28.80% | 39.24% | 80.34% |
| Whisper-small + LoRA | 27.57% | 38.93% | 70.07% |
| Whisper-large-v3 | 5.60% | 17.02% | 46.64% |

These values show variation across 28 speaker groups. They do not, by themselves, establish generalization to unseen speakers.

### Historical AV pilot results — separate checkpoint

The historical AV pilot report records the following results for `outputs/av_transcription_pilot.pt`, **not** the active app checkpoint `outputs/av_transcription_full.pt`:

| Split | Audio-only CER | AV CER | Coverage |
|---|---:|---:|---:|
| Validation | 34.3943% | 28.1161% | 2,239 clips |
| Official-test matched subset | 40.6707% | 35.5825% | 2,274 / 3,289 clips (69.14%) |

The pilot report records a 6.2782 percentage-point validation CER reduction (18.25% relative) and an approximately 5.0882 percentage-point reduction on the matched official-test subset (approximately 12.51% relative).

**Do not attribute these pilot scores to `outputs/av_transcription_full.pt`.** The matched official-test AV result excludes examples without available visual features and may have selection bias. A dedicated benchmark for the active full AV checkpoint is still needed.

See [docs/EVALUATION_RESULTS.md](docs/EVALUATION_RESULTS.md) and [FINAL_RESULTS.txt](FINAL_RESULTS.txt) for additional details and caveats.

### Translation and TTS evaluation status

The repository does not currently provide validated BLEU, chrF, COMET, human translation scores, MOS/listener study results, objective speech-quality scores, or a completed end-to-end benchmark for transcription → translation → speech. ASR CER does not measure translation accuracy or generated-speech quality.

---

## Repository layout

~~~text
whisper-speech-conversion/
├── app.py
├── app_audio_only.py
├── app_av_2k_test.py
├── requirements.txt
├── requirements-server-lock.txt
├── ARCHITECTURE.md
├── FINAL_RESULTS.txt
├── av_fusion.py
├── finetune_whisper_lora_2k.py
├── train_av_aishell6_2k.py
├── transcribe.py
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
│   ├── whisper_lora_small/
│   ├── av_transcription_full.pt
│   └── evaluation/
└── archive/
    └── conversion_experiments/
~~~

Other root-level scripts are retained as experiment entry points or compatibility launchers. The repository also contains `train_macbert_asr_corrector.py` as a separate/legacy experiment; the active `app.py` does not load MacBERT.

---

## Known limitations

- The active app requires the 2k LoRA adapter directory, which was not present in the inspected tracked `main` branch at the time this README was updated.
- The active full AV checkpoint has not yet been benchmarked in a committed, dedicated evaluation.
- The historical AV pilot results use a different checkpoint and incomplete official-test visual coverage.
- Whole-frame grayscale inputs are a coarse visual representation; the current app does not detect or crop the mouth region.
- The fusion weights (0.35 AV / 0.65 audio-only) are experimental and have not been established as optimal.
- Different models can disagree. A nonempty output is not necessarily a correct transcript; review predictions against the source audio.
- Translation and English TTS quality have not been quantitatively evaluated in the committed results.
- Edge TTS requires network access.
- The base Whisper-small and NLLB translation model may need to be downloaded on first use.
- Full datasets, manifests and intermediate video features are not all included. Obtain data separately and follow dataset licenses.
- The app's English speech is synthesized from translated text; it is not voice conversion and does not preserve the original speaker's identity or voice.

---

## Integrations not currently in main

The committed `app.py` and `requirements.txt` inspected for this README do **not** include Groq API calls, Groq Whisper transcription, or Groq text correction. No `GROQ_API_KEY` is required by the current committed app.

If you have a separate local Option A/Groq-enabled version, commit and push that implementation and its dependency changes before documenting Groq as an active repository feature.

---

## Acknowledgements and model usage

This project uses OpenAI Whisper, Hugging Face Transformers and PEFT, PyTorch, OpenCV, Librosa, SoundFile, Streamlit, Meta NLLB-200 and Edge TTS.

Review each model's license, usage terms and the training dataset's license before redistributing weights or data.
