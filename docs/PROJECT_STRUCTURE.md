# Project Structure

Use the repository root as the working directory for existing commands. Root-level compatibility launchers remain so earlier commands continue to work, while most implementations are grouped by purpose under `scripts/`.

## Root files

| Path | Purpose |
|---|---|
| `app.py` | Active Streamlit application; uses OpenAI Whisper-large-v3 for audio transcription |
| `av_fusion.py` | Legacy audio-visual model components retained for earlier experiments |
| `project_paths.py` | Shared project path helpers |
| `README.md` | Setup and quick overview |
| `ARCHITECTURE.md` | Active large-v3 pipeline explanation |
| `FINAL_RESULTS.txt` | Recorded project results |
| `outputs_README_NOTE.md` | Notes about model/output artifacts |
| `requirements.txt` | Base runtime/evaluation dependencies; install PyTorch separately for the chosen environment |
| root-level `.py` launchers | Backward-compatible command names that delegate into `scripts/` or show archive notices |

## Organized scripts

### `scripts/data_preparation/`

Manifest building, training-sample preparation, 16 kHz audio caches and video feature extraction. Includes:
- `build_av_manifest.py`, `build_manifest.py`, `build_manifest_all.py`
- `build_pairs.py`, `build_training_manifest.py`
- `make_cache16k.py`, `prepare_training.py`
- `extract_video_features.py`, `extract_train_video_features.py`, `extract_test_video_features.py`

### `scripts/training/`

Legacy and research model training implementations:
- `train_whisper_lora.py` — Whisper-small LoRA
- `train_lora_large_v3.py` — large-v3 fine-tuning experiment
- `train_baseline.py`
- `train_av_transcription.py`, `train_av_transcription_full.py`, `train_av_transcription_lowlr.py` — Whisper-small audio-visual adapter experiments

### `scripts/evaluation/`

Evaluation, official-test runs, rescoring, comparisons, smoke tests, adapter checks and decoding validation. These scripts are primarily for development/evaluation, not part of normal app inference.

- `score_official_predictions.py` — recompute CER, exact-match rate, empty-output counts, and per-speaker CER from the three tracked official-test ASR prediction CSVs.

### `scripts/translation/`

- `translate_one.py`
- `translate_to_english.py`

### `scripts/tts/`

- `english_tts.py` — generate English speech for a translation CSV.
- `english_tts_one.py` — generate a single English speech output.

## Active application model

The active Streamlit app loads `openai/whisper-large-v3` from Hugging Face through Transformers. It accepts audio-only input and can optionally show video frames as a preview; video is not passed into the ASR model. The rest of the active flow is optional local Qwen3 correction, NLLB-200 Chinese-to-English translation and Edge TTS.

The base model and processor are downloaded and cached on first use. The large-v3 model is substantially more memory-intensive than Whisper-small.

## Results and metrics

- `docs/EVALUATION_RESULTS.md` — metric definitions, recomputed official-test ASR results, historical AV pilot metrics, and evaluation limitations.
- `FINAL_RESULTS.txt` — text summary, including historical pilot-checkpoint results and the checkpoint caveat.

## Model outputs

The `outputs/` folder contains historical model and evaluation artifacts:
- `outputs/whisper_lora_small/` — Whisper-small LoRA adapter and tokenizer metadata.
- `outputs/whisper_lora_aishell6_2k/` — second Whisper-small audio LoRA experiment, when available.
- `outputs/av_transcription_full.pt` — legacy audio-visual adapter checkpoint.
- `outputs/evaluation/` — saved evaluation logs and prediction files.

The active large-v3 application does not load these adapters or checkpoints.

Keep datasets, caches, generated audio and machine-specific artifacts out of source control unless they are deliberately needed and safe to publish.

## Archived and legacy material

- `archive/conversion_experiments/` — inactive mel, acoustic-conversion and HiFi-GAN experiments. These are not part of the active Streamlit pipeline.
- Root-level `build_conversion_manifest.py` and `synthesize_deadline_preview.py` now print an archive notice and stop; they do not execute the old conversion pipeline.
- `backup_parts/` — legacy backup fragments; not used by the app.
- `new-workspace.ipynb` — exploratory notebook.
- `nlp_project_results.tar.gz` — bundled archive; retain only if needed for reproducibility.

## Intended active app flow

```text
Chinese audio upload
        |
        v
Mono conversion + resample to 16 kHz
        |
        v
30-second overlapping audio windows
        |
        v
Whisper-large-v3 transcription
        |
        v
Optional Qwen3 correction
        |
        v
NLLB Chinese-to-English translation
        |
        v
Edge TTS English audio
```

Optional matching video is decoded by OpenCV for preview only; the active ASR path is audio-only.

## Path and execution rule

Run from the repository root so relative data/output paths resolve as expected:

```bash
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```

Root-level compatibility launchers delegate to organized implementations. Keep them unless all existing commands and workflows have been updated and tested.
