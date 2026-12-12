# Project Structure

Use the repository root as the working directory for existing commands. Root-level compatibility launchers remain so earlier commands continue to work.

## Root files

| Path | Purpose |
|---|---|
| \`app.py\` | Active Streamlit application: Whisper-large-v3 audio ASR, optional CMLR visual lip reading, Qwen3 transcript adjudication, translation and TTS |
| \`av_fusion.py\` | Legacy audio-visual model components retained for earlier experiments |
| \`project_paths.py\` | Shared project path helpers |
| \`README.md\` | Setup, including optional CMLR environment and model checkpoints |
| \`ARCHITECTURE.md\` | Active audio-visual pipeline and limitations |
| \`requirements.txt\` | Main application dependencies; install PyTorch separately |
| root-level \`.py\` launchers | Backward-compatible command names |

## Modules

- \`modules/avsr_integration.py\` — invokes the upstream CMLR visual-only recognizer in a separate environment and reports setup/runtime failures without fabricating a transcript.
- \`modules/qwen3_corrector.py\` — conservative text-level adjudication of Whisper audio and CMLR lip-reading hypotheses.
- \`modules/mandarin_translator.py\` — Chinese-to-English translation.

## Active application models and flow

1. **Audio branch:** Whisper-large-v3 transcribes Mandarin audio, using overlapping 30-second windows.
2. **Visual branch:** when a synchronized video is supplied and CMLR is configured, the upstream visual-speech model tracks the face, aligns landmarks and decodes mouth-region sequences.
3. **Fusion:** Qwen3 compares both hypotheses conservatively. The audio transcript remains the safe fallback.
4. **Downstream:** NLLB-200 translates the selected Mandarin transcript and Edge TTS generates English speech.

The visual model is optional. Audio-only uploads continue to work. The current design performs text-level fusion of separate audio and visual transcripts; it is not a jointly trained audio-visual neural model.

## CMLR runtime

The upstream checkout, checkpoints and dependencies are not bundled in this repository. Install them in a separate Python 3.8 environment as described in the README. Configure \`AUTOAVSR_ROOT\` and \`AUTOAVSR_PYTHON\` to let the main app invoke its inference script.

The upstream CMLR model reports 8.0% CER on its own benchmark; this is not a project result. Benchmark audio-only, visual-only and fused outputs on held-out project recordings. Check the upstream research/benchmarking-only license and model/data terms before use.

## Legacy scripts and artifacts

The \`scripts/\` directory retains the previous Whisper-small LoRA, AV adapter training and evaluation workflows. They are historical research workflows and are not loaded by the active app. The active large-v3 app also does not load the legacy Whisper-small adapters.

Keep datasets, caches, downloaded checkpoints, generated audio and machine-specific artifacts out of source control unless deliberately needed and licensed for publication.

## Run the main app

Install PyTorch for the local platform, install main requirements, configure optional CMLR environment variables if using lip reading, then run:

\`\`\`bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
\`\`\`
