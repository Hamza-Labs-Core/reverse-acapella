---
name: reverse-acapella
description: >-
  Convert any audio or video file (.wav, .mp3, .mp4, .mov, .m4a, .flac, .ogg) into
  individual sounds as structured text, onomatopoeia, acoustic telemetry, subtitles (.srt),
  and Adobe Premiere Pro markers (.csv). Use whenever asked to analyze sound effects,
  decompose cinematic audio into individual SFX layers, reverse-engineer sound design,
  or build comparable sound effects from a reference clip.
---

# Reverse Acapella — Audio-to-Individual-Sounds-as-Text Skill

Decompose any audio or video file into simultaneous, timestamped individual sound events expressed as human-readable text + onomatopoeia + quantitative acoustic features (frequency centroid, attack/decay ms, peak/RMS dBFS, crest factor, stereo width/pan motion, and silence vacuum drops).

## Tool Location & Prerequisites

- **Repository:** `https://github.com/Hamza-Labs-Core/reverse-acapella`
- **Local Install (this machine):** `F:\Code\HamzaLabs\Tools\reverse_acapella`
- **Runtime:** Python 3.10+, `numpy`, `ffmpeg`, `ffprobe` (100% offline, zero API keys required; optional `--neural` AudioSet AST / `--gemini` / `--demucs` hooks).

## Quick CLI Usage

Run from `F:\Code\HamzaLabs\Tools\reverse_acapella` (or anywhere if installed via `pip install -e .`):

```bash
python -m reverse_acapella "<input_audio_or_video>" \
  -o "<output_directory>" \
  --min-event-ms 80 \
  --sensitivity medium \
  --max-events 240
```

### Key Flags
- `-o, --output-dir`: Directory for exported files (defaults to `<input_stem>_reverse_acapella/`).
- `--min-event-ms`: Minimum event duration in milliseconds (default `80`).
- `--sensitivity`: `low` (major impacts only), `medium` (balanced default), or `high` (micro-foley & subtle textures).
- `--max-events`: Maximum events returned, kept balanced across all 7 layers via round-robin stratified selection so loud sub-bass never starves steel clangs, swooshes, or silence drops.
- `--neural`: Enable optional local AudioSet AST neural tag enrichment (if `transformers` + `torch` installed).
- `--gemini`: Enable optional Gemini multimodal audio tag enrichment (if `GEMINI_API_KEY` set).

### Speech audit (generated voices)
- `--speech --lang ar --expect "<the line as scripted>" --pauses 0.2,0.5 --strict`: transcribes locally with whisper.cpp
  (`whisper-cli`, model from `--whisper-model` or `$REVERSE_ACAPELLA_WHISPER_MODEL`) and reports wrong or missing
  words, low-confidence words (likely mispronounced), every pause with its length against its target, and a cut-off
  ending. Sound events inside speech are set aside so a voice is not labelled as an effect.
- Before generating any Arabic voice, lint the lines: `reverse-acapella-lint -f lines.txt` (full harakat, shadda with
  haraka, pause marks, sukun at every stop).

## Output Artifacts

Every run writes 5 files into the output directory:
1. `*_reverse_acapella.txt` — Human-readable beat-by-beat timeline showing exact onset/offset timestamps, layer tag (`[SUB]`, `[IMPACT]`, `[STEEL]`, `[SWOOSH]`, `[TONAL]`, `[TEXTURE]`, `[VACUUM]`), onomatopoeia (`"CLANG-riiiing"`, `"THOOOM!"`, `"SHWOOOSH!"`, `"shhhk-shhhk"`, `"... [vacuum silence]"`), acoustic description, dBFS, and stereo position.
2. `*_events.json` — Complete structured JSON (`source`, `summary`, `events[]` with full `features` dict: `spectral_centroid_hz`, `attack_ms`, `decay_ms`, `peak_db`, `rms_db`, `crest_factor_db`, `stereo_width`, `pan_motion`, `vacuum_drop_db`, `band_energy`).
3. `*_sounds.srt` — Subtitle file displaying every sound effect as text on screen.
4. `*_premiere_markers.csv` — Adobe Premiere Pro importable timeline markers.
5. `*_trace.log` — Detailed stage-by-stage execution trace log.

## Standard Sound-Design Analysis & Recreation Workflow

When asked to **study a reference clip's sound design and build comparable effects**:
1. **Run Reverse Acapella** on the reference audio/video (`--max-events 240`).
2. **Aggregate the JSON Blueprint (`*_events.json`)** by `(layer_tag, sound_class)` to measure median `spectral_centroid_hz`, `attack_ms`, `duration_sec`, `peak_db`, `crest_factor_db`, `stereo_width`, and `band_energy` (especially `air_friction` >6 kHz share for dark-cinema warmth vs bright modern mixes).
3. **Generate or Master Comparable SFX** targeting those exact measured acoustic signatures (e.g., matching `<1.5% >6 kHz` dark warmth, `50–65 Hz` sub booms, `3.2–3.8 kHz` steel ring pockets, and `>= 9 dB` pre-impact vacuum silence drops).
4. **Closed-Loop Verification:** Run `python -m reverse_acapella` back on your newly created SFX pack and compare the resulting layer breakdown and band energy profile directly against the reference blueprint.
