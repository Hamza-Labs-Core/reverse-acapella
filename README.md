# Reverse Acapella

**Reverse Acapella** is a fast, local, zero-API Python CLI and library that converts **any audio or video file** (`.wav`, `.mp3`, `.mp4`, `.mov`, `.m4a`, `.flac`, `.ogg`) into **timestamped individual sounds as text** — including sound class, vivid description, onomatopoeia, multi-layer separation, stereo positioning/pan motion, vacuum silence drops, and acoustic profiles.

## Features
- **Universal FFmpeg Ingestion:** Decodes any audio or video container into 48 kHz stereo float32 + 16 kHz mono float32 with full `ffprobe` metadata.
- **Multi-Layer Acoustic Decomposition:** Pure NumPy STFT median-filter HPSS (Harmonic / Percussive Source Separation) + zero-phase 5-band physical split:
  - `sub_impact` (`< 90 Hz`)
  - `drum_body` (`90–300 Hz`)
  - `mid_voice_wood` (`300–2000 Hz`)
  - `metal_presence` (`2000–6500 Hz`)
  - `air_friction` (`> 6500 Hz`)
- **Simultaneous Multi-Layer Event Detection:** Overlapping sounds (e.g., a deep war drum boom + metallic sword clang + crackling fire bed) are extracted as separate events across `[SUB]`, `[IMPACT]`, `[STEEL]`, `[SWOOSH]`, `[TONAL]`, `[TEXTURE]`, and `[VACUUM]` (`>= 9 dB` sudden silence drops).
- **Rich Sound-to-Text & Onomatopoeia Engine:** Local acoustic/timbral classifier analyzing attack, decay, crest factor, centroid, rolloff, flatness, HNR, pitch trajectory, crackle index, periodicity, and stereo pan/width. Optional `--neural` (AudioSet AST), `--gemini`, and `--demucs` hooks gracefully skip if not installed/configured.
- **4 Production Export Formats:**
  1. `*_reverse_acapella.txt` — Cinematic beat-by-beat script
  2. `*_events.json` — Complete machine-readable event list & global spectral summary
  3. `*_sounds.srt` — SubRip subtitle track displaying individual sounds on video
  4. `*_premiere_markers.csv` — Adobe Premiere Pro importable marker CSV
- **Structured File Tracing:** Every stage writes structured timing & diagnostic traces to `logs/reverse_acapella.log` and a per-run `*_trace.log`.

## Quick Start (CLI)

From `F:\Code\HamzaLabs\Tools\reverse_acapella`:

```powershell
python -m reverse_acapella "F:\Code\HamzaLabs\Movie\02_Audio_Assets\01_War_Drums\war_drums_collection_sampler.mp3" -o ".\demo_output"
```

### Options
```text
python -m reverse_acapella <input_path>
    [-o <out_dir>]
    [--min-event-ms 80]
    [--sensitivity low|medium|high]
    [--max-events 250]
    [--fps 30]
    [--neural]
    [--gemini]
    [--demucs]
    [--verbose]
```

## Python Library Usage

```python
from reverse_acapella import analyze_file

result = analyze_file(
    r"F:\Code\HamzaLabs\Movie\01_Video_Scenes\02_Forge_B_Roll_Variations\B15b_damascus_stacked_billet_weld.mp4",
    out_dir="./out",
    sensitivity="medium",
)
for ev in result.events[:5]:
    print(f"[{ev.start_sec:.2f}s] [{ev.layer_tag}] {ev.onomatopoeia} — {ev.label}")
```

## Running Tests

```powershell
cd F:\Code\HamzaLabs\Tools\reverse_acapella
python -m pytest -v
```
