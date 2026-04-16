# Code-Switched Speech Understanding Assignment

This repository is a submission-ready baseline for the Speech Understanding assignment on Hinglish lecture transcription, low-resource translation, zero-shot voice cloning, anti-spoofing, and adversarial robustness. The code is written in Python with a PyTorch-centric stack and is organized so you can train the missing models, run inference, and prepare the report from one place.

## What This Repo Covers

- Task 1.1: frame-level multi-head LID with an auxiliary switch-boundary head
- Task 1.2: constrained Whisper decoding with syllabus-trained n-gram biasing for technical terms
- Task 1.3: denoising via spectral subtraction
- Task 2.1: Hinglish-aware IPA conversion with Devanagari and Roman-script rules
- Task 2.2: dictionary-based Maithili translation with a generated 500+ entry seed lexicon
- Task 3.1: speaker embedding extraction
- Task 3.2: DTW-based prosody warping on pitch and energy contours
- Task 3.3: conditioned TTS scaffold with Griffin-Lim waveform reconstruction
- Task 4.1: LFCC-based anti-spoofing classifier and EER evaluation
- Task 4.2: waveform-space FGSM attack wrapper for LID robustness experiments

## Important Data Note

`data/student_voice_ref.wav` now loads correctly as PCM WAV in this workspace, but the assignment still expects it to be exactly 60 seconds. Use `scripts/trim_reference_audio.py` if you need to trim it precisely.

## Approved Alternate Dataset

This repository now supports using the approved alternate source video:

- `Narendra Modi: Prime Minister of India - Power, Democracy, War & Peace | Lex Fridman Podcast #460`
- Main link: `https://www.youtube.com/watch?v=ZPUtA3W-7_I`
- Approved window: `02:20:00` to `02:54:00`

The default extraction script chooses the 10-minute span `02:21:42` to `02:31:42`, which stays inside the approved window and aligns well with the official transcript chapters. See `docs/dataset_source.md` for the dataset note you can reuse in the report.

## Repository Layout

- `pipeline.py`: end-to-end inference entry point
- `train.py`: training CLI for LID and anti-spoofing
- `models/`: PyTorch model definitions
- `utils/`: audio, decoding, IPA, translation, metrics, prosody, and adversarial utilities
- `scripts/bootstrap_resources.py`: generates the lexicon, syllabus seed corpus, and technical-term list
- `scripts/extract_assignment2_segment.py`: extracts the approved 10-minute segment from the alternate source WAV
- `scripts/import_kathbath_lid.py`: imports Hindi LID rows from AI4Bharat Kathbath after Hugging Face gated access is accepted
- `scripts/generate_spoof_manifests.py`: creates anti-spoof train/val manifests from bona fide and spoof audio
- `scripts/evaluate_assignment.py`: computes the local assignment metrics that can be measured from your files
- `scripts/trim_reference_audio.py`: trims the student reference WAV to the exact required duration
- `scripts/package_submission.py`: creates the final `Rollno PA1.zip`
- `resources/`: generated text resources for Tasks 1.2 and 2.2
- `docs/report_template.md`: report structure and formulas to convert into your IEEE/CVPR PDF
- `docs/implementation_note_template.md`: 1-page implementation note template
- `docs/dataset_source.md`: source citation and selected timestamp window

## Quick Start

0. Install the Python dependencies in a virtual environment:

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

1. If you are using the approved alternate YouTube source, first download its audio locally as a PCM WAV and extract the chosen 10-minute segment:

```bash
venv/bin/python scripts/extract_assignment2_segment.py \
  --input-wav data/modi_full_source.wav \
  --output-wav data/original_segment.wav
```

You can override the start time as long as the full 10-minute span stays inside `02:20:00` to `02:54:00`.

2. Generate the dictionary and syllabus resources:

```bash
venv/bin/python scripts/bootstrap_resources.py
```

3. Train the frame-level LID model with JSONL manifests:

```bash
venv/bin/python scripts/generate_lid_manifests.py \
  --input-audio data/original_segment.wav \
  --transcript-json outputs/modi_run/transcript.json

venv/bin/python train.py lid \
  --train-manifest manifests/lid_train.jsonl \
  --val-manifest manifests/lid_val.jsonl \
  --output checkpoints/lid_model.pt
```

The manifest generator creates weak frame labels from transcript timing and language heuristics. If the resulting `manifests/lid_manifest_stats.json` shows almost no Hindi frames, your chosen segment is not suitable for the assignment's English-vs-Hindi LID benchmark and you should replace or augment the data.

To augment the current English-only segment with Hindi examples from AI4Bharat Kathbath, first accept the dataset terms on Hugging Face and export a token:

```bash
export HF_TOKEN=hf_your_token_here
venv/bin/python scripts/import_kathbath_lid.py \
  --max-examples 300 \
  --output-train manifests/lid_train_augmented.jsonl \
  --output-val manifests/lid_val_augmented.jsonl

venv/bin/python train.py lid \
  --train-manifest manifests/lid_train_augmented.jsonl \
  --val-manifest manifests/lid_val_augmented.jsonl \
  --output checkpoints/lid_model.pt
```

The importer labels Kathbath Hindi clips as Hindi-only frame sequences and merges them with the existing lecture-derived English rows. This does not replace the need for real code-switch boundary annotations, but it gives the LID model genuine Hindi acoustic evidence instead of false labels.

If you use the locally added `data/Rural_Women_ASR_v2` folder instead, make sure the parquet files are real files rather than Git LFS pointers. The current local copy needs LFS materialization first:

```bash
git -C data/Rural_Women_ASR_v2 lfs pull
```

Then import the Hindi split with its local audio column name:

```bash
venv/bin/python scripts/import_kathbath_lid.py \
  --dataset-name data/Rural_Women_ASR_v2 \
  --config default \
  --split Hindi \
  --audio-field audio_path \
  --no-streaming \
  --max-examples 1000 \
  --output-train manifests/lid_train_augmented.jsonl \
  --output-val manifests/lid_val_augmented.jsonl
```

4. Train the LFCC anti-spoofing countermeasure:

```bash
venv/bin/python scripts/generate_spoof_manifests.py \
  --bona-fide-audio data/student_voice_ref.wav \
  --spoof-audio data/output_LRL_cloned.wav

venv/bin/python train.py antispoof \
  --train-manifest manifests/spoof_train.jsonl \
  --val-manifest manifests/spoof_val.jsonl \
  --output checkpoints/antispoof_model.pt
```

5. Train the lightweight conditioned TTS checkpoint so the synthesis path is runnable:

```bash
venv/bin/python train.py tts \
  --audio-path data/original_segment.wav \
  --text-json outputs/modi_run/transcript.json \
  --max-segments 4 \
  --output checkpoints/tts_model.pt
```

6. Run the full inference pipeline:

```bash
venv/bin/python pipeline.py \
  --input-audio data/original_segment.wav \
  --voice-ref data/student_voice_ref.wav \
  --lid-checkpoint checkpoints/lid_model.pt \
  --tts-checkpoint checkpoints/tts_model.pt \
  --speaker-checkpoint checkpoints/speaker_encoder.pt
```

Outputs are written under `outputs/`.

If Whisper is not cached or network access is unavailable, reuse an existing transcript and run the downstream LID/IPA/translation/TTS path:

```bash
venv/bin/python pipeline.py \
  --transcript-json outputs/modi_run/transcript.json \
  --output-dir outputs/final_fixed_from_cache
```

7. Evaluate the metrics that can be computed from your local checkpoints and audio:

```bash
venv/bin/python scripts/evaluate_assignment.py \
  --reference-transcript-json outputs/modi_run/transcript.json \
  --predicted-summary outputs/modi_with_lid/pipeline_summary.json
```
