# vlm_video_prompt

ComfyUI node that turns a **section of video frames** into a text prompt describing
what a person is doing — overall action, body/head motion, facial expression, and
fine mouth/lip/teeth/tongue movement — using a local Qwen3-VL model fed with **true
video input** (temporal), not per-frame captions.

## Node: `Video Section → Prompt (Qwen3-VL)`

**Inputs**
- `images` — IMAGE batch (video frames, e.g. from VHS Load Video)
- `start_frame` / `end_frame` — slice the section (end exclusive, `-1` = to end)
- `max_frames` — frames sampled uniformly from the section and sent to the VLM
  (default 24; raise for finer temporal detail, costs VRAM/time)
- `fps` — source fps, so the model judges motion speed correctly
- `model` — Qwen3-VL 8B / 4B / 2B Instruct (auto-downloads to `models/VLM/`, persistent)
- `preset`:
  - `vace_video_prompt` — one flowing paragraph, ready for WAN/VACE text encode
  - `detailed_breakdown` — labeled ACTION / MOTION / EXPRESSION / MOUTH sections
  - `mouth_and_face_only` — face and mouth/tongue detail only
  - `custom` — use `custom_instruction` verbatim
- `custom_instruction` — extra guidance appended to any preset (or the whole
  instruction when preset=custom)
- `temperature` — 0 = deterministic
- `keep_model_loaded` — keep VLM in VRAM (~17 GB for 8B) between runs; off = unload after

**Outputs**
- `prompt` — STRING
- `sampled_frames` — IMAGE batch of the frames actually shown to the VLM (for preview)

## Prompt-file nodes

Plumbing for saving prompts per video section and recalling them in another workflow.
Chunks are stored as plain text with `=== label ===` headers.

- **`Prompt Chunk Concat (labeled)`** — append a section prompt to a running text
  under a labeled header. Loop-friendly: wire the output back into `previous` on
  the next iteration; empty label auto-numbers (`chunk N`).
- **`Save Prompt Text (chunks)`** — write the text to a file. `overwrite` mode for
  use with the Concat accumulator, `append` mode to add one labeled chunk per run
  inside a loop. Relative paths resolve against the ComfyUI output directory.
- **`Load Prompt Chunk`** — read one chunk back by 1-based index or by label.
- **`Load Prompt Chunks (multi-output)`** — expose every chunk as its own STRING
  output socket (up to 32; `output_count` controls how many sockets are shown,
  via the bundled JS extension).
- **`Video Path → Prompt Path`** — single source of truth for the video path.
  Type the path once; wire `video_path` into VHS Load Video (Path)'s `video`
  input (convert widget to input) and `prompt_path` into Save/Load `file_path`,
  so the prompt file is named after the video:
  `/path/abcd000.mp4` → `prompts/abcd000.txt`. Also outputs the bare `name` stem.

## Notes
- Weights stored in `/workspace/ComfyUI/models/VLM/<model-name>` (HF cache in /root
  is ephemeral on this pod).
- 8B bf16 needs ~17 GB VRAM + a few GB activations. With WAN models resident there
  is ~24 GB free on the H200 — it fits, but set `keep_model_loaded=false` if a WAN
  sampling run follows in the same workflow.
- Requires transformers >= 4.57 (Qwen3-VL); tested on 5.1.0.
