# vlm_video_prompt — describe a section of video frames with a local VLM (Qwen3-VL).
#
# Feeds the frames to the model as a TRUE video (temporal input), not per-frame
# captions, so it can describe motion, expression changes, and mouth/tongue
# movement over time. Output is a STRING prompt suitable for WAN/VACE text encode.
#
# Model weights persist in /workspace/ComfyUI/models/VLM/ (HF cache in /root is
# ephemeral on this pod).

import gc
import os
import re

import numpy as np
import torch

import folder_paths

VLM_DIR = os.path.join(folder_paths.models_dir, "VLM")

MODEL_CHOICES = [
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-2B-Instruct",
    "perpetual3x/Qwen3-VL-8B-NSFW-Caption-V4.5",
    "KLATY/Huihui-Qwen3-VL-8B-Instruct-abliterated",
]

SYSTEM_PROMPT = (
    "You are an expert video analyst who writes prompts for video generation "
    "models. You describe only what is visually present, in precise physical "
    "detail, in present tense. You never mention 'the video', 'the clip', "
    "'frames', or timestamps in your description."
)

PRESETS = {
    "vace_video_prompt": (
        "Watch the person in this clip carefully, then write ONE flowing paragraph "
        "usable as a text prompt for a video generation model. Cover, woven into "
        "natural prose: the person's appearance and setting in brief; what action "
        "they are performing and how their body and head move through the clip "
        "(direction, speed, range of motion); their facial expression and how it "
        "evolves; and their mouth in close detail — lip position and shape, how far "
        "the mouth opens and closes, lip corner movement, whether teeth are visible, "
        "and any tongue movement (visibility, position, direction). Describe motion "
        "as continuous action in present tense. Do not speculate about sound, "
        "speech content, thoughts, or anything not visible. Output only the "
        "paragraph, no preamble."
    ),
    "detailed_breakdown": (
        "Analyze the person in this clip and answer in four labeled sections:\n"
        "ACTION: What the person is doing overall.\n"
        "MOTION: How their body, head, and hands move through the clip — direction, "
        "speed, range, and how the motion progresses from start to end.\n"
        "EXPRESSION: Facial expression and how it changes over the clip (brows, "
        "eyes, cheeks).\n"
        "MOUTH: Precise mouth detail over time — lip shape and separation, jaw "
        "opening/closing, lip corner movement, teeth visibility, and tongue "
        "visibility/position/movement.\n"
        "Describe only what is visible. Present tense."
    ),
    "mouth_and_face_only": (
        "Focus exclusively on the person's face in this clip. Write a detailed "
        "present-tense description of: their facial expression and how it evolves "
        "(brows, eyes, cheeks); and their mouth in fine detail over time — lip "
        "shape, mouth opening and closing amount, lip corner movement, teeth "
        "visibility, and tongue visibility, position, and movement. Do not describe "
        "the body, clothing, or background. Output only the description."
    ),
}


_CACHE = {"key": None, "model": None, "processor": None}


def _local_model_path(repo_id):
    name = repo_id.split("/")[-1]
    return os.path.join(VLM_DIR, name)


def _ensure_weights(repo_id):
    path = _local_model_path(repo_id)
    if not os.path.isfile(os.path.join(path, "config.json")):
        print(f"[vlm_video_prompt] Downloading {repo_id} to {path} ...")
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id, local_dir=path)
    return path


def _unload():
    if _CACHE["model"] is not None:
        print("[vlm_video_prompt] Unloading VLM")
    _CACHE["key"] = None
    _CACHE["model"] = None
    _CACHE["processor"] = None
    gc.collect()
    torch.cuda.empty_cache()


def _load(repo_id):
    if _CACHE["key"] == repo_id and _CACHE["model"] is not None:
        return _CACHE["model"], _CACHE["processor"]
    _unload()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = _ensure_weights(repo_id)
    print(f"[vlm_video_prompt] Loading {repo_id} from {path}")
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()

    _CACHE["key"] = repo_id
    _CACHE["model"] = model
    _CACHE["processor"] = processor
    return model, processor


def _sample_indices(n_frames, max_frames):
    if n_frames <= max_frames:
        return list(range(n_frames))
    idx = np.linspace(0, n_frames - 1, max_frames)
    return sorted(set(int(round(i)) for i in idx))


class VideoSectionToPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Video frames (batch). Slice a section with start/end_frame or feed a pre-sliced batch."}),
                "model": (MODEL_CHOICES, {"default": MODEL_CHOICES[0]}),
                "preset": (list(PRESETS.keys()) + ["custom"], {"default": "vace_video_prompt"}),
                "custom_instruction": ("STRING", {"default": "", "multiline": True, "tooltip": "Used when preset=custom, or appended to the preset as extra guidance otherwise."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 999999, "tooltip": "First frame of the section (inclusive)."}),
                "end_frame": ("INT", {"default": -1, "min": -1, "max": 999999, "tooltip": "Last frame of the section (exclusive). -1 = through the end."}),
                "max_frames": ("INT", {"default": 24, "min": 2, "max": 128, "tooltip": "Frames sent to the VLM, sampled uniformly from the section. More = better temporal detail, more VRAM/time."}),
                "fps": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": "FPS of the source frames, used for the model's sense of timing/speed."}),
                "max_new_tokens": ("INT", {"default": 512, "min": 32, "max": 2048}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "0 = deterministic (greedy)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "keep_model_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the VLM in VRAM for the next run. Off = unload and free VRAM after generating."}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("prompt", "sampled_frames")
    FUNCTION = "describe"
    CATEGORY = "prompt/vlm"
    DESCRIPTION = "Describe what a person is doing in a section of video frames (action, motion, expression, mouth/tongue) using Qwen3-VL fed with true video input."

    def describe(self, images, model, preset, custom_instruction, start_frame,
                 end_frame, max_frames, fps, max_new_tokens, temperature, seed,
                 keep_model_loaded):
        n = images.shape[0]
        end = n if end_frame < 0 else min(end_frame, n)
        start = min(start_frame, max(end - 1, 0))
        section = images[start:end]
        if section.shape[0] == 0:
            raise ValueError(f"Empty frame section: start_frame={start_frame}, end_frame={end_frame}, batch has {n} frames")

        idx = _sample_indices(section.shape[0], max_frames)
        sampled = section[idx]
        # Effective fps of the sampled sequence, so motion speed reads correctly
        effective_fps = max(fps * len(idx) / section.shape[0], 0.1)

        video = (sampled.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)  # (T,H,W,C)

        if preset == "custom":
            instruction = custom_instruction.strip() or PRESETS["vace_video_prompt"]
        else:
            instruction = PRESETS[preset]
            if custom_instruction.strip():
                instruction += "\n\nAdditional guidance: " + custom_instruction.strip()

        vlm, processor = _load(model)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "video"},
                {"type": "text", "text": instruction},
            ]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        kwargs = {}
        try:
            from transformers.video_utils import VideoMetadata
            kwargs["video_metadata"] = [VideoMetadata(
                total_num_frames=video.shape[0],
                fps=effective_fps,
                duration=video.shape[0] / effective_fps,
                frames_indices=list(range(video.shape[0])),
            )]
        except Exception as e:
            print(f"[vlm_video_prompt] VideoMetadata unavailable ({e}); proceeding without")

        try:
            inputs = processor(text=[text], videos=[video], return_tensors="pt",
                               do_sample_frames=False, **kwargs)
        except TypeError:
            inputs = processor(text=[text], videos=[video], return_tensors="pt", **kwargs)

        inputs = {k: (v.to("cuda:0") if torch.is_tensor(v) else v) for k, v in inputs.items()}

        gen_kwargs = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            torch.manual_seed(seed)
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})

        with torch.inference_mode():
            out = vlm.generate(**inputs, **gen_kwargs)

        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        prompt = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        if not keep_model_loaded:
            _unload()

        print(f"[vlm_video_prompt] frames {start}:{end} ({len(idx)} sampled @ {effective_fps:.1f} fps) -> {len(prompt)} chars")
        return (prompt, sampled)


class PromptChunkConcat:
    """Append a chunk prompt to a running text with a visible labeled header.

    Loop-friendly: wire the accumulated output back in as `previous` on the next
    iteration. Leave `label` empty to auto-number chunks.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "new_prompt": ("STRING", {"forceInput": True}),
                "label": ("STRING", {"default": "", "tooltip": "Header for this chunk, e.g. 'frames 0-80'. Empty = auto 'chunk N'."}),
            },
            "optional": {
                "previous": ("STRING", {"forceInput": True, "tooltip": "Accumulated text so far. Leave unconnected on the first chunk."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "concat"
    CATEGORY = "prompt/vlm"
    DESCRIPTION = "Concatenate chunk prompts with '=== label ===' headers and blank lines, so each chunk stays readable."

    def concat(self, new_prompt, label, previous=""):
        previous = (previous or "").rstrip()
        new_prompt = (new_prompt or "").strip()
        label = (label or "").strip()
        if not new_prompt:
            # Upstream produced nothing this iteration (bypassed/empty loop pass):
            # pass the accumulator through unchanged instead of erroring.
            return (previous,)
        if not label:
            import re
            label = f"chunk {len(re.findall(r'^=== .* ===$', previous, re.MULTILINE)) + 1}"
        block = f"=== {label} ===\n{new_prompt}"
        return (f"{previous}\n\n{block}" if previous else block,)


def _resolve_prompt_path(file_path):
    file_path = (file_path or "").strip() or "prompts/video_prompts.txt"
    if not os.path.isabs(file_path):
        file_path = os.path.join(folder_paths.get_output_directory(), file_path)
    return file_path


_CHUNK_HEADER = re.compile(r"^=== (.*) ===$", flags=re.MULTILINE)


def _parse_chunks(text):
    """Split text into [(label, body)]. Text before any header (or a file with
    no headers at all) becomes one unlabeled chunk."""
    chunks = []
    matches = list(_CHUNK_HEADER.finditer(text))
    preamble = text[: matches[0].start()].strip() if matches else text.strip()
    if preamble:
        chunks.append(("", preamble))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunks.append((m.group(1).strip(), text[m.end():end].strip()))
    return chunks


class SavePromptText:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "file_path": ("STRING", {"default": "prompts/video_prompts.txt", "tooltip": "Absolute path, or relative to the ComfyUI output directory."}),
                "mode": (["overwrite", "append"], {"default": "overwrite", "tooltip": "overwrite: file = this text (use with PromptChunkConcat accumulator). append: add this text as a new chunk each run (use inside a loop)."}),
                "label": ("STRING", {"default": "", "tooltip": "Optional '=== label ===' header written above the text. In append mode an empty label auto-numbers."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "save"
    CATEGORY = "prompt/vlm"
    OUTPUT_NODE = True
    DESCRIPTION = "Save prompt text to a file, optionally as labeled chunks. Pair with Load Prompt Chunk to recall sections in another workflow."

    def save(self, text, file_path, mode, label):
        text = (text or "").strip()
        label = (label or "").strip()
        path = _resolve_prompt_path(file_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if mode == "append" and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                existing = f.read().rstrip()
        else:
            existing = ""

        if mode == "append" and not label:
            label = f"chunk {len(_parse_chunks(existing)) + 1}"

        block = f"=== {label} ===\n{text}" if label else text
        out = f"{existing}\n\n{block}" if existing else block
        with open(path, "w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"[vlm_video_prompt] Saved {len(block)} chars to {path} ({mode})")
        return (text,)


class VideoPathToPromptPath:
    """Single source of truth for the video path in a prompt-captioning flow.

    Type the video path here once; wire `video_path` into Load Video's `video`
    input (convert the widget to an input) and `prompt_path` into Save Prompt
    Text / Load Prompt Chunk `file_path`, so the prompt file is named after
    the video: /workspace/input_vids/abcd000.mp4 -> prompts/abcd000.txt
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": "", "tooltip": "Full path to the video, e.g. /workspace/input_vids/abcd000.mp4. Quotes are stripped."}),
                "directory": ("STRING", {"default": "prompts", "tooltip": "Directory for the prompt file. Relative paths resolve against the ComfyUI output directory (in the Save/Load nodes)."}),
                "extension": ("STRING", {"default": ".txt"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt_path", "video_path", "name")
    FUNCTION = "derive"
    CATEGORY = "prompt/vlm"
    DESCRIPTION = "Derive the prompt file path from a video path (prompts/<video name>.txt). Wire video_path into Load Video (Path) and prompt_path into Save Prompt Text / Load Prompt Chunk."

    def derive(self, video_path, directory, extension):
        video_path = (video_path or "").strip().strip("'\"")
        if not video_path:
            raise ValueError("video_path is empty — enter the video file path, e.g. /workspace/input_vids/abcd000.mp4")
        name = os.path.splitext(os.path.basename(video_path))[0]
        extension = (extension or "").strip()
        if extension and not extension.startswith("."):
            extension = "." + extension
        prompt_path = os.path.join((directory or "").strip(), name + extension)
        return (prompt_path, video_path, name)


class LoadPromptChunk:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "prompts/video_prompts.txt", "tooltip": "Absolute path, or relative to the ComfyUI output directory."}),
                "chunk_index": ("INT", {"default": 1, "min": 1, "max": 9999, "tooltip": "1-based chunk number, in file order. Ignored when label is set."}),
                "label": ("STRING", {"default": "", "tooltip": "Select chunk by its '=== label ===' header instead of by index."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("prompt", "label", "chunk_count")
    FUNCTION = "load"
    CATEGORY = "prompt/vlm"
    DESCRIPTION = "Read one labeled chunk from a prompt text file saved by Save Prompt Text / Prompt Chunk Concat."

    @classmethod
    def IS_CHANGED(cls, file_path, chunk_index, label):
        path = _resolve_prompt_path(file_path)
        try:
            st = os.stat(path)
            return f"{path}:{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            return "missing"

    def load(self, file_path, chunk_index, label):
        path = _resolve_prompt_path(file_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            chunks = _parse_chunks(f.read())
        if not chunks:
            raise ValueError(f"Prompt file is empty: {path}")

        label = (label or "").strip()
        if label:
            for lbl, body in chunks:
                if lbl == label:
                    return (body, lbl, len(chunks))
            raise ValueError(f"No chunk labeled '{label}' in {path}. Labels: {[l for l, _ in chunks]}")

        if chunk_index > len(chunks):
            raise ValueError(f"chunk_index {chunk_index} out of range: {path} has {len(chunks)} chunks")
        lbl, body = chunks[chunk_index - 1]
        return (body, lbl, len(chunks))


MAX_CHUNK_OUTPUTS = 32


class LoadPromptChunksMulti:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file_path": ("STRING", {"default": "prompts/video_prompts.txt", "tooltip": "Absolute path, or relative to the ComfyUI output directory."}),
                "output_count": ("INT", {"default": 16, "min": 1, "max": MAX_CHUNK_OUTPUTS, "tooltip": "How many chunk_N output sockets the node shows."}),
            },
        }

    # chunk_count first so the chunk_N sockets sit at the tail — the JS extension
    # (web/dynamic_outputs.js) adds/removes tail sockets to match output_count,
    # keeping slot indices aligned with these RETURN_TYPES.
    RETURN_TYPES = ("INT",) + ("STRING",) * MAX_CHUNK_OUTPUTS
    RETURN_NAMES = ("chunk_count",) + tuple(f"chunk_{i + 1}" for i in range(MAX_CHUNK_OUTPUTS))
    FUNCTION = "load"
    CATEGORY = "prompt/vlm"
    DESCRIPTION = "Read a chunked prompt file and expose each chunk as its own output, one wire per prompt box. output_count sets how many sockets are shown (max 32). Missing chunks return empty strings."

    @classmethod
    def IS_CHANGED(cls, file_path, output_count):
        return LoadPromptChunk.IS_CHANGED(file_path, 1, "")

    def load(self, file_path, output_count):
        path = _resolve_prompt_path(file_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            chunks = _parse_chunks(f.read())
        if len(chunks) > output_count:
            print(f"[vlm_video_prompt] WARNING: {path} has {len(chunks)} chunks but output_count is {output_count}; the extras are not wired anywhere")
        bodies = [body for _, body in chunks[:MAX_CHUNK_OUTPUTS]]
        bodies += [""] * (MAX_CHUNK_OUTPUTS - len(bodies))
        return (len(chunks), *bodies)


NODE_CLASS_MAPPINGS = {
    "VideoSectionToPrompt": VideoSectionToPrompt,
    "PromptChunkConcat": PromptChunkConcat,
    "SavePromptText": SavePromptText,
    "VideoPathToPromptPath": VideoPathToPromptPath,
    "LoadPromptChunk": LoadPromptChunk,
    "LoadPromptChunksMulti": LoadPromptChunksMulti,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoSectionToPrompt": "Video Section → Prompt (Qwen3-VL)",
    "PromptChunkConcat": "Prompt Chunk Concat (labeled)",
    "SavePromptText": "Save Prompt Text (chunks)",
    "VideoPathToPromptPath": "Video Path → Prompt Path",
    "LoadPromptChunk": "Load Prompt Chunk",
    "LoadPromptChunksMulti": "Load Prompt Chunks (multi-output)",
}
