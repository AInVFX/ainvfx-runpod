#!/usr/bin/env python3
"""ainvfx-runpod · train.py: LoRA training ON THE POD, with musubi-tuner and sd-scripts.

The `train` profile installs it (bootstrap.sh): the two trainers, each in its own environment, and the `train`
command, which runs this file with musubi-tuner's Python. In a terminal on the pod (JupyterLab: File, New, Terminal; or `python pod.py ssh <pod>`):

  train recipes                                 every recipe: what it learns, its dataset, its base files
  train caption <dataset> --trigger WORD        writes a caption (.txt) next to every image or clip that has none
  train prep <recipe> <run> --dataset <dataset> checks the dataset, then writes and shows the run's dataset.toml and
                                                prompts.txt, to read and edit before the run; nothing starts
  train <recipe> <run> --dataset <dataset>      trains a LoRA in the background; its log follows on screen
  train log                                     follows the log of the run in progress (or of the last one) again
  train status                                  the run in progress: stage, last lines, checkpoints, GPU
  train stop                                    stops the run in progress

<dataset> is a folder of /workspace/dataset (`python pod.py push --dataset NAME FOLDER` puts one there), or a dataset
config (.toml) in musubi-tuner's format, for several folders or other settings. A run writes everything into
ComfyUI/output/train/<run>/ (checkpoints, samples, logs, its dataset config and prompts), which `python pod.py pull`
downloads, and links every checkpoint into ComfyUI's LoRA list, under train/<run>/.

The recipes repeat the settings of the AInVFX LoRA kit, proven on RTX PRO 6000 pods in September 2026, on the
musubi-tuner commit that bootstrap.sh pins; `moss` follows the MOSS-Image guide of sd-scripts, the trainer that
bootstrap.sh pins for it. README.md, "Training a LoRA", is the guide.
"""
import argparse
import codecs
import collections
import contextlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.request
from collections import Counter
from xml.sax.saxutils import escape
from pathlib import Path

ROOT = Path(os.environ.get("AINVFX_ROOT", "/workspace"))          # the tests point it at a temporary folder
COMFY = ROOT / "ComfyUI"
MUSUBI = ROOT / "musubi-tuner"
SDSCRIPTS = ROOT / "sd-scripts"
DATASETS = ROOT / "dataset"
CACHE = ROOT / "cache"
RUNS = COMFY / "output" / "train"
LORAS = COMFY / "models" / "loras" / "train"
MODELS_JSON = ROOT / "models.json"                                  # the models list bootstrap.sh fetched
JOB = RUNS / ".job.json"                                            # the run in progress, or the last one
STAGING = ROOT / ".hfdl-train"
TRAINERS = {"musubi-tuner": (MUSUBI, "src/musubi_tuner/"), "sd-scripts": (SDSCRIPTS, "")}   # folder, scripts there
COMFY_URL = os.environ.get("AINVFX_COMFY_URL", "http://127.0.0.1:8188")
CAPTION_MODEL = "Qwen/Qwen3-VL-8B-Instruct"                         # Apache 2.0, 17.6 GB, downloaded at first use
IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")        # the fork's IMAGE_EXTENSIONS and VIDEO_EXTENSIONS
VIDEOS = (".mp4", ".webm", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg")
SOUNDS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".wma")    # the fork's AUDIO_EXTENSIONS
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
ACTIVE = ("starting", "running")
SAVE_EVERY = 250          # steps between two checkpoints, and two sets of samples
PREPARED = ("dataset.toml", "prompts.txt", ".prep.json")   # what `train prep` writes into a run's folder
STABLE_SECONDS = 15       # a checkpoint untouched this long is complete: it is then converted for ComfyUI
BEAT = float(os.environ.get("AINVFX_BEAT", "30"))   # seconds between two marks of a run in its record (`beat`), its sign
                                                    # of life, and two looks for new checkpoints; the tests shorten it
CLIP_FPS = 25.0           # the frame rate the trainer reads an LTX clip at, when its block names none
FRAME_STEP = 8            # LTX's video encoder takes the first frame alone, then groups of 8: 8k + 1 frames
LONG_CLIP = 10            # a clip read whole that runs this many times the frames kept is named: decoded whole
SOUND_SHARE = 0.3         # the least share of steps with sound in a mixed run; the trainer's guide aims at 30-50%
MIX = (("images", "images"), ("clips", "clips"), ("audio", "sounds"))   # a mixed dataset: sub-folder, kind
KINDS = {"images": (IMAGES, "image_directory"), "clips": (VIDEOS, "video_directory"),
         "sounds": (SOUNDS, "audio_directory")}       # a kind's files and the block key the trainer reads

# ----------------------------------------------------------------------------- recipes
# A recipe is one kind of LoRA: its family of base files (the `training` part of models.json names them), the data it
# reads, its trainer (musubi-tuner unless named), the settings of the dataset config written for a folder, the
# trainer's caching steps, the training script and its arguments, how its checkpoints load in ComfyUI, and its
# sample prompts. {name} placeholders are filled per run: the base files by role, and config, prompts, run (the
# run's folder) and name.
COMMON = ["--dataset_config", "{config}", "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers",
          "--save_every_n_steps", str(SAVE_EVERY), "--sample_at_first", "--sample_every_n_steps", str(SAVE_EVERY),
          "--sample_prompts", "{prompts}", "--seed", "42", "--log_with", "tensorboard", "--logging_dir", "{run}/logs",
          "--output_dir", "{run}", "--output_name", "{name}"]
LTX_LATENTS = ["ltx2_cache_latents.py", "--ltx2_checkpoint", "{checkpoint}", "--vae", "{vae}", "--ltx_version", "2.5",
               "--device", "cuda", "--vae_dtype", "bf16"]
# The sample prompts are encoded with the captions and read back by the training (--use_precached_sample_prompts),
# which then loads no text encoder. The samples stay small and are decoded in one piece: LTX 2.5's video decoder
# imposes its own tiling and refuses --sample_tiled_vae.
LTX_TEXT = ["ltx2_cache_text_encoder_outputs.py", "--ltx2_checkpoint", "{checkpoint}", "--ltx2_text_encoder_checkpoint",
            "{text_encoder}", "--ltx_version", "2.5", "--device", "cuda", "--mixed_precision", "bf16", "--batch_size", "4",
            "--precache_sample_prompts", "--sample_prompts", "{prompts}"]
# The LTX base file is the dev model in bf16 (42 GB). The trainer turns its frozen weights to fp8 as it loads them
# (--fp8_base --fp8_scaled) and computes in bf16. Measured on an RTX PRO 6000 in November 2026, with the ltx_mix recipe at
# its own size and clips of 121 frames: 22.4 GB once loaded, 27.0 GB at the first step; in bf16, the 22 billion weights
# alone would take about 44 GB. The trainer's guide (docs/ltx_2.md at the pinned commit) uses the same two flags. A
# training with the base in bf16 ran out of memory; its figures were not kept.
LTX_TRAIN = ["--mixed_precision", "bf16", "--ltx2_checkpoint", "{checkpoint}", "--ltx2_video_vae", "{vae}",
             "--ltx_version", "2.5", "--ltx_version_check_mode", "warn", "--sdpa", "--fp8_base", "--fp8_scaled",
             "--gradient_checkpointing", "--network_module", "networks.lora_ltx2", "--network_dim", "32",
             "--network_alpha", "32", "--learning_rate", "1e-4", "--optimizer_type", "AdamW8bit",
             "--lr_scheduler", "constant_with_warmup", "--lr_warmup_steps", "10", "--use_precached_sample_prompts",
             "--sample_sampling_preset", "ltx25_full", "--sample_with_offloading", "--save_checkpoint_metadata"]
LTX_CLIPS = dict(target_frames=[121], frame_extraction="head", target_fps=25.0)   # 121 frames from the first; fps a decimal
LTX_SAMPLE = "--n blurry, low quality, static, watermark --w 768 --h 448 --f 65 --s 30 --l 4.0 --d 42"
LTX_STYLE = ["--ltx2_mode", "video", "--lora_target_preset", "video_sa_ca_ff", "--timestep_sampling",
             "shifted_logit_normal", "--shifted_logit_uniform_prob", "0.30", "--caption_dropout_rate", "0.1",
             "--max_train_steps", "1500"]
# The sound and the picture together (ltx_av and ltx_mix): the caches read each clip's own sound track.
LTX_AV_CACHE = [LTX_LATENTS + ["--ltx2_audio_vae", "{audio_vae}", "--ltx2_mode", "av", "--ltx2_audio_source", "video"],
                LTX_TEXT + ["--ltx2_mode", "av"]]
LTX_AV = LTX_TRAIN + ["--ltx2_audio_vae", "{audio_vae}", "--ltx2_mode", "av", "--separate_audio_buckets",
                      "--lora_target_preset", "t2v", "--audio_dim", "16", "--audio_alpha", "16", "--audio_lr", "5e-5",
                      "--timestep_sampling", "shifted_logit_normal", "--shifted_logit_uniform_prob", "0.30",
                      "--caption_dropout_rate", "0.1", "--max_train_steps", "1500", "--sample_merge_audio"]
LTX_AV_SAMPLE = ("a control room, rows of consoles under a large screen, slow pan; a voice on the radio counts down, "
                 "the room is quiet")
RECIPES = {
    "zimage": dict(
        about="Z-Image LoRA on Z-Image Base: a style, a character, an object",
        family="zimage", data="images", general=dict(resolution=[1024, 1024], batch_size=2), block={},
        cache=[["zimage_cache_latents.py", "--vae", "{vae}"],
               ["zimage_cache_text_encoder_outputs.py", "--text_encoder", "{text_encoder}", "--batch_size", "16"]],
        script="zimage_train_network.py",
        args=["--dit", "{dit}", "--vae", "{vae}", "--text_encoder", "{text_encoder}", "--sdpa", "--mixed_precision",
              "bf16", "--timestep_sampling", "logsnr", "--logit_mean", "-6.0", "--logit_std", "2.0",
              "--optimizer_type", "optimi.AdamW", "--optimizer_args", "betas=[0.9,0.99]", "weight_decay=0.01",
              "eps=1e-8", "--learning_rate", "1e-4", "--network_module", "networks.lora_zimage", "--network_dim", "32",
              "--network_alpha", "16", "--max_train_steps", "1500"],
        comfy="convert",
        sample="a narrow street at dusk, wet cobblestones, a woman in a red coat walking away, warm shop windows",
        options="--n blurry, low quality, watermark, text --w 1024 --h 1024 --fs 2.0 --s 25 --l 4 --d 42", control=None),
    "qwen_edit": dict(
        about="Qwen-Image-Edit-2511 LoRA: one edit, learned from pairs (an image to edit, its result)",
        family="qwen_edit", data="image pairs", general=dict(resolution=[1024, 1024], batch_size=1),
        block=dict(control_resolution=[1024, 1024]),
        cache=[["qwen_image_cache_latents.py", "--vae", "{vae}", "--model_version", "edit-2511"],
               ["qwen_image_cache_text_encoder_outputs.py", "--text_encoder", "{text_encoder}", "--batch_size", "1",
                "--model_version", "edit-2511"]],
        script="qwen_image_train_network.py",
        args=["--dit", "{dit}", "--vae", "{vae}", "--text_encoder", "{text_encoder}", "--model_version", "edit-2511",
              "--sdpa", "--mixed_precision", "bf16", "--timestep_sampling", "shift", "--weighting_scheme", "none",
              "--discrete_flow_shift", "2.2", "--optimizer_type", "adamw8bit", "--learning_rate", "5e-5",
              "--gradient_checkpointing", "--network_module", "networks.lora_qwen_image", "--network_dim", "16",
              "--network_alpha", "1", "--max_train_steps", "1250"],
        comfy="same", sample="make it night, the street lit by sodium lamps",
        options="--n blurry, low quality, watermark --w 1024 --h 1024 --s 20 --l 4.0 --d 42", control="--ci"),
    # sd-scripts trains MOSS-Image, which musubi-tuner does not: its own dataset format, its caches made by the training
    # itself (next to the images), the settings of its MOSS-Image guide (the timestep distribution of the pre-training).
    "moss": dict(
        about="MOSS-Image LoRA on MOSS-Image Base: a style, a character, an object (trained by sd-scripts)",
        family="moss", data="images", trainer="sd-scripts", general=dict(resolution=[1024, 1024], batch_size=1),
        block={}, cache=[], script="moss_image_train_network.py",
        args=["--pretrained_model_name_or_path", "{dit}", "--text_encoder", "{text_encoder}", "--vae", "{vae}",
              "--save_model_as", "safetensors", "--network_module", "networks.lora_generic", "--network_dim", "16",
              "--network_alpha", "1", "--network_train_unet_only", "--learning_rate", "1e-4", "--optimizer_type",
              "AdamW8bit", "--lr_scheduler", "constant", "--timestep_sampling", "truncated_logit_normal",
              "--logit_mean", "-1.09", "--logit_std", "0.95", "--discrete_flow_shift", "1.0", "--mixed_precision", "bf16",
              "--gradient_checkpointing", "--cache_latents", "--cache_latents_to_disk", "--cache_text_encoder_outputs",
              "--cache_text_encoder_outputs_to_disk", "--max_train_steps", "1500"],
        comfy="same",
        sample="a narrow street at dusk, wet cobblestones, a woman in a red coat walking away, warm shop windows",
        options="--w 1024 --h 1024 --s 30 --l 3.0 --d 42", control=None),
    "ltx": dict(
        about="LTX 2.5 LoRA from clips: a style or a motion",
        family="ltx", data="clips", general=dict(resolution=[960, 544], batch_size=1), block=LTX_CLIPS,
        cache=[LTX_LATENTS, LTX_TEXT], script="ltx2_train_network.py", args=LTX_TRAIN + LTX_STYLE, comfy="fork",
        sample="a slow dolly in on a lighthouse at dusk, waves breaking on the rocks, gulls crossing the frame",
        options=LTX_SAMPLE, control=None),
    "ltx_images": dict(
        about="LTX 2.5 LoRA from still images: a look (colours, lines, materials), never a motion",
        family="ltx", data="images", general=dict(resolution=[1024, 576], batch_size=1), block={},
        cache=[LTX_LATENTS, LTX_TEXT], script="ltx2_train_network.py", args=LTX_TRAIN + LTX_STYLE, comfy="fork",
        sample="a slow dolly in on a lighthouse at dusk, waves breaking on the rocks, gulls crossing the frame",
        options=LTX_SAMPLE, control=None),
    # The control video is encoded at half size (--reference_downscale 2): the LoRA file then carries that factor, which
    # the LTX IC-LoRA Loader Model Only node reads in ComfyUI, and the trainer aligns buckets on 64 pixels, hence
    # 1024 x 576. The samples need 121 frames, the length the control video is encoded at.
    "ltx_iclora": dict(
        about="LTX 2.5 IC-LoRA: a control video turned into a result, learned from pairs",
        family="ltx", data="clip pairs", general=dict(resolution=[1024, 576], batch_size=1), block=LTX_CLIPS,
        cache=[LTX_LATENTS + ["--reference_frames", "121", "--reference_downscale", "2", "--precache_sample_latents",
                              "--sample_prompts", "{prompts}"], LTX_TEXT],
        script="ltx2_train_network.py",
        args=LTX_TRAIN + ["--ltx2_mode", "video", "--lora_target_preset", "v2v", "--reference_frames", "121",
                          "--reference_downscale", "2", "--ltx2_first_frame_conditioning_p", "0.2",
                          "--timestep_sampling", "shifted_logit_normal", "--max_train_steps", "2000",
                          "--sample_include_reference"],
        comfy="fork", sample="a woman walks along a harbour at sunset, warm rim light, gentle camera pan",
        options="--n blurry, low quality, watermark --w 576 --h 320 --f 121 --s 30 --l 4.0 --d 42", control="--v"),
    "ltx_av": dict(
        about="LTX 2.5 LoRA from clips with their sound: the picture and the audio together",
        family="ltx", data="clips", general=dict(resolution=[960, 544], batch_size=1), block=LTX_CLIPS,
        cache=LTX_AV_CACHE, script="ltx2_train_network.py", args=LTX_AV, comfy="fork", sample=LTX_AV_SAMPLE,
        options=LTX_SAMPLE, control=None),
    # Stills, clips and sound files in one run, as the trainer's guide sets it out (« Mixed Audio-Video Training »),
    # with the settings of ltx_av and one block per kind of file. A still teaches the look and gives the sound
    # nothing; a clip teaches the motion, and the sound when it has a sound track; a sound file teaches the sound
    # alone. The trainer takes each item once per pass over the data, so the share of steps with sound is the share
    # of items with sound: the blocks with sound repeat until it reaches SOUND_SHARE (mixed_blocks), and
    # --audio_batch_probability spreads those steps through each pass. The clips are read whole up to 121 frames.
    "ltx_mix": dict(
        about="LTX 2.5 LoRA from stills, clips and sound files together: the look, the motion and the sound",
        family="ltx", data="mixed", general=dict(resolution=[960, 544], batch_size=1),
        block=dict(frame_extraction="full", max_frames=121, target_fps=25.0), cache=LTX_AV_CACHE,
        script="ltx2_train_network.py",
        args=LTX_AV + ["--audio_batch_probability", "0.4", "--audio_supervision_mode", "warn"], comfy="fork",
        sample=LTX_AV_SAMPLE, options=LTX_SAMPLE, control=None),
}
DATA = {
    "images": "images, each with its caption: a .txt of the same name",
    "clips": "video clips of 121 frames or more, each with its caption",
    "image pairs": "targets/ (the results, with their captions) and control/ (the images to edit, same names)",
    "clip pairs": "targets/ (the result clips, with their captions) and control/ (the control clips, same names)",
    "mixed": "images/ (stills), clips/ (any length, with or without a sound track) and audio/ (sound files), each optional, every file with its caption",
}
# A caption starts with its subject and says only what is seen (and, for a clip with sound, what is heard): never
# what is absent, and no word about the picture's own quality, grain, blur, colour cast, age or lens faults. For a
# style LoRA those belong to the trigger word, which learns them from the pictures.
CAPTION_PROMPTS = {
    "image": "Write a caption of this image for a training dataset: one or two short sentences, in the present tense. "
             "Start with the main subject, then what it does and where it is. Say only what is seen, never what is "
             "absent. Use no word about the picture itself: its quality, grain, blur, colour cast, age or lens faults. "
             "No opinions.",
    "video": "Write a caption of this video clip for a training dataset: one or two short sentences, in the present "
             "tense. Start with the main subject and its action, then the camera's movement. Say only what is seen, "
             "never what is absent. Use no word about the picture itself: its quality, grain, blur, colour cast, age "
             "or lens faults. No opinions.",
    "audio": "Write a caption of this video clip for a training dataset: two short sentences, in the present tense. "
             "First the main subject, its action and the camera's movement; then WHAT is heard (a voice and its words, "
             "a radio, an ambience, a noise), never how it sounds. Say only what is seen and heard, never what is "
             "absent. Use no word about the picture or the sound themselves: their quality, grain, blur, colour cast, "
             "distortion, age or lens faults. No opinions.",
    "edit": "You see two images. The first is the SOURCE, the second is the RESULT after an edit. Write the single "
            "instruction, in the imperative, one sentence, that turns the first image into the second: what to change "
            "(style, shading, colours, rendering, objects) and what to keep (subject, pose, framing). Do not describe "
            "the images, do not add commentary, output only the instruction.",
}
# --avoid: an instruction to the caption model (a system message), then one request to rewrite a caption that still
# uses a word. No code deletes a word from a caption: a sentence without its word is no sentence.
AVOID_RULE = ("You write captions for a training dataset, in complete sentences. Never use these words, in any form "
              "(singular, plural or any other): {}. Describe the picture with other words, or leave that detail out.")
REWRITE = ("Rewrite this caption: {}. Keep every other fact, in complete sentences. Answer with the caption only."
           "\n\n{}")
# What a test can see of the caption rules: a caption that starts with what the picture is (« The image shows »), or
# that states an absence (« No visible people », « There is no movement »).
OPENING = re.compile(r"(?i)^(?:in |on )?(?:the|this|an?)\s+(?:image|picture|photo(?:graph)?|still|video|clip|footage|"
                     r"frame|shot|scene\s+(?:shows|depicts|features|captures|presents))\b")
ABSENCE = re.compile(r"(?i)\b(?:no|without(?: any)?)\s+(?:visible\s+|other\s+|discernible\s+|apparent\s+)?(?:people|"
                     r"person|persons|one|humans?|figures?|movement|motion|action|activity|text|writing|sound|audio|life|"
                     r"living|signs?|animals?|vehicles?|clouds?|stars?|objects?|details?)\b|\b(?:nothing|nobody|"
                     r"no one|none)\b|\bnot\s+(?:visible|present|shown|seen|moving|occurring)\b|\bthere (?:is|are) no\b|"
                     r"\babsen(?:t|ce)\b")
STOP_WORDS = set("""a an the and or of in on at to with from by for is are was were be been this that these those it its
as into over under near behind against while during their his her they them he she we you very soft hard light dark""".split())


# ----------------------------------------------------------------------------- small helpers
VIA = os.environ.get("AINVFX_TRAIN_VIA", "")   # "python pod.py " when the words came from a computer (pod.py train)


def as_typed(msg):
    """A message as its reader types it: when the command came through `python pod.py train`, every train command
    that the message names starts with those words too."""
    return re.sub(r"(`|Next:  |\()train ", lambda m: m.group(1) + VIA + "train ", str(msg)) if VIA else msg


def say(msg=""):
    print(as_typed(msg), flush=True)


def die(msg, code=2):
    print("\nERROR: " + as_typed(msg), file=sys.stderr, flush=True)
    sys.exit(code)


def next_line(command, why, computer=False):
    """The last line of a command's output: the command to type next, then why, in a few words. A command of the
    computer (push, pull, down) is introduced as one when the words were typed on the pod."""
    say("Next:  {}{}   ({})".format("on your computer, " if computer and not VIA else "", command, why))


def dataset_name(ref):
    """The dataset that a command names: a dataset config (.toml) as it is; else the first folder under
    /workspace/dataset, since a sub-folder such as NAME/images belongs to the dataset NAME."""
    if ref.endswith(".toml"):
        return ref
    p = Path(ref)
    if p.is_absolute():
        try:
            return p.relative_to(DATASETS).parts[0]
        except (ValueError, IndexError):
            return ref
    parts = [x for x in p.parts if x not in (".", "")]
    return parts[0] if parts else ref


def duration(secs):
    secs = int(secs)
    if secs >= 3600:
        return "{} h {:02d} min".format(secs // 3600, secs % 3600 // 60)
    return "{} min {:02d} s".format(secs // 60, secs % 60) if secs >= 60 else "{} s".format(secs)


def resolve_path(ref, base):
    """A path as given: absolute, or relative to this folder when it exists here, else under `base`."""
    p = Path(ref).expanduser()
    if p.is_absolute() or p.exists():
        return p.resolve()
    return base / ref


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def set_flag(args, flag, value):
    """The arguments with `flag value` replaced, or added when the flag is absent."""
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def with_rank(args, rank, dim_flag="--network_dim", alpha_flag="--network_alpha"):
    """Rank and alpha change by the same factor: the trainer scales every LoRA update by alpha / rank, so changing
    the rank alone would change the learning speed. The learning rate is the speed setting. The sound of ltx_av and
    ltx_mix has its own pair, --audio_dim and --audio_alpha."""
    dim, alpha = int(arg_value(args, dim_flag)), float(arg_value(args, alpha_flag))
    return set_flag(set_flag(args, dim_flag, str(rank)), alpha_flag, "{:g}".format(alpha * rank / dim))


def has_sound(recipe):
    """True for the recipes that train a sound LoRA beside the picture's (ltx_av, ltx_mix): --audio-lr and
    --audio-rank set it."""
    return "--audio_dim" in RECIPES[recipe]["args"]


def fill(args, values):
    return [re.sub(r"\{(\w+)\}", lambda m: values[m.group(1)], a) for a in args]


def alive(pid):
    """True while the process runs; a zombie (ended, not yet collected) counts as ended."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path("/proc/{}/stat".format(pid)).read_text().rsplit(") ", 1)[-1][:1] != "Z"
    except OSError:
        return True


# ----------------------------------------------------------------------------- the run's record
def read_job():
    try:
        return json.loads(JOB.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_job(job):
    tmp = JOB.with_name(".job.json.tmp")
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    os.replace(tmp, JOB)


def update_job(**changes):
    job = read_job() or {}
    job.update(changes)
    write_job(job)
    return job


def active_job():
    """The run in progress, or None. A run whose process is gone (a pod restart) is not in progress."""
    job = read_job()
    if not job or job.get("state") not in ACTIVE:
        return None
    if job.get("pid"):
        return job if alive(job["pid"]) else None
    return job if time.time() - job.get("created", 0) < 60 else None


# ----------------------------------------------------------------------------- base files
def family_files(family):
    """{role: dict(key, repo, path, gb, gated, dest)} for one family of base files, from the pod's models list."""
    try:
        spec = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        die("no readable models list at {}: bootstrap.sh writes it at start (`bash /tmp/ainvfx-bootstrap.sh models` "
            "downloads it again).".format(MODELS_JSON))
    fam = (spec.get("training") or {}).get(family)
    if not fam:
        die("the models list has no training entry for {}: a models list of your own needs the `training` part of the "
            "course's models.json.".format(family))
    out = {}
    for role, key in fam.items():
        f = (spec.get("files") or {}).get(key)
        if not f:
            die("the models list names {} for {}, and has no such file.".format(key, family))
        out[role] = dict(key=key, repo=f["repo"], path=f["path"], gb=float(f.get("gb") or 0), gated=bool(f.get("gated")),
                         dest=COMFY / "models" / f["dir"] / Path(f["path"]).name)
    return out


def present(f):
    return f["dest"].is_file() and f["dest"].stat().st_size > 0


def hf_token():
    """The pod's Hugging Face token: HF_TOKEN, else the container's own variables (a terminal can lack them).
    Runpod's placeholder for a missing secret counts as no token."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        try:
            for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
                if item.startswith(b"HF_TOKEN="):
                    token = item[len(b"HF_TOKEN="):].decode("utf-8", "replace")
                    break
        except OSError:
            pass
    return "" if "{{" in token else token


def ensure_models(family):
    """The paths of a family's base files by role, downloaded first when missing: once per pod."""
    files = family_files(family)
    todo = [f for f in files.values() if not present(f)]
    if todo:
        need, free = sum(f["gb"] for f in todo), shutil.disk_usage(ROOT).free / 1e9
        if need * 1.05 > free:
            die("{:.0f} GB to download for this recipe and {:.0f} GB free on the disk: create the pod with more disk "
                "(`python pod.py up train` sizes it for the largest recipe).".format(need, free))
        download(todo)
    return {role: str(f["dest"]) for role, f in files.items()}


def download(todo):
    from huggingface_hub import hf_hub_download          # part of the trainer's environment
    token, waiting = hf_token(), []
    say("models: {} base file(s) for this recipe, {:.1f} GB, downloaded once and kept for the next runs".format(
        len(todo), sum(f["gb"] for f in todo)))
    for k, f in enumerate(todo, 1):
        say("models {}/{} · {} ({:.2f} GB) from {}".format(k, len(todo), f["dest"].name, f["gb"], f["repo"]))
        t0 = time.time()
        try:
            got = hf_hub_download(f["repo"], f["path"], local_dir=str(STAGING), token=token or None)
        except Exception as e:                            # huggingface_hub's GatedRepoError, or the network
            if f["gated"] and ("gated" in type(e).__name__.lower() or " 401" in str(e) or " 403" in str(e)):
                waiting.append(f)
                continue
            die("{} could not be downloaded from {}: {}: {}. Run the same command again: the files already here are "
                "kept.".format(f["dest"].name, f["repo"], type(e).__name__, str(e)[:300]))
        f["dest"].parent.mkdir(parents=True, exist_ok=True)
        os.replace(got, f["dest"])
        say("models {}/{} · {} in {}".format(k, len(todo), f["dest"].name, duration(time.time() - t0)))
    shutil.rmtree(STAGING, ignore_errors=True)
    if waiting:
        pages = ", ".join("https://huggingface.co/" + r for r in sorted({f["repo"] for f in waiting}))
        if token:
            die("ACTION NEEDED · the Hugging Face account of this pod's token has not accepted the licence of {}. Logged "
                "in to huggingface.co with that account, open each page and click « Agree and access repository », "
                "then run the same command again.".format(pages))
        die("ACTION NEEDED · {} is gated and this pod has no Hugging Face token. On your computer: python pod.py setup "
            "--hf-token, accept the licence on each page, then create a new pod.".format(pages))


# ----------------------------------------------------------------------------- datasets
def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    return "[" + ", ".join(toml_value(x) for x in v) + "]"


def cache_name(folder):
    try:
        rel = str(folder.relative_to(DATASETS))
    except ValueError:
        rel = folder.name
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rel)


def make_config(recipe, folder):
    """The dataset config of one folder, in its trainer's format, with the recipe's settings."""
    r = RECIPES[recipe]
    head = ["# Written by train.py for the {} recipe. To change a setting, edit this file between `train prep` and the "
            "run, or edit a copy and give --dataset <the copy>.toml.".format(recipe), ""]
    if r.get("trainer") == "sd-scripts":           # one dataset of one subset; sd-scripts caches next to the images
        lines = head + ["[general]", 'caption_extension = ".txt"', "enable_bucket = true", "", "[[datasets]]"]
        lines += ["{} = {}".format(k, toml_value(v)) for k, v in r["general"].items()]
        lines += ["", "[[datasets.subsets]]", "image_dir = {}".format(toml_value(str(folder))), "num_repeats = 1"]
        return "\n".join(lines) + "\n"
    general = dict(dict(caption_extension=".txt", enable_bucket=True, bucket_no_upscale=False), **r["general"])
    if r["data"] == "mixed":
        blocks = mixed_blocks(recipe, folder)
    else:
        cache = CACHE / recipe / cache_name(folder)
        block = {}
        if r["data"] == "images":
            block["image_directory"] = str(folder)
        elif r["data"] == "clips":
            block["video_directory"] = str(folder)
        elif r["data"] == "image pairs":
            block.update(image_directory=str(folder / "targets"), control_directory=str(folder / "control"))
        else:
            block.update(video_directory=str(folder / "targets"), reference_directory=str(folder / "control"),
                         reference_cache_directory=str(cache) + "_control")
        block.update(r["block"])
        block.update(cache_directory=str(cache), num_repeats=1)
        blocks = [block]
    lines = head + ["[general]"]
    lines += ["{} = {}".format(k, toml_value(v)) for k, v in general.items()]
    for block in blocks:
        lines += ["", "[[datasets]]"] + ["{} = {}".format(k, toml_value(v)) for k, v in block.items()]
    return "\n".join(lines) + "\n"


def mix_parts(folder):
    """[(kind, folder)] of a dataset for the ltx_mix recipe: its sub-folders images/, clips/ and audio/, those that
    exist; or, with none of them, the folder itself once for each kind of file it holds. The trainer lists a folder by
    its files' extensions, so the blocks of one folder each take their own kind."""
    subs = [(kind, folder / sub) for sub, kind in MIX if (folder / sub).is_dir()]
    return subs or [(kind, folder) for _, kind in MIX if media_files(folder, KINDS[kind][0])]


def sound_repeats(stills, sound, silent):
    """How many times the blocks with sound (clips and sound files) repeat in one pass over the data: the least, up to
    10, that gives at least SOUND_SHARE of the steps with sound. Stills repeat once. When even 10 falls short (many
    clips without sound), 1, and the check says what to change."""
    for r in range(1, 11):
        if sound and r * sound >= SOUND_SHARE * (stills + r * (sound + silent)):
            return r
    return 1


def mixed_blocks(recipe, folder):
    """The blocks of a mixed dataset: one per kind of file, each with its own cache; the clips read whole up to 121
    frames; the blocks with sound repeated as sound_repeats says, from the captioned files' count."""
    parts = mix_parts(folder)
    if not parts:
        die("{} holds no images, clips or sound files, and no images/, clips/ or audio/ folder (README, \"Stills, clips "
            "and sound in one run\")".format(folder))
    others = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")
                    and p.name not in [sub for sub, _ in MIX])
    if others and any(where != folder for _, where in parts):
        say("{}: not read: {} (the ltx_mix recipe reads images/, clips/ and audio/)".format(folder, ", ".join(others)))
    if len({where for _, where in parts}) < len(parts):  # one folder for several kinds: one caption per name
        stems = Counter(f.stem for kind, where in parts for f in media_files(where, KINDS[kind][0]))
        shared = sorted(s for s, k in stems.items() if k > 1)
        if shared:
            die("{}: a still, a clip or a sound file share a name, and so one caption: {}. Give each file its own name, "
                "or put each kind in its own sub-folder: images/, clips/, audio/".format(folder, ", ".join(shared[:4])))
    stills = sound = silent = 0
    for kind, where in parts:
        files = [f for f in media_files(where, KINDS[kind][0]) if caption_of(f)]
        if kind == "images":
            stills += len(files)
        elif kind == "sounds":
            sound += len(files)
        else:                                           # a clip that cannot be read here counts as one with sound
            probes = [clip_probe(f) for f in files]
            silent += sum(1 for p in probes if p and not p[2])
            sound += sum(1 for p in probes if not p or p[2])
    repeats, blocks = sound_repeats(stills, sound, silent), []
    for kind, where in parts:
        block = {KINDS[kind][1]: str(where)}
        if kind == "clips":
            block.update(RECIPES[recipe]["block"])
        name = cache_name(where) if where != folder else "{}_{}".format(cache_name(folder), kind)
        block.update(cache_directory=str(CACHE / recipe / name), num_repeats=1 if kind == "images" else repeats)
        blocks.append(block)
    return blocks


def dataset_config(recipe, ref):
    """(the dataset config's text, where it comes from): the .toml named, or one written for the folder named."""
    if ref.endswith(".toml"):
        path = resolve_path(ref, DATASETS)
        try:
            return path.read_text(encoding="utf-8"), str(path)
        except OSError:
            die("no dataset config {}".format(path))
    folder = resolve_path(ref, DATASETS)
    if not folder.is_dir():
        die("no dataset folder {} (python pod.py push --dataset {} <your folder> sends one)".format(folder, ref))
    return make_config(recipe, folder), str(folder)


def dataset_blocks(text, source):
    """Every folder block of a config, with the settings it inherits and the format it came in: musubi-tuner's
    (the folder in the [[datasets]] block) or sd-scripts' (one folder per [[datasets.subsets]], image_dir)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        die("{} is not valid TOML: {}".format(source, e))
    general, blocks = data.get("general") or {}, []
    for b in data.get("datasets") or []:
        if "subsets" not in b:
            blocks.append(dict(general, _format="musubi-tuner", **b))
            continue
        for s in b["subsets"]:
            m = dict(general, _format="sd-scripts")
            m.update((k, v) for k, v in b.items() if k != "subsets")
            m.update(s)
            if "image_dir" in m:
                m["image_directory"] = m.pop("image_dir")
            blocks.append(m)
    if not blocks:
        die("{} has no [[datasets]] block".format(source))
    return blocks


def media_files(folder, exts):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."))


def caption_of(f):
    try:
        return " ".join(f.with_suffix(".txt").read_text(encoding="utf-8").split())
    except OSError:
        return ""


def control_index(folder):
    """{file name without extension: file} of a control folder: a pair is matched by name, whatever the extension."""
    return {p.stem: p for p in media_files(folder, IMAGES + VIDEOS)}


# ----------------------------------------------------------------------------- clips: their length and their sound
def have_pyav():
    """True when PyAV can be imported: the trainer's environment holds it, so `train` always has it on a pod."""
    import importlib.util
    return importlib.util.find_spec("av") is not None


def clip_probe(path):
    """(frames, frames per second, has a sound track) of a clip, read from its container by PyAV; None when the file
    cannot be read, or when PyAV is missing. The frame count is the one the video stream states, or its packets
    counted when the container states none."""
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as c:
            v = c.streams.video[0]
            fps = float(v.average_rate or v.base_rate or 0)
            frames = int(v.frames or 0) or sum(1 for p in c.demux(v) if p.size)
            return frames, fps, any(s.type == "audio" for s in c.streams)
    except Exception:                                     # PyAV's own errors, or a file without a video stream
        return None


def frames_at(frames, fps, rate, end=None):
    """The frames a clip gives at the block's frame rate, counted as the trainer counts them. Within 1 fps of the rate
    (the source's rate rounded up), every frame is read as it is. A faster source loses frames to reach the rate. A
    slower source keeps every frame, and the trainer numbers them at the block's rate: with `end`, the longest length
    "head" asks for, it stops at the frame numbered `end`, so it reads fewer frames than that."""
    if not fps or abs(math.ceil(fps) - rate) <= 1:
        return frames
    step = rate / fps
    if step < 1:
        return int((frames - 1) * step) + 1
    return frames if end is None else min(frames, math.ceil(end / step))


def frame_length(n):
    """A length as LTX's video encoder takes it: rounded down to 8k + 1 frames (0 for none)."""
    return (n - 1) // FRAME_STEP * FRAME_STEP + 1 if n > 0 else 0


def frames_kept(block, frames):
    """The frames the trainer takes from a clip that gives `frames` at the block's rate, 0 when it leaves the clip out:
    from the start, the longest length of target_frames that fits ("head", the default), or the whole clip up to
    max_frames ("full"); both as 8k + 1 frames."""
    if block.get("frame_extraction", "head") == "full":
        return frame_length(min(frames, int(block.get("max_frames", 129))))
    return max((frame_length(t) for t in block.get("target_frames", [1]) if frames >= frame_length(t)), default=0)


def av_recipe(recipe):
    """True for a recipe that trains the sound too (--ltx2_mode av)."""
    return arg_value(RECIPES[recipe]["args"], "--ltx2_mode") == "av"


def check_clips(where, block, files, av_run):
    """The clips' lengths before any GPU time: the frames each clip gives at the block's frame rate, against what the
    trainer takes from it. Says how many clips the trainer leaves out and names the first ones; in a run with sound,
    names the clips without a sound track. Returns (a problem when no clip can be used, else None; the number of
    clips with a sound track, None when PyAV is missing here)."""
    if not have_pyav():
        say("{}: the clips' lengths are not checked here: PyAV is missing (the trainer's environment holds it)".format(
            where))
        return None, None
    rate, full = float(block.get("target_fps") or CLIP_FPS), block.get("frame_extraction", "head") == "full"
    source, most = block.get("source_fps"), frames_kept(block, 10 ** 9)
    end = None if full else max(block.get("target_frames", [1]))     # "head" stops reading at its longest length
    rows, unread, slow = [], [], []
    for f in files:
        probe = clip_probe(f)
        if probe:
            fps = float(source or probe[1])
            n = frames_at(probe[0], fps, rate, end)
            rows.append((f.name, n, frames_kept(block, n), probe[2]))
            if not frames_kept(block, n) and frames_kept(block, frames_at(probe[0], fps, rate)):
                slow.append("{} ({:g} fps)".format(f.name, fps))
        else:
            unread.append(f.name)

    def named(items):
        names = [x if isinstance(x, str) else "{} ({})".format(x[0], x[1]) for x in items]
        return ", ".join(names[:4]) + (" and {} more".format(len(names) - 4) if len(names) > 4 else "")
    kept, out = [r for r in rows if r[2]], [r for r in rows if not r[2]]
    if full:
        lengths = sorted(Counter(r[2] for r in kept).items(), reverse=True)
        say("{}: at {:g} fps, each clip is read whole up to {} frames: {}".format(where, rate, most, ", ".join(
            "{} clip(s) of {} frames".format(c, k) for k, c in lengths) or "none"))
        stills = [r for r in kept if r[2] == 1]
        if stills:
            say("  {} clip(s) give fewer than {} frames: the trainer keeps one frame of each, as a still: {}".format(
                len(stills), FRAME_STEP + 1, named(stills)))
        long_ = [r for r in kept if r[1] > LONG_CLIP * most]
        if long_:
            say("  {} clip(s) run far longer than {} frames, and the trainer decodes each whole first: cut them to save "
                "time and memory: {}".format(len(long_), most, named(long_)))
    elif most == 1:
        say("{}: target_frames is [1], the trainer's default, so it takes 1 frame of each clip, as a still. For clips, "
            "set target_frames = [121], or frame_extraction = \"full\" with max_frames = 121".format(where))
    else:
        say("{}: at {:g} fps, {} of {} clips give the {} frames the trainer takes".format(
            where, rate, len(kept), len(files), most))
        if out:
            say("  {} clip(s) give fewer frames, and the trainer leaves them out: {}".format(len(out), named(out)))
        if slow:
            say("  {} of them run slower than {:g} fps: the trainer numbers their frames at {:g} fps and stops at frame "
                "{}, before the clip gives enough. Have each read whole (README, \"Clips of several lengths\"): "
                "{}".format(len(slow), rate, rate, end, named(slow)))
    if unread:
        say("  {} file(s) could not be read as clips, and the trainer leaves them out: {}".format(
            len(unread), named(unread)))
    silent = [r[0] for r in rows if not r[3]]
    if av_run and silent:
        say("  {} clip(s) have no sound: they train the picture only, and the trainer's sound cache counts each as "
            "failed (\"No audio stream found\"): {}".format(len(silent), named(silent)))
    if kept:
        return None, sum(1 for r in rows if r[3])
    if full:
        return "{}: no file here could be read as a clip".format(where), 0
    need = min(frame_length(t) for t in block.get("target_frames", [1]))
    return ("{}: no clip gives {} frames at {:g} fps, so the trainer would have nothing to learn from. Use clips of {} "
            "frames or more ({:.1f} s), or have each read whole (README, \"Clips of several lengths\")".format(
                where, need, rate, need, need / rate)), 0


def block_kind(b):
    """The kind of files a block holds: images, clips, image pairs, clip pairs or sounds."""
    if "audio_directory" in b or "audio_jsonl_file" in b:
        return "sounds"
    pairs = " pairs" if b.get("reference_directory") or b.get("control_directory") else "s"
    return ("clip" if "video_directory" in b or "video_jsonl_file" in b else "image") + pairs


def check_blocks(recipe, blocks, source):
    """Every block of a dataset config, checked against the recipe before any GPU time is spent: its folder, its files,
    their captions and partners, the clips' lengths, two settings the trainer refuses, and for a mixed run the share
    of steps with sound. Returns one summary per block (None for a JSONL dataset, which is not checked here)."""
    want, infos, caches, problems = RECIPES[recipe]["data"], [], [], []
    trainer = RECIPES[recipe].get("trainer", "musubi-tuner")
    accepted = ("images", "clips", "sounds") if want == "mixed" else (want,)
    for n, b in enumerate(blocks, 1):
        where = "{} (block {})".format(source, n) if len(blocks) > 1 else source
        if b.get("_format") != trainer:
            problems.append("{} is in {}'s dataset format, and the {} recipe trains with {}".format(
                where, b.get("_format"), recipe, trainer))
            continue
        if "image_jsonl_file" in b or "video_jsonl_file" in b or "audio_jsonl_file" in b:
            say("{}: a JSONL dataset, not checked here".format(where))
            infos.append(None)
            continue
        kind = block_kind(b)
        if kind not in accepted:
            problems.append("{} holds {}, and the {} recipe trains on {}".format(
                where, kind, recipe, "stills, clips and sound files" if want == "mixed" else want))
            continue
        video, sounds = kind.startswith("clip"), kind == "sounds"
        folder = b.get("video_directory") or b.get("image_directory") or b.get("audio_directory")
        control = b.get("reference_directory") or b.get("control_directory")
        if not folder or not Path(folder).is_dir():
            problems.append("{}: no folder {}{}".format(where, folder, " (a pair dataset holds targets/ and control/)"
                                                        if control else ""))
            continue
        files = media_files(folder, SOUNDS if sounds else VIDEOS if video else IMAGES)
        noun = "sound files" if sounds else "clips" if video else "images"
        captioned = [f for f in files if caption_of(f)]
        bare = [f.name for f in files if not caption_of(f)]
        index = control_index(control) if control and Path(control).is_dir() else {}
        if not files:
            problems.append("{}: no {} in {}".format(where, noun, folder))
        elif not captioned:
            problems.append("{}: no captions in {}: {}".format(where, folder, "write one for each sound file (README, "
                            "\"Stills, clips and sound in one run\")" if sounds else
                            "`train caption <dataset> --trigger <word>` writes them"))
        elif bare and (video or sounds):                # the trainer opens each caption and stops on a missing one
            problems.append("{}: {} {} without a caption, and the trainer stops on the first one: write theirs, or "
                            "take them out: {}".format(where, len(bare), "clip(s)" if video else "sound file(s)",
                                                       ", ".join(bare[:4])))
        elif control and not Path(control).is_dir():
            problems.append("{}: no folder {} (the files the model is given, same names as the results)".format(
                where, control))
        elif control and any(f.stem not in index for f in files):
            lonely = [f.name for f in files if f.stem not in index]
            problems.append("{}: {} file(s) without a partner of the same name in {}: {}".format(
                where, len(lonely), control, ", ".join(lonely[:3])))
        fps = b.get("target_fps")
        if fps is not None and not isinstance(fps, float):
            problems.append("{}: write target_fps as a decimal ({:.1f}): the trainer refuses a whole number".format(
                where, fps))
        if trainer == "musubi-tuner":                    # sd-scripts keeps its caches next to the images
            cache = b.get("cache_directory")
            if not cache:
                problems.append("{}: no cache_directory".format(where))
            elif cache in caches:
                problems.append("{}: cache_directory {} is another block's too: the trainer needs one per "
                                "block".format(where, cache))
            caches.append(cache)
        sound = len(captioned) if sounds else 0
        if files and captioned:
            say("{}: {} {}, {} with a caption{}".format(where, len(files), noun, len(captioned),
                                                        ", each with its partner" if control else ""))
            if bare and not (video or sounds):
                say("  {} without a caption: write theirs, or take them out{}".format(
                    len(bare), " (the trainer leaves them out)" if trainer == "musubi-tuner" else ""))
            if video:
                problem, sound = check_clips(where, b, captioned, av_recipe(recipe))
                if problem:
                    problems.append(problem)
        infos.append(dict(files=captioned, control=control, index=index, kind=kind, sound=sound,
                          repeats=int(b.get("num_repeats", 1))))
    if want == "mixed" and not problems:
        mix_share(source, [i for i in infos if i], problems)
    if problems:
        die("the dataset is not ready:\n  " + "\n  ".join(problems))
    return infos


def mix_share(source, infos, problems):
    """The share of steps with sound in a mixed run, said before any GPU time. No sound stops the run, since the
    trainer's sampler fails without it (--audio_batch_probability), and so does sound without a still or a clip."""
    if not infos:
        return
    if all(i["kind"] == "sounds" for i in infos):
        problems.append("{}: only sound files: the ltx_mix recipe needs stills or clips beside them".format(source))
        return
    steps = sum(len(i["files"]) * i["repeats"] for i in infos)
    heard = sum((len(i["files"]) if i["sound"] is None else i["sound"]) * i["repeats"] for i in infos)
    if not heard:
        problems.append("{}: no clip with a sound track and no sound file, and the ltx_mix recipe trains the sound too. "
                        "For the picture alone: `train ltx_images` on the stills, then `train ltx` on the clips with "
                        "--from the first run".format(source))
        return
    say("{}: {} of the {} steps of each pass over the data have sound ({:.0%}; the trainer's guide aims at 30 to "
        "50%)".format(source, heard, steps, heard / steps))
    if heard / steps < SOUND_SHARE:
        say("  Under 30%, the sound learns slowly. Add clips with sound or sound files, take stills out, or raise "
            "num_repeats on the blocks with sound in a copy of the run's dataset.toml")


# ----------------------------------------------------------------------------- sample prompts
PROMPTS_HEAD = ("# The sample prompts of this run, one per line, with their options after the text (--w, --h, --s, --d...).\n"
                "# The trainer renders them at the start and every {} steps, into the run's sample folder.\n".format(SAVE_EVERY))


def prompt_lines(text):
    """The prompts of a prompts file: its lines that are neither empty nor comments."""
    return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def sample_line(r, text, partner):
    text = " ".join(text.replace(" --", " - ").split())        # a caption must not open an option of the prompt line
    ctrl = "{} {} ".format(r["control"], partner) if r["control"] and partner else ""
    return "{} {}{}".format(text, ctrl, r["options"])


def guess_trigger(caption):
    """The trigger word of a caption written by `train caption`: the word before its first comma."""
    m = re.match(r"([^\s,]+),\s", caption)
    return m.group(1) if m else ""


def make_prompts(recipe, info, trigger):
    """(the text of the sample prompts, the trigger used): two captions of the dataset (the first and the middle one),
    to see early that the LoRA learns what it sees, then the recipe's own subject with the trigger, to see whether
    the LoRA carries over to something new."""
    r, files = RECIPES[recipe], info["files"]
    picks = [files[0]] + ([files[len(files) // 2]] if len(files) > 1 else [])

    def partner(f):
        return info["index"].get(f.stem) if r["control"] else None
    lines = [sample_line(r, caption_of(f), partner(f)) for f in picks]
    trigger = trigger or guess_trigger(caption_of(files[0]))
    if trigger:
        lines.append(sample_line(r, "{}, {}".format(trigger, r["sample"]), partner(files[0])))
    return PROMPTS_HEAD + "\n".join(lines) + "\n", trigger


# ----------------------------------------------------------------------------- a run
def resolve_from(ref, earlier):
    """The weights a stage starts from: a run's final LoRA by the run's name, a checkpoint by its file name, or a path."""
    if ref.endswith((".comfy.safetensors", "_comfy.safetensors")):
        die("--from takes a checkpoint in musubi-tuner's own format ({}), not its ComfyUI copy".format(
            ref.replace(".comfy.safetensors", ".safetensors").replace("_comfy.safetensors", ".safetensors")))
    if not ref.endswith(".safetensors"):                          # a run's name: its final weights
        path = RUNS / ref / (ref + ".safetensors")
        if ref not in earlier and not path.is_file():
            die("--from {}: no finished run of that name ({} is missing)".format(ref, path))
        return str(path)
    if "/" in ref or os.sep in ref:
        path = Path(ref).expanduser()
        if not path.is_file():
            die("--from: no file {}".format(path))
        return str(path.resolve())
    hits = sorted(RUNS.glob("*/" + ref))
    if len(hits) != 1:
        die("--from {}: {} in {}".format(ref, "no such checkpoint" if not hits else "several runs hold that name", RUNS))
    return str(hits[0])


def parse_stages(recipe, argv):
    """(stages, trigger) from `<run> [options] --then <run> [options] ...`. A stage without --dataset takes the one
    before."""
    groups, cur = [], []
    for a in argv:
        if a == "--then":
            groups.append(cur)
            cur = []
        else:
            cur.append(a)
    groups.append(cur)
    p = argparse.ArgumentParser(prog="train {} <run>".format(recipe), description=RECIPES[recipe]["about"] + ". Dataset: "
                                + DATA[RECIPES[recipe]["data"]] + ". Several stages: --then <run> [options], repeated.")
    p.add_argument("run", help="the run's name: its folder in ComfyUI/output/train and the name of its files")
    p.add_argument("--dataset", help="a folder of /workspace/dataset, or a dataset config (.toml)")
    p.add_argument("--steps", type=int, help="the number of training steps (the recipe's own otherwise)")
    p.add_argument("--lr", type=float, help="the learning rate (the recipe's own otherwise)")
    p.add_argument("--rank", type=int, help="the LoRA's rank; alpha changes by the same factor")
    p.add_argument("--audio-lr", dest="audio_lr", type=float,
                   help="ltx_av and ltx_mix: the sound's learning rate (the recipe's own otherwise); --lr sets the picture's")
    p.add_argument("--audio-rank", dest="audio_rank", type=int,
                   help="ltx_av and ltx_mix: the sound's rank, its alpha by the same factor; --rank sets the picture's")
    p.add_argument("--from", dest="start", metavar="RUN_OR_CHECKPOINT",
                   help="start from these weights: a run's name (its final LoRA) or a checkpoint's file name; with --steps")
    p.add_argument("--trigger", help="the trigger word of the third sample prompt (read from the captions otherwise)")
    p.add_argument("--prompts", nargs="?", const="", help=argparse.SUPPRESS)   # gone: train prep writes prompts.txt
    stages, earlier, first = [], [], None
    for i, group in enumerate(groups):
        if not group:
            die("--then must be followed by a run name and its options")
        a = p.parse_args(group)
        first = first or a
        if not RUN_NAME.fullmatch(a.run):
            die("a run name takes letters, digits, _ and -, up to 64 (got \"{}\")".format(a.run))
        if a.run in earlier:
            die("two stages are named {}".format(a.run))
        if a.prompts is not None:
            die("--prompts is gone: `train prep {} {} --dataset ...` writes the run's prompts.txt, which you edit before "
                "the run".format(recipe, a.run))
        if i and a.trigger:
            die("--trigger goes with the first run")
        if (a.steps is not None and a.steps < 1) or (a.rank is not None and a.rank < 1) or (a.lr is not None and a.lr <= 0) \
                or (a.audio_rank is not None and a.audio_rank < 1) or (a.audio_lr is not None and a.audio_lr <= 0):
            die("--steps, --rank, --lr, --audio-rank and --audio-lr take positive numbers")
        if (a.audio_lr or a.audio_rank) and not has_sound(recipe):
            die("--audio-lr and --audio-rank set the sound of ltx_av and ltx_mix; {} trains no sound: use --lr and "
                "--rank".format(recipe))
        dataset = a.dataset or (stages[-1]["dataset"] if stages else None)
        if not dataset:
            die("which data? --dataset NAME (a folder of /workspace/dataset) or --dataset FILE.toml")
        if a.start and not a.steps:
            die("--from needs --steps N: the steps of the new run, whose count starts at 0")
        stages.append(dict(name=a.run, dataset=dataset, steps=a.steps, lr=a.lr, rank=a.rank, audio_lr=a.audio_lr,
                           audio_rank=a.audio_rank, start=resolve_from(a.start, earlier) if a.start else None))
        earlier.append(a.run)
    return stages, first.trigger


def stage_commands(recipe, stage, values):
    """[title, argv] of every step of one stage: the trainer's caches (musubi-tuner makes them first, sd-scripts
    within the training), then the training, each with the trainer's own Python."""
    r = RECIPES[recipe]
    home, scripts = TRAINERS[r.get("trainer", "musubi-tuner")]
    python, accelerate = str(home / ".venv" / "bin" / "python"), str(home / ".venv" / "bin" / "accelerate")
    cmds = [["caching ({})".format(c[0].split("_cache_")[1][:-3].replace("_", " ")),
             [python, scripts + c[0], "--dataset_config", values["config"]] + fill(c[1:], values)]
            for c in r["cache"]]
    args = fill(r["args"] + COMMON, values)
    if stage["steps"]:
        args = set_flag(args, "--max_train_steps", str(stage["steps"]))
    if stage["lr"]:
        args = set_flag(args, "--learning_rate", "{:g}".format(stage["lr"]))
    if stage["rank"]:
        args = with_rank(args, stage["rank"])
    if stage.get("audio_lr"):                   # .get: a stage that train prep of 1.9.0 recorded has no such key
        args = set_flag(args, "--audio_lr", "{:g}".format(stage["audio_lr"]))
    if stage.get("audio_rank"):
        args = with_rank(args, stage["audio_rank"], "--audio_dim", "--audio_alpha")
    if stage["start"]:
        args = set_flag(args, "--network_weights", stage["start"])
    if r.get("trainer") == "sd-scripts":
        args.append("--console_log_simple")      # one line per log record, without colours (library/utils.py)
    cmds.append(["training", [accelerate, "launch", "--num_cpu_threads_per_process", "1", "--num_processes", "1",
                              "--num_machines", "1", "--dynamo_backend", "no", "--mixed_precision", "bf16",
                              scripts + r["script"]] + args])      # the three values accelerate otherwise warns about
    return cmds


def trainer_env():
    """The environment of a trainer's commands. Python's SyntaxWarning, about the libraries' own source code, is
    silenced: it is never about the run. Output is unbuffered, so train.log follows the run as it goes, in order."""
    warnings = [w for w in os.environ.get("PYTHONWARNINGS", "").split(",") if w]
    return dict(os.environ, PYTHONWARNINGS=",".join(warnings + ["ignore::SyntaxWarning"]), PYTHONUNBUFFERED="1")


def publish(recipe, run, name, final=False):
    """Every checkpoint of a run, usable in ComfyUI: Z-Image's converted (musubi-tuner's own format does not load
    there), LTX's as the fork writes them (.comfy.safetensors), Qwen-Image-Edit's and MOSS-Image's as they are; each linked into ComfyUI's LoRA
    list, under train/<run>/."""
    kind, now = RECIPES[recipe]["comfy"], time.time()
    weights = [f for f in sorted(run.glob(name + "*.safetensors"))
               if not f.name.endswith((".comfy.safetensors", "_comfy.safetensors"))]
    if kind == "convert":
        for f in weights:
            out = f.with_name(f.stem + "_comfy.safetensors")
            if out.exists() or (not final and now - f.stat().st_mtime < STABLE_SECONDS):
                continue
            tmp = out.with_name("." + out.name)
            r = subprocess.run([str(MUSUBI / ".venv" / "bin" / "python"), "src/musubi_tuner/convert_lora.py",
                                "--input", str(f), "--output", str(tmp), "--target", "other"],
                               cwd=str(MUSUBI), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if r.returncode == 0 and tmp.is_file():
                os.replace(tmp, out)
            else:
                tmp.unlink(missing_ok=True)
                print("conversion of {} for ComfyUI failed: {}".format(f.name, r.stderr.decode("utf-8", "replace")[-300:]),
                      file=sys.stderr, flush=True)
    ending = {"convert": "_comfy.safetensors", "fork": ".comfy.safetensors"}.get(kind)
    usable = [f for f in sorted(run.glob(name + "*.safetensors")) if (f.name.endswith(ending) if ending else f in weights)]
    if usable:
        folder = LORAS / name
        folder.mkdir(parents=True, exist_ok=True)
        for f in usable:
            link = folder / f.name
            if not link.is_symlink() and not link.exists():
                link.symlink_to(f)


# ----------------------------------------------------------------------------- the sample sheet
# One picture of a run's samples, made again after each round of samples: a row for each sample prompt, in the order
# of prompts.txt, and a column for each round, its step above it. The trainers name a sample
# <run>_<step>_<prompt>_<date and time>_<seed>, the step as 000250, or e000000 for the samples before the first step;
# a name with an epoch above 0 (e000039) is the second render of a step's samples, which the LTX trainer makes when a
# pass over the dataset ends on a step that renders samples: the same pictures, left out. An LTX sample is three files:
# the picture (.mp4), the sound (.wav), both (_av.mp4). Pillow and PyAV come with the trainer's environment.
SHEET = "sample_sheet.jpg"
SHEET_COLUMNS = 12        # past this many rounds, as many columns evenly spaced, the first and the last always in
SHEET_CELL = 320          # pixels across a cell
SHEET_SETTLE = 5          # seconds: a sample written more recently may be unfinished, and waits for the next sheet
SAMPLE_FILE = re.compile(r"_(e?)(\d{6})_(\d\d)_\d{14}_\d+(_av)?\.(png|jpg|jpeg|webp|mp4)$")
AI_SOURCE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
SHEET_XMP = ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
             'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
             'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmlns:dc="http://purl.org/dc/elements/1.1/">'
             '<Iptc4xmpExt:DigitalSourceType>{}</Iptc4xmpExt:DigitalSourceType><dc:description><rdf:Alt>'
             '<rdf:li xml:lang="x-default">{}</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF>'
             '</x:xmpmeta>\n<?xpacket end="w"?>')


def sample_grid(names):
    """{step: {prompt: name}} of a run's sample files; for a video, the picture alone, else the file with sound."""
    grid = {}
    for name in sorted(names):
        m = SAMPLE_FILE.search(name)
        if not m or (m.group(1) == "e" and int(m.group(2))):
            continue
        cell = grid.setdefault(int(m.group(2)), {})
        prompt = int(m.group(3))
        if prompt not in cell or cell[prompt].endswith("_av.mp4"):
            cell[prompt] = name
    return grid


def sheet_steps(steps, limit=SHEET_COLUMNS):
    """The rounds the sheet shows: every one up to limit; past it, limit of them evenly spaced, with the first and the
    last."""
    if len(steps) <= limit:
        return list(steps)
    return [steps[i] for i in sorted({round(k * (len(steps) - 1) / (limit - 1)) for k in range(limit)})]


def sample_picture(path):
    """A sample as a picture: an image as it is; of a clip, its middle frame."""
    from PIL import Image
    if path.suffix.lower() != ".mp4":
        with Image.open(path) as im:
            return im.convert("RGB")
    import av
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        middle, frames = (int(v.frames) // 2 if v.frames else None), []
        for k, frame in enumerate(c.decode(v)):
            if k == middle:
                return frame.to_image().convert("RGB")
            frames.append(frame)
        if not frames:
            raise ValueError("no frame in " + path.name)
        return frames[len(frames) // 2].to_image().convert("RGB")


def make_sheet(run, name, settle=SHEET_SETTLE):
    """Writes sample_sheet.jpg in the run's folder, from the samples there; returns (prompts, steps), or None when
    there is no sample yet. A sample written in the last `settle` seconds waits; one that cannot be read leaves its
    cell empty."""
    from PIL import Image, ImageDraw, ImageFont
    folder = run / "sample"
    now = time.time()
    files = [f for f in folder.iterdir() if f.is_file() and now - f.stat().st_mtime >= settle] if folder.is_dir() else []
    grid = sample_grid(f.name for f in files)
    if not grid:
        return None
    try:
        rows = len(prompt_lines((run / "prompts.txt").read_text(encoding="utf-8")))
    except OSError:
        rows = 0
    rows = max([rows] + [p + 1 for cell in grid.values() for p in cell])
    steps = sheet_steps(sorted(grid))
    pictures = {}
    for step in steps:
        for prompt, file in grid[step].items():
            try:
                pictures[step, prompt] = sample_picture(folder / file)
            except Exception:                             # unfinished, or unreadable: an empty cell
                pass
    if not pictures:
        return None
    first = next(iter(pictures.values()))
    cell_w, gap, band = SHEET_CELL, 8, 48
    cell_h = max(1, round(cell_w * first.height / first.width))
    sheet = Image.new("RGB", (len(steps) * (cell_w + gap) - gap, band + rows * (cell_h + gap) - gap), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:                                     # Pillow before 10.1
        font = ImageFont.load_default()
    for c, step in enumerate(steps):
        x, label = c * (cell_w + gap), "{:,}".format(step).replace(",", " ")
        draw.text((x + (cell_w - draw.textlength(label, font=font)) / 2, 8), label, fill="#0A0A0A", font=font)
        for prompt in range(rows):
            if (step, prompt) in pictures:
                sheet.paste(pictures[step, prompt].resize((cell_w, cell_h), Image.LANCZOS),
                            (x, band + prompt * (cell_h + gap)))
    tmp = run / (".tmp_" + SHEET)
    xmp = SHEET_XMP.format(AI_SOURCE, escape("AI-generated samples of the training run " + name))
    sheet.save(tmp, "JPEG", quality=88, xmp=xmp.encode("utf-8"))
    os.replace(tmp, run / SHEET)
    return rows, steps


def sample_sheet(run, name, state, note, final=False):
    """Makes the sheet again when the run's samples changed, and at the end of the run. It never fails the run: one
    [AINVFX] line says why a sheet cannot be made."""
    folder = run / "sample"
    try:
        seen = sorted((f.name, f.stat().st_size) for f in folder.iterdir()) if folder.is_dir() else []
    except OSError:
        seen = []
    if not seen or (seen == state.get("seen") and not final):
        return
    state["seen"] = seen
    try:
        made = make_sheet(run, name, 0 if final else SHEET_SETTLE)    # at the end, the trainer has closed every file
    except Exception as e:
        why = (str(e).splitlines() or [type(e).__name__])[0][:200]
        if state.get("why") != why:
            state["why"] = why
            note("no sample sheet: {}".format(why))
        return
    if made and (final or not state.get("said")):
        state["said"] = True
        note("sample sheet: {} · {} prompt(s) · {}".format(run / SHEET, made[0], "steps {} to {}".format(
            made[1][0], made[1][-1]) if len(made[1]) > 1 else "step {}".format(made[1][0])) + (
            "" if final else ", made again after each round of samples"))


def free_comfy_memory():
    """ComfyUI, when it runs on this pod, unloads its models: a training run needs the GPU's memory."""
    req = urllib.request.Request(COMFY_URL + "/free", data=b'{"unload_models": true, "free_memory": true}',
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=10).close()
        say("ComfyUI unloaded its models from the GPU for the run (run no workflow until it ends)")
    except OSError:
        pass


def show_file(label, path, text, origin, hint=None):
    """A run's file in full, under a line that names it and says where its text comes from."""
    say("{}: {} ({})".format(label, path, origin))
    if hint:
        say("  " + hint)
    for line in text.splitlines():                       # the file as it is: no word of it is changed for display
        print("    " + line, flush=True)


def show_settings(recipe, st):
    """The settings a stage trains with, each from the recipe or from an option."""
    args = RECIPES[recipe]["args"]
    dim, alpha = int(arg_value(args, "--network_dim")), float(arg_value(args, "--network_alpha"))
    rank = st["rank"] or dim
    rows = [("steps", st["steps"] or arg_value(args, "--max_train_steps"), "--steps" if st["steps"] else "the recipe"),
            ("learning rate", "{:g}".format(st["lr"]) if st["lr"] else arg_value(args, "--learning_rate"),
             "--lr" if st["lr"] else "the recipe"),
            ("rank", rank, "--rank" if st["rank"] else "the recipe"),
            ("alpha", "{:g}".format(alpha * rank / dim), "--rank: alpha follows it" if st["rank"] else "the recipe")]
    if has_sound(recipe):                        # the sound's own LoRA: its learning rate, rank and alpha
        adim, aalpha = int(arg_value(args, "--audio_dim")), float(arg_value(args, "--audio_alpha"))
        arank, alr = st.get("audio_rank") or adim, st.get("audio_lr")
        rows += [("sound lr", "{:g}".format(alr) if alr else arg_value(args, "--audio_lr"),
                  "--audio-lr" if alr else "the recipe"),
                 ("sound rank", arank, "--audio-rank" if st.get("audio_rank") else "the recipe"),
                 ("sound alpha", "{:g}".format(aalpha * arank / adim),
                  "--audio-rank: alpha follows it" if st.get("audio_rank") else "the recipe")]
    say("settings of {} (recipe {}):".format(st["name"], recipe))
    for name, value, source in rows:
        say("  {:<14} {:<8} from {}".format(name, value, source))
    say("  a checkpoint and samples every {} steps".format(SAVE_EVERY))
    if st["start"]:
        say("  starts from {}".format(st["start"]))


def write_prep(recipe, argv, stages, trigger, plans, prompts):
    """`train prep`: each stage's dataset.toml, and the first stage's prompts.txt (a chain has one), written into the
    run folders and shown in full, after the settings of each stage, with what was given (.prep.json); nothing
    starts."""
    first = RUNS / stages[0]["name"]
    for i, (st, (text, _, _)) in enumerate(zip(stages, plans)):
        run = RUNS / st["name"]
        run.mkdir(parents=True, exist_ok=True)
        (run / "dataset.toml").write_text(text, encoding="utf-8")
        if i == 0:
            (run / "prompts.txt").write_text(prompts, encoding="utf-8")
    (first / ".prep.json").write_text(json.dumps(dict(recipe=recipe, stages=stages, trigger=trigger, words=argv),
                                                 indent=1), encoding="utf-8")
    for st in stages:
        show_settings(recipe, st)
    for st, (text, _, origin) in zip(stages, plans):
        show_file("dataset config", RUNS / st["name"] / "dataset.toml", text, origin,
                  "To change the size, the length, the frame rate or the repeats: resolution, target_frames, "
                  "target_fps, num_repeats (README, \"Sizes and lengths\").")
    show_file("sample prompts", first / "prompts.txt", prompts, "written from the recipe",
              "One prompt per line, its options after the text (--w, --h, --s, --d...).")
    if len(stages) > 1:
        say("The chain has one prompts file, this one: every stage renders its samples from it.")
    say("Nothing started: no base file downloaded, no GPU memory used.")
    next_line("train {} {}".format(recipe, " ".join(shlex.quote(w) for w in argv)),
              "starts the run with these files, edited or not")
    return 0


def cmd_train(recipe, argv, prep=False):
    """A run, or with prep its preparation: every check of a run, then the run's dataset.toml and prompts.txt written
    and shown, to read and edit; nothing starts. A run whose folder holds only what prep wrote reads those files,
    edited or not, and checks them again; one given other words than its prep stops."""
    trainer = RECIPES[recipe].get("trainer", "musubi-tuner")
    if not (TRAINERS[trainer][0] / ".venv" / "bin" / "python").is_file():
        die("{} is not installed on this pod: create the pod with the train profile, or install the trainers "
            "here: bash /tmp/ainvfx-bootstrap.sh trainer".format(trainer))
    stages, trigger = parse_stages(recipe, argv)
    job = active_job()
    if job and not prep:
        die("a run is in progress: {}. `train status` shows it, `train stop` stops it.".format(
            job["stages"][job.get("stage", 0)]["name"]))
    for st in stages:
        run = RUNS / st["name"]
        if run.is_dir() and {p.name for p in run.iterdir()} - set(PREPARED):
            die("a run named {} exists ({}): choose another name, or delete that folder first".format(st["name"], run))
    first = RUNS / stages[0]["name"]
    if not prep and (first / ".prep.json").is_file():
        try:
            saved = json.loads((first / ".prep.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if (saved.get("recipe"), saved.get("stages"), saved.get("trigger")) != (recipe, stages, trigger):
            die("the run {} was prepared with other words: `train prep {}`. Run it with the same words, or run `train "
                "prep` again with the new ones.".format(stages[0]["name"], " ".join(
                    shlex.quote(str(w)) for w in [saved.get("recipe")] + list(saved.get("words") or []))))
    plans = []
    for st in stages:
        toml = RUNS / st["name"] / "dataset.toml"
        if not prep and toml.is_file():
            text, source, origin = toml.read_text(encoding="utf-8"), str(toml), "prepared"
        else:
            text, source = dataset_config(recipe, st["dataset"])
            origin = "copied from " + source if source.endswith(".toml") else "written from the recipe"
        say("dataset of {}: {}".format(st["name"], source))
        plans.append((text, check_blocks(recipe, dataset_blocks(text, source), source), origin))
    pfile = first / "prompts.txt"
    if not prep and pfile.is_file():
        prompts, porigin = pfile.read_text(encoding="utf-8"), "prepared"
    else:
        infos = [i for i in plans[0][1] if i]          # a mixed run's prompts start from a clip's caption
        info = next((i for i in infos if i["kind"] == "clips"), infos[0] if infos else None)
        prompts, porigin = PROMPTS_HEAD, "written from the recipe"
        if info:
            prompts, found = make_prompts(recipe, info, trigger)
            if not found:
                say("no trigger word found (`train caption` starts every caption with it): the third sample prompt is "
                    "left out; --trigger WORD adds it")
    if not prompt_lines(prompts):
        if not prep:
            die("{} has no prompt line, and a run needs one: write one prompt per line under its header, its options "
                "after the text, then run the same command again (`train prep` writes that file).".format(pfile))
        say("No sample prompt could be written: this dataset's files cannot be read here. Write the prompts in {}, one "
            "per line, its options after the text.".format(pfile))
    if prep:
        return write_prep(recipe, argv, stages, trigger, plans, prompts)
    for st, (text, _, origin) in zip(stages, plans):
        show_file("dataset config", RUNS / st["name"] / "dataset.toml", text, origin)
    show_file("sample prompts", pfile, prompts, porigin)
    paths = ensure_models(RECIPES[recipe]["family"])
    job = dict(recipe=recipe, state="starting", stage=0, created=time.time(), beat=time.time(), stages=[])
    for st, (text, _, _) in zip(stages, plans):
        run = RUNS / st["name"]
        (run / "logs").mkdir(parents=True, exist_ok=True)
        (run / "dataset.toml").write_text(text, encoding="utf-8")
        (run / "prompts.txt").write_text(prompts, encoding="utf-8")      # a chain: the first stage's, in every stage
        values = dict(paths, config=str(run / "dataset.toml"), prompts=str(run / "prompts.txt"), run=str(run),
                      name=st["name"])
        job["stages"].append(dict(name=st["name"], run=str(run), cwd=str(TRAINERS[trainer][0]),
                                  commands=stage_commands(recipe, st, values)))
    (first / ".prep.json").unlink(missing_ok=True)       # the run has used what prep wrote
    free_comfy_memory()
    write_job(job)
    with open(RUNS / ".job.log", "ab") as out:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_run"], cwd=str(MUSUBI),
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    say("The run started in the background{}. Ctrl+C stops following the log, never the run; `train log` follows it "
        "again.".format(" ({} stages)".format(len(stages)) if len(stages) > 1 else ""))
    next_line("python pod.py down --when-done", "in a second terminal: it downloads the run's files during the run, and "
              "terminates the pod when the run ends", computer=True)
    say()
    return follow(proc)


def run_job(argv=None):
    """The background part of a run (`train _run`): every stage in order; the first failure ends the run."""
    job = update_job(pid=os.getpid(), state="running", started=time.time(), beat=time.time())
    for i, st in enumerate(job["stages"]):
        update_job(stage=i)
        rc = run_stage(job["recipe"], st, i, len(job["stages"]))
        if rc:
            update_job(state="failed", rc=rc, ended=time.time())
            return rc
    update_job(state="done", rc=0, ended=time.time())
    return 0


def run_stage(recipe, st, i, n):
    run = Path(st["run"])
    with open(run / "train.log", "ab", buffering=0) as log:
        def note(text):
            log.write("[AINVFX] {}\n".format(text).encode("utf-8"))
        note("{} · recipe {} · stage {} of {} · {}".format(st["name"], recipe, i + 1, n, time.strftime("%Y-%m-%d %H:%M %Z")))
        for title, cmd in st["commands"]:
            note("{}: {}".format(title, " ".join(shlex.quote(a) for a in cmd)))
            t0 = last = time.time()
            p = subprocess.Popen(cmd, cwd=st["cwd"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 env=trainer_env())
            sheet = {}
            while p.poll() is None:
                time.sleep(2)
                if time.time() - last >= BEAT:
                    update_job(beat=time.time())          # the record of a run in progress keeps moving
                    if title == "training":
                        publish(recipe, run, st["name"])
                        sample_sheet(run, st["name"], sheet, note)
                    last = time.time()
            if p.returncode:
                note("FAILED · {} ended with code {} after {}: the lines above say why".format(
                    title, p.returncode, duration(time.time() - t0)))
                return p.returncode
            note("{} done in {}".format(title, duration(time.time() - t0)))
        publish(recipe, run, st["name"], final=True)
        sample_sheet(run, st["name"], sheet, note, final=True)
        final = run / (st["name"] + ".safetensors")
        if not final.is_file():
            note("FAILED · the trainer ended without writing {}".format(final.name))
            return 1
        note("DONE · {} · in ComfyUI's LoRA list under train/{}/ (press r to refresh it)".format(final, st["name"]))
    return 0


def follow(proc=None, tail=None, then_down=False, every=False):
    """Prints the run's log as it grows, stage after stage, until the run ends; returns its code. On screen the log
    is a view (LogView), the lines that matter; with every, each line as the trainer wrote it. Ctrl+C stops the
    printing only: the run goes on in the background. With then_down, a run that ends well names `down` next."""
    stage, pos, view, text = None, None, None, None

    def show(out):
        if out:
            sys.stdout.write(out)
            sys.stdout.flush()
    try:
        while True:
            job = read_job()
            if not job or not job.get("stages"):
                die("no run on this pod yet")
            current = job.get("stage", 0)
            stage = current if stage is None else stage
            log = Path(job["stages"][stage]["run"]) / "train.log"
            if pos is None:
                pos = max(0, log.stat().st_size - tail) if tail and log.exists() else 0
            if text is None:
                view, text = (None if every else LogView()), codecs.getincrementaldecoder("utf-8")("replace")
            chunk = b""
            if log.exists():
                with open(log, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                pos += len(chunk)
            if chunk:
                show(text.decode(chunk) if view is None else view.feed(text.decode(chunk)))
                continue
            if view is not None:
                show(view.flush())
            if stage < current:                                  # the next stage has started: its own log
                show(view.flush(final=True) if view is not None else "")
                stage, pos, text = stage + 1, 0, None
                continue
            if job.get("state") not in ACTIVE:
                show(view.flush(final=True) if view is not None else "")
                return report_end(job, then_down)
            gone = proc.poll() is not None if proc else bool(job.get("pid")) and not alive(job["pid"])
            late = job.get("state") == "starting" and not job.get("pid") and time.time() - job.get("created", 0) > 60
            if gone or late:
                time.sleep(1)                                    # it may have written its end just before exiting
                job = read_job()
                if job.get("state") in ACTIVE:
                    job = update_job(state="failed", rc=1, ended=time.time())
                    say("\nThe run's process stopped without writing how it ended. Its own log: {}".format(
                        RUNS / ".job.log"))
                continue
            time.sleep(1)
    except KeyboardInterrupt:
        say("\nStopped following. The run continues: `train log` follows it again, `train stop` stops it.")
        return 130


def report_end(job, then_down=False):
    state, last = job.get("state"), job["stages"][job.get("stage", 0)]
    if state == "done":
        say("\nThe run is done{}. Its folder on the pod: {}. `python pod.py pull` downloads it.".format(
            ": {} stages".format(len(job["stages"])) if len(job["stages"]) > 1 else "", last["run"]))
        if then_down:
            next_line("python pod.py down", "it downloads the run's files, then terminates the pod; a down --when-done "
                      "that waits does both", computer=True)
        return 0
    if state == "stopped":
        say("\nThe run was stopped. Its checkpoints stay in {}; `--from <checkpoint> --steps N` continues from one of "
            "them.".format(last["run"]))
    else:
        say("\nThe run FAILED at {} (code {}): the lines above say why. Its log: {}; `train log --all` shows every line "
            "of it.".format(last["name"], job.get("rc"), Path(last["run"]) / "train.log"))
    return job.get("rc") or 1


# ----------------------------------------------------------------------------- the run's log on screen
# The trainers print everything: each step twice, a log record wrapped over several lines, every request to Hugging
# Face, a progress bar for each sample. On screen a run shows a view of its log: every [AINVFX] line, the caches and
# their length, the steps with their loss at a calm rate, one line for each round of samples and each checkpoint, and
# every warning and error, each once. A traceback shows whole, after the hidden lines before it; so do the hidden
# lines before a FAILED line. train.log keeps every line, and `train log --all` prints it as written.
VIEW_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][0-9A-Za-z]")
VIEW_RICH = re.compile(r"^(?:\d{4}-\d\d-\d\d \d\d:\d\d:\d\d| {19}) (DEBUG|INFO|WARNING|ERROR|CRITICAL) +(.*)$")
VIEW_RICH_MORE = re.compile(r"^ {21,}(\S.*)$")      # the next line of a record that the rich library wraps
VIEW_RECORD = re.compile(r"^\s*(DEBUG|INFO|WARNING|ERROR|CRITICAL):[\w.]+:(.*)$")   # Python's own logging format
VIEW_BAR = re.compile(r"^(?P<bar>[^|\r\n]{0,90}?\d+%\|[^|]*\|\s*\d+/\d+ \[[^\]]*\]|[^|\r\n]{0,90}?\b\d+it \[[^\]]*\])"
                      r"(?P<rest>.*)$")
VIEW_STEPS = re.compile(r"^steps:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d\d)")
VIEW_DONE = re.compile(r"\|\s*(\d+)/(\d+) \[")
VIEW_SAMPLES = re.compile(r"(?i)^generating sample images at step\b\D*(\d+)$")
VIEW_CACHE = re.compile(r"(?i)^(caching .*\.\.\.|encoding dataset \[\d+\])$")
VIEW_START = re.compile(r"(?i)^load(?:ed)? network weights\b")    # a run with --from: what loaded, what did not
VIEW_PYWARN = re.compile(r"^\S.*?:\d+: (\w+Warning): ")    # Python's warnings: <file>:<line>: <Category>: <text>
VIEW_WORDS = re.compile(r"(?i)\b(errors?|exception|traceback|warnings?|fail|failed|failure|fatal|cannot|can't|could not|"
                        r"unable|not found|out of memory|killed|abort(ed)?|nan)\b")
VIEW_NOISE = re.compile(r"HTTP Request: |SyntaxWarning: invalid escape sequence|^The following values were not passed "
                        r"to `accelerate launch`|^\s*`--\w+` was set to a value of|^To avoid this warning pass in values")
VIEW_STEP_LINES = 15      # about this many lines of steps a run
VIEW_QUIET = 600          # and one at least every 10 minutes of training
VIEW_BEFORE = 15          # the hidden lines shown before a traceback or a FAILED line


class LogView:
    """The view of a run's log: feed(text) takes the log as it comes, in pieces of any size, and returns the lines to
    show; flush() shows what waits for the next line (the step held back, an open record) once nothing more comes,
    and flush(final=True) what waits for the end of the stage (a cache's last count). Python's logging format
    (musubi-tuner) and the rich library's wrapped records (sd-scripts without --console_log_simple) are read as
    records: an INFO record shows only when it marks samples, a checkpoint, a cache or the end; a WARNING, an ERROR
    or a CRITICAL always shows, with its level. A line without a level shows when it says a warning or an error."""
    NICE = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)

    def __init__(self):
        self.part, self.out, self.seen = "", [], set()
        self.hidden = collections.deque(maxlen=VIEW_BEFORE)
        self.record = None            # [level, text] of a wrapped record still open
        self.held = None              # (step, line) of a step to show, held for the same step with its new loss
        self.last_step, self.next_step, self.every, self.last_time, self.clock = -1, 0, None, 0, 0
        self.cache, self.cache_bar = None, None
        self.in_traceback, self.after_warning = False, False

    @classmethod
    def lines_of(cls, text):
        """The view of a whole log, as a list of lines."""
        view = cls()
        return (view.feed(text) + view.flush(final=True)).splitlines()

    def feed(self, text):
        pieces = re.split(r"\r\n|\r|\n", self.part + text)
        self.part = pieces.pop()
        for piece in pieces:
            self.piece(piece)
        return self.take()

    def flush(self, final=False):
        if final and self.part:
            self.piece(self.part)
            self.part = ""
        self.close_record()
        self.emit_held()
        if final:
            self.end_cache()
        return self.take()

    def take(self):
        out, self.out = self.out, []
        return "".join(line + "\n" for line in out)

    def show(self, line):
        self.emit_held()
        self.hidden.clear()
        self.out.append(line)
        self.last_time = self.clock

    def hide(self, line):
        if line.strip():
            self.hidden.append(line)

    def show_once(self, line):
        key = re.sub(r"\d+", "#", line)
        if key not in self.seen:
            self.seen.add(key)
            self.show(line)

    def show_hidden(self):
        lines = list(self.hidden)
        self.emit_held()
        self.out.extend(lines)
        self.hidden.clear()

    def emit_held(self):
        if self.held:
            step, line = self.held
            self.held = None
            self.out.append(line)
            self.hidden.clear()
            self.last_step = step

    def piece(self, raw):
        line = VIEW_ANSI.sub("", raw).rstrip()
        if self.in_traceback:
            return self.traceback_line(line)
        if self.record and (VIEW_RICH_MORE.match(line) and not VIEW_RICH.match(line)):
            more, text = line.strip(), self.record[1]
            self.record[1] += ("" if text and ord(text[-1]) > 0x2E7F and ord(more[0]) > 0x2E7F else " ") + more
            return
        self.close_record()
        bar = VIEW_BAR.match(line)
        if not bar and self.cache_bar and not VIEW_DONE.search(self.cache_bar):
            self.end_cache()                      # a count without a total ends with the next line
        if bar:
            self.progress(bar.group("bar").strip())
            if bar.group("rest").strip():
                self.piece(bar.group("rest"))
            return
        rich = VIEW_RICH.match(line)
        if rich:
            self.record = [rich.group(1), re.sub(r"\s{2,}[\w./:-]*$", "", rich.group(2).rstrip())]
            return
        record = VIEW_RECORD.match(line)
        if record:
            return self.record_line(record.group(1), record.group(2).strip(), line)
        self.plain(line)

    def close_record(self):
        if self.record:
            level, text = self.record
            self.record = None
            self.record_line(level, text, "{} {}".format(level, text))

    def record_line(self, level, text, raw):
        if level in ("WARNING", "ERROR", "CRITICAL") and not VIEW_NOISE.search(text):
            return self.show_once("{}: {}".format(level, text))
        self.marked(text) or self.hide(raw)

    def marked(self, text):
        """True when the line marks what the view shows: samples, a checkpoint, a cache, the end of the training."""
        samples = VIEW_SAMPLES.match(text)
        if samples:
            self.show("Generating sample images at step {}".format(samples.group(1)))
        elif text.startswith("saving checkpoint: ") or text == "model saved." or VIEW_START.match(text):
            self.show(text)
        elif VIEW_CACHE.match(text):
            self.end_cache()
            self.cache, self.cache_bar = text, None
        else:
            return False
        return True

    def plain(self, line):
        if not line.strip():
            return
        if line.startswith("Traceback (most recent call last)"):
            self.show_hidden()
            self.in_traceback = True
            return self.out.append(line)
        if line.startswith("[AINVFX]"):
            self.end_cache()
            if " FAILED" in line:
                self.show_hidden()
            return self.show(line)
        if self.after_warning and line[:1].isspace():         # the source line Python prints under a warning
            self.after_warning = False
            return self.hide(line)
        self.after_warning = False
        if VIEW_NOISE.search(line):
            return self.hide(line)
        if VIEW_PYWARN.match(line):
            self.after_warning = True
            return self.show_once(line)
        if self.marked(line.strip()):
            return
        if VIEW_WORDS.search(line):
            return self.show_once(line)
        self.hide(line)

    def traceback_line(self, line):
        """Every line of a traceback shows, up to the line that names the exception."""
        self.out.append(line)
        top = line.strip()
        if top and not line[:1].isspace() and not top.startswith(("Traceback", "During handling",
                                                                   "The above exception")):
            self.in_traceback = False

    def progress(self, bar):
        steps = VIEW_STEPS.match(bar)
        if steps:
            return self.step(bar, steps)
        if self.cache:
            self.cache_bar = bar
            done = VIEW_DONE.search(bar)
            if done and done.group(1) == done.group(2):
                self.end_cache()
            return
        self.hide(bar)

    def end_cache(self):
        if self.cache and self.cache_bar:
            self.show("{}  {}".format(self.cache, self.cache_bar))
        self.cache, self.cache_bar = None, None

    def step(self, bar, m):
        step, total = int(m.group(1)), int(m.group(2))
        seconds = self.clock = int(m.group(3) or 0) * 3600 + int(m.group(4)) * 60 + int(m.group(5))
        if self.held and self.held[0] == step:
            if "avr_loss=" in bar:
                self.held = (step, bar)               # the same step again, with its new loss
            return
        self.emit_held()
        if "avr_loss=" not in bar or step <= self.last_step:
            return self.hide(bar)
        if self.every is None:
            self.every = next((n for n in self.NICE if n * VIEW_STEP_LINES >= total), self.NICE[-1])
        if self.last_step < 0 or step >= self.next_step or step == total or seconds - self.last_time >= VIEW_QUIET:
            self.held = (step, bar)
            self.next_step = (step // self.every + 1) * self.every
            self.last_time = seconds
        else:
            self.hide(bar)


# ----------------------------------------------------------------------------- the other commands
def cmd_log(argv):
    p = argparse.ArgumentParser(prog="train log", description="Follows the log of the run in progress, or shows the "
                                "last one: the lines that matter. train.log keeps every line.")
    p.add_argument("--all", action="store_true", help="every line of the log as the trainer wrote it, from its last "
                                                      "lines on")
    a = p.parse_args(argv)
    if not read_job():
        say("No run on this pod yet. `train recipes` lists the recipes.")
        return 0
    return follow(tail=6000 if a.all else None, then_down=True, every=a.all)


def cmd_status(argv):
    argparse.ArgumentParser(prog="train status", description="The run in progress, or the last one: its stage, its last "
                                                            "lines, its checkpoints, the GPU.").parse_args(argv)
    job = read_job()
    running = bool(job and job.get("stages") and active_job())
    if not job or not job.get("stages"):
        say("No run on this pod yet. `train recipes` lists the recipes.")
    else:
        st, state = job["stages"][job.get("stage", 0)], job.get("state")
        if state in ACTIVE and not active_job():
            state = "stopped without writing how it ended (did the pod restart?)"
        since = time.time() - job.get("started", job.get("created", time.time()))
        say("{} · recipe {} · stage {} of {} · {} · {} since its start".format(
            st["name"], job["recipe"], job.get("stage", 0) + 1, len(job["stages"]), state, duration(since)))
        log = Path(st["run"]) / "train.log"
        if log.exists():
            for line in LogView.lines_of(log.read_text(encoding="utf-8", errors="replace"))[-6:]:
                say("  " + line[:200])
        weights = sorted(Path(st["run"]).glob("*.safetensors"))
        say("checkpoints: " + (", ".join(f.name for f in weights[-4:]) if weights else "none yet (one every {} steps)".format(
            SAVE_EVERY)))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        say("GPU: " + gpu)
    except (OSError, subprocess.SubprocessError):
        pass
    say("disk free: {:.0f} GB".format(shutil.disk_usage(ROOT).free / 1e9))
    if running:
        next_line("train log", "follows the run's log")
    return 0


def cmd_stop(argv):
    p = argparse.ArgumentParser(prog="train stop", description="Stops the run in progress. Its checkpoints stay.")
    p.add_argument("-y", "--yes", action="store_true", help="no question")
    a = p.parse_args(argv)
    job = active_job()
    if not job:
        say("No run in progress.")
        return 0
    name = job["stages"][job.get("stage", 0)]["name"]
    if not a.yes and input("Stop the run {}? Its checkpoints stay. [y/N] ".format(name)).strip().lower() not in ("y", "yes"):
        say("The run continues.")
        return 0
    pid = job.get("pid")
    if pid:
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            for _ in range(wait):
                if not alive(pid):
                    break
                time.sleep(1)
            if not alive(pid):
                break
    update_job(state="stopped", rc=143, ended=time.time())
    say("Stopped: {}. Its checkpoints stay in {}.".format(name, job["stages"][job.get("stage", 0)]["run"]))
    return 0


def cmd_recipes(argv):
    argparse.ArgumentParser(prog="train recipes", description="Every recipe and its base files.").parse_args(argv)
    for name, r in RECIPES.items():
        files = family_files(r["family"])
        on_pod = all(present(f) for f in files.values())
        say("{:<11} {}".format(name, r["about"]))
        say("{:<11} dataset: {}".format("", DATA[r["data"]]))
        say("{:<11} base files: {:.0f} GB, {} · {} steps, learning rate {}, rank {}".format(
            "", sum(f["gb"] for f in files.values()), "on this pod" if on_pod else "downloaded by its first run",
            arg_value(r["args"], "--max_train_steps"), arg_value(r["args"], "--learning_rate"),
            arg_value(r["args"], "--network_dim")))
    say()
    next_line("train prep <recipe> <run> --dataset <dataset>", "checks the dataset and shows the run's two files; "
              "nothing starts")
    return 0


# ----------------------------------------------------------------------------- captions
def caption_targets(ref, audio):
    """[dict(files, control, index, mode)] for one dataset: its folder (with targets/ and control/ for pairs, or the
    kinds of a mixed dataset), or each block of a dataset config. Images with an image to edit get an edit
    instruction; clips are described, with what is heard when --audio is given or, in a mixed dataset, when the clip
    has a sound track; sound files get none, since the caption model hears nothing."""
    if ref.endswith(".toml"):
        path = resolve_path(ref, DATASETS)
        try:
            blocks = dataset_blocks(path.read_text(encoding="utf-8"), str(path))
        except OSError:
            die("no dataset config {}".format(path))
        parts = [(b.get("video_directory") or b.get("image_directory") or b.get("audio_directory"),
                  b.get("control_directory"), "sounds" if block_kind(b) == "sounds" else None) for b in blocks]
    else:
        folder = resolve_path(ref, DATASETS)
        if (folder / "targets").is_dir():
            parts = [(str(folder / "targets"), str(folder / "control") if (folder / "control").is_dir() else None, None)]
        elif folder.is_dir() and (any((folder / sub).is_dir() for sub, _ in MIX) or len(mix_parts(folder)) > 1):
            parts = [(str(where), None, kind) for kind, where in mix_parts(folder)]
        else:
            parts = [(str(folder), None, None)]
    targets = []
    for media, control, kind in parts:
        if not media or not Path(media).is_dir():
            die("no folder {} (from {})".format(media, ref))
        if kind == "sounds":
            files, mode = media_files(media, SOUNDS), "sound"
        else:
            videos = [] if kind == "images" else media_files(media, VIDEOS)
            files = videos or ([] if kind == "clips" else media_files(media, IMAGES))
            edit = bool(control) and not videos
            mode = ("audio" if audio else "clips" if kind == "clips" else "video") if videos else (
                "edit" if edit else "image")
        if not files:
            die("no {} in {}".format("sound files" if kind == "sounds" else "images or clips", media))
        targets.append(dict(files=files, control=control, index=control_index(control) if mode == "edit" else {},
                            mode=mode))
    return targets


def caption_prompt(target, f):
    """The prompt for one file: a clip of a mixed dataset is described with what is heard when it has a sound track."""
    if target["mode"] != "clips":
        return target["mode"]
    probe = clip_probe(f)
    return "video" if probe and not probe[2] else "audio"


def clean_caption(text):
    """A caption on one line, without the quotes a model can put around it."""
    return " ".join(text.replace("\r", " ").split()).strip().strip("\"'")


def avoided_in(text, avoid):
    """The words of --avoid that a caption uses: whole words, in any case, and their plain plural."""
    return [w for w in avoid if re.search(r"\b{}(?:e?s)?\b".format(re.escape(w)), text, re.I)]


def caption_faults(text):
    """The caption rules a caption breaks, of those a test can see: it starts with what the picture is, or it states
    an absence."""
    return (["it starts with « {} »".format(OPENING.match(text).group(0))] if OPENING.match(text) else []) + (
        ["it says « {} »".format(ABSENCE.search(text).group(0))] if ABSENCE.search(text) else [])


def rewrite_request(words, faults, text):
    """The one request to rewrite a caption: what to change, then the caption."""
    asks = (["use none of the words {}, in any form".format(", ".join(words))] if words else []) + (
        ["start with its subject, never with what the picture is"] if any("starts with" in f for f in faults) else []) + (
        ["say only what is seen, never what is absent"] if any("says" in f for f in faults) else [])
    return REWRITE.format("; ".join(asks), text)


def model_on_disk(repo, cache_dir=None):
    """True when Hugging Face's cache on this pod holds every weights file of the model."""
    try:
        from huggingface_hub import try_to_load_from_cache
        index = try_to_load_from_cache(repo, "model.safetensors.index.json", cache_dir=cache_dir)
        if not isinstance(index, str):
            return False
        shards = set(json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"].values())
        return all(isinstance(try_to_load_from_cache(repo, s, cache_dir=cache_dir), str) for s in shards)
    except Exception:                                     # no huggingface_hub here, or an unreadable index
        return False


DOC_CHECK = re.compile(r"^\[ERROR\] `[^`]+` is part of .+, but not documented\. Make sure to add it to the docstring of "
                       r"the function in .+\.$")


class DropDocCheck:
    """sys.stdout while the caption model loads. transformers' documentation check (utils/auto_docstring.py) prints a
    line for each parameter that a class's docstring lacks, "[ERROR] `min_frames` is part of ..., but not
    documented. ...": a note for the library's developers. Exactly those lines are dropped; every other line passes."""
    def __init__(self, out):
        self.out, self.part = out, ""

    def write(self, text):
        lines = (self.part + text).split("\n")
        self.part = lines.pop()
        for line in lines:
            if not DOC_CHECK.match(line):
                self.out.write(line + "\n")
        return len(text)

    def flush(self):
        self.out.flush()

    def close(self):
        if self.part and not DOC_CHECK.match(self.part):
            self.out.write(self.part)
        self.part = ""
        self.out.flush()


def caption_model():
    """The caption model, loaded once. Returns ask(messages), which gives the text the model writes for a chat: the one
    place where the model is called, so that a test can give a stand-in."""
    say("loading {}{}".format(CAPTION_MODEL, "" if model_on_disk(CAPTION_MODEL) else " (17.6 GB, downloaded this time)"))
    quiet = DropDocCheck(sys.stdout)
    with contextlib.redirect_stdout(quiet):
        import torch                                      # the trainer's environment holds these
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(CAPTION_MODEL, dtype=torch.bfloat16, device_map="cuda")
        processor = AutoProcessor.from_pretrained(CAPTION_MODEL)
    quiet.close()

    def ask(messages):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        return processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    return ask


def word_report(files, trigger):
    """The 15 words found in the most captions: a word in nearly all of them often describes the style, which the
    LoRA should learn from the pictures, not from the words: it goes in --avoid."""
    caps = [c for c in (caption_of(f) for f in files) if c]
    if not caps:
        return
    count = Counter()
    for cap in caps:
        words = set(re.findall(r"[a-z']{3,}", cap.lower())) - STOP_WORDS - {trigger.lower()}
        count.update(words)
    say("\nWords in the most captions (share of captions): " + ", ".join(
        "{} ({}%)".format(w, 100 * k // len(caps)) for w, k in count.most_common(15)))
    say("A word in most captions that describes the style: add it to --avoid, then run again with --overwrite.")


def caption_files(todo, trigger, avoid, max_words, ask=None, faulty=None):
    """Writes the caption of each file, and prints it whole under the file's name. With words to avoid, the model is
    told never to use them. A caption that still uses one, or that breaks a caption rule a test can see
    (caption_faults), is rewritten once; when it still does, or when that request fails, it is written whole all the
    same. Returns those that keep a word: [(caption file, [words])]; those that still break a rule go into `faulty`,
    a list, when one is given: [(caption file, [rules])]."""
    ask = ask or caption_model()
    rule = [{"role": "system", "content": [{"type": "text", "text": AVOID_RULE.format(", ".join(avoid))}]}] if avoid else []
    kept = []
    for k, (t, f) in enumerate(todo, 1):
        mode = caption_prompt(t, f)
        if mode in ("video", "audio"):
            content = [{"type": "video", "video": str(f), "fps": 2.0, "max_pixels": 360 * 640}]
        elif mode == "edit":
            source = t["index"].get(f.stem)
            if not source:
                say("[{}/{}] {}: no image of the same name in {}: skipped".format(k, len(todo), f.name, t["control"]))
                continue
            content = [{"type": "image", "image": str(source), "max_pixels": 1024 * 1024},
                       {"type": "image", "image": str(f), "max_pixels": 1024 * 1024}]
        else:
            content = [{"type": "image", "image": str(f), "max_pixels": 1024 * 1024}]
        prompt = CAPTION_PROMPTS[mode] + " Maximum {} words.".format(max_words)
        text = clean_caption(ask(rule + [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]))
        words, faults = avoided_in(text, avoid), caption_faults(text)
        failed = None
        if words or faults:                               # once: a rewrite of the text alone, every other fact kept
            try:
                text = clean_caption(ask(rule + [{"role": "user", "content": [
                    {"type": "text", "text": rewrite_request(words, faults, text)}]}])) or text
            except Exception as e:                        # a request of its own: when it fails, the caption written
                failed = (str(e).splitlines() or [type(e).__name__])[0][:120]   # from the picture stays, and is named
            words, faults = avoided_in(text, avoid), caption_faults(text)
            if words:
                kept.append((f.with_suffix(".txt"), words))
            if faults and faulty is not None:
                faulty.append((f.with_suffix(".txt"), faults))
        caption = "{}, {}".format(trigger, text)
        f.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8", newline="\n")
        say("[{}/{}] {}".format(k, len(todo), f.name))
        say("  " + caption)
        if failed:
            say("  the request to rewrite this caption failed ({}): it is kept as first written".format(failed))
    return kept


def cmd_caption(argv):
    p = argparse.ArgumentParser(prog="train caption", description="Writes a caption next to every image or clip that has "
                                "none, with {}. Each caption starts with the trigger word.".format(CAPTION_MODEL))
    p.add_argument("datasets", nargs="+", help="folders of /workspace/dataset, or dataset configs (.toml)")
    p.add_argument("--trigger", required=True, help="the trigger word, at the start of every caption")
    p.add_argument("--avoid", default="", help="words the captions must not use, separated by commas: those that "
                                               "describe the style. The caption model is told to write without them")
    p.add_argument("--overwrite", action="store_true", help="write every caption again")
    p.add_argument("--audio", action="store_true", help="clips: say also what is heard (the ltx_av recipe)")
    p.add_argument("--max-words", type=int, default=40, help="the most words a caption may have, the trigger word left "
                                                             "out (40)")
    p.add_argument("--dry-run", action="store_true", help="list the files to caption, write nothing")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[^\s,]+", a.trigger):
        die("the trigger is one word, without spaces or commas")
    avoid = [w.strip() for w in a.avoid.split(",") if w.strip()]
    targets = [t for ref in a.datasets for t in caption_targets(ref, a.audio)]
    seen = [t for t in targets if t["mode"] != "sound"]
    todo = [(t, f) for t in seen for f in t["files"] if a.overwrite or not caption_of(f)]
    unheard = [f for t in targets if t["mode"] == "sound" for f in t["files"] if not caption_of(f)]
    kept, faulty = [], []
    say("{} file(s), {} to caption{}".format(sum(len(t["files"]) for t in seen), len(todo),
                                              "" if a.overwrite else " (the captions already written are kept; "
                                                                     "--overwrite writes them again)"))
    if a.dry_run:
        for _, f in todo:
            say("  " + str(f))
    elif todo:
        if active_job():
            say("A training run is in progress: captioning shares the GPU with it.")
        kept = caption_files(todo, a.trigger, avoid, a.max_words, faulty=faulty)
    if unheard:
        say("{} sound file(s) without a caption. The caption model hears nothing, so write each yourself, in a .txt of "
            "the same name: the trigger word {}, then what is heard (a voice and its words, a place, a noise): {}".format(
                len(unheard), a.trigger, ", ".join(f.name for f in unheard[:6])
                + (" and {} more".format(len(unheard) - 6) if len(unheard) > 6 else "")))
    if a.dry_run:
        return 0
    word_report([f for t in targets for f in t["files"]], a.trigger)
    if kept:
        say("{} caption(s) still use a word of --avoid: {}. Edit each of them by hand before training.".format(
            len(kept), ", ".join("{} ({})".format(f, ", ".join(w)) for f, w in kept)))
    if faulty:
        say("{} caption(s) still start with what the picture is, or say what is absent: {}. Edit each of them by hand "
            "before training.".format(len(faulty), ", ".join("{} ({})".format(f, "; ".join(r)) for f, r in faulty)))
    if not VIA:                                           # from a computer, pod.py downloads them and says where they are
        say("The captions are beside their files in {}. Read each one before training: the model makes mistakes, and a "
            "wrong word is learned like the others.".format(", ".join(
                "the folders of " + r if r.endswith(".toml") else str(resolve_path(r, DATASETS)) for r in a.datasets)))
    next_line("train prep <recipe> <run> --dataset {}".format(dataset_name(a.datasets[0])),
              "checks the dataset and shows the run's two files; `train recipes` lists the recipes")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "{{" in os.environ.get("HF_TOKEN", ""):     # Runpod's placeholder for a missing secret: Hugging Face would
        del os.environ["HF_TOKEN"]                  # refuse even the public files with it
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if not argv or argv[0] in ("-h", "--help", "help"):
        say(__doc__.split("\n\n")[1])
        say("\nRecipes: " + ", ".join(RECIPES) + ". README.md, \"Training a LoRA\", is the guide.")
        return 0
    if argv[0] in RECIPES:
        return cmd_train(argv[0], argv[1:])
    if argv[0] == "prep":
        if len(argv) > 1 and argv[1] in RECIPES:
            return cmd_train(argv[1], argv[2:], prep=True)
        say("train prep <recipe> <run> --dataset <dataset> [options]: the words of the run, after prep. It checks the "
            "dataset, then writes and shows the run's dataset.toml and prompts.txt; nothing starts. Recipes: {}.".format(
                ", ".join(RECIPES)))
        return 0 if argv[1:2] in (["-h"], ["--help"]) else 2
    commands = {"recipes": cmd_recipes, "recipe": cmd_recipes, "caption": cmd_caption, "log": cmd_log, "status": cmd_status, "stop": cmd_stop,
                "_run": run_job}
    if argv[0] not in commands:
        die("no command or recipe named {}. Commands: recipes, caption, prep, log, status, stop. Recipes: {}.".format(
            argv[0], ", ".join(RECIPES)))
    return commands[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
