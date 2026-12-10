#!/usr/bin/env python3
"""ainvfx-runpod · pod.py: create, use and terminate a Runpod GPU pod running ComfyUI.

One file, Python 3.8 or newer, standard library only. Windows, macOS and Linux.

  python pod.py setup              once: Runpod API key, nearest data centers, SSH key (optional)
  python pod.py setup --hf-token   store your Hugging Face token as a Runpod secret (gated models)
  python pod.py up image           create a pod; profiles: image, 3d, video, audio, train, joined by + (image+3d), or all
  python pod.py status [pod]       GPU, data center, cost so far, ComfyUI address, last log lines
  python pod.py logs [pod]         follow the pod's log until READY
  python pod.py open [pod]         open ComfyUI in your browser
  python pod.py push [pod] FILES   send files into the pod's input folder; --dataset NAME for training
  python pod.py push [pod] URL     the pod downloads a file or a folder page itself; --frames 480-600, --into NAME
  python pod.py push --lora [pod] FILE|URL   a model file into ComfyUI's models/loras; --to FOLDER for any other
                                   model folder (vae, diffusion_models, text_encoders...)
  python pod.py pull [pod]         download the pod's output folder into outputs/<pod name>/
  python pod.py down [pod]         download, then terminate (billing stops); --all for every pod recorded here;
                                   --when-done waits first for the training run in progress on the pod to end,
                                   downloading its new files every 5 minutes meanwhile
  python pod.py ssh [pod]          a terminal on the pod
  python pod.py tunnel [pod]       ComfyUI on the pod at http://127.0.0.1:8188 on this computer, through SSH, until
                                   Ctrl+C: the address for comfy-mcp, and for Comfy Agent (AINVFX_COMFY_AGENT=1)
  python pod.py train [pod] ...    the pod's train command, run from here: train caption, train prep, train <recipe>,
                                   train log, train status, train stop (the same words as on the pod)
  python pod.py list               every pod of your account
  python pod.py doctor             check this machine and the configuration

Useful `up` options: --gpu NAME (repeatable, tried in order), --retry (wait until a GPU is free),
--community (also Community Cloud), --name NAME (a second pod), --models-url URL, --set AINVFX_KEY=VALUE.

[pod] is the profile, the --name given to `up`, the pod's name or its id, matched exactly (`image`
never selects an `image+3d` pod); it can be left out when one pod is recorded. Every pod choice lives
in settings.env; your own values go in settings.local.env.
Full guide: README.md, or https://github.com/AInVFX/ainvfx-runpod
"""
import argparse
import base64
import getpass
import hashlib
import http.client
import inspect
import io
import json
import os
import platform
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

VERSION = "1.13.0"
REPO_RAW = "https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/latest"   # the branch that follows each release
DEFAULT_MODELS_URL = REPO_RAW + "/models.json"
TEMPLATE_ID = "4i789znkrd"   # the public template "AInVFX bootcamp ComfyUI": image, ports, start command
MIN_CUDA = "13.0"            # host driver 580 or newer: the int8 kernels of the course models need it
COMFY_PORT, JUPYTER_PORT = 8188, 8888
HF_SECRET = "huggingface_token"                        # the Runpod secret holding the Hugging Face token
HF_SECRET_REF = "{{ RUNPOD_SECRET_%s }}" % HF_SECRET   # Runpod puts the value in when the pod boots
FINAL = ("EXITED", "ERROR", "TERMINATED")
WINDOWS = platform.system() == "Windows"

HERE = Path(__file__).resolve().parent
CONFIG_DIR = Path.home() / ".ainvfx-runpod"
CONFIG = CONFIG_DIR / "config.json"


def env_num(name, default, kind=int):
    return kind(os.environ.get(name, default))


# Overridable through the environment (the tests point them at a fake API and shorten every wait).
API = os.environ.get("AINVFX_API_BASE", "https://api.runpod.io/v2")
GRAPHQL = os.environ.get("AINVFX_GRAPHQL", "https://api.runpod.io/graphql")
PROXY_FMT = os.environ.get("AINVFX_PROXY_FMT", "https://{id}-{port}.proxy.runpod.net")
OUTPUTS = Path(os.environ.get("AINVFX_OUTPUTS") or HERE / "outputs")
SETTINGS = Path(os.environ.get("AINVFX_SETTINGS") or HERE / "settings.env")
SETTINGS_LOCAL = Path(os.environ.get("AINVFX_SETTINGS_LOCAL") or SETTINGS.with_name("settings.local.env"))
MAX_PRICE = env_num("AINVFX_MAX_PRICE", "0", float)        # USD per hour: your own ceiling for what `up` picks by
#                                                             itself; 0 follows Runpod's prices of the day (price_cap)
MAINT_HOURS = env_num("AINVFX_MAINT_HOURS", "24", float)   # a host with maintenance this close is refused
HOST_WAIT = env_num("AINVFX_HOST_WAIT", "40")              # seconds to wait for the API to name the host
RETRY_EVERY = max(1, env_num("AINVFX_RETRY_EVERY", "15"))  # `up --retry`: seconds between catalog reads
RETRY_NOTE = env_num("AINVFX_RETRY_NOTE", "60")            # seconds between two "still waiting" lines
# Runpod's live log stream has been seen staying open and silent while the pod wrote its last lines, so
# the stream is reopened every STREAM_MAX_AGE seconds and the pod's own copy of the log is read every PROXY_POLL.
STREAM_MAX_AGE = env_num("AINVFX_STREAM_MAX_AGE", "60")
STREAM_IDLE = env_num("AINVFX_STREAM_IDLE", "30")          # seconds without a byte before the stream is reopened
PROXY_POLL = env_num("AINVFX_PROXY_POLL", "15")
STATUS_POLL = env_num("AINVFX_STATUS_POLL", "45")          # seconds between two reads of the pod's status
PULL_SUMMARY = env_num("AINVFX_PULL_SUMMARY", "15")        # seconds between two image-download summaries
HEARTBEAT = env_num("AINVFX_HEARTBEAT", "60")              # seconds of silence before a "waiting" line
STALL_MINUTES = env_num("AINVFX_STALL_MINUTES", "8", float)  # no container this long after creation: warn
RATE_RETRIES = 5   # a 429 from the Runpod API is retried after Retry-After, or 2, 4, 8, 16, 32 s
TUNNEL_WAIT = env_num("AINVFX_TUNNEL_WAIT", "30")          # `tunnel`: seconds for ComfyUI to answer through it

# Each profile names its preferred GPU and the least VRAM it needs; a combination takes the largest.
PROFILES = {
    "image": dict(vram=32, gpu="NVIDIA GeForce RTX 5090"),
    "3d":    dict(vram=32, gpu="NVIDIA GeForce RTX 5090"),
    "video": dict(vram=96, gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    "audio": dict(vram=32, gpu="NVIDIA GeForce RTX 5090"),
    "ltxbf16": dict(vram=96, gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    "train": dict(vram=96, gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition"),
}
PROFILE_ORDER = ["image", "3d", "video", "audio", "ltxbf16", "train"]
# A profile of a models list of your own (a fork, --models-url) that PROFILES does not name rents the image profile's GPU.
OTHER_PROFILE = dict(vram=32, gpu="NVIDIA GeForce RTX 5090")
# Beside the GPUs that fit the profile, `up` offers a few others in stock, created only when you choose one by number:
# whole GPUs with ALT_MIN_VRAM GB or more (an RTX 5090 for video), Blackwell or newer first, then cheapest, ALT_ROWS at most.
ALT_MIN_VRAM = 32
ALT_ROWS = 6
# `up` picks on its own only a Blackwell GPU or newer, and never a 1g MIG slice (the smallest share of a
# bigger GPU: one ran the self-test in 111 s against 16 s on an RTX 5090). `--gpu` still takes any GPU.
NEWER_GPU = re.compile(r"blackwell|rubin|\brtx [5-9]0[5-9]0\b|\bg?b[1-9]00\b|\bv?r[1-9]00\b", re.I)
SMALL_SLICE = re.compile(r"\bMIG 1g\.", re.I)
REGION_NAMES = {"EU": "Europe", "NA": "North America"}
CANADA_ZONES = ("Toronto", "Montreal", "Vancouver", "Edmonton", "Winnipeg", "Halifax", "Regina", "St_Johns",
                "Moncton", "Whitehorse", "Yellowknife", "Iqaluit", "Calgary")
EUROPE_CITY_COUNTRY = {"Paris": "FR", "Prague": "CZ", "Bucharest": "RO", "Amsterdam": "NL", "Stockholm": "SE",
                       "Reykjavik": "IS", "Oslo": "NO"}
# bootstrap.sh writes its log inside ComfyUI's input folder, so the pod also serves it through its proxy.
LOG_VIEW = "/view?filename=bootstrap.log&subfolder=ainvfx&type=input"
OUTPUT_DIRS = ("workspace/ComfyUI/output", "ComfyUI/output")   # the output folder seen from JupyterLab's root
DATASET_DIRS = ("workspace/dataset", "dataset")                 # and the datasets' folder
SKIP_NAMES = {"_output_images_will_be_put_here"}               # the empty placeholder ComfyUI creates
SHEET = "sample_sheet.jpg"     # train.py makes it again after each round of samples: each pull downloads it when it changed
# Training: a pod with `train` also holds the trainers' environments, the caption model, caches and checkpoints.
TRAIN_RESERVE_GB = 70
UPLOAD_CHUNK = env_num("AINVFX_UPLOAD_CHUNK", str(8 << 20))   # bytes per request through JupyterLab, far under the
                                                              # proxy's limit
UPLOAD_NOTE = env_num("AINVFX_UPLOAD_NOTE", "10")           # seconds between two progress lines of a model file going up
TEXT_SUFFIXES = (".txt", ".toml", ".json", ".jsonl", ".md", ".csv")
DATASET_IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")   # train.py's IMAGES and VIDEOS
DATASET_VIDEOS = (".mp4", ".webm", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg")
DATASET_SKIP = {"__MACOSX", "Thumbs.db", "desktop.ini"}       # left behind, as every hidden name
DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
WEB_ADDRESS = re.compile(r"https?://", re.I)
POD_INPUT = os.environ.get("AINVFX_POD_INPUT", "/workspace/ComfyUI/input")     # where a pod keeps ComfyUI's input folder
POD_DATASET = os.environ.get("AINVFX_POD_DATASET", "/workspace/dataset")       # and its training datasets
POD_TRAIN = os.environ.get("AINVFX_POD_TRAIN", "/usr/local/bin/train")         # and the train command bootstrap.sh writes
POD_MODELS = os.environ.get("AINVFX_POD_MODELS", "/workspace/ComfyUI/models")  # and its model folders
# ComfyUI's own model folders (folder_paths.py at v0.46.4), and the other names people give some of them
MODEL_FOLDERS = ("audio_encoders", "background_removal", "checkpoints", "classifiers", "clip_vision", "configs",
                 "controlnet", "datasets", "detection", "diffusers", "diffusion_models", "embeddings",
                 "frame_interpolation", "geometry_estimation", "gligen", "hypernetworks", "latent_upscale_models",
                 "loras", "model_patches", "optical_flow", "photomaker", "style_models", "text_encoders",
                 "upscale_models", "vae", "vae_approx")
FOLDER_ALIASES = {"lora": "loras", "checkpoint": "checkpoints", "diffusion_model": "diffusion_models",
                  "unet": "diffusion_models", "text_encoder": "text_encoders", "clip": "text_encoders",
                  "upscale_model": "upscale_models", "latent_upscale_model": "latent_upscale_models",
                  "embedding": "embeddings", "model_patch": "model_patches", "controlnets": "controlnet"}
# train.py keeps the record of its run in ComfyUI's output folder, so the pod serves it through its proxy, as its log.
RUN_VIEW = "/view?filename=.job.json&subfolder=train&type=output"
RUN_ACTIVE = ("starting", "running")                       # the record's states of a run in progress (train.py's ACTIVE)
RUN_POLL = max(1, env_num("AINVFX_RUN_POLL", "60"))        # `down --when-done`: seconds between two looks at the run
RUN_STALE = env_num("AINVFX_RUN_STALE", "300")             # a run in progress marks its record every 30 s: one whose
                                                           # record stands still this long has died without a word
RUN_NOTE = env_num("AINVFX_RUN_NOTE", "600")               # seconds between two "in progress" lines of the wait
PULL_EVERY = max(0, env_num("AINVFX_PULL_EVERY", "300"))   # `down --when-done`: seconds between two pulls during the wait
TRIES = 3                                                  # a file sent to the pod, the pod's address, `down`'s last
                                                           # pull: how many times each is tried before pod.py gives up
PULL_RETRY = max(0, env_num("AINVFX_PULL_RETRY", "20"))    # `down`: seconds between two tries of its last pull
SEND_RETRY = max(0, env_num("AINVFX_SEND_RETRY", "5"))     # seconds between two tries of a file sent, or of the address


# ----------------------------------------------------------------------------- small helpers
def die(msg, code=1):
    print("\nERROR: " + msg, file=sys.stderr)
    sys.exit(code)


def say(msg=""):
    print(msg, flush=True)


def confirm(question, yes=False):
    return yes or input(question).strip().lower() in ("", "y", "yes")


def fmt_money(x):
    return "{:.2f} USD".format(x)


def fmt_duration(hours):
    minutes = int(round(hours * 60))
    if minutes < 1:
        return "under a minute"
    h, m = divmod(minutes, 60)
    return "{} h {:02d} min".format(h, m) if h else "{} min".format(m)


def fmt_since(t):
    """'3 min' or '40 s' from an aware datetime to now."""
    if not t:
        return "?"
    secs = int((datetime.now(timezone.utc) - t).total_seconds())
    return "{} min".format(secs // 60) if secs >= 60 else "{} s".format(secs)


def parse_time(s):
    """An RFC 3339 timestamp ('2026-10-07T14:50:00Z') as an aware datetime, or None."""
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def to_time(value):
    """An API time (RFC 3339 text, or epoch seconds or milliseconds) as an aware datetime, or None."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)) or re.fullmatch(r"\d{9,13}(\.\d+)?", str(value)):
        x = float(value)
        return datetime.fromtimestamp(x / 1000 if x > 1e11 else x, tz=timezone.utc)
    return parse_time(str(value))


def ainvfx_lines(lines):
    return [l for l in lines if "[AINVFX]" in l]


# ----------------------------------------------------------------------------- settings and models list
def read_env_file(path):
    """The AINVFX_* variables of one KEY=value file: # comments and empty values dropped, quotes removed."""
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for raw in lines:
        key, sep, value = raw.strip().partition("=")
        key, value = key.strip(), value.strip()
        if not sep or key.startswith("#"):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.startswith("AINVFX_") and value:
            values[key] = value
    return values


def load_settings():
    """settings.env, then settings.local.env: a key in the local file replaces the same key."""
    values = read_env_file(SETTINGS)
    values.update(read_env_file(SETTINGS_LOCAL))
    return values


def parse_profiles(text, names=None, not_in_all=()):
    """`image`, `image+3d`, `image,video,train` or `all` -> the profiles named, no duplicate, in order: the course's
    first (PROFILE_ORDER), then the others of the models list. `names` are the profiles of that list; default the
    course's. `all` leaves out the profiles of `not_in_all` (the models list's `not_in_all`): they come only when named."""
    names = names or PROFILE_ORDER
    order = [p for p in PROFILE_ORDER if p in names] + [p for p in names if p not in PROFILE_ORDER]
    parts = [p.strip().lower() for p in re.split(r"[+,\s]+", (text or "image").strip()) if p.strip()]
    if "all" in parts:
        return [p for p in order if p not in not_in_all] + [p for p in order if p in not_in_all and p in parts]
    unknown = [p for p in parts if p not in order]
    if unknown:
        die("unknown profile(s): {}. Known: {}, joined by + (image+3d), or all.".format(
            ", ".join(unknown), ", ".join(order)))
    return [p for p in order if p in parts]


def is_web(src):
    """True for an address the pod downloads itself: http(s)://, or hf:// (a Hugging Face file)."""
    return bool(WEB_ADDRESS.match(src)) or src.lower().startswith("hf://")


def hf_url(src):
    """A Hugging Face address as the file itself. A file page (.../blob/<revision>/<path>) becomes its download
    address (.../resolve/<revision>/<path>); hf://[datasets/]<owner>/<repo>[@<revision>]/<path>, the form of
    huggingface_hub, becomes one too, on main by default. Any other address comes back as it is."""
    m = re.match(r"hf://((?:datasets/|spaces/)?)([^/@]+)/([^/@]+)(?:@([^/]+))?/(.+)$", src, re.I)
    if m:
        return "https://huggingface.co/{}{}/{}/resolve/{}/{}".format(m.group(1), m.group(2), m.group(3),
                                                                  m.group(4) or "main", m.group(5))
    return re.sub(r"^(https?://(?:www\.)?(?:huggingface|hf)\.co/(?:datasets/|spaces/)?[^/]+/[^/]+)/blob/", r"\1/resolve/",
                  src, flags=re.I)


def direct_url(url):
    """A share link turned into a link to the file itself: Google Drive, Dropbox, a file page on GitHub.
    bootstrap.sh does the same conversion on the pod."""
    m = re.match(r"https?://drive\.google\.com/(?:file/d/|open\?id=)([\w-]+)", url)
    if m:
        return "https://drive.google.com/uc?export=download&id=" + m.group(1)
    url = re.sub(r"^https?://github\.com/([^/]+)/([^/]+)/blob/", r"https://raw.githubusercontent.com/\1/\2/", url)
    return re.sub(r"(dropbox\.com/.*[?&])dl=0\b", r"\1dl=1", url)


def fetch_json(url):
    """The JSON file at `url`, as the pod reads it: the copy next to this script for the course's release, else
    downloaded (a share link works)."""
    local = HERE / url.rsplit("/", 1)[-1]
    if url.startswith(REPO_RAW + "/") and local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    req = urllib.request.Request(direct_url(url), headers={"User-Agent": "ainvfx-runpod/" + VERSION})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def read_models(url=DEFAULT_MODELS_URL):
    """The list the pod will download: the copy next to this script for the course's list, else fetched."""
    try:
        data = fetch_json(url)
        if not (isinstance(data, dict) and isinstance(data.get("profiles"), dict) and isinstance(data.get("files"), dict)):
            raise ValueError("no profiles and files")
        return data
    except ValueError:                        # a web page, or JSON of another shape
        why = "the link gives a web page or another file, not the JSON itself"
    except OSError as e:                      # unreachable, 404, refused
        why = str(e)
    die("the models list at {} could not be read: {}. Give a raw link, or a Google Drive, Dropbox or GitHub "
        "share link to the file.".format(url, why))


def read_nodes(url):
    """{profile: custom node URLs} from a custom_nodes.json; none when the file is missing or not one (a fork of an
    older release): the pod then installs the same, nothing but AINVFX_CUSTOM_NODES."""
    try:
        data = fetch_json(url)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if not k.startswith("_") and isinstance(v, list)}


def profile_names(models):
    """The profiles `up` accepts with this models list: its own, and train, which installs the trainers. No list names
    train: each run downloads the base files of its training family."""
    return list(models["profiles"]) + ([] if "train" in models["profiles"] else ["train"])


def profile_nodes(profiles, nodes):
    """The custom nodes of one or several profiles: those `nodes` (custom_nodes.json) lists under each name, each once,
    as bootstrap.sh installs them."""
    out = []
    for p in profiles:
        out += [url for url in nodes.get(p, []) if url not in out]
    return out


def profile_spec(profiles, models=None):
    """disk, vram, gpu, the size of the models (GB) and the label (`image+3d`) for one or several profiles.
    The disk is 115% of the models plus 30 GB for the environment, rounded up to 10, never under 100. With `train`,
    the models include the largest family of training base files (a run downloads its own), and the disk
    TRAIN_RESERVE_GB more."""
    models = models or read_models()
    missing = [p for p in profiles if p not in profile_names(models)]
    if missing:
        die("the models list has no profile {} (it has: {}).".format(", ".join(missing), ", ".join(models["profiles"])))
    keys = []

    def walk(name, seen=()):                  # `@image` inside a profile includes the image profile
        for item in models["profiles"].get(name, []):
            if item.startswith("@"):
                if item[1:] not in seen:
                    walk(item[1:], seen + (name,))
            elif item not in keys:
                keys.append(item)
    for p in profiles:
        walk(p)
    training = (models.get("training") or {}) if "train" in profiles else {}
    unknown = [k for k in keys + [k for fam in training.values() for k in fam.values()] if k not in models["files"]]
    if unknown:
        die("the models list names files that are not in its files list: {}.".format(", ".join(unknown)))
    gb = sum(models["files"][k].get("gb") or 0 for k in keys)
    gb += max([sum(models["files"][k].get("gb") or 0 for k in set(fam.values()) - set(keys))
               for fam in training.values()] or [0])
    gpus = [PROFILES.get(p, OTHER_PROFILE) for p in profiles]
    vram = max(g["vram"] for g in gpus)
    gpu = next(g["gpu"] for g in gpus if g["vram"] == vram)
    disk = max(100, int(-(-(gb * 1.15 + 30 + (TRAIN_RESERVE_GB if "train" in profiles else 0)) // 10) * 10))
    return dict(disk=disk, vram=vram, gpu=gpu, gb=round(gb), label="+".join(profiles))


# ----------------------------------------------------------------------------- configuration
def load_config():
    if CONFIG.exists():
        try:
            cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            die("{} is unreadable: delete it and run `setup` again".format(CONFIG))
        first = {}                            # one record per pod: 1.1.0 could record a pod twice; the oldest stays
        for tag, rec in (cfg.get("pods") or {}).items():
            first.setdefault(str(rec.get("id")), (tag, rec))
        cfg["pods"] = dict(first.values())
        return cfg
    return {"api_key": "", "region": "", "template_id": "", "ssh_key": "", "hf_secret": False, "pods": {}}


def save_config(cfg):
    """Written to a private temporary file, then moved into place: never readable by others, never half written."""
    CONFIG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = CONFIG.with_name("{}.{}.tmp".format(CONFIG.name, os.getpid()))
    try:
        with os.fdopen(os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            f.write(json.dumps(cfg, indent=2) + "\n")
        os.replace(str(tmp), str(CONFIG))
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    restrict(CONFIG)


def restrict(path):
    """Only this account may read the file (the API key is in it)."""
    try:
        if WINDOWS:
            who = subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip() or getpass.getuser()
            subprocess.run(["icacls", str(path), "/inheritance:r"], capture_output=True)
            subprocess.run(["icacls", str(path), "/grant:r", "{}:(R,W)".format(who)], capture_output=True)
        else:
            os.chmod(path, 0o600)
    except Exception:
        pass


def remember_pod(cfg, tag, rec):
    """Write one pod record, or remove it (rec None). The file is read again just before the write, so two
    commands running at once (two terminals, two `up`) keep each other's records."""
    fresh = load_config()
    pods = fresh.setdefault("pods", {})
    if rec is None:
        pods.pop(tag, None)
    else:
        pods[tag] = rec
    save_config(fresh)
    cfg["pods"] = pods


def api_key(cfg):
    key = os.environ.get("RUNPOD_API_KEY") or cfg.get("api_key")
    if not key:
        die("no Runpod API key. First:  python pod.py setup")
    return key


# ----------------------------------------------------------------------------- HTTP
class ApiError(Exception):
    """Every HTTP or network failure. Code 0 means no HTTP answer (no network, refused, timed out). `detail` always
    gives a reason in words: an answer without text gets its code and the code's name, a failure that names nothing
    gets "no answer"."""
    def __init__(self, code, text, url):
        self.code, self.detail, self.errors, self.retry_after, self.url = code, text, None, None, url
        try:                       # Runpod errors are application/problem+json: title, status, detail, errors
            prob = json.loads(text)
            self.detail = prob.get("detail") or prob.get("title") or text
            self.errors = prob.get("errors")
        except (ValueError, AttributeError):
            pass
        if not str(self.detail or "").strip():
            self.detail = ("error {} ({}), with no explanation".format(code, http.client.responses.get(code, "no name"))
                           if code else "no answer")
        super().__init__("HTTP {} on {}: {}".format(code, url, self.detail))

    @property
    def timed_out(self):
        return "timed out" in (self.detail or "").lower()

    def hint(self):
        if self.code == 401:
            return "The API key is missing, wrong or expired. Runpod console > Account > Credentials > API Keys. Then:  python pod.py setup"
        if self.code == 403:
            return "The API key does not allow this call. Console > Account > Credentials > API Keys: edit the key and set api.runpod.io/graphql to Read / Write, or create a new key with that permission."
        if self.code == 402:
            return "Insufficient balance on the Runpod account: add credit, then try again."
        if self.code == 429:
            return "Too many requests: the Runpod API allows 180 a minute and 3,600 an hour per account; wait a minute, then try again."
        if self.code == 0 and self.timed_out:
            return "The server accepted the request but did not answer in time: a host that is not responding, or a slow link. Try again; `python pod.py status` shows the pod."
        if self.code == 0 and (self.url or "").startswith((API, GRAPHQL)):
            return "No network, or api.runpod.io unreachable from this machine."
        if self.code == 0:
            return "No network, or {} cannot be reached from this computer.".format(
                urllib.parse.urlsplit(self.url or "").netloc or "the address")
        return ""

    def hint_line(self):
        """The hint on a line of its own, or nothing when there is none."""
        hint = self.hint()
        return "\n" + hint if hint else ""

    def explain(self):
        """The error, then its hint when it has one."""
        return str(self) + self.hint_line()


def plain_failure(err):
    """A failed connection in plain words: what happened, then the system's own words when it gives any."""
    if not isinstance(err, BaseException):
        return str(err or "").strip() or "no answer"                     # urllib can give its reason as text
    if isinstance(err, ConnectionRefusedError):
        cause = "the connection was refused"
    elif isinstance(err, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, http.client.IncompleteRead,
                          http.client.RemoteDisconnected)):
        cause = "the connection was closed before the answer"
    elif isinstance(err, (socket.timeout, TimeoutError)):
        cause = "no answer in time"
    elif isinstance(err, socket.gaierror):
        cause = "the address was not found: no network, or no name server"
    elif type(err).__name__.startswith("SSL"):
        cause = "the secure connection failed"
    else:
        cause = "no answer"
    words = str(err).strip()
    return "{} ({}{})".format(cause, type(err).__name__, ": " + words if words else "")


def request(method, url, key=None, body=None, timeout=60, raw=False, headers=None, stream=False, data=None):
    """One HTTP request. Returns parsed JSON, bytes (raw=True), or the open response (stream=True).
    `body` is sent as JSON; `data` as given, with the Content-Type of `headers`. A 429 from the Runpod
    API is retried RATE_RETRIES times; a pod's proxy and other hosts are not retried."""
    runpod_host = url.startswith(API) or url.startswith(GRAPHQL)
    for attempt in range(RATE_RETRIES + 1):
        try:
            return _request_once(method, url, key, body, timeout, raw, headers, stream, data)
        except ApiError as e:
            if e.code != 429 or not runpod_host or attempt == RATE_RETRIES:
                raise
            wait = int(e.retry_after) if (e.retry_after or "").isdigit() else 2 ** (attempt + 1)
            print("   Runpod rate limit (429): waiting {} s, try {} of {}".format(wait, attempt + 2, RATE_RETRIES + 1), flush=True)
            time.sleep(wait)


def _request_once(method, url, key, body, timeout, raw, headers, stream, data):
    hdrs = {"Accept": "application/json", "User-Agent": "ainvfx-runpod/" + VERSION}
    if key:
        hdrs["Authorization"] = "Bearer " + key
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        err = ApiError(e.code, e.read().decode("utf-8", "replace")[:1000], url)
        err.retry_after = e.headers.get("Retry-After")
        raise err
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            raise ApiError(0, "timed out after {} s (connecting)".format(timeout), url)
        raise ApiError(0, plain_failure(e.reason), url)
    except (socket.timeout, TimeoutError):
        raise ApiError(0, "timed out after {} s (no answer)".format(timeout), url)
    except (OSError, http.client.HTTPException) as e:
        raise ApiError(0, plain_failure(e), url)
    if stream:
        return r
    try:
        with r:
            payload = r.read()
    except (socket.timeout, TimeoutError):
        raise ApiError(0, "timed out after {} s (reading the answer)".format(timeout), url)
    except (OSError, http.client.HTTPException) as e:
        raise ApiError(0, plain_failure(e), url)
    if raw:
        return payload
    if not payload:
        return {}
    try:
        return json.loads(payload.decode("utf-8"))
    except ValueError:
        return {"_text": payload.decode("utf-8", "replace")}


def rp(method, path, cfg, body=None, timeout=60, headers=None, stream=False):
    """A call to the Runpod REST API v2 (https://api.runpod.io/v2/openapi.json)."""
    return request(method, API + path, api_key(cfg), body, timeout, headers=headers, stream=stream)


def graphql(cfg, query):
    """The `data` of a GraphQL answer, or None when it cannot be read. Used only for what REST v2 lacks:
    the pod's host (maintenance) and the account's credit."""
    try:
        data = request("POST", GRAPHQL, api_key(cfg), body={"query": query}, timeout=20)
    except ApiError:
        return None
    if not isinstance(data, dict) or data.get("errors") or "data" not in data:
        return None
    return data.get("data") or {}


def pod_url(pod_id, port=COMFY_PORT):
    return PROXY_FMT.format(id=pod_id, port=port)


def proxy_log(pod_id):
    """The [AINVFX] lines of the bootstrap log, read through the pod's own ComfyUI; [] when not readable."""
    try:
        data = request("GET", pod_url(pod_id) + LOG_VIEW, timeout=10, raw=True)
    except ApiError:
        return []
    return ainvfx_lines(data.decode("utf-8", "replace").splitlines())


def comfy_alive(pod_id):
    try:
        request("GET", pod_url(pod_id) + "/system_stats", timeout=8)
        return True
    except ApiError:
        return False


def pod_answers(pod_id):
    """True when the pod's ComfyUI answers. A pod's address can fail for a moment, and one failure proves nothing: it
    is asked up to TRIES times, SEND_RETRY seconds apart."""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(SEND_RETRY)
        if comfy_alive(pod_id):
            return True
    return False


def pod_silent(rec):
    """Why the pod does not answer, as one message: a pod seen at READY has lost its connection for now; a pod never
    seen at READY is still starting."""
    if rec.get("ready"):
        return ("the pod {} reached READY, and its address did not answer {} times: the connection to the pod is lost "
                "for now. Check this computer's network, then type the same command again; `python pod.py status` "
                "shows the pod.".format(rec.get("name") or rec["id"], TRIES))
    return "the pod does not answer yet: wait for READY (`python pod.py status`)."


def seen_ready(rec):
    """Notes in the pod's record that pod.py saw it at READY: from then on, a pod that does not answer has lost its
    connection, and is not still starting."""
    if not rec.get("ready"):
        rec["ready"] = True
        keep_record(rec)


# ----------------------------------------------------------------------------- where the person is
def region_of(dc_id):
    p = (dc_id or "").upper()
    if p.startswith(("EU", "EUR")):
        return "EU"
    if p.startswith(("US", "CA")):
        return "NA"
    return "OTHER"


def country_of(dc_id):
    """'CA' for CA-MTL-1, 'FR' for EU-FR-1, 'IS' for EUR-IS-2, 'US' for US-TX-3."""
    parts = (dc_id or "").upper().split("-")
    if len(parts) >= 3 and parts[0] in ("EU", "EUR"):
        return parts[1]
    return parts[0] if parts else ""


def local_zone():
    """This computer's time zone name (America/Toronto, Europe/Paris, or a Windows name), or ''."""
    tz = os.environ.get("TZ", "")
    if tz:
        return tz
    try:
        if WINDOWS:
            return subprocess.run(["tzutil", "/g"], capture_output=True, text=True, timeout=5).stdout.strip()
        for cand in ("/etc/localtime", "/var/db/timezone/localtime"):
            if os.path.islink(cand):
                target = os.readlink(cand)
                if "zoneinfo/" in target:
                    return target.split("zoneinfo/", 1)[1]
        return Path("/etc/timezone").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def local_place():
    """(region, country) guessed from this computer's clock: ('NA', 'CA') for America/Toronto,
    ('EU', 'FR') for Europe/Paris, ('EU', '') for Europe/Berlin, ('NA', 'US') for America/Chicago."""
    zone = local_zone()
    city = zone.split("/")[-1] if "/" in zone else ""
    if zone.startswith("Canada/") or (zone.startswith("America/") and city in CANADA_ZONES):
        return "NA", "CA"
    if zone.startswith(("America/", "US/")) or zone.endswith("Standard Time") and any(
            k in zone for k in ("Eastern", "Central", "Mountain", "Pacific", "Atlantic", "Alaskan", "Hawaiian")):
        return "NA", "US"
    if zone.startswith("Europe/"):
        return "EU", EUROPE_CITY_COUNTRY.get(city, "")
    offset_h = (time.localtime().tm_gmtoff or 0) / 3600          # no zone name: the UTC offset decides
    return ("NA", "") if offset_h <= -2 else ("EU", "")


def dc_order(dc_id, region, country):
    """Sort key: the person's country first, then the rest of their region, then the other main region."""
    same_region = region_of(dc_id) == region
    return (0 if country and same_region and country_of(dc_id) == country else
            1 if same_region else 2 if region_of(dc_id) in REGION_NAMES else 3)


# ----------------------------------------------------------------------------- pods
def get_pod(cfg, pod_id):
    return rp("GET", "/pods/" + pod_id, cfg)


def list_pods(cfg):
    pods, cursor = [], None
    while True:
        q = "?" + urllib.parse.urlencode({"cursor": cursor}) if cursor else ""
        data = rp("GET", "/pods" + q, cfg)
        pods += data.get("pods") or []
        cursor = (data.get("pagination") or {}).get("nextCursor")
        if not cursor:
            return pods


def pod_status(pod):
    return str(pod.get("status") or "?").upper()


def pod_price(pod):
    try:
        return float(pod.get("cost"))
    except (TypeError, ValueError):
        return None


def pod_summary(pod):
    """(GPU, data center, price per hour) of a pod, '?' when not reported."""
    return str((pod.get("gpu") or {}).get("id") or "?"), str(pod.get("dataCenterId") or "?"), pod_price(pod)


def pod_spent(pod, rec=None):
    """(hours, USD, price per hour) since the pod was created: an estimate, since Runpod bills from creation.
    None when the price or the creation time is unknown."""
    price = pod_price(pod)
    created = parse_time(pod.get("createdAt") or "") or parse_time((rec or {}).get("created", ""))
    if not price or not created:
        return None
    hours = max(0.0, (datetime.now(timezone.utc) - created).total_seconds() / 3600)
    return hours, hours * price, price


def pod_ssh(pod):
    """(kind, host, port, user): 'direct' (full ssh, scp, rsync) if 22/tcp got a public port, else 'proxy' (shell only)."""
    ssh = pod.get("ssh") or {}
    for kind in ("direct", "proxy"):
        c = ssh.get(kind)
        if c and c.get("host") and c.get("port") and c.get("username"):
            return kind, c["host"], int(c["port"]), c["username"]
    return None, None, None, None


def outputs_of(rec):
    """outputs/<pod name>/, the pod name made safe as a folder name."""
    folder = re.sub(r"[\\/:]+", "-", rec.get("name") or "").strip(". ")
    return OUTPUTS / (folder or rec["id"])


def forget_gone(cfg, account):
    """Remove the records of pods no longer in the account (terminated from the console, from another machine,
    or by Runpod). A stopped pod is still in the account and keeps its record. Returns the names forgotten."""
    alive = {str(p.get("id")) for p in account}
    gone = [(t, r) for t, r in list((cfg.get("pods") or {}).items()) if str(r.get("id")) not in alive]
    for t, _ in gone:
        remember_pod(cfg, t, None)
    return [r.get("name") or t for t, r in gone]


def is_slug(text):
    """True for the profiles part of a pod name, as `up` writes it: image, image-3d, image-3d-video..."""
    parts = text.split("-")
    return parts == [p for p in PROFILE_ORDER if p in parts]


def named_for(name, tag):
    """True when `up` names a pod `name` and records it as `tag`: ainvfx-<profiles>-<MMDD-HHMM> when the tag is
    the profiles, ainvfx-<profiles>-<tag> for a --name. Exact: `image` never matches the pod of image+3d+video."""
    if is_slug(tag) and re.fullmatch(r"ainvfx-{}-\d{{4}}-\d{{4}}".format(re.escape(tag)), name):
        return True
    head, tail = "ainvfx-", "-" + tag
    return name.startswith(head) and name.endswith(tail) and is_slug(name[len(head):-len(tail)])


def which_pod(cfg, ref):
    """The pod a command targets: (tag, record). `ref` names it exactly: its tag here (the profiles given to `up`,
    or its --name), the pod's name or its id; nothing when one pod is recorded. Records of pods gone from the
    account are forgotten first. A pod found in the account but not here (created from the console or another
    machine) is attached: recorded here. A pod already recorded here is never recorded a second time."""
    try:
        account = list_pods(cfg)
    except ApiError:
        account = None                        # Runpod unreachable: the records as they are
    if account is not None:                   # a record of a gone pod would end in an HTTP 404
        gone = forget_gone(cfg, account)
        if gone:
            say("forgot {} pod(s) no longer on Runpod: {}".format(len(gone), ", ".join(gone)))
    pods = cfg.setdefault("pods", {})
    if not ref:
        if len(pods) == 1:
            return next(iter(pods.items()))
        if not pods:
            die("no pod recorded here. `python pod.py up image` creates one; "
                "`python pod.py list` shows the account's pods, then `python pod.py status <name or id>` attaches to one.")
        die("several pods recorded, name one: {}".format(
            "  ".join("{} ({})".format(t, r.get("name")) for t, r in pods.items())))
    ref = ref.strip().replace("+", "-")       # `down image+3d` and `down image-3d` name the same pod
    if ref in pods:
        return ref, pods[ref]
    for tag, rec in pods.items():
        if ref in (rec.get("id"), rec.get("name")):
            return tag, rec
    if account is None:
        account = list_pods(cfg)              # asked again: an error now is the command's error
    hits = []
    for p in account:
        pid, pname = str(p.get("id") or ""), str(p.get("name") or "")
        if ref in (pid, pname) or named_for(pname, ref):
            hits.append((pid, pname, p))
    if len(hits) > 1:
        die("several pods in your account match '{}': {}. Name one: `python pod.py status <name or id>`.".format(
            ref, "  ".join("{} ({})".format(pname, pid) for pid, pname, _ in hits)))
    if not hits:
        die("no pod '{}' recorded here or in your account. `python pod.py list` shows them.".format(ref))
    pid, pname, p = hits[0]
    for tag, rec in pods.items():             # already recorded under another tag: that record, never a second one
        if str(rec.get("id")) == pid:
            say("using {} ({}), recorded here as `{}`".format(rec.get("name") or pid, pid, tag))
            return tag, rec
    tag = ref if named_for(pname, ref) else (pname or pid)
    rec = {"id": pid, "name": pname or pid, "profile": next((k for k in PROFILES if "-{}-".format(k) in pname), ""),
           "created": p.get("createdAt") or ""}
    remember_pod(cfg, tag, rec)
    say("attached to {} ({}) as `{}`".format(rec["name"], pid, tag))
    return tag, rec


# ----------------------------------------------------------------------------- the GPU catalog
def read_catalog(cfg, cloud):
    """Every GPU type with its pod stock on `cloud` (SECURE or COMMUNITY) for hosts on CUDA MIN_CUDA or newer:
    id, name, memory (GB), price per cloud, availability, and for Secure the data centers with stock."""
    q = urllib.parse.urlencode({"include": "AVAILABILITY", "product": "POD", "minCudaVersion": MIN_CUDA, "cloud": cloud})
    data = rp("GET", "/catalog/gpus?" + q, cfg)
    return [g for g in (data.get("gpus") or []) if isinstance(g, dict) and g.get("id")]


def read_catalogs(cfg, community, fatal=True):
    """{cloud: GPU types} for each cloud considered. When the Secure catalog cannot be read, `up` stops (fatal),
    or the ApiError goes up to the --retry wait, which reads again at its next try."""
    catalogs = {}
    for cloud in (("SECURE", "COMMUNITY") if community else ("SECURE",)):
        try:
            catalogs[cloud] = read_catalog(cfg, cloud)
        except ApiError as e:
            if cloud == "SECURE":
                if not fatal:
                    raise
                die("the Runpod catalog could not be read ({}: {}).{}".format(e.code, e.detail[:200], e.hint_line()))
            if fatal:
                say("Community Cloud catalog not readable ({}): Secure Cloud only.".format(e.code))
    return catalogs


def in_stock(level):
    return str(level or "").upper() not in ("", "NONE")


def newer_gpu(gpu):
    """True for a Blackwell GPU (RTX 50 series, RTX PRO Blackwell, B200, B300 and their MIG slices) or a newer one."""
    return bool(NEWER_GPU.search("{} {}".format(gpu.get("id", ""), gpu.get("name", ""))))


def make_offers(catalogs, region, country):
    """One offer per GPU type and cloud with stock, cheapest first (Secure first at the same price):
    dict(id, name, vram, cloud, price, dcs, newer, slice). A Secure offer lists its data centers with stock,
    the person's country first; Secure stock with no data center named is skipped, so a Secure pod always
    names its data center. A Community offer has none: Runpod picks the host."""
    offers = []
    for cloud, gpus in catalogs.items():
        for g in gpus:
            price = (g.get("price") or {}).get(cloud.lower())
            if not in_stock(g.get("availability")) or not price:
                continue
            dcs = [d.get("id") for d in (g.get("dataCenters") or []) if d.get("id") and in_stock(d.get("availability"))]
            if cloud == "SECURE" and not dcs:
                continue
            dcs.sort(key=lambda d: dc_order(d, region, country))
            offers.append({"id": g["id"], "name": str(g.get("name") or g["id"]), "vram": int(g.get("memory") or 0),
                           "cloud": cloud, "price": float(price), "dcs": dcs, "newer": newer_gpu(g),
                           "slice": bool(SMALL_SLICE.search(g["id"]))})
    offers.sort(key=lambda o: (o["price"], o["cloud"] != "SECURE", -o["vram"], o["name"]))
    return offers


def fits_profile(offer, vram):
    """True when `up` may pick the offer on its own: enough VRAM, Blackwell or newer, not a 1g MIG slice."""
    return offer["vram"] >= vram and offer["newer"] and not offer["slice"]


def find_gpu(catalog, ref):
    """The catalog entry `ref` names: its full id or short name ("RTX PRO 4500 SE"), in any case, or a part of
    either that matches one GPU type only."""
    r = ref.strip().lower()
    for key in ("id", "name"):
        hits = [g for g in catalog if str(g.get(key, "")).lower() == r]
        if hits:
            return hits[0]
    hits = {}                                  # the same GPU type comes once per cloud: keep the first
    for g in catalog:
        if r in str(g.get("id", "")).lower() or r in str(g.get("name", "")).lower():
            hits.setdefault(g["id"], g)
    if len(hits) == 1:
        return next(iter(hits.values()))
    if not hits:
        die("no GPU type named \"{}\" in the Runpod catalog. `python pod.py up` lists the GPUs in stock. "
            "For several GPUs, repeat --gpu: --gpu B200 --gpu B300.".format(ref))
    die("\"{}\" matches several GPU types: {}. Give one of these names to --gpu.".format(
        ref, ", ".join('"{}"'.format(g.get("name") or g["id"]) for g in list(hits.values())[:12])))


def price_cap(secure, own=None):
    """The most `up` takes per hour on its own, in USD. `own` when the person set one (--max-price, AINVFX_MAX_PRICE).
    Otherwise it follows Runpod's prices: the Secure price, read in the catalog at this moment, of the dearest GPU
    that the course's profiles name. No price is written in this script. None when the catalog prices none of those
    GPUs: `up` then takes no other GPU on its own."""
    if own:
        return float(own)
    course = {p["gpu"] for p in PROFILES.values()}
    prices = []
    for g in secure or []:
        if g.get("id") in course:
            try:
                prices.append(float((g.get("price") or {}).get("secure") or 0))
            except (TypeError, ValueError):
                pass
    prices = [x for x in prices if x > 0]
    return max(prices) if prices else None


def pick_candidates(catalogs, wants, named, spec, region, country, max_price):
    """What `up` may create now, in the order it tries them. With --gpu: the GPUs named, in the order given.
    Without: the profile's GPU on Secure Cloud, then every GPU that fits the profile at max_price or less,
    cheapest first (none when max_price is None). Returns (offers, fits, preferred, candidates)."""
    offers = make_offers(catalogs, region, country)
    fits = [o for o in offers if fits_profile(o, spec["vram"])]
    if named:
        return offers, fits, None, [o for w in wants for o in offers if o["id"] == w["id"]]
    preferred = next((o for o in offers if o["id"] == wants[0]["id"] and o["cloud"] == "SECURE"), None)
    rest = [o for o in fits if o is not preferred and max_price is not None and o["price"] <= max_price]
    return offers, fits, preferred, ([preferred] + rest) if preferred else rest


def retry_cap(wants, named, community, max_price):
    """The highest price per hour a --retry wait may create at: the dearest GPU named with --gpu, on the clouds
    considered; without --gpu, max_price or the profile's GPU, whichever costs more. None when unknown."""
    keys = ("secure", "community") if community else ("secure",)
    prices = []
    for w in wants:
        for k in keys:
            try:
                prices.append(float((w.get("price") or {}).get(k)))
            except (TypeError, ValueError):
                pass
    if not named and max_price is not None:
        prices.append(max_price)
    return max(prices) if prices else None


def offer_where(o, limit=4):
    if not o["dcs"]:
        return "a host Runpod picks"
    more = len(o["dcs"]) - limit
    return ", ".join(o["dcs"][:limit]) + (" and {} more".format(more) if more > 0 else "")


def offer_line(o):
    return "{} ({} GB of VRAM, {} per hour, {} Cloud, {})".format(
        o["name"], o["vram"], fmt_money(o["price"]), o["cloud"].title(), offer_where(o))


def alternatives(offers, exclude):
    """The GPUs `up` offers beside those that fit: whole GPUs (never a 1g MIG slice) with ALT_MIN_VRAM GB or more,
    none of the ids in `exclude`, one row per GPU type, Blackwell or newer first, then cheapest (Secure first at
    the same price), ALT_ROWS at most."""
    rows, seen = [], set(exclude)
    for o in sorted(offers, key=lambda o: (not o["newer"], o["price"], o["cloud"] != "SECURE")):
        if o["id"] not in seen and not o["slice"] and o["vram"] >= ALT_MIN_VRAM:
            seen.add(o["id"])
            rows.append(o)
    return rows[:ALT_ROWS]


def show_offers(rows, fit_count, pick, spec, max_price):
    """The GPUs in stock, numbered for the prompt: the first `fit_count` fit the profile, cheapest first; the others
    are alternatives, each with what keeps `up` from taking it on its own. `>` marks the GPU `up` proposes."""
    say("      #  {:<18} {:>6}  {:>9}  {:<9}  {}".format("GPU", "VRAM", "per hour", "cloud", "in stock in"))
    for n, o in enumerate(rows, 1):
        if n == fit_count + 1:
            say("   Also in stock, created only if you choose it:")
        why = []
        if n > fit_count and o["vram"] < spec["vram"]:
            why.append("below {} GB of VRAM".format(spec["vram"]))
        if n > fit_count and not o["newer"]:
            why.append("not Blackwell: untested with the course's models")
        if max_price is None:
            if n <= fit_count and o is not pick:
                why.append("by number or --gpu")
        elif o["price"] > max_price:
            why.append("above {}{}".format(fmt_money(max_price), ": by number or --gpu" if n <= fit_count else ""))
        say("   {} {:>2}  {:<18} {:>3} GB  {:>9}  {:<9}  {}{}".format(
            ">" if o is pick else " ", n, o["name"][:18], o["vram"], fmt_money(o["price"]), o["cloud"].title(),
            offer_where(o), "   ({})".format("; ".join(why)) if why else ""))


def choose(question, rows, default, yes=False):
    """The offer answered at a prompt: Enter or y takes `default` (None: nothing), n takes nothing, a number takes
    that row of the table. --yes takes `default` without asking; no answer at all (no terminal) takes nothing."""
    while True:
        if yes:
            return default
        try:
            answer = input(question).strip().lower()
        except EOFError:
            return None
        if answer in ("", "y", "yes"):
            return default
        if answer in ("n", "no"):
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(rows):
            return rows[int(answer) - 1]
        say("   Answer Enter, n{}.".format(", or a number from 1 to {}".format(len(rows)) if rows else ""))


def gpu_report(want, offers, region, community):
    """Four lines on one GPU type: its availability on Secure Cloud, where it is in stock, its prices."""
    secure = next((o for o in offers if o["id"] == want["id"] and o["cloud"] == "SECURE"), None)
    dcs = secure["dcs"] if secure else []
    price = want.get("price") or {}
    p_secure, p_comm = price.get("secure"), price.get("community")
    say("\n{}: availability {} on Secure Cloud with hosts on CUDA {} or newer".format(
        want.get("name") or want["id"], str(want.get("availability", "?")).upper(), MIN_CUDA))
    say("   in stock in {}: {}".format(REGION_NAMES.get(region, region),
                                       ", ".join(d for d in dcs if region_of(d) == region) or "none right now"))
    say("   elsewhere: {}".format(", ".join(d for d in dcs if region_of(d) != region) or "none"))
    say("   price per hour: {} Secure, {} Community{}".format(
        fmt_money(p_secure) if p_secure else "?", fmt_money(p_comm) if p_comm else "?",
        "" if community else " (not considered: add --community)"))


# ----------------------------------------------------------------------------- host, money and secrets
# Two reads stay on GraphQL: REST v2 has no host maintenance window, no balance and no spend rate (its specification,
# https://api.runpod.io/v2/openapi.json 2.0.0, read on 29 Oct 2026). pod.py works without them: graphql() then
# returns None, `up` skips the host check and the credit line (test_up_and_down_work_without_graphql).
MACHINE_QUERY = ("query {{ pod(input: {{podId: {} }}) {{ id machine {{ podHostId dataCenterId location "
                 "maintenanceStart maintenanceEnd maintenanceNote }} }} }}")
MONEY_QUERY = "query { myself { clientBalance currentSpendPerHr } }"


def pod_machine(cfg, pod_id):
    """The pod's host: a dict, empty while no host is assigned; None when GraphQL cannot be read."""
    data = graphql(cfg, MACHINE_QUERY.format(json.dumps(pod_id)))
    if data is None:
        return None
    machine = (data.get("pod") or {}).get("machine") or {}
    return machine if any(machine.values()) else {}


def maintenance_of(machine, now=None):
    """A sentence when the host has maintenance under way or starting within MAINT_HOURS, else None.
    A window that is over, or starts later, does not matter for a pod that lives one session. A time that
    cannot be read counts as under way: refusing a host costs less than a dead pod."""
    machine = machine or {}
    start_raw, end_raw = machine.get("maintenanceStart"), machine.get("maintenanceEnd")
    if not start_raw and not end_raw:
        return None
    now = now or datetime.now(timezone.utc)
    start, end = to_time(start_raw), to_time(end_raw)
    if (end and end <= now) or (start and start > now + timedelta(hours=MAINT_HOURS)):
        return None

    def when(t, raw):
        return t.strftime("%d %b %Y %H:%M UTC") if t else str(raw)
    if start_raw:
        text = "maintenance {} {}".format("from" if start and start > now else "since", when(start, start_raw))
    else:
        text = "maintenance under way"
    if end_raw:
        text += ", until {}".format(when(end, end_raw))
    note = " ".join(str(machine.get("maintenanceNote") or "").split())
    if note:
        text += ' ("{}")'.format(note if len(note) <= 140 else note[:140] + "...")
    return text


def host_check(cfg, pod_id):
    """(machine, problem) for a pod just created. machine is None when GraphQL cannot be read, {} when no host
    is reported within HOST_WAIT seconds; problem is the maintenance sentence, or None."""
    deadline = time.time() + HOST_WAIT
    while True:
        machine = pod_machine(cfg, pod_id)
        if machine is None or machine:
            return machine, (maintenance_of(machine) if machine else None)
        if time.time() >= deadline:
            return {}, None
        time.sleep(3)


def account_money(cfg):
    """(credit left in USD, what the account spends now in USD per hour); (None, None) when unreadable."""
    me = (graphql(cfg, MONEY_QUERY) or {}).get("myself")
    if not isinstance(me, dict):
        return None, None

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    return num(me.get("clientBalance")), num(me.get("currentSpendPerHr"))


def say_credit(balance, spend, price, middle, tail=""):
    """The credit line `up` prints before its question, and the warning under 3 hours."""
    line = "   Your Runpod credit: {}, about {} hours {}{} per hour{}".format(
        fmt_money(balance), int(balance // price), middle, fmt_money(price), tail)
    if spend:
        line += "; your account already spends {} per hour".format(fmt_money(spend))
    say(line + ".")
    if balance < 3 * price:
        say("   That is under 3 hours: add credit in the Runpod console (Billing), or pick a cheaper card.")


def secrets_named(cfg):
    data = rp("GET", "/account/secrets?" + urllib.parse.urlencode({"name": HF_SECRET}), cfg)
    items = data if isinstance(data, list) else (data.get("secrets") or data.get("items") or [])
    return [s for s in items if isinstance(s, dict) and str(s.get("name", "")).lower() == HF_SECRET]


def secret_exists(cfg):
    """True when the account holds the Hugging Face secret; None when the key cannot list secrets."""
    try:
        return bool(secrets_named(cfg))
    except ApiError:
        return None


# ----------------------------------------------------------------------------- logs
def log_stream(cfg, pod_id, tail=200, since=None, source=None, idle=20, max_age=None):
    """Yield (event_id, source, line) from GET /pods/{id}/logs, a Server-Sent Events stream (an `id:` line, the
    event's time, and a `data:` JSON line per event). `tail` lines come first, or with `since` (RFC 3339) the
    stream resumes from that time. Stops after `idle` seconds without data, or `max_age` seconds in all cases.
    Yields (None, None, None) on keepalive lines, so the caller can do periodic work."""
    q = {"since": since} if since else {"tail": tail}
    if source:
        q["source"] = source
    opened = time.time()
    r = rp("GET", "/pods/{}/logs?{}".format(pod_id, urllib.parse.urlencode(q)), cfg, timeout=idle,
           headers={"Accept": "text/event-stream"}, stream=True)
    eid = None
    try:
        while not (max_age and time.time() - opened > max_age):
            try:
                raw = r.readline()
            except (socket.timeout, TimeoutError, OSError):
                return
            if not raw:
                return
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("id:"):
                eid = line[3:].strip()
            elif line.startswith("data:"):
                payload = line[5:].strip()
                try:
                    ev = json.loads(payload)
                except ValueError:
                    ev = {"line": payload}
                if isinstance(ev, dict):
                    yield eid, str(ev.get("source") or ""), str(ev.get("line") or "")
            else:
                yield None, None, None          # a blank or comment line: a keepalive
    finally:
        try:
            r.close()
        except Exception:
            pass


def pod_logs(cfg, pod_id, tail=400, seconds=10, source="container"):
    """(the last `tail` lines of one source, None) or (None, ApiError); the stream is left after `seconds`."""
    try:
        return [l for _, _, l in log_stream(cfg, pod_id, tail=tail, source=source, idle=3, max_age=seconds) if l], None
    except ApiError as e:
        return None, e


def resume_point(event_id, seconds=5):
    """An RFC 3339 time a few seconds before the given event id (itself a time): a reconnect overlaps the lines
    already seen instead of skipping those written in the same second."""
    t = parse_time(event_id or "")
    if not t:
        return None
    return (t - timedelta(seconds=seconds)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Runpod's system log narrates the image download one Docker layer at a time, many lines per layer.
LAYER_DONE = ("Pull complete", "Already exists")
LAYER_RE = re.compile(r"^([0-9a-f]{12})\s+(Pulling fs layer|Waiting|Downloading|Verifying Checksum|"
                      r"Download complete|Extracting|Pull complete|Already exists)\b")


class ImagePull:
    """The state of the image download, from the layer lines of the system log."""
    def __init__(self):
        self.layers, self.started = {}, None

    def feed(self, line):
        """True when the line is a layer line (and was counted)."""
        m = LAYER_RE.match(line.strip())
        if not m:
            return False
        self.layers[m.group(1)] = m.group(2)
        self.started = self.started or time.time()
        return True

    def counts(self):
        done = sum(1 for s in self.layers.values() if s in LAYER_DONE)
        extracting = sum(1 for s in self.layers.values() if s == "Extracting")
        return len(self.layers), done, extracting, len(self.layers) - done - extracting

    def summary(self):
        n, done, extracting, downloading = self.counts()
        elapsed = int(time.time() - (self.started or time.time()))
        return "image download: {} layers · {} done · {} extracting · {} downloading ({} min {:02d} s)".format(
            n, done, extracting, downloading, elapsed // 60, elapsed % 60)


def follow_logs(cfg, pod_id, minutes=25, pod=None, created=None):
    """Print the pod's log as it appears, until READY (True), FAILED, a dead pod or the time limit (False).

    [AINVFX] lines come from bootstrap.sh through two sources: the API stream, reopened every STREAM_MAX_AGE
    seconds a few seconds back (duplicates dropped), and every PROXY_POLL seconds the copy of the log that the
    pod serves through its own ComfyUI. [RUNPOD] lines are Runpod's system log (the image download, summarised
    every PULL_SUMMARY seconds; the container start). A heartbeat follows HEARTBEAT seconds of silence, and a
    warning when no container has started STALL_MINUTES after creation. An API error is a message, never a
    traceback: the pod exists and bills."""
    deadline = time.time() + minutes * 60
    seen, printed, last_id = set(), set(), None
    created = created or parse_time((pod or {}).get("createdAt") or "")
    pull = ImagePull()
    st = {"container": False, "failed": False, "stall_told": False, "stream_told": False,
          "status": pod_status(pod) if pod else "?", "last_output": time.time(), "last_check": time.time(),
          "last_poll": time.time(), "pull_shown": 0.0, "pull_done": False}

    def out(text):
        say("  " + text)
        st["last_output"] = time.time()

    def show(line, key):
        """An [AINVFX] line, once. True when it ends the wait: READY, or FAILED."""
        if key in seen or line in printed:
            return False
        seen.add(key)
        printed.add(line)
        st["container"] = True
        out(line[line.index("[AINVFX]"):])
        st["failed"] = "[AINVFX] FAILED" in line
        return st["failed"] or "READY" in line

    def done():
        if st["failed"]:
            say("\nThe pod reported FAILED (the line above): it cannot work on that machine, and it bills until "
                "it is terminated. Terminate it and create another, which runs on another machine:\n"
                "    python pod.py down    then    python pod.py up")
            return False
        return True

    def system(line):
        text = line.strip()
        if not text:
            return
        if pull.feed(text):
            pull_summary(False)
        elif text not in printed:
            printed.add(text)
            out("[RUNPOD] " + text[:200])

    def pull_summary(final):
        if not pull.layers or st["pull_done"]:
            return
        if not st["pull_shown"] and not final and time.time() - pull.started < 3:
            return                          # let the backlog of layer lines arrive before judging
        n, finished_layers, _, _ = pull.counts()
        finished = n and finished_layers == n
        if not (final or finished or time.time() - st["pull_shown"] >= PULL_SUMMARY):
            return
        if not st["pull_shown"] and finished:
            out("[RUNPOD] the image is already on the host ({} layers present): the container starts now".format(n))
            st["pull_shown"], st["pull_done"] = time.time(), True
            return
        if not st["pull_shown"]:
            out("[RUNPOD] the host is downloading the pod's image from Docker Hub (several minutes; a host "
                "that already has it starts the container within seconds)")
        st["pull_shown"] = time.time()
        out("[RUNPOD] " + pull.summary())
        st["pull_done"] = bool(finished)

    def poll_proxy():
        st["last_poll"] = time.time()
        return any(show(line, ("proxy", line)) for line in proxy_log(pod_id))

    def pod_gone():
        """Every STATUS_POLL seconds: True when the pod has ended; warns once when no container has started."""
        if time.time() - st["last_check"] < STATUS_POLL:
            return False
        st["last_check"] = time.time()
        try:
            current = get_pod(cfg, pod_id)
        except ApiError:
            return False
        st["status"] = pod_status(current)
        if st["status"] in FINAL:
            out("the pod is {}. Read its log in the console, then `python pod.py down` and `up` again.".format(st["status"]))
            return True
        if (not st["container"] and current.get("runtime") is None and created and not st["stall_told"]
                and (datetime.now(timezone.utc) - created).total_seconds() > STALL_MINUTES * 60):
            st["stall_told"] = True
            dc = pod_summary(current)[1]
            out("Warning: no container {} after creation (status {}, {}). The host is still downloading the image, or "
                "does not respond; the console (Pods > your pod) shows its log and any maintenance notice. "
                "The pod bills meanwhile. Usual answer:  python pod.py down <pod>  then  python pod.py up  again, "
                "usually in another data center.".format(fmt_since(created), st["status"],
                                                         dc if dc != "?" else "data center not reported"))
        return False

    def tick():
        """The periodic work between two lines. None to go on, else the result of the wait."""
        if pod_gone():
            return False
        pull_summary(False)
        if time.time() - st["last_output"] >= HEARTBEAT:
            out("[RUNPOD] waiting: pod {}, {}{} since creation".format(
                st["status"], "" if st["container"] else "no container yet, ", fmt_since(created)))
        return None

    while time.time() < deadline:
        try:
            for eid, source, line in log_stream(cfg, pod_id, tail=500, since=resume_point(last_id),
                                                idle=STREAM_IDLE, max_age=STREAM_MAX_AGE):
                if line and "[AINVFX]" in line:
                    if show(line, (eid, line)):
                        pull_summary(True)
                        return done()
                elif line and source == "system":
                    system(line)
                last_id = eid or last_id
                if time.time() - st["last_poll"] > PROXY_POLL and poll_proxy():
                    return done()
                result = tick()
                if result is not None:
                    return result
                if time.time() > deadline:
                    break
        except ApiError as e:
            if not st["stream_told"]:
                st["stream_told"] = True
                if e.code == 0 and e.timed_out:
                    out("[RUNPOD] the log stream did not answer ({}): the host may not be ready; retrying".format(e.detail))
                else:
                    out("(the log cannot be read through the API from here: {}. Follow it in the console, "
                        "Pods > your pod > Logs, or wait: the pod's own copy is read as well.)".format(e.detail))
            time.sleep(min(PROXY_POLL, 10))
        if poll_proxy():
            return done()
        result = tick()
        if result is not None:
            return result
    say("Still working after {} minutes: `python pod.py status` shows where it is.".format(minutes))
    return False


# ----------------------------------------------------------------------------- creating a pod
def create_pod(cfg, body, where):
    """POST /pods for one candidate. Returns the pod, or None to try the next candidate: 401, 402, 404 and 422
    stop, 403 and 400 move on, a 5xx is retried twice (a 429 is already retried by `request`)."""
    for attempt in range(3):
        try:
            return rp("POST", "/pods", cfg, body=body, timeout=120)
        except ApiError as e:
            if e.code in (401, 402, 404, 422):
                detail = e.detail if not e.errors else "{} {}".format(e.detail, json.dumps(e.errors)[:400])
                die("{}: {}{}".format(e.code, detail, e.hint_line()))
            if e.code >= 500 and attempt < 2:
                say("   {}: Runpod error {}, retrying".format(where, e.code))
                time.sleep(5)
                continue
            if e.code == 403:
                say("   {}: not accessible with this account (403), skipped".format(where))
            else:
                say("   {}: no machine ({}: {})".format(where, e.code, e.detail[:160].replace("\n", " ")))
            return None


def try_create(cfg, candidates, name, disk, env):
    """Create one pod from the candidates, in order: for a Secure offer, every data center with stock; then the
    next offer. A pod whose host has maintenance under way, or starting within MAINT_HOURS, is terminated at
    once and the next machine tried. Returns (pod, host, stray): pod None when nothing could be created; stray
    lists the refused pods that could not be terminated."""
    stray = []
    template = cfg.get("template_id") or TEMPLATE_ID   # image, start command and ports come from the template
    for n, offer in enumerate(candidates):
        if n:
            say("   Now trying: {}.".format(offer_line(offer)))
        for dc in (offer["dcs"] if offer["cloud"] == "SECURE" else [None]):
            body = {"name": name, "cloud": offer["cloud"], "disk": disk, "env": env, "templateId": template,
                    "startSsh": True, "startJupyter": True,
                    "gpu": {"id": offer["id"], "count": 1, "minCudaVersion": MIN_CUDA}}
            if dc:
                body["dataCenterIds"] = [dc]
            where = "{} {}".format(offer["cloud"], dc or "(host picked by Runpod)")
            pod = create_pod(cfg, body, where)
            if not (pod and pod.get("id")):
                continue
            say("   created on {}: pod {} ({})".format(where, pod["id"], offer["name"]))
            machine, problem = host_check(cfg, pod["id"])
            if problem:
                say("   REFUSED: its host has {}.".format(problem))
                try:
                    rp("DELETE", "/pods/" + pod["id"], cfg)
                    say("   pod {} terminated at once (a few seconds billed). Trying the next machine.".format(pod["id"]))
                except ApiError as e:
                    say("   pod {} COULD NOT BE TERMINATED ({}): run `python pod.py down {}` once this ends."
                        .format(pod["id"], e.detail[:100], pod["id"]))
                    stray.append(pod["id"])
                continue
            if machine is None:
                say("   host check skipped: the GraphQL API did not answer. The log below shows whether the host works.")
            elif not machine:
                say("   host check: no host reported after {} s. The log below shows whether it works.".format(HOST_WAIT))
            else:
                say("   host checked: no maintenance planned{}.".format(
                    " ({})".format(machine["dataCenterId"]) if machine.get("dataCenterId") else ""))
            return pod, (machine or {}), stray
    return None, None, stray


def stop_on_stray(stray):
    """A --retry wait never goes on while a refused pod still runs: it would bill next to the next pod."""
    if stray:
        die("pod {} could not be terminated, and it bills: `python pod.py down {}` terminates it. "
            "The wait stops here.".format(", ".join(stray), stray[0]))


def wait_for_stock(cfg, args, tag, wants, named, spec, region, country, max_price, make_name, disk, env, own_cap=None):
    """`up --retry`: read the catalog every RETRY_EVERY seconds until a candidate is free, then create it: one
    pod, never more. Returns (pod, host, name). Before each creation the record of `tag` is read again: if
    another `up` has created a pod under that name meanwhile, the wait stops. Ctrl+C exits with code 130."""
    if named:
        what = " or ".join(str(w.get("name") or w["id"]) for w in wants)
    else:
        what = "{}, or any GPU that fits the {} profile{}".format(
            wants[0].get("name") or wants[0]["id"], spec["label"],
            " at up to {} per hour".format(fmt_money(max_price)) if max_price is not None else "")
    say("\nWaiting on {} for {}. Every {} s, `up` reads the catalog and creates the first one free.".format(
        "Secure and Community Cloud" if args.community else "Secure Cloud", what, RETRY_EVERY))
    say("Ctrl+C stops the wait. No pod bills before one is created.")

    def reads(n):
        return "{} read{}".format(n, "" if n == 1 else "s")
    started = last_note = time.time()
    tries, creating, name = 0, False, None
    try:
        while True:
            time.sleep(RETRY_EVERY)
            tries += 1
            now = datetime.now().strftime("%H:%M:%S")
            try:
                catalogs = read_catalogs(cfg, args.community, fatal=False)
            except ApiError as e:
                if e.code in (401, 403):
                    die("the Runpod catalog could not be read ({}: {}).{}".format(e.code, e.detail[:200], e.hint_line()))
                if time.time() - last_note >= RETRY_NOTE:
                    say("   {}  the catalog could not be read ({}): still waiting".format(now, e.code or e.detail[:80]))
                    last_note = time.time()
                continue
            max_price = price_cap(catalogs.get("SECURE"), own_cap) or max_price   # the ceiling follows each read
            candidates = pick_candidates(catalogs, wants, named, spec, region, country, max_price)[3]
            if not candidates:
                if time.time() - last_note >= RETRY_NOTE:
                    say("   {}  still waiting: {} in {}, none free".format(
                        now, reads(tries), fmt_duration((time.time() - started) / 3600)))
                    last_note = time.time()
                continue
            first = candidates[0]
            say("   {}  {} free on {} Cloud ({}): creating it".format(now, first["name"], first["cloud"].title(), offer_where(first)))
            rec = (load_config().get("pods") or {}).get(tag)
            if rec:
                die("a pod was recorded as `{}` while this wait ran, by another command on this machine: {} ({}). "
                    "The wait stops here, so that two pods do not bill. `python pod.py list` shows your pods.".format(
                        tag, rec.get("name"), rec.get("id")))
            name = make_name()
            creating = True
            pod, host, stray = try_create(cfg, candidates, name, disk, env)
            creating = False
            if pod:
                say("   The wait took {} ({}).".format(fmt_duration((time.time() - started) / 3600), reads(tries)))
                return pod, host, name
            stop_on_stray(stray)
            say("   {}  taken in the meantime: still waiting".format(datetime.now().strftime("%H:%M:%S")))
            last_note = time.time()
    except KeyboardInterrupt:
        if creating:
            say("\nStopped during a creation request: `python pod.py list` shows whether pod {0} exists, and "
                "`python pod.py down {0}` terminates it.".format(name))
        else:
            say("\nStopped waiting after {}: this wait created no pod.".format(reads(tries)))
        sys.exit(130)


# ----------------------------------------------------------------------------- commands
def cmd_setup(args):
    cfg = load_config()
    say("ainvfx-runpod {} · setup".format(VERSION))
    key = args.key or os.environ.get("RUNPOD_API_KEY", "") or cfg.get("api_key", "")
    if not key:
        say("\n1. Your Runpod API key. Console > Account > Credentials > API Keys > Create API Key.")
        say("   Name: ainvfx-runpod (any name works; this one says what the key is for).")
        say("   Permission: Restricted. Then two lines appear:")
        say("     api.runpod.io/graphql  ->  Read / Write   (the API this script uses: pods, catalog, secrets, SSH keys)")
        say("     api.runpod.ai          ->  None           (Serverless endpoints, not used here)")
        say("   Paste it below (nothing shows while you type), then Enter.")
        key = getpass.getpass("   API key: ").strip()
    if not key:
        die("empty key")
    if key.startswith("hf_"):
        die("this is a Hugging Face token (it starts with hf_), not a Runpod API key. Run `python pod.py setup` "
            "again with the Runpod key; the token goes in after, with `python pod.py setup --hf-token`.")
    cfg["api_key"] = key
    say("   checking the key...")
    try:
        pods = list_pods(cfg)
    except ApiError as e:
        die("the key does not work: " + e.explain())
    say("   ok ({} pod(s) in the account right now)".format(len(pods)))

    guess_region, guess_country = local_place()
    region = args.region or cfg.get("region") or guess_region
    country = (args.country or cfg.get("country") or (guess_country if region == guess_region else "")).upper()
    cfg["region"], cfg["country"] = region, country
    say("\n2. Nearest data centers first: {}{} (from this computer's clock: {}).".format(
        REGION_NAMES.get(region, region), ", " + country + " first" if country else "", local_zone() or "UTC offset only"))
    say("   Runpod names them by country: CA-MTL-1, US-TX-3, EU-FR-1, EUR-IS-2... `up` tries yours first,")
    say("   then the rest of the region, then the other region. Change with `setup --region EU --country FR`.")
    cfg["template_id"] = args.template or cfg.get("template_id") or TEMPLATE_ID
    say("   template: {}".format(cfg["template_id"]))

    say("\n3. Hugging Face token (for the gated files of models.json: FLUX 3 Image Klein in the image profile, LTX in the video profile and its training recipes).")
    if args.hf_token:
        say("   The token is stored on Runpod as the secret '{}' and never on this machine. Pods created".format(HF_SECRET))
        say("   by `up` receive it as HF_TOKEN. A read token from https://huggingface.co/settings/tokens.")
        token = getpass.getpass("   Hugging Face token: ").strip()
        if token:
            store_hf_secret(cfg, token)
    else:
        found = secret_exists(cfg)
        cfg["hf_secret"] = bool(found)
        say("   secret '{}': {}. To store a token:  python pod.py setup --hf-token".format(
            HF_SECRET, "present" if found else "absent" if found is False else "unknown (the key cannot list secrets)"))

    say("\n4. SSH key (optional: for `pod.py ssh` and `pod.py tunnel`; everything else goes through the browser).")
    if shutil.which("ssh") and shutil.which("ssh-keygen"):
        register_ssh_key(cfg, args.yes)
    else:
        say("   no `ssh` on this machine: skipped. JupyterLab's terminal replaces it on the pod.")
    cfg.setdefault("pods", {})
    save_config(cfg)
    say("\nSaved in {} (readable by your account only).".format(CONFIG))
    say("Next:  python pod.py up image   (creates a pod for the image profile; README, \"Profiles\", lists the others)")


def store_hf_secret(cfg, token):
    """Create the Runpod secret holding the Hugging Face token, or rotate its value when it exists."""
    try:
        rp("POST", "/account/secrets", cfg,
           body={"name": HF_SECRET, "value": token, "description": "Hugging Face read token (ainvfx-runpod)"})
        say("   secret '{}' created".format(HF_SECRET))
        cfg["hf_secret"] = True
    except ApiError as e:
        if e.code != 409:
            say("   could not store the secret ({}): {}".format(e.code, e.hint() or e.detail))
            say("   Console > Account > Credentials > Secrets > name '{}', value: your token.".format(HF_SECRET))
            return
        try:                                  # 409: the name exists
            rp("PATCH", "/account/secrets/" + secrets_named(cfg)[0]["id"], cfg, body={"value": token})
            say("   secret '{}' updated".format(HF_SECRET))
            cfg["hf_secret"] = True
        except (ApiError, IndexError, KeyError) as e2:
            say("   could not update the secret: {}".format(e2))


def register_ssh_key(cfg, yes):
    """Create ~/.ssh/id_ed25519 if asked, and add its public half to the Runpod account."""
    keyfile = Path(cfg.get("ssh_key") or Path.home() / ".ssh" / "id_ed25519")
    pub = keyfile.with_name(keyfile.name + ".pub")
    if not keyfile.exists() and confirm("   No SSH key found. Create one now? [Y/n] ", yes):
        keyfile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(keyfile), "-q",
                        "-C", "ainvfx-runpod {}".format(getpass.getuser())])
    if not pub.exists():
        return
    pubkey = pub.read_text(encoding="utf-8").strip()
    try:
        keys = [k for k in (rp("GET", "/account/ssh-keys", cfg).get("keys") or []) if isinstance(k, str)]
        if not any(pubkey.split()[1] in k for k in keys if len(k.split()) > 1):
            rp("PUT", "/account/ssh-keys", cfg, body={"keys": keys + [pubkey]})   # PUT replaces the full set
            say("   public key registered on your Runpod account")
        else:
            say("   public key already registered")
        cfg["ssh_key"] = str(keyfile)
        if WINDOWS:
            restrict(keyfile)
    except ApiError as e:
        say("   could not register the key ({}): `pod.py ssh` will not work, the rest will. "
            "Console > Account > Credentials > SSH Public Keys.".format(e.code))


def cmd_up(args):
    cfg = load_config()
    env = load_settings()                     # settings.env, then settings.local.env
    for item in args.set or []:               # `--set KEY=VALUE`, for this pod only
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.startswith("AINVFX_") or not value:
            die("--set takes AINVFX_KEY=value (got \"{}\"). The keys are listed in settings.env.".format(item))
        env[key] = value
    if args.models_url:
        env["AINVFX_MODELS_URL"] = args.models_url.strip()
    repo = (env.get("AINVFX_REPO_RAW") or REPO_RAW).rstrip("/")   # where the pod takes its files, as bootstrap.sh does
    models_url = env.get("AINVFX_MODELS_URL") or repo + "/models.json"
    models = read_models(models_url)          # its profiles are the ones `up` accepts
    profiles = parse_profiles(args.profile, profile_names(models), models.get("not_in_all") or ())
    profile = "+".join(profiles)              # `image+3d`: the value AINVFX_PROFILE carries
    slug = profile.replace("+", "-")
    api_key(cfg)
    tag = "".join(c if c.isalnum() or c in "-_" else "-" for c in (args.name or "")).strip("-") or slug
    old = cfg.setdefault("pods", {}).get(tag)
    if old:
        try:
            st = pod_status(get_pod(cfg, old["id"]))
            if st not in FINAL and st != "?":
                say("A pod already exists as `{}`: {} ({}). Address: {}".format(tag, old.get("name"), st, pod_url(old["id"])))
                say("Use it, terminate it first (python pod.py down {}), or create another one with `up {} --name <name>`."
                    .format(tag, profile))
                return
        except ApiError as e:
            if e.code != 404:
                die(e.explain())
        remember_pod(cfg, tag, None)

    region = args.region or cfg.get("region") or local_place()[0]
    country = (cfg.get("country") or "").upper() if not args.region or args.region == cfg.get("region") else ""

    def make_name():                          # called at creation: after a --retry wait, the name has the creation's time
        return "ainvfx-{}-{}".format(slug, tag if tag != slug else datetime.now().strftime("%m%d-%H%M"))

    env["AINVFX_PROFILE"] = profile
    if cfg.get("hf_secret") or secret_exists(cfg):
        env["HF_TOKEN"] = HF_SECRET_REF       # the reference, never the token itself
    if not args.selftest:
        env["AINVFX_SELFTEST"] = "0"
    spec = profile_spec(profiles, models)    # before anything is spent
    nodes = profile_nodes(profiles, read_nodes(repo + "/custom_nodes.json"))
    disk = args.disk or spec["disk"]

    catalogs = read_catalogs(cfg, args.community)
    secure = catalogs.get("SECURE") or []
    own_cap = MAX_PRICE if args.max_price is None else args.max_price     # the person's own ceiling, or none
    max_price = price_cap(secure, own_cap)                                # else Runpod's price of the day
    named = bool(args.gpu)
    if named:                                 # `--gpu B200 --gpu B300`: those GPUs only, in that order
        wants = []
        for ref in args.gpu:
            g = find_gpu(secure + (catalogs.get("COMMUNITY") or []), ref)
            if all(g["id"] != w["id"] for w in wants):
                wants.append(g)
    else:
        wants = [next((g for g in secure if g["id"] == spec["gpu"]), {"id": spec["gpu"], "name": spec["gpu"]})]
    offers, fits, preferred, candidates = pick_candidates(catalogs, wants, named, spec, region, country, max_price)
    wname = " or ".join(str(w.get("name") or w["id"]) for w in wants)

    for want in wants:
        gpu_report(want, offers, region, args.community)
    if models_url != DEFAULT_MODELS_URL:
        say("   models list: {} (your own, not the course's)".format(models_url))
    course = read_env_file(SETTINGS)
    for key in sorted(k for k in env if k.startswith("AINVFX_") and course.get(k) != env[k]
                      and k not in ("AINVFX_PROFILE", "AINVFX_MODELS_URL", "AINVFX_SELFTEST")):
        say("   {}: {} (yours)".format(key, env[key]))

    profile_rule = "{} GB of VRAM or more, Blackwell or newer, not a 1g MIG slice, host on CUDA {} or newer".format(
        spec["vram"], MIN_CUDA)
    say("   profile {}: about {} GB of models, a {} GB container disk".format(profile, spec["gb"], disk))
    if nodes:
        say("   custom nodes of the profile: {}".format(" ".join(nodes)))
    named_ids = {w["id"] for w in wants} if named else set()
    shown = [o for o in fits if o["id"] not in named_ids]    # the GPUs that fit, beside any named with --gpu
    table = shown + alternatives(offers, named_ids | {o["id"] for o in shown})
    if named:                                 # the GPUs named on the command line, unless you choose another below
        if not candidates:
            say("   No {} in stock right now{}.".format(wname, " on Secure Cloud" if not args.community else ""))
            if shown:
                say('   To take one:  python pod.py up {} --gpu "{}"'.format(profile, shown[0]["name"]))
    elif preferred:
        say("   tried first: {}".format(preferred["dcs"][0]))
    else:
        say("   No {} is free on Secure Cloud. `up` never creates a pod where the catalog shows no stock:".format(wname))
        say("   Runpod would then pick any host, and twice that was a host being removed from the platform.")
        if candidates:
            say("   Replacement: {}.".format(offer_line(candidates[0])))
        elif fits:
            say('   To take one{}:  python pod.py up {} --gpu "{}"'.format(
                " above {} per hour".format(fmt_money(max_price)) if max_price is not None else "", profile, fits[0]["name"]))
        if not args.community:
            say("   Community Cloud is not considered: add --community to include it (cheaper; the host is"
                " picked by Runpod and can fail to start).")
    rows = table if table and not (named and candidates) else []   # the GPUs named are in stock: nothing else offered
    if rows:
        say("\nIn stock now for the {} profile ({}), cheapest first:".format(profile, profile_rule))
        show_offers(rows, len(shown), candidates[0] if candidates else None, spec, max_price)
    elif not candidates:
        say("\nIn stock now for the {} profile: none right now.".format(profile))

    balance, spend = account_money(cfg)
    created, host = None, None
    first = candidates[0] if candidates else None
    if first:
        if balance is not None:
            say_credit(balance, spend, first["price"], "of {} at ".format(first["name"]))
        if not args.yes:
            if len(candidates) > 1:
                say("   If it is taken in the meantime, `up` tries {}, up to {} per hour.".format(
                    "the next GPU named, in the order given" if len(wants) > 1 else "the next GPUs that fit, cheapest first",
                    fmt_money(max(o["price"] for o in candidates))))
            if args.retry:
                cap = retry_cap(wants, named, args.community, max_price)
                say("   With --retry: if none can be created now, `up` reads the catalog every {} s and creates the first "
                    "one free{}, without asking again.".format(RETRY_EVERY, ", at up to {} per hour".format(fmt_money(cap)) if cap else ""))
        pick = choose("   Create a {} at {} per hour, with a {} GB disk, billed from creation? [Y/n{}] ".format(
            first["name"], fmt_money(first["price"]), disk, ", or a number from the list" if rows else ""),
            rows, first, args.yes)
        if pick is None:
            say("Nothing created.")
            return
    elif args.retry:                          # nothing free: one question, to wait or to take a GPU of the table
        cap = retry_cap(wants, named, args.community, max_price)
        if balance is not None and cap:
            say_credit(balance, spend, cap, "at ", ", the highest price this wait accepts")
        pick = choose("   Wait, then create the first {} free ({}a {} GB disk, billed from creation)? [Y/n{}] ".format(
            wname if named else "GPU that fits", "up to {} per hour, ".format(fmt_money(cap)) if cap else "", disk,
            ", or a number from the list" if rows else ""), rows, "wait", args.yes)
        if pick is None:
            say("Nothing created.")
            return
        if pick == "wait":
            pick = None
    else:
        pick = choose("   Take one of these? [a number, or Enter for nothing] ", rows, None) if rows and not args.yes else None
        if pick is None:
            die("nothing created." if named else "nothing in stock fits the {} profile{}. Try again in a few minutes.".format(
                profile, " at {} per hour or less".format(fmt_money(max_price)) if max_price is not None else ""))
    if pick is not None and pick is not first:   # chosen by number: that GPU only, as --gpu would, waits included
        wants = [next((g for gpus in catalogs.values() for g in gpus if g["id"] == pick["id"]), pick)]
        named, wname, candidates = True, pick["name"], [pick]
        if balance is not None:
            say_credit(balance, spend, pick["price"], "of {} at ".format(pick["name"]))
    if pick is not None:
        name = make_name()
        created, host, stray = try_create(cfg, candidates, name, disk, env)
        if not created:
            if not args.retry:
                die("no pod could be created: the machines in stock were taken in the meantime, or under maintenance.\n"
                    "Try again in a minute: `python pod.py up {}` reads the stock again.".format(profile))
            stop_on_stray(stray)
            say("   None could be created now: waiting, as --retry asks.")
    if not created:
        created, host, name = wait_for_stock(cfg, args, tag, wants, named, spec, region, country, max_price, make_name,
                                             disk, env, own_cap)

    pod_id = created["id"]
    created_at = datetime.now(timezone.utc)
    rec = {"id": pod_id, "name": name, "profile": profile, "created": created_at.isoformat()}
    remember_pod(cfg, tag, rec)
    say("\nWaiting for the machine (PROVISIONING, STARTING, then RUNNING)...")
    pod = wait_running(cfg, pod_id, created, profile)
    gpu, dc, price = pod_summary(pod)
    if dc == "?" and host.get("dataCenterId"):
        dc = host["dataCenterId"]
    say("Pod {} · {} · {} · CUDA {} · {}".format(
        name, gpu, dc if dc != "?" else "data center not reported yet (the console shows it)",
        pod.get("cudaVersion") or "?", (fmt_money(price) + " per hour") if price else "price in the console"))
    say("ComfyUI address (ready once the log says COMFYUI UP): {}".format(pod_url(pod_id)))
    say("JupyterLab: {}  (the READY line gives the link with its token)".format(pod_url(pod_id, JUPYTER_PORT)))
    say("The pod bills from now on; `python pod.py down {}` terminates it at any time.\n".format(tag))
    try:
        ready = follow_logs(cfg, pod_id, minutes=args.wait, pod=pod, created=created_at)
    except KeyboardInterrupt:
        say("\nStopped following the log. The pod keeps running: `python pod.py logs {0}` to follow again, "
            "`python pod.py down {0}` to terminate.".format(tag))
        sys.exit(130)
    except ApiError as e:
        say("\nThe log could not be followed ({}). {}".format(e.detail, e.hint()))
        say("The pod keeps running: `python pod.py status {0}` shows it, `python pod.py down {0}` terminates it.".format(tag))
        sys.exit(1)
    say("\nWhen you are done:  python pod.py down {}".format(tag))
    if not ready:
        sys.exit(1)
    seen_ready(rec)
    ready_next(cfg, tag, profile)


def ready_next(cfg, tag, profile):
    """The Next line of a pod at READY: a pod that trains takes a dataset, any other opens ComfyUI."""
    pod = " " + tag if len(cfg.get("pods") or {}) > 1 else ""
    if profile == "all" or "train" in profile.split("+"):
        say("Next:  python pod.py push{} --dataset <name> <your folder>   (sends your images and clips to the pod, "
            "for training)".format(pod))
    else:
        say("Next:  python pod.py open{}   (opens ComfyUI in your browser)".format(pod))


def wait_running(cfg, pod_id, pod, profile):
    """The pod once RUNNING (15 minutes at most), with its data center and price when the API reports them."""
    def reread(p):
        try:
            return get_pod(cfg, pod_id)
        except ApiError:
            return p
    wait_until = time.time() + 15 * 60
    while time.time() < wait_until:
        pod = reread(pod)
        st = pod_status(pod)
        if st == "RUNNING":
            break
        if st in FINAL:
            die("the pod is {} before it ran. Read its log in the console, then `python pod.py down {}` and try again.".format(st, profile))
        time.sleep(8)
    for _ in range(4):                        # the data center and the price arrive a few seconds after RUNNING
        _, dc, price = pod_summary(pod)
        if dc != "?" and price:
            break
        time.sleep(5)
        pod = reread(pod)
    return pod


def cmd_logs(args):
    cfg = load_config()
    tag, rec = which_pod(cfg, args.profile)
    try:
        pod = get_pod(cfg, rec["id"])
    except ApiError:
        pod = None
    try:
        ready = follow_logs(cfg, rec["id"], minutes=args.wait, pod=pod, created=parse_time(rec.get("created") or ""))
    except KeyboardInterrupt:
        say("\nStopped following the log. The pod keeps running: `python pod.py down {}` terminates it.".format(tag))
        sys.exit(130)
    if ready:
        seen_ready(rec)
        ready_next(cfg, tag, rec.get("profile") or "")


def cmd_status(args):
    cfg = load_config()
    tag, rec = which_pod(cfg, args.profile)
    try:
        pod = get_pod(cfg, rec["id"])
    except ApiError as e:
        if e.code == 404:
            die("the pod no longer exists on Runpod (terminated from the console?). Run `up` for a new one.")
        die(e.explain())
    gpu, dc, _ = pod_summary(pod)
    st = pod_status(pod)
    say("`{}` · {} · {} · {} · CUDA {} · {}".format(tag, rec.get("name"), gpu, dc, pod.get("cudaVersion") or "?", st))
    spent = pod_spent(pod, rec)
    if spent:
        say("running for {} · about {} spent so far at {} per hour".format(fmt_duration(spent[0]), fmt_money(spent[1]), fmt_money(spent[2])))
        balance, _ = account_money(cfg)
        if balance is not None:
            say("credit left on Runpod: {}, about {} more hours of this pod".format(fmt_money(balance), int(balance // spent[2])))
    rt = pod.get("runtime") or {}
    if rt.get("gpus"):
        g = rt["gpus"][0]
        say("GPU in use: {}% · VRAM {}%".format(g.get("util", "?"), g.get("memoryUtil", "?")))
    elif st == "RUNNING" and pod.get("runtime") is None:
        say("container: not started yet (the host is downloading the image, or has a problem): Runpod's system log below says which")
    say("ComfyUI: {}  ({})".format(pod_url(rec["id"]), "answers" if comfy_alive(rec["id"]) else "not answering yet"))
    say("JupyterLab: {}".format(pod_url(rec["id"], JUPYTER_PORT)))
    kind, host, port, user = pod_ssh(pod)
    if kind:
        say("SSH ({}): ssh -p {} {}@{}".format(kind, port, user, host))
    lines = proxy_log(rec["id"])              # the pod's own copy is complete; the API stream is the fallback
    err = None
    if not lines:
        lines, err = pod_logs(cfg, rec["id"])
        lines = ainvfx_lines(lines or [])
    if not lines:
        say("log: nothing from the pod's script yet{}; open it in the console, Pods > your pod > Logs".format(
            " (the API said: {})".format(err.detail) if err is not None else ""))
        system, _ = pod_logs(cfg, rec["id"], tail=40, source="system")
        if system:
            pull = ImagePull()
            others = [l for l in system if not pull.feed(l)]
            if pull.layers:
                say("  [RUNPOD] " + pull.summary())
            for l in others[-5:]:
                say("  [RUNPOD] " + l.strip()[:200])
    for l in lines[-15:]:
        say("  " + l[l.index("[AINVFX]"):])


def cmd_open(args):
    _, rec = which_pod(load_config(), args.profile)
    url = pod_url(rec["id"])
    say(url)
    webbrowser.open(url)


def multipart(fields, filefield, path):
    boundary = "----ainvfx" + uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += ("--{}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n{}\r\n".format(boundary, k, v)).encode()
    body += ("--{}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\n"
             "Content-Type: application/octet-stream\r\n\r\n".format(boundary, filefield, path.name)).encode()
    body += path.read_bytes()
    body += ("\r\n--{}--\r\n".format(boundary)).encode()
    return bytes(body), "multipart/form-data; boundary=" + boundary


def cmd_push(args):
    if args.to:
        return push_to_models(args)
    if any(is_web(f) for f in args.files):
        if len(args.files) != 1:
            die("push takes local files, or one web address: one command for each")
        return push_url(args, args.files[0])
    if args.frames or args.into:
        die("--frames and --into go with a web address: python pod.py push https://... --into NAME")
    if args.dataset and not DATASET_NAME.fullmatch(args.dataset):
        name = args.files[0].rstrip("/\\") if len(args.files) == 1 else ""
        if Path(args.dataset).expanduser().exists() and DATASET_NAME.fullmatch(name):   # the two were swapped
            die("--dataset takes the dataset's name first, then your folder. The other way round:\n"
                "  python pod.py push --dataset {} {}".format(name, args.dataset))
        die("--dataset takes a folder name, the one the dataset has on the pod: letters, digits, _ . or - (got \"{}\"). "
            "Your folder comes after it: python pod.py push --dataset mysubject path/to/mysubject/".format(args.dataset))
    files = [Path(f).expanduser() for f in args.files]
    for f in files:
        if not f.exists():
            die("file not found: {}{}".format(f, ". With --dataset, the name comes first, then your folder: python pod.py "
                                              "push --dataset {} path/to/your/folder/".format(args.dataset)
                                              if args.dataset else ""))
        if f.is_dir() and not args.dataset:
            die("{} is a folder: ComfyUI's input takes files; a training dataset goes with --dataset NAME".format(f))
    _, rec = which_pod(load_config(), args.profile)   # after the files: a wrong path stops before any lookup
    if args.dataset:
        return push_dataset(rec, args.dataset, files)
    if not pod_answers(rec["id"]):
        die(pod_silent(rec))
    for f in files:
        body, ctype = multipart({"overwrite": "true", "type": "input"}, "image", f)
        send_tries("sending " + f.name, lambda: request("POST", pod_url(rec["id"]) + "/upload/image", data=body,
                                                          headers={"Content-Type": ctype}, timeout=600, raw=True),
                   again="Type the same command again.")
        say("  {}  ({:.1f} MB) -> input/".format(f.name, f.stat().st_size / 1e6))
    say("Done. The files are in the lists of the Load Image and Load Video nodes.")


def cmd_pull(args):
    _, rec = which_pod(load_config(), args.profile)
    n = pull(rec)
    say("{} file(s) new in {}".format(n, outputs_of(rec)))
    tensorboard_next([outputs_of(rec)])


def tensorboard_next(folders):
    """The Next line once a training run's files are here: TensorBoard on the outputs folder, and where the samples
    are. Before it, where each run's sample sheet is. Nothing when none of these pods' folders holds a run."""
    runs = sorted(d for f in folders for d in (f / "train").glob("*")
                  if d.is_dir() and any(x.name not in PREP_FILES for x in d.iterdir()))   # more than what prep downloads
    if not runs:
        return
    for run in runs:
        if (run / SHEET).is_file():
            say("The sample sheet of {}: {}".format(run.name, run / SHEET))

    def shown(p):
        try:
            p = p.relative_to(Path.cwd())
        except ValueError:
            pass
        return '"{}"'.format(p) if " " in str(p) else str(p)
    samples = runs[0] / "sample" if len(runs) == 1 else runs[0].parent / "<run>" / "sample"
    say("Next:  uvx tensorboard --logdir {}   (the loss curves, at http://localhost:6006; the samples are in {})".format(
        shown(OUTPUTS), shown(samples)))


# Pull reads two sources. (1) The whole output folder, walked through JupyterLab's contents API with the token
# of the READY line: it also finds files a node saves without reporting them (a trained LoRA) and files made
# before a ComfyUI restart. (2) ComfyUI's history, every key ("images", "3d"...), through /view: the fallback
# when JupyterLab is off. ComfyUI itself has no recursive listing of its output folder.
def history_files(history):
    """(subfolder, filename) of every output file ComfyUI's history reports, whatever the key; temp and input
    entries left out; each file once."""
    found = []

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("filename"), str) and v.get("type") in (None, "output"):
                found.append((v.get("subfolder") or "", v["filename"]))
                return
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    for entry in (history or {}).values():
        if isinstance(entry, dict):
            walk(entry.get("outputs") or {})
    return list(dict.fromkeys(found))


def jupyter_token(lines):
    """The JupyterLab token of the bootstrap's READY line (`.../lab?token=...`), or None."""
    for line in reversed(lines or []):
        m = re.search(r"/lab\?token=([^\s·]+)", line)
        if m:
            return m.group(1)
    return None


def safe_rel(rel):
    """A relative path inside the output folder, with / separators, or None for anything that could leave it."""
    parts = [x for x in (rel or "").replace("\\", "/").split("/") if x not in ("", ".")]
    if not parts or ".." in parts or rel.startswith("/") or ":" in parts[0]:
        return None
    return "/".join(parts)


def jupyter_tree(base, hdrs, root, unlisted=None):
    """[(relative path, size)] of every file under `root`, through JupyterLab's contents API (one folder per
    request), hidden names left out; None when `root` is not a folder there. A sub-folder that cannot be listed is
    named in `unlisted`, when that list is given: its files are not in the answer."""
    def listing(path):
        return request("GET", base + "/api/contents/" + urllib.parse.quote(path) + "?content=1", headers=hdrs, timeout=60)

    try:
        top = listing(root)
    except ApiError:
        return None
    if top.get("type") != "directory":
        return None
    files, todo = [], [top]
    while todo:
        for e in todo.pop().get("content") or []:
            name, path = e.get("name") or "", e.get("path") or ""
            if name.startswith(".") or name in SKIP_NAMES or not path.startswith(root + "/"):
                continue
            if e.get("type") == "directory":
                try:
                    todo.append(listing(path))
                except ApiError as err:
                    say("  could not list {} ({})".format(path[len(root) + 1:], err.code or err.detail[:60]))
                    if unlisted is not None:
                        unlisted.append(path[len(root) + 1:] + "/")
            elif e.get("type") in ("file", "notebook"):
                rel = safe_rel(path[len(root) + 1:])
                if rel:
                    files.append((rel, e.get("size")))
    return sorted(files)


def jupyter_files(pod_id, token, unlisted=None):
    """(root, [(relative path, size)]) for every file under the pod's output folder, through JupyterLab;
    (None, []) when JupyterLab does not answer or has no output folder."""
    base, hdrs = pod_url(pod_id, JUPYTER_PORT), {"Authorization": "token " + token}
    for root in OUTPUT_DIRS:
        files = jupyter_tree(base, hdrs, root, unlisted)
        if files is not None:
            return root, files
    return None, []


def clean_text(raw):
    """A caption or a config as the pod wants it: UTF-8 without the BOM that Notepad can add (it would stick to the
    trigger word) and with LF line ends (a CR breaks bash and TOML)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def dataset_plan(paths):
    """(local file, path inside the dataset folder) for every file to send: a folder's contents keep their
    subfolders, a file goes to the top; hidden files and system clutter stay behind."""
    plan = []
    for p in paths:
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(p)
                if f.is_file() and not any(x.startswith(".") or x in DATASET_SKIP for x in rel.parts):
                    plan.append((f, rel.as_posix()))
        elif not p.name.startswith(".") and p.name not in DATASET_SKIP:
            plan.append((p, p.name))
    seen = set()
    for _, rel in plan:
        if rel in seen:
            die("two files would go to {} in the dataset: send one of them".format(rel))
        seen.add(rel)
    return plan


def digest(raw):
    """A text file's fingerprint as the pod receives it (clean_text): the same with a BOM or CR line ends."""
    return hashlib.sha256(clean_text(raw)).hexdigest()


def jupyter_reach(rec, without=""):
    """((JupyterLab's address, headers with the token of the READY line), None), or (None, the message that says
    why): pod_silent for a pod that does not answer, or no token in its log (not READY yet, or no JupyterLab),
    followed by `without`. The address is asked up to TRIES times, SEND_RETRY seconds apart: a pod's proxy can fail
    for a moment."""
    pod_id, answered = rec["id"], False
    for attempt in range(TRIES):
        if attempt:
            time.sleep(SEND_RETRY)
        if comfy_alive(pod_id):
            answered = True
            token = jupyter_token(proxy_log(pod_id))
            if token:
                seen_ready(rec)
                return (pod_url(pod_id, JUPYTER_PORT), {"Authorization": "token " + token}), None
    if not answered:
        return None, pod_silent(rec)
    return None, "no JupyterLab token in the pod's log: the pod is not READY yet, or runs without JupyterLab.{}".format(
        " " + without if without else "")


def jupyter_link(rec):
    """(base address, headers) of the pod's JupyterLab, with the token of the READY line; None when it does not
    answer (jupyter_reach)."""
    return jupyter_reach(rec)[0]


def jupyter_read(base, hdrs, path):
    """The bytes of one file of the pod, through JupyterLab; None when the pod has no such file."""
    try:
        return request("GET", base + "/files/" + urllib.parse.quote(path), headers=hdrs, timeout=120, raw=True)
    except ApiError as e:
        if e.code == 404:
            return None
        raise


def write_if_changed(target, data):
    """Writes the bytes into the file, through a temporary file, unless it holds them already. True when written."""
    try:
        if target.read_bytes() == data:
            return False
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".ainvfx-tmp")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(target))
    return True


def pod_dataset_name(ref):
    """The dataset a `train` word names on the pod: NAME for NAME, NAME/images or /workspace/dataset/NAME/...; None
    for anything else."""
    parts = [x for x in ref.replace("\\", "/").split("/") if x not in ("", ".")]
    if ref.startswith("/"):
        root = [x for x in POD_DATASET.split("/") if x]
        if parts[:len(root)] != root:
            return None
        parts = parts[len(root):]
    return parts[0] if parts and DATASET_NAME.fullmatch(parts[0]) else None


def caption_refs(words):
    """The datasets that `train caption ...` names: its words that are neither options nor their values."""
    refs, value = [], False
    for w in words[1:]:
        if value:
            value = False
        elif w in ("--trigger", "--avoid", "--max-words"):
            value = True
        elif not w.startswith("-"):
            refs.append(w)
    return refs


def keep_record(rec):
    """Saves a pod's record into the configuration, under the name it has there."""
    cfg = load_config()
    for tag, known in (cfg.get("pods") or {}).items():
        if known.get("id") == rec.get("id"):
            remember_pod(cfg, tag, rec)
            return


def option_values(words, option):
    """The values given to an option among a command's words: `--dataset X` and `--dataset=X`."""
    return [b for a, b in zip(words, words[1:]) if a == option] + [w[len(option) + 1:] for w in words
                                                                   if w.startswith(option + "=")]


def dataset_names(refs):
    """The datasets of the pod that these words name, each once; a dataset config (.toml) names none."""
    names = []
    for ref in refs:
        name = None if ref.endswith(".toml") else pod_dataset_name(ref)
        if name and name not in names:
            names.append(name)
    return names


def dataset_top(base, hdrs, name):
    """A dataset's folder as the pod's JupyterLab names it (workspace/dataset/<n>, or dataset/<n>); None when the
    pod has no such folder. Any other failure is an ApiError: a folder that did not answer is not a folder missing."""
    for top in DATASET_DIRS:
        try:
            if request("GET", base + "/api/contents/" + urllib.parse.quote(top + "/" + name) + "?content=0", headers=hdrs,
                       timeout=60).get("type") == "directory":
                return top + "/" + name
        except ApiError as e:
            if e.code != 404:
                raise
    return None


def download_captions(cfg, tag, rec, refs):
    """After `train caption`: every caption (.txt) of each dataset named is downloaded into
    outputs/<pod name>/dataset/<n>/, with the pod's sub-folders: the one place to read and edit captions on this
    computer. The pod's record keeps each caption's fingerprint, which tells later the captions edited here
    (send_captions, pull)."""
    link = jupyter_link(rec)
    if not link:
        say("The pod's JupyterLab does not answer: the captions are on the pod, under /workspace/dataset. `python pod.py "
            "pull` downloads them into {} later.".format(outputs_of(rec) / "dataset"))
        return
    base, hdrs = link
    record = rec.setdefault("captions", {})
    for ref in refs:
        if ref.endswith(".toml"):
            say("{} is a dataset config: no caption downloaded for it (`python pod.py pull` downloads every caption of "
                "the pod).".format(ref))
    for name in dataset_names(refs):
        top = dataset_top(base, hdrs, name)
        files = jupyter_tree(base, hdrs, top) if top else None
        if files is None:
            say("No dataset folder {} on the pod: no caption downloaded.".format(name))
            continue
        copy, count = outputs_of(rec) / "dataset" / name, 0
        for rel, _ in files:
            if rel.lower().endswith(".txt"):
                data = jupyter_read(base, hdrs, top + "/" + rel)
                if data is not None:
                    write_if_changed(copy.joinpath(*rel.split("/")), data)
                    record[name + "/" + rel] = digest(data)
                    count += 1
        say("{} caption(s) downloaded into {}. Read each one before training, and edit it there: the caption model makes "
            "mistakes, and a wrong word is learned like the others. The next `python pod.py train` command sends your "
            "edits to the pod.".format(count, copy))
    remember_pod(cfg, tag, rec)


def send_captions(cfg, tag, rec, names):
    """Before `train caption`, `train prep` and a run: each caption of outputs/<pod name>/dataset/<n>/ edited on this
    computer since it was downloaded goes to the same place on the pod, cleaned (clean_text), and replaces the pod's.
    A caption not edited here is left alone, here and on the pod."""
    record = rec.setdefault("captions", {})
    edited = []
    for name in names:
        folder = outputs_of(rec) / "dataset" / name
        for f in sorted(folder.rglob("*.txt")) if folder.is_dir() else []:
            if f.name.startswith(".") or not f.is_file():
                continue
            try:
                mine = f.read_bytes()
            except OSError:
                continue
            rel = f.relative_to(folder).as_posix()
            if record.get(name + "/" + rel) != digest(mine):
                edited.append((name, rel, f, mine))
    if not edited:
        return
    link, why = jupyter_reach(rec)
    if not link:
        die("{} The {} caption(s) edited on this computer are not sent: nothing started.".format(why, len(edited)))
    base, hdrs = link
    tops, sent = {}, []

    def send_one(path, mine):
        """The caption goes when the pod's copy differs: True when sent."""
        theirs = jupyter_read(base, hdrs, path)
        if theirs is not None and digest(theirs) == digest(mine):
            return False
        jupyter_upload(base, hdrs, path, None, clean_text(mine))
        return True
    for name, rel, f, mine in edited:
        if name not in tops:
            tops[name] = send_tries("reading the folder of the dataset " + name, lambda: dataset_top(base, hdrs, name))
        if not tops[name]:
            continue                                      # no such dataset on the pod: the pod's train says so
        if send_tries("sending {}/{}".format(name, rel), lambda: send_one(tops[name] + "/" + rel, mine)):
            sent.append(f)
        record[name + "/" + rel] = digest(mine)
    if sent:
        say("{} caption(s) edited on this computer sent to the pod: {}{}".format(
            len(sent), ", ".join(x.name for x in sent[:6]), " and {} more".format(len(sent) - 6) if len(sent) > 6 else ""))
    remember_pod(cfg, tag, rec)


def send_tries(what, action, again="Type the same command again: it skips the files already sent."):
    """action() tried up to TRIES times, SEND_RETRY seconds apart, for one file sent to the pod (`what`: "sending
    still_19.jpg"): a pod's address can fail for a moment. A try that fails says so, with the reason and the number of
    the next try. After the last, the command stops with the reason, then `again`. Returns what action returns."""
    for attempt in range(1, TRIES + 1):
        try:
            return action()
        except ApiError as e:
            reason = e.detail[:200].rstrip(". ")
            if attempt == TRIES:
                die("{} failed {} times: {}. {}".format(what, TRIES, reason, again))
            say("  {} failed ({}): try {} of {}{}".format(what, reason, attempt + 1, TRIES,
                                                          " in {} s".format(SEND_RETRY) if SEND_RETRY else ""))
            time.sleep(SEND_RETRY)


def jupyter_upload(base, hdrs, path, local, data=None, progress=None):
    """One file through JupyterLab's contents API. A file that fits one request is written by one PUT, which Jupyter
    writes atomically; a larger one goes in chunks into <name>.part (chunk 1 starts it, -1 ends it), renamed over
    the target at the end: an interrupted upload never leaves a half file under the real name, and the trainers
    skip a .part file. Not a hidden name: JupyterLab refuses to create one. After each chunk, `progress` receives
    the bytes sent so far."""
    def put(target, chunk, number=None):
        model = {"type": "file", "format": "base64", "name": target.rsplit("/", 1)[-1], "path": target,
                 "content": base64.b64encode(chunk).decode("ascii")}
        if number is not None:
            model["chunk"] = number
        request("PUT", base + "/api/contents/" + urllib.parse.quote(target), body=model, headers=hdrs, timeout=600)

    size = len(data) if data is not None else local.stat().st_size
    if size <= UPLOAD_CHUNK:
        put(path, data if data is not None else local.read_bytes())
        return
    part = path + ".part"
    with (io.BytesIO(data) if data is not None else open(str(local), "rb")) as f:
        number = 1
        while True:
            chunk = f.read(UPLOAD_CHUNK)
            last = f.tell() >= size
            put(part, chunk, -1 if last else number)
            if progress:
                progress(f.tell())
            if last:
                break
            number += 1
    try:
        request("DELETE", base + "/api/contents/" + urllib.parse.quote(path), headers=hdrs, timeout=60)
    except ApiError as e:
        if e.code != 404:
            raise
    request("PATCH", base + "/api/contents/" + urllib.parse.quote(part), body={"path": path}, headers=hdrs, timeout=60)


def model_folder(name):
    """The folder of ComfyUI's models that `push --to NAME` writes into: one of ComfyUI's own (loras, vae,
    diffusion_models...), another name people give one of them (lora, unet, clip...), or a custom node's own folder;
    one subfolder at most (loras/ltx). Never a path that leaves models/."""
    parts = name.strip("/").split("/")
    if not 1 <= len(parts) <= 2 or not all(DATASET_NAME.fullmatch(p) for p in parts):
        die("--to takes a folder of ComfyUI's models, such as loras, vae or diffusion_models (got \"{}\")".format(name))
    parts[0] = FOLDER_ALIASES.get(parts[0].lower(), parts[0])
    if parts[0] == "custom_nodes":
        die("--to sends model files into ComfyUI's models; a custom node goes in with --set AINVFX_CUSTOM_NODES=<git URL>")
    if parts[0] not in MODEL_FOLDERS:
        say("{} is not one of ComfyUI's own model folders: a custom node may read it (its README says).".format(parts[0]))
    return "/".join(parts)


def push_to_models(args):
    """`push --to FOLDER` (or --lora): model files into ComfyUI's models/FOLDER, from this computer through the pod's
    JupyterLab, or one web address that the pod downloads itself."""
    if args.dataset or args.into or args.frames:
        die("--to sends model files: --dataset, --into and --frames go with the other pushes")
    folder = model_folder(args.to)
    if any(is_web(f) for f in args.files):
        if len(args.files) != 1:
            die("push takes local files, or one web address: one command for each")
        return push_url(args, args.files[0], folder)
    files = [Path(f).expanduser() for f in args.files]
    for f in files:
        if not f.exists():
            die("file not found: {}".format(f))
        if f.is_dir():
            die("{} is a folder: --to sends model files, each one named on the command line".format(f))
    _, rec = which_pod(load_config(), args.profile)
    return push_models(rec, folder, files)


def push_models(rec, folder, paths):
    """Model files into ComfyUI's models/<folder>/, through the pod's JupyterLab, in chunks renamed at the end; a
    file already there with the same size is skipped."""
    link, why = jupyter_reach(rec, "A model file from this computer is sent through JupyterLab; a web address does "
                                   "not need it.")
    if not link:
        die(why)
    base, hdrs = link
    try:      # JupyterLab's root is / on Runpod's current images, /workspace on older ones
        top = "workspace/ComfyUI" if request("GET", base + "/api/contents/workspace?content=0", headers=hdrs,
                                             timeout=30).get("type") == "directory" else "ComfyUI"
    except ApiError:
        top = "ComfyUI"
    dest = "{}/models/{}".format(top, folder)
    there = dict(jupyter_tree(base, hdrs, dest) or [])
    parts = dest.split("/")
    for i in range(1, len(parts) + 1):     # every level, as push --dataset does: a folder already there is kept
        folder_path = "/".join(parts[:i])
        send_tries("sending the folder " + folder_path, lambda: request(
            "PUT", base + "/api/contents/" + urllib.parse.quote(folder_path), body={"type": "directory"}, headers=hdrs,
            timeout=60))
    sent = kept = done = 0
    t0, total = time.time(), sum(f.stat().st_size for f in paths)
    todo = sum(f.stat().st_size for f in paths if there.get(f.name) != f.stat().st_size)
    noted = [t0]

    def progress(n):       # n: the bytes of this push sent so far; a line every UPLOAD_NOTE seconds while a file goes up
        now = time.time()
        if now - noted[0] >= UPLOAD_NOTE:
            rate = max(n / max(now - t0, 1e-9), 1e-9)
            say("   {:.0f} of {:.0f} MB · {:.1f} MB/s · about {} left".format(n / 1e6, todo / 1e6, rate / 1e6,
                                                                       fmt_duration((todo - n) / rate / 3600)))
            noted[0] = now

    for f in paths:
        size = f.stat().st_size
        if there.get(f.name) == size:
            kept += 1
            continue
        say("  {}  ({:.1f} MB) -> models/{}/".format(f.name, size / 1e6, folder))
        send_tries("sending " + f.name, lambda: jupyter_upload(base, hdrs, dest + "/" + f.name, f,
                                                               progress=lambda n, before=done: progress(before + n)))
        sent += 1
        done += size
    say("{} file(s) sent, {} unchanged, {:.1f} MB in {:.0f} s -> models/{}".format(sent, kept, total / 1e6,
                                                                              time.time() - t0, folder))
    say("Done. In ComfyUI, press R to refresh the model lists.")


def push_dataset(rec, name, paths):
    """Files and folders into /workspace/dataset/<name>/, through the pod's JupyterLab with the token of the READY
    line. Captions and configs go cleaned (clean_text); a file already there with the same size is skipped, except
    text files, which always go (an edited caption can keep its size)."""
    plan = dataset_plan(paths)
    if not plan:
        die("nothing to send: the folders hold no files (hidden ones stay behind)")
    link, why = jupyter_reach(rec, "A training dataset is sent through JupyterLab.")
    if not link:
        die(why)
    base, hdrs = link
    try:      # JupyterLab's root is / on Runpod's current images, /workspace on older ones
        top = "workspace/dataset" if request("GET", base + "/api/contents/workspace?content=0", headers=hdrs,
                                             timeout=30).get("type") == "directory" else "dataset"
    except ApiError:
        top = "dataset"
    dest = "{}/{}".format(top, name)
    there = dict(jupyter_tree(base, hdrs, dest) or [])
    folders = {top, dest}
    for _, rel in plan:
        parts = rel.split("/")[:-1]
        folders.update("/".join([dest] + parts[:i]) for i in range(1, len(parts) + 1))
    for d in sorted(folders, key=lambda x: x.count("/")):
        send_tries("sending the folder " + d, lambda: request("PUT", base + "/api/contents/" + urllib.parse.quote(d),
                                                              body={"type": "directory"}, headers=hdrs, timeout=60))
    total = sum(f.stat().st_size for f, _ in plan)
    sent = kept = done = 0
    t0 = last = time.time()
    for k, (local, rel) in enumerate(plan, 1):
        size = local.stat().st_size
        text = local.suffix.lower() in TEXT_SUFFIXES
        if not text and there.get(rel) == size:
            kept += 1
        else:
            send_tries("sending " + rel, lambda: jupyter_upload(base, hdrs, dest + "/" + rel, local,
                                                               clean_text(local.read_bytes()) if text else None))
            sent += 1
        done += size
        if time.time() - last >= 5:
            last = time.time()
            say("   {}/{} files · {:.0f} of {:.0f} MB".format(k, len(plan), done / 1e6, total / 1e6))
    say("{} file(s) sent, {} unchanged, {:.1f} MB in {:.0f} s -> /workspace/dataset/{}".format(
        sent, kept, total / 1e6, time.time() - t0, name))
    media = [rel for _, rel in plan if rel.lower().endswith(DATASET_IMAGES + DATASET_VIDEOS)]
    captions = {rel.rsplit(".", 1)[0] for _, rel in plan if rel.lower().endswith(".txt")}
    if not media or any(rel.rsplit(".", 1)[0] not in captions for rel in media):
        say("Next:  python pod.py train caption {} --trigger <word>   (writes a caption beside each image and clip that "
            "has none)".format(name))
    else:
        say("Next:  python pod.py train prep <recipe> <run> --dataset {}   (each image and clip has its caption: this "
            "checks the dataset and shows the run's two files)".format(name))

# --------------------------------------------------------------------------- push from a web address
# `push URL` makes the pod download by itself: nothing passes through the user's connection. pod.py starts a kernel in
# the pod's JupyterLab (its REST API), sends it one piece of Python over the kernel's WebSocket, prints what it prints,
# then removes the kernel. The Python sent is the source of the functions below (inspect.getsource): they are tested
# here and run there. The WebSocket client is the small part of RFC 6455 that a kernel needs: text frames, ping, close.
def index_links(page_url, html):
    """(name, url) of each file that a folder page lists, in page order, each once: the links that point one level
    under the page itself. Links to the parent folder, to subfolders, to sort orders (?C=N) and to other sites are
    left out. Reads the index pages that web servers write themselves (Apache, nginx)."""
    if not page_url.endswith("/"):
        page_url += "/"
    base = urllib.parse.urlsplit(page_url)
    seen, out = set(), []
    for href in re.findall(r"""href\s*=\s*["']([^"'#]+)["']""", html, re.I):
        u = urllib.parse.urlsplit(urllib.parse.urljoin(page_url, href.strip()))
        if u.scheme not in ("http", "https") or u.netloc != base.netloc or u.query or not u.path.startswith(base.path):
            continue
        rest = u.path[len(base.path):]
        name = urllib.parse.unquote(rest)
        if not rest or "/" in rest or name.startswith(".") or name in seen:
            continue
        seen.add(name)
        out.append((name, urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, "", ""))))
    return out


def frame_split(name):
    """(prefix, number, digits, tail) around the last run of digits before the extension, or None when the name has
    no number: `shot_00480.exr` gives ('shot_', 480, 5, '.exr')."""
    stem, dot, ext = name.rpartition(".")
    if not stem:                                   # no extension, or a name that starts with a dot
        stem, dot, ext = name, "", ""
    m = re.match(r"^(.*?)(\d+)(\D*)$", stem)
    if not m:
        return None
    return m.group(1), int(m.group(2)), len(m.group(2)), m.group(3) + dot + ext


def frames_in_range(names, first, last):
    """The files of a frame range: (names, pattern, lowest, highest). The sequence is the largest set of names that
    differ only by their last number; `pattern` shows it with # for the digits (None when no two names form a
    sequence); `names` are its files numbered first..last, in order; lowest and highest are the numbers it holds."""
    groups = {}
    for n in names:
        sp = frame_split(n)
        if sp:
            groups.setdefault((sp[0], sp[3]), []).append((sp[1], sp[2], n))
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        return [], None, 0, 0
    (prefix, tail), seq = max(groups.items(), key=lambda kv: len(kv[1]))
    seq.sort()
    pattern = prefix + "#" * min(d for _, d, _ in seq) + tail
    return [n for num, _, n in seq if first <= num <= last], pattern, seq[0][0], seq[-1][0]


def hf_host(url):
    """Runs on the pod as well. True when the address is Hugging Face's own site, the only one that receives the
    pod's HF_TOKEN; its storage hosts (cas-bridge.xethub.hf.co, cdn-lfs.hf.co) take signed links instead."""
    return (urllib.parse.urlsplit(url).hostname or "").lower() in ("huggingface.co", "www.huggingface.co", "hf.co")


class HfRedirect(urllib.request.HTTPRedirectHandler):
    """Runs on the pod as well. Follows a redirect, and drops the token when it leaves Hugging Face's own site, as
    curl does: a download then moves to a storage host with a signed link, which a second credential can break."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = urllib.request.HTTPRedirectHandler.redirect_request(self, req, fp, code, msg, headers, newurl)
        if new is not None and not hf_host(newurl):
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def open_url(u, timeout=120):
    """Runs on the pod as well. Opens u; an address on Hugging Face's own site gets the pod's HF_TOKEN, so a gated
    file whose licence the account accepted comes down. A token Runpod left unresolved ({{ ... }}) is ignored."""
    hdrs = {"User-Agent": "Mozilla/5.0 (compatible; ainvfx-runpod)"}
    token = os.environ.get("HF_TOKEN", "")
    if token and "{{" not in token and hf_host(u):
        hdrs["Authorization"] = "Bearer " + token
    return urllib.request.build_opener(HfRedirect).open(urllib.request.Request(u, headers=hdrs), timeout=timeout)


def remote_push(url, base, into, frames):
    """Runs on the pod. Downloads `url` under `base`: one file, or every file a folder page lists (into base/<into>,
    by default the folder's own name), or with `frames` (first, last) the frames of that range. Eight downloads at a
    time, each through a .part file; a file already there with the same size is skipped. Prints progress, then one
    line that pod.py reads: AINVFX_PUSH_DONE {json} or AINVFX_PUSH_ERROR message."""
    import concurrent.futures
    import threading

    def fail(msg):
        print("AINVFX_PUSH_ERROR " + msg, flush=True)

    def get(u, timeout=120):
        return open_url(u, timeout)
    url = direct_url(url)
    try:
        r = get(url)
    except Exception as e:
        return fail("the pod cannot open {} ({})".format(url, e))
    with r:
        final = r.geturl()
        if (r.headers.get("Content-Type") or "").lower().startswith("text/html"):
            files = index_links(final, r.read(16 << 20).decode("utf-8", "replace"))
            if not files:
                return fail("this page lists no file. Give the address of a file, or of a folder page that lists its files.")
            if frames:
                names, pattern, lo, hi = frames_in_range([n for n, _ in files], frames[0], frames[1])
                if pattern is None:
                    return fail("the {} files of this folder carry no frame numbers that form a sequence, so --frames "
                                "cannot pick a range. To send the whole folder, run the command again without --frames."
                                .format(len(files)))
                if not names:
                    return fail("no frame from {} to {} in this folder: {} runs from {} to {}."
                                .format(frames[0], frames[1], pattern, lo, hi))
                keep = set(names)
                files = [(n, u) for n, u in files if n in keep]
                print("   {}: frames {} to {}, {} files".format(pattern, frames[0], frames[1], len(files)), flush=True)
            folder = into or urllib.parse.unquote(urllib.parse.urlsplit(final).path.rstrip("/").rsplit("/", 1)[-1]) or "download"
            dest = os.path.join(base, folder)
        else:
            if frames:
                return fail("--frames picks frames in a folder, and this address is one file. Give the folder's address.")
            m = re.search(r'filename="?([^";]+)', r.headers.get("Content-Disposition") or "")
            name = m.group(1) if m else urllib.parse.unquote(urllib.parse.urlsplit(final).path.rsplit("/", 1)[-1])
            files = [(os.path.basename(name.strip()) or "download", url)]
            dest = os.path.join(base, into) if into else base
    os.makedirs(dest, exist_ok=True)
    lock, count = threading.Lock(), {"bytes": 0, "done": 0, "kept": 0}

    def fetch(item):
        name, u = item
        path = os.path.join(dest, name)
        with get(u, 600) as resp:
            size = int(resp.headers.get("Content-Length") or -1)
            if size >= 0 and os.path.isfile(path) and os.path.getsize(path) == size:
                with lock:
                    count["kept"] += 1
                    count["done"] += 1
                return
            with open(path + ".part", "wb") as f:
                for chunk in iter(lambda: resp.read(1 << 20), b""):
                    f.write(chunk)
                    with lock:
                        count["bytes"] += len(chunk)
        os.replace(path + ".part", path)
        with lock:
            count["done"] += 1
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(fetch, item) for item in files]
        while concurrent.futures.wait(jobs, timeout=3)[1]:
            print("   {}/{} files · {:.0f} MB".format(count["done"], len(files), count["bytes"] / 1e6), flush=True)
    failed = ["{} ({})".format(item[0], job.exception()) for item, job in zip(files, jobs) if job.exception() is not None]
    if failed:
        return fail("{} of {} files did not arrive; the first: {}. Run the command again: it skips the files already there."
                    .format(len(failed), len(files), failed[0][:200]))
    print("AINVFX_PUSH_DONE " + json.dumps({"files": len(files), "kept": count["kept"], "bytes": count["bytes"],
                                            "seconds": round(time.time() - t0, 1), "dest": dest}), flush=True)


def remote_code(url, base, into, frames):
    """The Python that the pod runs for `push URL`: the functions above, then the call."""
    parts = ["import json\nimport os\nimport re\nimport time\nimport urllib.parse\nimport urllib.request"]
    parts += [inspect.getsource(f) for f in (direct_url, index_links, frame_split, frames_in_range, hf_host, HfRedirect,
                                             open_url, remote_push)]
    parts.append("remote_push({!r}, {!r}, {!r}, {!r})".format(url, base, into, frames))
    return "\n\n".join(parts) + "\n"


def ws_connect(url, headers, timeout=120):
    """Open a WebSocket (ws:// or wss://) and return its socket, the handshake done."""
    u = urllib.parse.urlsplit(url)
    secure = u.scheme == "wss"
    sock = socket.create_connection((u.hostname, u.port or (443 if secure else 80)), timeout=timeout)
    if secure:
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
    lines = ["GET {} HTTP/1.1".format(u.path + ("?" + u.query if u.query else "")), "Host: " + u.netloc,
             "Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13",
             "Sec-WebSocket-Key: " + base64.b64encode(os.urandom(16)).decode("ascii")]
    lines += ["{}: {}".format(k, v) for k, v in headers.items()]
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    head = b""
    while not head.endswith(b"\r\n\r\n"):      # one byte at a time: the frames that follow stay in the socket
        byte = sock.recv(1)
        if not byte or len(head) > 65536:
            break
        head += byte
    status = head.split(b"\r\n", 1)[0].decode("latin-1")
    if " 101" not in status:
        sock.close()
        raise ApiError(0, "the WebSocket was refused: " + (status or "no answer"), url)
    return sock


def ws_send(sock, text, opcode=0x1):
    """One masked frame, as a client must send it."""
    data = text.encode("utf-8") if isinstance(text, str) else text
    n = len(data)
    head = bytes([0x80 | opcode]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n)
                                     if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
    mask = os.urandom(4)
    sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))


def ws_messages(sock):
    """Each text message of the socket, whole. Answers a ping, stops when the other side closes."""
    def need(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the connection closed")
            buf += chunk
        return buf
    parts = []
    while True:
        b0, b1 = need(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", need(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", need(8))[0]
        mask = need(4) if b1 & 0x80 else None
        data = need(n)
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        opcode = b0 & 0x0F
        if opcode == 0x8:
            return
        if opcode == 0x9:
            ws_send(sock, data, 0xA)
        elif opcode in (0x0, 0x1, 0x2):
            parts.append(data)
            if b0 & 0x80:
                yield b"".join(parts).decode("utf-8", "replace")
                parts = []


class LinkBroken(ApiError):
    """The link to the pod's JupyterLab broke; `started` says whether the code had been sent to the kernel."""
    started = False


def kernel_run(rec, code, on_line, on_text=None, keep_running=False):
    """Run `code` in a new Python kernel of the pod's JupyterLab; each line it prints goes to on_line, or, with
    on_text, each piece of text as it comes. The kernel is removed at the end, also on Ctrl+C, which stops what it
    was doing. With keep_running, a link that breaks before the code ends leaves the kernel on the pod, so the code
    goes on there, as a command does in JupyterLab's terminal when its browser tab closes."""
    link, why = jupyter_reach(rec, "This command goes through JupyterLab.")
    if not link:
        die(why)
    base, hdrs = link
    kernel = request("POST", base + "/api/kernels", body={}, headers=hdrs, timeout=60).get("id")
    if not kernel:
        die("JupyterLab did not start a kernel on the pod. Try again in a minute.")
    sock, msg_id, sent, ended, interrupted = None, uuid.uuid4().hex, False, False, False
    try:
        sock = ws_connect(re.sub(r"^http", "ws", base) + "/api/kernels/{}/channels".format(kernel),
                          dict(hdrs, **{"User-Agent": "ainvfx-runpod/" + VERSION}))
        ws_send(sock, json.dumps({
            "header": {"msg_id": msg_id, "msg_type": "execute_request", "username": "ainvfx", "session": uuid.uuid4().hex,
                       "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                        "allow_stdin": False, "stop_on_error": True}}))
        sent = True
        pending = ""
        for text in ws_messages(sock):
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                continue
            kind, content = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type"), msg.get("content") or {}
            if kind == "stream" and on_text:
                on_text(content.get("text", ""))
            elif kind == "stream":
                pending += content.get("text", "")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    on_line(line)
            elif kind == "error":
                ended = True
                raise ApiError(0, "the pod's Python stopped: {}: {}".format(content.get("ename"), content.get("evalue")), base)
            elif kind == "status" and content.get("execution_state") == "idle":
                ended = True
                break
        if pending:
            on_line(pending)
    except KeyboardInterrupt:
        interrupted = True
        raise
    except (OSError, ConnectionError) as e:
        broken = LinkBroken(0, "the connection to the pod was lost ({}). Run the command again: it skips the files already "
                               "there.".format(plain_failure(e)), base)
        broken.started = sent
        raise broken
    finally:
        if sock is not None:
            sock.close()
        if ended or interrupted or not (keep_running and sent):
            try:
                request("DELETE", base + "/api/kernels/" + kernel, headers=hdrs, timeout=30)
            except ApiError:
                pass


def push_url(args, url, models=None):
    """`push URL`: the pod downloads one file, a folder page's files, or a frame range of them, into ComfyUI's input
    folder (or /workspace/dataset/NAME with --dataset, or ComfyUI's models/FOLDER with --to)."""
    url = hf_url(url)
    frames = None
    if args.frames:
        m = re.fullmatch(r"(\d+)-(\d+)", args.frames)
        if not m or int(m.group(1)) > int(m.group(2)):
            die("--frames takes a first and a last frame number, such as 480-600 (got \"{}\")".format(args.frames))
        frames = (int(m.group(1)), int(m.group(2)))
    if args.into and args.dataset:
        die("--into names a folder of ComfyUI's input; with --dataset, the dataset's name is the folder")
    for opt, name in ((" --into", args.into), ("--dataset", args.dataset)):
        if name and not DATASET_NAME.fullmatch(name):
            die("{} takes a folder name: letters, digits, _ . or - (got \"{}\")".format(opt.strip(), name))
    _, rec = which_pod(load_config(), args.profile)
    if models:
        base, into = POD_MODELS, models
    else:
        base, into = (POD_DATASET, args.dataset) if args.dataset else (POD_INPUT, args.into)
    say("The pod downloads {}".format(url))
    got = {}

    def on_line(line):
        if line.startswith("AINVFX_PUSH_DONE "):
            got.update(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("AINVFX_PUSH_ERROR "):
            got["error"] = line.split(" ", 1)[1]
        elif line.strip():
            say(line.rstrip())
    kernel_run(rec, remote_code(url, base, into, frames), on_line)
    if got.get("error"):
        die(got["error"])
    if "files" not in got:
        die("the pod did not say how the download ended. Run the command again: it skips the files already there.")
    say("{} file(s) downloaded, {} unchanged, {:.1f} MB in {:.0f} s -> {}".format(
        got["files"] - got["kept"], got["kept"], got["bytes"] / 1e6, got["seconds"], got["dest"]))
    if args.dataset:
        say("Next:  python pod.py train caption {} --trigger <word>   (README: Training a LoRA)".format(args.dataset))
    elif models:
        say("Done. In ComfyUI, press R to refresh the model lists.")
    else:
        say("Done. In ComfyUI, press R to refresh the lists of the loading nodes.")


def fetch_to(url, target, headers=None, timeout=600):
    """Download url into target through a .part file, so an interrupted download never leaves a half file.
    Returns the size in bytes. What fails on this computer (a full disk, a file that another program holds open) is
    an ApiError as what fails on the network is: the failure of one file, which its caller can skip."""
    part = target.with_name(target.name + ".part")
    hdrs = {"Accept": "*/*"}
    hdrs.update(headers or {})
    r = request("GET", url, headers=hdrs, timeout=timeout, stream=True)
    size = 0
    try:
        with r:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(part, "wb") as f:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    f.write(chunk)
                    size += len(chunk)
        os.replace(str(part), str(target))
    except (socket.timeout, TimeoutError, OSError, http.client.HTTPException) as e:
        try:
            part.unlink()
        except OSError:
            pass
        raise ApiError(0, plain_failure(e), url)
    return size


def pull(rec, report=None):
    """Every file of the pod's output folder not here yet, into outputs/<pod name>/, subfolders kept. Returns
    the number of files downloaded. A file that is not downloaded is skipped: the next pull takes it. With `report`, a
    dict, the pull also says what it could not bring: `failed`, the files skipped and the folders not listed;
    `answered`, whether the pod's ComfyUI answered; `listed`, whether JupyterLab gave the output folder, the only
    way to the files of a training run."""
    pod_id, dest = rec["id"], outputs_of(rec)
    comfy = comfy_alive(pod_id)
    prepared = rec.get("prepared") or {}

    def edited_here(rel):
        """A file of a prepared run changed on this computer since `train prep`: kept, for the run to send."""
        parts = rel.split("/")
        known = (prepared.get(parts[1]) or {}).get(parts[2]) if len(parts) == 3 and parts[0] == "train" else None
        try:
            return bool(known) and digest(dest.joinpath(*parts).read_bytes()) != known
        except OSError:
            return False
    token = jupyter_token(proxy_log(pod_id)) if comfy else None
    count, listed, root, failed = 0, set(), None, []
    if report is not None:
        report.update(failed=failed, answered=comfy, listed=False)

    def get(rel, url, size=None, headers=None):
        nonlocal count
        if edited_here(rel):
            return
        target = dest.joinpath(*rel.split("/"))
        again = rel.rsplit("/", 1)[-1] == SHEET              # made again under its name: read again at each pull
        if target.exists() and not again and (size is None or target.stat().st_size == size):
            return
        try:
            if again:
                data = request("GET", url, headers=dict({"Accept": "*/*"}, **(headers or {})), timeout=600, raw=True)
                if not write_if_changed(target, data):
                    return
                n = len(data)
                if report is not None:
                    report.setdefault("sheets", []).append(target)
            else:
                n = fetch_to(url, target, headers=headers)
        except (ApiError, OSError) as e:
            say("  skipped {} ({})".format(rel, getattr(e, "code", 0) or getattr(e, "detail", str(e))[:100]))
            failed.append(rel)
            return
        count += 1
        say("  {}  ({:.1f} MB)".format(target.relative_to(OUTPUTS), n / 1e6))

    if token:
        root, files = jupyter_files(pod_id, token, failed)
        if report is not None:
            report["listed"] = root is not None
        for rel, size in files:
            listed.add(rel)
            get(rel, pod_url(pod_id, JUPYTER_PORT) + "/files/" + urllib.parse.quote(root + "/" + rel), size,
                {"Authorization": "token " + token})
        record = rec.setdefault("captions", {})
        before = dict(record)
        count += pull_dataset_texts(pod_url(pod_id, JUPYTER_PORT), {"Authorization": "token " + token}, dest, failed, record)
        if record != before:
            keep_record(rec)
    if not comfy:
        say("ComfyUI does not answer on the pod: nothing to download through it.")
        return count
    try:
        history = request("GET", pod_url(pod_id) + "/history", timeout=60)
    except ApiError as e:
        say("could not read the history: {}".format(e))
        history = None
    for sub, name in history_files(history):
        rel = safe_rel((sub + "/" + name) if sub else name)
        if rel and rel not in listed:
            q = urllib.parse.urlencode({"filename": name, "subfolder": sub, "type": "output"})
            get(rel, pod_url(pod_id) + "/view?" + q)
    if not root:
        say("JupyterLab did not answer: only the files in ComfyUI's history were downloaded. A file saved before a "
            "ComfyUI restart, or by a node that reports nothing, stays on the pod: download it from JupyterLab's file "
            "browser.")
    return count


def pull_dataset_texts(base, hdrs, dest, failed, record):
    """The text files of the pod's datasets (captions and dataset configs, never media) into <dest>/dataset/, with the
    pod's sub-folders. A file edited on this computer since its download stays as it is here (`record` holds the
    fingerprints of what was downloaded); any other is read again at every pull, so a caption edited on the pod is
    downloaded even when its size did not change. Returns how many are new or changed here."""
    top, texts, count = None, None, 0
    for top in DATASET_DIRS:
        texts = jupyter_tree(base, hdrs, top, failed)
        if texts is not None:
            break
    for rel, _ in texts or []:
        if not rel.lower().endswith(TEXT_SUFFIXES):
            continue
        target = dest.joinpath("dataset", *rel.split("/"))
        try:
            if digest(target.read_bytes()) != record.get(rel):
                continue                                  # edited here, or not downloaded by pod.py: this copy stays
        except OSError:
            pass                                          # not on this computer yet
        try:
            data = jupyter_read(base, hdrs, top + "/" + rel)
        except ApiError as e:
            say("  skipped dataset/{} ({})".format(rel, e.code or e.detail[:100]))
            failed.append("dataset/" + rel)
            continue
        if data is not None:
            record[rel] = digest(data)
            if write_if_changed(target, data):
                count += 1
                say("  {}  ({:.1f} MB)".format(target.relative_to(OUTPUTS), len(data) / 1e6))
    return count


def read_run(pod_id):
    """The record train.py keeps of its run, read through the pod's own ComfyUI: {} when the pod holds none.
    ApiError when ComfyUI does not answer, or answers something else than a record."""
    url = pod_url(pod_id) + RUN_VIEW
    try:
        data = request("GET", url, timeout=10, raw=True)
    except ApiError as e:
        if e.code == 404 and comfy_alive(pod_id):         # ComfyUI answers and has no such file: no run on this pod
            return {}
        raise
    try:
        run = json.loads(data.decode("utf-8", "replace"))
    except ValueError:
        run = None
    if not isinstance(run, dict):
        raise ApiError(0, "not the record of a run", url)
    return run


def run_in_progress(run, still):
    """True while a run's record says the run is in progress. `still` is how long the record has not changed, in
    seconds: train.py marks the record of a run in progress every 30 seconds (`beat`), so a record that stands still
    for RUN_STALE seconds is of a run that died without a word (a pod restart). A record without that mark, written
    by train.py before 1.6.1, is believed."""
    return run.get("state") in RUN_ACTIVE and not ("beat" in run and still > RUN_STALE)


def run_label(run):
    """A run's name from its record, with its stage when the run has several: "mychar_v1, stage 2 of 3"."""
    stages = run.get("stages") or [{}]
    i = min(int(run.get("stage") or 0), len(stages) - 1)
    name = str(stages[i].get("name") or "?")
    return name if len(stages) == 1 else "{}, stage {} of {}".format(name, i + 1, len(stages))


def wait_for_run(cfg, rec, pull_every=None):
    """`down --when-done`: returns when the training run in progress on the pod has ended (True), or when the pod
    itself is gone (False). One look at the run's record every RUN_POLL seconds; a look that the pod does not answer
    is tried again.
    With pull_every, the new files of the pod's output folder are downloaded at the first check, then every pull_every
    seconds while the run continues (its samples, checkpoints and loss logs), so they are here as the run makes them; a
    download that fails is tried again at the next one, and never ends the wait."""
    pod_id, name = rec["id"], rec.get("name") or rec["id"]
    start = moved = time.time()
    last = said = None
    noted = 0
    pulled = None                                 # the first download comes at the first check
    while True:
        now = time.time()
        try:
            run = read_run(pod_id)
        except ApiError:
            run = None
        if run is None:
            try:
                gone = pod_status(get_pod(cfg, pod_id)) in FINAL
            except ApiError as e:
                gone = e.code == 404
            if gone:
                say("The pod {} is no longer running.".format(name))
                return False
            note = "the pod does not answer"
        else:
            if run != last:
                last, moved = run, now
            if not run_in_progress(run, now - moved):
                if not run.get("stages"):                 # deleted on the pod: unknown never reads as "terminate now"
                    die("the run's record is gone from {}: the pod keeps running and billing. Check the pod "
                        "(`python pod.py open`), then `python pod.py down`.".format(name))
                elif run.get("state") in RUN_ACTIVE:
                    say("The run {} has not updated its record for {} s: its process stopped, perhaps when the pod "
                        "restarted.".format(run_label(run), RUN_STALE))
                else:
                    say("The run {} has ended ({}).".format(run_label(run), run.get("state") or "?"))
                return True
            note = "{}: in progress".format(run_label(run))
        if said is None:
            say("Waiting for the training run on {} to end: a check every {} s{}. Ctrl+C stops the wait; the pod "
                "keeps running and billing.".format(name, RUN_POLL, "" if pull_every is None else
                                                    ", and its new files downloaded now, then every {} min".format(
                                                        max(1, round(pull_every / 60)))))
        if note != said or now - noted >= RUN_NOTE:
            say("  {} (waited {})".format(note, fmt_duration((now - start) / 3600)))
            said, noted = note, now
        if run is not None and pull_every is not None and (pulled is None or now - pulled >= pull_every):
            report = {}
            try:
                count = pull(rec, report)
            except (ApiError, OSError) as e:          # the wait continues: the next download tries again
                say("  download skipped ({}); the next one tries again".format(e))
            else:
                if count:
                    say("  {} new file(s) in {}".format(count, outputs_of(rec)))
                for sheet in report.get("sheets") or []:
                    say("  the sample sheet, with the samples so far: {}".format(sheet))
            pulled = time.time()
        time.sleep(RUN_POLL)


def pull_before_down(rec, run_ended):
    """The pull that comes before a pod is terminated, since its disk is erased with it. What did not come is tried
    again, TRIES times in all, PULL_RETRY seconds apart. Returns what is still missing: the files skipped and,
    after a training run (run_ended), the whole output folder when the pod or its JupyterLab did not answer."""
    count, missing = 0, []
    for attempt in range(TRIES):
        if attempt:
            say("  some files were not downloaded: try {} of {}{}".format(
                attempt + 1, TRIES, " in {} s".format(PULL_RETRY) if PULL_RETRY else ""))
            time.sleep(PULL_RETRY)
        report = {}
        count += pull(rec, report)
        missing = list(report["failed"])
        if run_ended and not (report["answered"] and report["listed"]):
            missing = ["the output folder (the pod's JupyterLab did not answer)"]
        if not missing:
            break
    say("{} file(s) downloaded into {}".format(count, outputs_of(rec)))
    return missing


def cmd_down(args):
    cfg = load_config()
    if args.all and args.when_done:
        die("--when-done waits for the training run of one pod: name that pod, without --all.")
    if args.all:
        targets = list((cfg.get("pods") or {}).items())
        if not targets:
            die("no pod recorded here. `python pod.py list` shows the account's pods.")
    else:
        targets = [which_pod(cfg, args.profile)]
    names = ", ".join(r.get("name") or r["id"] for _, r in targets)
    pulled = [] if args.no_pull else [outputs_of(r) for _, r in targets]
    if args.when_done:                                    # nothing to wait for must never read as "terminate now"
        run = read_run(targets[0][1]["id"])
        if not run_in_progress(run, 0):
            die("no training run in progress on {}{}. --when-done waits for a run that has started: the first run of "
                "a recipe downloads its base files before it starts. `python pod.py down` terminates now.".format(
                    names, ": {} has ended ({})".format(run_label(run), run.get("state")) if run.get("stages") else ""))
    when = "when its training run ends" if args.when_done else "now"
    if not confirm("Terminate {} {}? The disk is erased, billing stops. [Y/n] ".format(names, when), args.yes):
        say("Kept running. Remember: a pod bills until terminated.")
        return
    for tag, rec in targets:
        ended = args.when_done and wait_for_run(cfg, rec, None if args.no_pull else PULL_EVERY)
        missing = [] if args.no_pull else pull_before_down(rec, ended)
        if missing:                                           # terminating erases them: never without a word
            name = rec.get("name") or rec["id"]
            what = "Not downloaded from {}: {}{}.".format(name, ", ".join(missing[:4]), " and {} more".format(
                len(missing) - 4) if len(missing) > 4 else "")
            if args.when_done:
                die("{} The pod keeps running and billing, so that nothing is lost. `python pod.py down` tries again, "
                    "and asks before it terminates without them.".format(what))
            say(what)
            if not args.yes:
                try:
                    answer = input("Terminate {} without them? They are erased with the pod. [y/N] ".format(name))
                except EOFError:
                    answer = ""
                if answer.strip().lower() not in ("y", "yes"):
                    say("Kept running. Remember: a pod bills until terminated.")
                    continue
        try:
            spent = pod_spent(get_pod(cfg, rec["id"]), rec)
        except ApiError:
            spent = None
        try:
            rp("DELETE", "/pods/" + rec["id"], cfg)          # terminate: 204, no body
            if spent:
                say("Terminated: {}. It ran {} at {} per hour: about {} spent.".format(
                    rec.get("name"), fmt_duration(spent[0]), fmt_money(spent[2]), fmt_money(spent[1])))
            else:
                say("Terminated: {}".format(rec.get("name")))
        except ApiError as e:
            if e.code != 404:
                die(e.explain())
            say("{}: no longer on Runpod.".format(rec.get("name")))
        remember_pod(cfg, tag, None)
    try:
        running = [p for p in list_pods(cfg) if pod_status(p) not in FINAL]
    except ApiError:
        running = None
    if running:
        say("Attention: {} other pod(s) still running, {} per hour in total:".format(
            len(running), fmt_money(sum(pod_price(p) or 0 for p in running))))
        for p in running:
            price = pod_price(p)
            say("  - {} ({}{})".format(p.get("name") or p.get("id"), pod_status(p),
                                       ", {} per hour".format(fmt_money(price)) if price else ""))
        say("`python pod.py down <name>` terminates one of them.")
    elif running is not None:
        say("No pod running in your account. Nothing bills.")
    balance, _ = account_money(cfg)
    if balance is not None:
        say("Credit left on Runpod: {} (the last minutes may still be deducted).".format(fmt_money(balance)))
    tensorboard_next(pulled)


def cmd_list(args):
    cfg = load_config()
    pods = list_pods(cfg)
    if not pods:
        say("No pod in your account.")
    tags = {r.get("id"): t for t, r in (cfg.get("pods") or {}).items()}
    for p in pods:
        gpu, dc, price = pod_summary(p)
        say("{:<28} {:<12} {:<40} {:<10} {}".format(
            str(p.get("name") or "?")[:28], pod_status(p)[:12], gpu[:40], dc[:10],
            (fmt_money(price) + "/h") if price else ""))
        tag = tags.get(p.get("id"))
        say("    id {}   {}   ComfyUI {}".format(
            p.get("id"), "here: `{}`".format(tag) if tag else "not recorded here", pod_url(str(p.get("id")))))
    if pods:
        say("Commands take the name in backquotes, the pod name or the id: `python pod.py status <that>`. "
            "A pod not recorded here is attached by its first command.")
    gone = forget_gone(cfg, pods)
    if gone:
        say("Forgot {} record(s) of pods no longer on Runpod: {}.".format(len(gone), ", ".join(gone)))


def cmd_ssh(args):
    cfg = load_config()
    _, rec = which_pod(cfg, args.profile)
    pod = get_pod(cfg, rec["id"])
    kind, host, port, user = pod_ssh(pod)
    if not kind:
        die("no SSH address yet (the pod is {}). Use JupyterLab's terminal: {}".format(
            pod_status(pod), pod_url(rec["id"], JUPYTER_PORT)))
    if kind == "proxy":
        say("(through Runpod's SSH proxy: a shell only, no scp or rsync; the pod has no public port for 22/tcp)")
    cmd = ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=accept-new"]
    if cfg.get("ssh_key"):
        cmd += ["-i", cfg["ssh_key"]]
    cmd += ["{}@{}".format(user, host)] + (args.command or [])
    say(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


def port_taken(port):
    """True when a program on this computer already answers at 127.0.0.1:port (your own ComfyUI, on 8188)."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        return True
    except OSError:
        return False


def tunnel_command(cfg, pod, port):
    """The ssh command that makes ComfyUI on the pod (127.0.0.1:8188 there) answer at 127.0.0.1:port on this computer.
    None when the pod has no public SSH port: Runpod's SSH proxy carries a shell, never a port forward. For ComfyUI the
    tunnel's requests come from the pod itself, which Comfy Agent requires; comfy-mcp needs a local address too."""
    kind, host, ssh_port, user = pod_ssh(pod)
    if kind != "direct":
        return None
    cmd = ["ssh", "-N", "-L", "{}:127.0.0.1:{}".format(port, COMFY_PORT), "-p", str(ssh_port),
           "-o", "StrictHostKeyChecking=accept-new", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30"]
    if cfg.get("ssh_key"):
        cmd += ["-i", cfg["ssh_key"]]
    return cmd + ["{}@{}".format(user, host)]


def local_answers(url):
    """True when ComfyUI answers at this address of this computer (no HTTP proxy of the environment in between)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/system_stats", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def cmd_tunnel(args):
    cfg = load_config()
    _, rec = which_pod(cfg, args.profile)
    pod = get_pod(cfg, rec["id"])
    if not shutil.which("ssh"):
        die("this computer has no ssh command. Windows: Settings, System, Optional features, add OpenSSH Client; "
            "macOS and Linux have it.")
    cmd = tunnel_command(cfg, pod, args.port)
    if not cmd:
        if not pod_ssh(pod)[0]:
            die("no SSH address yet (the pod is {}): try again in a minute.".format(pod_status(pod)))
        die("this pod has no public SSH port, and Runpod's SSH proxy carries no tunnel. Pods on Secure Cloud have "
            "one: python pod.py down, then python pod.py up, without --community.")
    if port_taken(args.port):
        die("port {} is already used on this computer (your own ComfyUI?). Close that program, or take another port: "
            "python pod.py tunnel {} --port {}".format(args.port, args.profile or rec["id"], args.port + 2))
    local = "http://127.0.0.1:{}".format(args.port)
    say(" ".join(cmd))
    proc = subprocess.Popen(cmd)
    try:
        deadline, answered = time.time() + TUNNEL_WAIT, False
        while not answered and time.time() < deadline and proc.poll() is None:
            answered = local_answers(local)
            if not answered:
                time.sleep(1)
        if proc.poll() is not None:
            die("the tunnel closed (ssh ended with code {}): the lines above say why. A refused key: python pod.py "
                "setup registers yours, then the next pod has it.".format(proc.returncode))
        if answered:
            say("ComfyUI answers at {} on this computer until Ctrl+C.".format(local))
        else:
            say("The tunnel is open, but ComfyUI does not answer through it yet: it starts with the pod "
                "(python pod.py logs). Its address here: {}".format(local))
        say("Open it in your browser, or give it to comfy-mcp. Comfy Agent works there on a pod started with "
            "AINVFX_COMFY_AGENT=1 (README: Comfy Agent).")
        say("Next:  Ctrl+C closes the tunnel; the pod keeps running until python pod.py down")
        code = proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        say("\nTunnel closed. The pod keeps running: python pod.py down downloads, then terminates it.")
        sys.exit(0)
    say("The tunnel closed (ssh ended with code {}). The pod keeps running: python pod.py tunnel opens it again.".format(code))
    sys.exit(code or 1)


# ----------------------------------------------------------------------------- train, from this computer
TRAIN_WORDS = ("recipes", "recipe", "caption", "prep", "log", "status", "stop", "_run", "help")   # the pod's train: not a run
PREP_FILES = ("dataset.toml", "prompts.txt")                                         # what `train prep` downloads


def run_names(words):
    """The runs that a run's words name, after the recipe: the first word, and the word after each --then."""
    names = [words[0]] if words and not words[0].startswith("-") else []
    return names + [b for a, b in zip(words, words[1:]) if a == "--then" and not b.startswith("-")]


def pod_output_file(base, hdrs, rel):
    """(the output folder as JupyterLab names it, the bytes) of one file of the pod's output folder; (None, None)
    when the pod has no such file."""
    for root in OUTPUT_DIRS:
        data = jupyter_read(base, hdrs, root + "/" + rel)
        if data is not None:
            return root, data
    return None, None


def download_prepared(cfg, tag, rec, runs):
    """After `train prep`: each run's dataset.toml and prompts.txt into outputs/<pod name>/train/<run>/, to read and
    edit there. The pod's record keeps each file's fingerprint, to tell later which side changed it."""
    link = jupyter_link(rec)
    if not link:
        say("The pod's JupyterLab does not answer: the run's files stay on the pod.")
        return
    base, hdrs = link
    record = rec.setdefault("prepared", {})
    for run in runs:
        record[run], folder = {}, outputs_of(rec) / "train" / run
        for name in PREP_FILES:
            data = pod_output_file(base, hdrs, "train/{}/{}".format(run, name))[1]
            if data is not None:
                write_if_changed(folder / name, data)
                record[run][name] = digest(data)
        if record[run]:
            say("{} downloaded into {}. Edit them there: the run sends your changes to the pod.".format(
                " and ".join(sorted(record[run])), folder))
    remember_pod(cfg, tag, rec)


def send_prepared(cfg, tag, rec, runs):
    """Before a run: each file of a prepared run that was changed on this computer since `train prep` downloaded it
    goes back to the pod, cleaned (clean_text), and replaces the pod's. A file not changed here is left alone."""
    record = rec.get("prepared") or {}
    edited = []
    for run in runs:
        for name in sorted(record.get(run) or {}):
            local = outputs_of(rec) / "train" / run / name
            try:
                mine = local.read_bytes()
            except OSError:
                continue
            if digest(mine) != record[run][name]:
                edited.append((run, name, local, mine))
    if not edited:
        return
    link, why = jupyter_reach(rec)
    if not link:
        die("{} The run's files edited on this computer are not sent: the run did not start.".format(why))
    base, hdrs = link
    for run, name, local, mine in edited:
        rel = "train/{}/{}".format(run, name)
        root, theirs = send_tries("reading {} on the pod".format(rel), lambda: pod_output_file(base, hdrs, rel))
        if theirs is None:
            continue
        if digest(theirs) != digest(mine):
            send_tries("sending " + rel, lambda: jupyter_upload(base, hdrs, "{}/{}".format(root, rel), None,
                                                                clean_text(mine)))
            say("sent to the pod: {}".format(local))
        record[run][name] = digest(mine)
    remember_pod(cfg, tag, rec)
# `python pod.py train ...` is the pod's own `train` command, run with the same words in a kernel of the pod's
# JupyterLab, as if typed in its terminal: Ctrl+C acts as it does there (a run that has started goes on, in a session
# of its own), and a link that breaks leaves the command running on the pod. Every TRAIN_ALIVE seconds without
# output, a sign of life (\x1e) keeps the link open; the last line gives the exit code.
TRAIN_ALIVE = 20
TRAIN_CODE = r"""
import codecs, os, select, signal, subprocess, sys
exe, argv, alive = ARGS["exe"], ARGS["argv"], ARGS["alive"]
try:                                       # loaded here: after fork, the child only calls it
    import ctypes
    _prctl = ctypes.CDLL("libc.so.6").prctl
except Exception:
    _prctl = None
def _with_kernel():
    if _prctl:
        _prctl(1, int(signal.SIGTERM))     # PR_SET_PDEATHSIG: the command ends when this kernel does
if not os.path.exists(exe):
    print("This pod has no train command: its profile does not train (train, image+train, video+train, all), or "
          "the trainers did not install (the pod's log says why; bash /tmp/ainvfx-bootstrap.sh trainer tries again).")
    code = 2
else:
    p = subprocess.Popen([exe] + argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         preexec_fn=_with_kernel, env=dict(os.environ, PYTHONUNBUFFERED="1", AINVFX_TRAIN_VIA="python pod.py "))
    text = codecs.getincrementaldecoder("utf-8")("replace")
    while True:
        if not select.select([p.stdout], [], [], alive)[0]:
            sys.stdout.write("\x1e")
            sys.stdout.flush()
            continue
        chunk = os.read(p.stdout.fileno(), 65536)
        if not chunk:
            break
        sys.stdout.write(text.decode(chunk))
        sys.stdout.flush()
    sys.stdout.write(text.decode(b"", True))
    p.stdout.close()
    code = p.wait()
sys.stdout.write("\x1eainvfx-exit %d\n" % code)
sys.stdout.flush()
"""


def train_code(words, exe=None, alive=None):
    """The code a pod's kernel runs for `python pod.py train WORDS`: its values first, as JSON, then TRAIN_CODE."""
    values = {"exe": exe or POD_TRAIN, "argv": list(words), "alive": alive or TRAIN_ALIVE}
    return "import json\nARGS = json.loads({!r})\n".format(json.dumps(values)) + TRAIN_CODE


def show_text(text):
    """Print text as it comes, flushed; a character this terminal cannot show becomes ?, never an error."""
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "ascii"
        sys.stdout.write(text.encode(enc, "replace").decode(enc, "replace"))
    sys.stdout.flush()


class TrainOutput:
    """The output of the pod's `train`, shown as it comes: a line shows once it ends, with \n or with the \r of a
    progress bar. The signs of life never show, and the exit code is kept apart, even when its line comes in two
    pieces. The output ends with a new line, so what follows never starts in the middle of one. A last line that
    names the next command (Next:) is held back until `release`, so that it stays last."""
    MARK = re.compile(r"\x1eainvfx-exit (-?\d+)\n")

    def __init__(self, write=show_text):
        self.out, self.held, self.code, self.last, self.next_line = write, "", None, "\n", ""

    def write(self, text):
        self.out(text)
        self.last = text[-1]

    def feed(self, text):
        text = self.held + text
        cut = max(text.rfind("\n"), text.rfind("\r"))
        self.held = text[cut + 1:]
        self.show(text[:cut + 1])

    def show(self, text):
        m = self.MARK.search(text)
        if m:
            self.code = int(m.group(1))
            text = text[:m.start()] + text[m.end():]
        text = text.replace("\x1e", "")
        if not text:
            return
        self.release()                            # more output came after a Next line: it was not the last one
        lines = text.splitlines(True)
        if lines[-1].startswith("Next:  ") and lines[-1].endswith("\n"):
            self.next_line = lines.pop()          # held back: what pod.py does after the command comes before it
        if lines:
            self.write("".join(lines))

    def release(self):
        """Shows the Next line held back, if any."""
        if self.next_line:
            line, self.next_line = self.next_line, ""
            self.write(line)

    def finish(self):
        held, self.held = self.held, ""
        self.show(held)
        if self.last != "\n":
            self.write("\n")


def train_target(pods, words):
    """(the pod named or None, the words for the pod's `train`): a first word that names a pod recorded here, by its
    tag, its name or its id, is the pod; any other word is the train command's own."""
    if words:
        ref = words[0].strip().replace("+", "-")
        if ref in pods or any(ref in (r.get("id"), r.get("name")) for r in pods.values()):
            return words[0], words[1:]
    return None, words


def exit_status(code):
    """A shell's exit status for train's code: a process ended by signal N gives 128 + N."""
    return 128 - code if code < 0 else code


def cmd_train(args):
    cfg = load_config()
    ref, words = train_target(cfg.get("pods") or {}, list(args.words))
    tag, rec = which_pod(cfg, ref)
    helped = bool({"-h", "--help"} & set(words))
    a_run = bool(words) and words[0] not in TRAIN_WORDS and not words[0].startswith("-")
    if not helped and "--dry-run" not in words:               # first, what was edited on this computer
        if words[:1] == ["caption"]:
            send_captions(cfg, tag, rec, dataset_names(caption_refs(words)))
        elif words[:1] == ["prep"] or a_run:
            send_captions(cfg, tag, rec, dataset_names(option_values(words, "--dataset")))
        if a_run:
            send_prepared(cfg, tag, rec, run_names(words[1:]))
    if words[:1] == ["stop"] and not {"-y", "--yes"} & set(words[1:]):
        try:
            answer = input("Stop the training run on {}? Its checkpoints stay. [y/N] ".format(rec.get("name")))
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            say("Nothing stopped.")
            return
        words.append("--yes")
    out = TrainOutput()
    try:
        kernel_run(rec, train_code(words), None, on_text=out.feed, keep_running=True)
    except KeyboardInterrupt:
        out.finish()
        out.release()
        say("\nStopped here, as Ctrl+C does in the pod's terminal. A run that had started continues: "
            "`python pod.py train status` shows its state.")
        sys.exit(130)
    except LinkBroken as e:
        out.finish()
        out.release()
        if not e.started:
            die("the connection to the pod was lost before train started there: run the command again.")
        say("\nThe connection to the pod was lost, and the command continues on the pod: do not run it again. "
            "`python pod.py train log` shows its log again, and `python pod.py train status` its state.")
        sys.exit(1)
    out.finish()
    if out.code is None:
        out.release()
        say("\nThe connection to the pod closed before train ended, and the command continues on the pod. "
            "`python pod.py train status` shows its state in a few minutes.")
        sys.exit(1)
    if out.code == 0 and not helped and words[:1] == ["caption"] and "--dry-run" not in words:
        try:
            download_captions(cfg, tag, rec, caption_refs(words))
        except ApiError as e:
            say("The captions could not be downloaded ({}): `python pod.py pull` tries again.".format(e.detail[:100]))
    if out.code == 0 and not helped and words[:1] == ["prep"]:
        try:
            download_prepared(cfg, tag, rec, run_names(words[2:]))
        except ApiError as e:
            say("The run's files could not be downloaded ({}): they are on the pod.".format(e.detail[:100]))
    out.release()
    sys.exit(exit_status(out.code))


def cmd_doctor(args):
    cfg = load_config()
    say("ainvfx-runpod {} · Python {} on {}".format(VERSION, sys.version.split()[0], platform.platform()))
    say("  ssh          {}".format(shutil.which("ssh") or "absent (JupyterLab replaces it)"))
    say("  config       {} ({})".format(CONFIG, "present" if CONFIG.exists() else "absent: run `setup`"))
    region, country = cfg.get("region") or local_place()[0], cfg.get("country") or ""
    say("  nearest      {}{}{}".format(REGION_NAMES.get(region, region), ", " + country + " first" if country else "",
                                        "" if cfg.get("region") else " (guessed from the clock: {})".format(local_zone() or "offset")))
    say("  template     {}".format(cfg.get("template_id") or TEMPLATE_ID))
    say("  settings     {}{}".format(SETTINGS, "" if SETTINGS.exists() else " (absent: the bootstrap's defaults apply)"))
    say("  yours        {}{}".format(SETTINGS_LOCAL, "" if SETTINGS_LOCAL.exists() else " (absent: nothing replaced)"))
    local = read_env_file(SETTINGS_LOCAL)
    for k, v in load_settings().items():
        say("    {:<22} {}{}".format(k, v, "   (settings.local.env)" if k in local else ""))
    if cfg.get("api_key") or os.environ.get("RUNPOD_API_KEY"):
        try:
            say("  API          ok, {} pod(s) in the account".format(len(list_pods(cfg))))
        except ApiError as e:
            say("  API          FAILED: {} · {}".format(e, e.hint()))
        found = secret_exists(cfg)
        say("  HF secret    {}".format("present" if found else "absent (setup --hf-token)" if found is False
                                       else "unknown: the key cannot list secrets"))
    for tag, rec in (cfg.get("pods") or {}).items():
        say("  pod `{}`: {} ({})".format(tag, rec.get("name"), rec.get("id")))


def main():
    ap = argparse.ArgumentParser(description="Runpod pod remote for the AInVFX bootcamp.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--version", action="version", version=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pod_ref = "which pod: the profile, the name given to `up --name`, the pod's name or its id (optional with one pod)"

    def command(name, func, hlp, pod=True):
        p = sub.add_parser(name, help=hlp)
        if pod:
            p.add_argument("profile", nargs="?", metavar="pod", help=pod_ref)
        p.set_defaults(func=func)
        return p

    p = command("setup", cmd_setup, "API key, region, Hugging Face secret, SSH key", pod=False)
    p.add_argument("--key", help="the Runpod API key (otherwise asked, hidden)")
    p.add_argument("--region", choices=["EU", "NA"], help="EU or NA: the data centers to try first")
    p.add_argument("--country", help="two letters (CA, US, FR, CZ, RO, NL, SE, IS, NO): tried before the rest of the region")
    p.add_argument("--template", help="a Runpod template id to create pods from")
    p.add_argument("--hf-token", action="store_true", help="store a Hugging Face token as the Runpod secret")
    p.add_argument("-y", "--yes", action="store_true")

    p = command("up", cmd_up, "create a pod", pod=False)
    p.add_argument("profile", nargs="?", default="image",
                   help="which models the pod downloads: image, 3d, video, audio, train, several joined by + (image+3d), "
                        "or all (default image)")
    p.add_argument("--name", help="a name for this pod, to run several pods of one profile (`up train --name jar-lora`)")
    p.add_argument("--gpu", action="append", metavar="NAME",
                   help='a GPU by its name ("RTX PRO 4500 SE") or full id; only that GPU is tried. '
                        "Repeat it to accept several, tried in the order given: --gpu B200 --gpu B300")
    p.add_argument("--max-price", type=float, help="the most per hour, in USD, that `up` takes on its own when the "
                                                   "profile's GPU has no stock (default: today's price of the "
                                                   "course's dearest GPU, read in Runpod's catalog)")
    p.add_argument("--disk", type=int, help="container disk in GB (default: from the models list)")
    p.add_argument("--region", choices=["EU", "NA"])
    p.add_argument("--community", action="store_true",
                   help="also consider Community Cloud (third-party machines, cheaper, the host picked by Runpod)")
    p.add_argument("--set", action="append", metavar="AINVFX_KEY=VALUE",
                   help="replace one settings.env value for this pod (repeatable); lasting changes go in settings.local.env")
    p.add_argument("--models-url", metavar="URL",
                   help="your own models.json for this pod: a raw link, or a Google Drive, Dropbox or GitHub share link")
    p.add_argument("--no-selftest", dest="selftest", action="store_false", help="skip the test image at the end of the install")
    p.add_argument("--retry", action="store_true",
                   help="when nothing is free, read the catalog every {} s and create the first GPU free (one pod); "
                        "Ctrl+C stops the wait".format(RETRY_EVERY))
    p.add_argument("--wait", type=int, default=25, help="minutes to follow the log (default 25)")
    p.add_argument("-y", "--yes", action="store_true", help="no confirmation prompt")

    command("logs", cmd_logs, "follow the log until READY").add_argument(
        "--wait", type=int, default=25, help="minutes (default 25)")
    command("status", cmd_status, "status, GPU, cost, address, log")
    command("open", cmd_open, "open ComfyUI in the browser")
    command("pull", cmd_pull, "download the outputs")
    p = command("push", cmd_push, "send files into the pod's input folder, a training dataset, or a model folder")
    p.add_argument("files", nargs="+", help="local files, or one web address that the pod downloads itself: a file, "
                                            "a folder page that lists its files, a Hugging Face file page, or "
                                            "hf://owner/repo/path")
    p.add_argument("--to", metavar="FOLDER", help="send model files into this folder of ComfyUI's models: loras, vae, "
                                                  "diffusion_models, text_encoders, checkpoints, upscale_models...")
    p.add_argument("--lora", action="store_const", const="loras", dest="to", help="the same as --to loras")
    p.add_argument("--dataset", metavar="NAME", help="send these files and folders into /workspace/dataset/NAME, "
                                                     "for training (through the pod's JupyterLab)")
    p.add_argument("--frames", metavar="FIRST-LAST", help="with a folder's web address: only the frames of this "
                                                          "range, found by the numbers in the file names (480-600)")
    p.add_argument("--into", metavar="NAME", help="with a web address: the folder under ComfyUI's input that "
                                                  "receives the files (default: the web folder's own name)")
    p = command("down", cmd_down, "download, then terminate")
    p.add_argument("--all", action="store_true", help="every pod recorded here")
    p.add_argument("--no-pull", action="store_true")
    p.add_argument("--when-done", action="store_true",
                   help="wait for the training run in progress on the pod to end, downloading its new files every {} "
                        "min meanwhile, then terminate; this computer must stay on and online until then. A pod whose "
                        "files were not all downloaded is kept".format(max(1, round(PULL_EVERY / 60))))
    p.add_argument("-y", "--yes", action="store_true")
    command("ssh", cmd_ssh, "a terminal on the pod").add_argument("command", nargs="*")
    command("tunnel", cmd_tunnel, "ComfyUI on the pod at http://127.0.0.1:8188 on this computer, until Ctrl+C").add_argument(
        "--port", type=int, default=COMFY_PORT,
        help="the port on this computer (default {}): another one when your own ComfyUI uses it".format(COMFY_PORT))
    command("train", cmd_train, "the pod's train command, run from here with the same words", pod=False).add_argument(
        "words", nargs=argparse.REMAINDER, help="[pod], then what the pod's train takes: `python pod.py train --help`")
    command("list", cmd_list, "every pod of the account, and which ones are recorded here", pod=False)
    command("doctor", cmd_doctor, "check this machine and the configuration", pod=False)

    words = sys.argv[1:]
    if words[:1] == ["train"]:                # every word after `train` is for the pod's train command, --help too
        args = argparse.Namespace(cmd="train", func=cmd_train, words=words[1:])
    else:
        args = ap.parse_args()
    # `push image file.png` and `push file.png` both work: a first argument that is a file or a web address is one
    if args.cmd == "push" and args.profile and (is_web(args.profile) or Path(args.profile).expanduser().exists()):
        args.files.insert(0, args.profile)
        args.profile = None
    try:
        args.func(args)
    except ApiError as e:
        die(e.explain())
    except KeyboardInterrupt:
        say("\nStopped.")
        sys.exit(130)
    except Exception as e:                    # never a bare traceback: the pods keep running and billing
        if os.environ.get("AINVFX_DEBUG"):
            raise
        die("unexpected error: {}: {}\nYour pods keep running: `python pod.py list` shows them, `python pod.py down` "
            "terminates one. Run the command again with AINVFX_DEBUG=1 for the full trace, and report it at "
            "https://github.com/AInVFX/ainvfx-runpod/issues".format(type(e).__name__, str(e)[:300]))


if __name__ == "__main__":
    main()
