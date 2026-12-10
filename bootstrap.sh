#!/usr/bin/env bash
# ainvfx-runpod · bootstrap.sh · runs ON THE POD as the container start command (the Runpod template's
# start command fetches it from AINVFX_REPO_RAW; pod.py sends the settings below as environment variables).
#
# Every line it prints starts with [AINVFX]. In order:
#   0. Runpod's own /start.sh in the background: SSH and JupyterLab are up within seconds
#   1. health check: GPU and driver (580 or newer), disk write and read speed
#   2. install: uv, Python, PyTorch for CUDA 13.0, ComfyUI at its newest release (or at the tag AINVFX_COMFY_TAG
#      names), the Manager, Comfy Agent, the custom nodes at their latest commit (or at a pin)
#   3. start ComfyUI for Runpod's proxy on port 8188           -> COMFYUI UP, PROXY OK
#      with AINVFX_COMFY_AGENT=1: Comfy Agent too              -> AGENT ON
#   4. the models of the profile, from models.json             -> MODELS DONE
#      with the profile train: the trainers and the train command  -> TRAINERS OK
#   5. one MOSS-Image test image (a thank-you poster)          -> SELFTEST OK, then READY
# A pod that cannot work (no Python, no PyTorch, no GPU from PyTorch, no ComfyUI) prints FAILED and stays up
# so its log can be read; pod.py stops on that line.
#
# The log is written to ComfyUI/input/ainvfx/bootstrap.log, so the pod also serves it through its proxy: pod.py
# reads it there when Runpod's log stream stays silent. The READY line carries JupyterLab's token: anyone with
# the pod's address can read it, so the address stays private.
#
# Environment variables, all optional (settings.env documents them; the defaults are the course's):
#   AINVFX_PROFILE        image · 3d · video · audio · ltxbf16 · train, several joined by + (image+3d), or all (without ltxbf16). Default image
#   AINVFX_COMFY_TAG      latest (default): ComfyUI's newest release, read once when the pod installs. A git tag
#                         pins a release (v0.48.1); a branch works too (master for the latest commit)
#   AINVFX_PYTHON         default 3.13
#   AINVFX_TORCH          the PyTorch packages, with pip flags if wanted. Default: torch torchvision torchaudio
#   AINVFX_TORCH_INDEX    default https://download.pytorch.org/whl/cu130
#   AINVFX_MODELS_URL     where models.json comes from (a raw link, or a Drive, Dropbox or GitHub share link)
#   AINVFX_CUSTOM_NODES   git URLs of custom nodes, separated by spaces, beside those custom_nodes.json lists
#                         for the profile. Each installs at its latest commit; URL@REF pins a tag, a branch or
#                         a commit. Default: none
#   AINVFX_HEALTHCHECK    1 measures the disk (default); 0 skips it
#   AINVFX_SELFTEST       1 renders the test image (default); 0 skips it
#   AINVFX_COMFY_AGENT    1 starts ComfyUI with Comfy Agent (--enable-agent), for a page opened through
#                         `pod.py tunnel`; 0 starts it without (default). The agent is installed either way
#   AINVFX_REPO_RAW       the raw address of the repository folder this script comes from, without a trailing
#                         slash: a release, a branch or a fork. models.json, custom_nodes.json and train.py come
#                         from there too.
#                         The template names a release; default: this repository's main branch
#   HF_TOKEN              a Hugging Face read token for the gated files; Runpod fills it from the secret
#                         huggingface_token. An unresolved {{ RUNPOD_SECRET_... }} placeholder counts as absent.
#
# `bash bootstrap.sh models` runs step 4 alone (the files still missing), then exits; `bash bootstrap.sh trainer`
# installs or repairs the trainers alone. A second run (a pod restart) skips what is already installed and downloaded.

set -uo pipefail

MODE="${1:-all}"
case "$MODE" in
  all|models|trainer) ;;
  *) echo "usage: bash $0 [models|trainer]   (models: download the files still missing; trainer: install the trainers)"; exit 2 ;;
esac
if [ "$MODE" != "all" ]; then
  # A terminal opened on the pod may lack the pod's variables: read them from the container's first process.
  for v in AINVFX_PROFILE AINVFX_MODELS_URL AINVFX_REPO_RAW HF_TOKEN; do
    if [ -z "${!v:-}" ] && [ -r /proc/1/environ ]; then
      val=$({ tr '\0' '\n' < /proc/1/environ; } 2>/dev/null | sed -n "s/^$v=//p" | head -1)
      [ -n "$val" ] && export "$v=$val"
    fi
  done
fi

PROFILE="${AINVFX_PROFILE:-image}"
TAG="${AINVFX_COMFY_TAG:-latest}"
COMFY_AGENT="${AINVFX_COMFY_AGENT:-0}"
PY="${AINVFX_PYTHON:-3.13}"
TORCH="${AINVFX_TORCH:-torch torchvision torchaudio}"
TORCH_INDEX="${AINVFX_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
# The release this script belongs to, logged at start: pod.py's VERSION (tests/test_repo.py checks they agree).
TOOLKIT_VERSION="1.12.0"
# models.json, custom_nodes.json and train.py come from the folder this script came from: the branch latest, which
# follows each release and which the template names, a release tag, or a branch or fork given in AINVFX_REPO_RAW.
REPO_RAW="${AINVFX_REPO_RAW:-https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/latest}"
REPO_RAW="${REPO_RAW%/}"
MODELS_URL="${AINVFX_MODELS_URL:-$REPO_RAW/models.json}"
CUSTOM_NODES="${AINVFX_CUSTOM_NODES:-}"
HEALTHCHECK="${AINVFX_HEALTHCHECK:-1}"
SELFTEST="${AINVFX_SELFTEST:-1}"
ROOT=/workspace
COMFY=$ROOT/ComfyUI
VENV=$ROOT/venv
LOG=$COMFY/input/ainvfx/bootstrap.log   # inside ComfyUI's input folder: readable through the proxy
STAGE=$ROOT/.hfdl
PORT=8188
PROXY="https://${RUNPOD_POD_ID:-<pod id>}-$PORT.proxy.runpod.net"
JUPYTER="https://${RUNPOD_POD_ID:-<pod id>}-8888.proxy.runpod.net"
SELF=$(readlink -f "$0" 2>/dev/null || echo "$0")   # this script on the pod, for the `models` command it prints
export HF_XET_HIGH_PERFORMANCE=1
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$(dirname "$LOG")"
ln -sfn "$LOG" $ROOT/ainvfx-bootstrap.log
exec > >(tee -a "$LOG") 2>&1

say()  { echo "[AINVFX] $*"; }
warn() { echo "[AINVFX] Warning: $*"; }
now()  { date +%s.%N; }
secs() { awk -v a="$1" -v b="$2" 'BEGIN {printf "%.3f", b - a}'; }        # seconds from $1 to $2
mbps() { awk -v b="$1" -v t="$2" 'BEGIN {if (t < 0.001) t = 0.001; printf "%d", b / 1e6 / t}'; }
fail() { echo "[AINVFX] FAILED: $*"; }
hold() {   # after FAILED: the pod stays up (SSH, JupyterLab, this log) until it is terminated
  say "the pod stays up so this log can be read, and it bills until you terminate it"
  if [ -n "${START_PID:-}" ]; then wait "$START_PID"; fi
  sleep infinity
}
# uv waits longer and retries more than its defaults (30 s, 3 retries): slow mirrors happen.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
uvi() {    # uv pip install, once more after a pause if the first attempt fails
  uv pip install --quiet "$@" && return 0
  warn "install failed, one more try in 10 s: uv pip install $*"
  sleep 10
  uv pip install --quiet "$@"
}
# PyTorch: its own index first. That index sends its NVIDIA libraries to pypi.nvidia.com, which some hosts
# cannot reach. PyPI carries the same CUDA 13.0 build of the stable release, with the
# NVIDIA libraries on its own servers, so it is the second route (stable cu130 only: PyPI has no other
# CUDA build and no nightlies). uv keeps finished downloads in its cache: a new attempt fetches only what failed.
install_torch() {
  # shellcheck disable=SC2086
  uv pip install --quiet $TORCH --index-url "$TORCH_INDEX" && return 0
  warn "PyTorch download from $TORCH_INDEX failed (the lines above name the file)"
  local pypi=0 attempt
  case "$TORCH_INDEX" in */whl/cu130|*/whl/cu130/) pypi=1 ;; esac
  case " $TORCH " in *" --pre "*) pypi=0 ;; esac
  for attempt in 1 2; do
    sleep 10
    if [ "$pypi" = "1" ]; then
      say "PyTorch: trying PyPI (attempt $attempt of 2): the same CUDA 13.0 build, with the NVIDIA libraries from PyPI"
      # shellcheck disable=SC2086
      uv pip install --quiet $TORCH && return 0
    else
      say "PyTorch: trying $TORCH_INDEX again (attempt $attempt of 2)"
      # shellcheck disable=SC2086
      uv pip install --quiet $TORCH --index-url "$TORCH_INDEX" && return 0
    fi
  done
  return 1
}
hf_state() {   # ok, gated, missing or error for one file of Hugging Face: one HEAD request, nothing downloaded
  local auth=() hdr code err
  [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  hdr=$(curl -sI --max-time 20 "${auth[@]}" "https://huggingface.co/$1/resolve/main/$2" 2>/dev/null | tr -d '\r')
  code=$(printf '%s\n' "$hdr" | awk '/^HTTP/ {c=$2} END {print c}')
  err=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1) == "x-error-code" {e=$2} END {print e}')
  case "$code" in
    2*|3*) echo ok ;;
    401|403) if [ "$err" = "GatedRepo" ]; then echo gated; else echo error; fi ;;
    404) echo missing ;;
    *) echo error ;;
  esac
}
NEED_REPOS=""; NOTOKEN_REPOS=""; WAITING=0; SKIPPED=0; HF_USER=""
print_links() {   # one page link per repo, each repo once, in the order met
  local r m
  # shellcheck disable=SC2086
  for r in $(printf '%s\n' $1 | awk 'NF && !seen[$0]++'); do
    m=$(awk -F'|' -v r="$r" '$1==r {print $4}' "${GATED_INFO:-/dev/null}" 2>/dev/null)
    say "   https://huggingface.co/$r · $(mode_text "${m:-unknown}")"
  done
}
mode_text() {   # what accepting the licence of a gated repo takes, from the Hugging Face API (gated: auto or manual)
  case "$1" in
    auto)   echo "approved at once on « Agree and access repository »" ;;
    manual) echo "approved by the repo's authors after a request (this can take days)" ;;
    open)   echo "not gated any more: a download will work" ;;
    *)      echo "approval mode unknown (the API did not answer)" ;;
  esac
}
access_summary() {   # the gated files that did not come, with the page of each and what to do
  if [ -n "$NEED_REPOS" ]; then
    say "ACTION NEEDED · $WAITING gated file(s) wait for a licence that the Hugging Face account${HF_USER:+ $HF_USER} has not accepted. Logged in to huggingface.co with that account, open each page and click « Agree and access repository »:"
    print_links "$NEED_REPOS"
    say "   then download them on this pod, without a new pod: bash $SELF models   (in JupyterLab's terminal, or after python pod.py ssh)"
    say "   a Read token works; a fine-grained token also needs its permission to read public gated repos"
  fi
  if [ -n "$NOTOKEN_REPOS" ]; then
    say "ACTION NEEDED · $SKIPPED gated file(s) skipped: this pod has no Hugging Face token. Store a Read token as the Runpod secret huggingface_token (python pod.py setup --hf-token), accept the licence on each page below, then create a new pod:"
    print_links "$NOTOKEN_REPOS"
  fi
}

# ComfyUI's release, and a custom node's pin.
COMFY_URL=https://github.com/Comfy-Org/ComfyUI
# The newest ComfyUI release: the highest vX.Y.Z tag of its repository. Other tags (a release candidate, `latest`) do
# not count. Prints nothing when GitHub cannot be read.
latest_comfy_tag() {
  git ls-remote --tags --refs "$COMFY_URL" 'v*' 2>/dev/null \
    | sed -n 's#^.*refs/tags/\(v[0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)$#\1#p' | sort -V | tail -1
}
# A custom node is a git URL, or URL@REF to pin a tag, a branch or a commit: sets NODE_URL and NODE_REF (empty: the
# latest commit). The text after the last @ is a pin only when it holds no / and no : (git@host:org/repo has none).
split_node() {
  NODE_URL=$1; NODE_REF=""
  case "$1" in
    *@*) NODE_REF="${1##*@}"
         case "$NODE_REF" in */*|*:*|"") NODE_REF="" ;; *) NODE_URL="${1%@*}" ;; esac ;;
  esac
}
# fetch_node <git url> <pin, or nothing> <folder>: the node's latest commit, or the tag, branch or commit of its pin.
# A failed fetch leaves no folder, so a restart tries again.
fetch_node() {
  if [ -z "$2" ]; then
    if git clone --quiet --depth 1 "$1" "$3" 2>/dev/null; then return 0; fi
  elif (
    if ! { mkdir -p "$3" && cd "$3" && git init --quiet && git remote add origin "$1"; }; then exit 1; fi
    # a tag, a branch or a full commit hash comes alone, in one shallow fetch; a short hash needs the history
    if git fetch --quiet --depth 1 origin "$2" 2>/dev/null; then git checkout --quiet FETCH_HEAD
    else git fetch --quiet --tags origin 2>/dev/null && git checkout --quiet "$2" 2>/dev/null; fi
  ); then
    return 0
  fi
  rm -rf "$3"
  return 1
}

# The trainers, for the profile train, each at the commit the course tested and in its own environment, beside
# ComfyUI's ($VENV: Python 3.13, CUDA 13.0) and never inside it: every uv call names its environment with --python.
#   musubi-tuner in AkaneTendo25's fork (branch ltx-2-dev): LTX 2.5, Z-Image and Qwen-Image-Edit. Its pyproject accepts
#   Python 3.10 to 3.12, and the course trained on PyTorch 2.8.0 for CUDA 12.8.
#   sd-scripts: MOSS-Image, which musubi-tuner does not train. It pins its own transformers and accelerate; its README
#   gives PyTorch 2.8.0 for CUDA 12.8 on Blackwell GPUs, the same build.
MUSUBI=$ROOT/musubi-tuner
MUSUBI_URL=https://github.com/AkaneTendo25/musubi-tuner
MUSUBI_COMMIT=9dc9abc2eb9d9b1884f7bebc21864d018aa1a55f
SDSCRIPTS=$ROOT/sd-scripts
SDSCRIPTS_URL=https://github.com/kohya-ss/sd-scripts
SDSCRIPTS_COMMIT=cb70b96858477e716a2096292ab8aab433277f38   # release v0.12.3
TRAIN_TORCH="torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0"
TRAIN_TORCH_INDEX=https://download.pytorch.org/whl/cu128
wants_trainer() { case "+$(printf '%s' "$PROFILE" | tr ', ' '++')+" in *+train+*|*+all+*) return 0 ;; esac; return 1; }
install_repo() {   # install_repo <folder> <git url> <commit> <what uv installs, from that folder>...
  local dir=$1 url=$2 commit=$3 py=$1/.venv/bin/python
  shift 3
  [ -f "$dir/.venv/.ainvfx_$commit" ] && return 0
  if [ ! -d "$dir/.git" ]; then
    mkdir -p "$dir" && (cd "$dir" && git init --quiet && git remote add origin "$url") || return 1
  fi
  (cd "$dir" && git fetch --quiet --depth 1 origin "$commit" && git checkout --quiet --force FETCH_HEAD) \
    || { warn "trainer: $url could not be downloaded at ${commit:0:7}"; return 1; }
  [ -x "$py" ] || uv venv "$dir/.venv" --python 3.12 --quiet \
    || { warn "trainer: Python 3.12 could not be installed in $dir"; return 1; }
  # PyTorch first, from its own index; PyPI's Linux wheels of 2.8.0 are the same CUDA 12.8 build
  # shellcheck disable=SC2086
  uv pip install --quiet --python "$py" $TRAIN_TORCH --index-url "$TRAIN_TORCH_INDEX" \
    || { sleep 10; uv pip install --quiet --python "$py" $TRAIN_TORCH; } \
    || { warn "trainer: PyTorch 2.8.0 could not be installed in $dir"; return 1; }
  (cd "$dir" && uv pip install --quiet --python "$py" "$@") \
    || { warn "trainer: the requirements of $dir could not be installed"; return 1; }
  # a requirement may have moved PyTorch: the tested build goes back
  # shellcheck disable=SC2086
  uv pip install --quiet --python "$py" $TRAIN_TORCH --index-url "$TRAIN_TORCH_INDEX" \
    || { warn "trainer: PyTorch 2.8.0 could not be put back in $dir"; return 1; }
  date -u +'%F %T' > "$dir/.venv/.ainvfx_$commit"
}
patch_fork() {   # the fork's known bug at that commit: a failed training sample left the transformer in eval mode, so
                 # the next step ran without gradient checkpointing and out of memory (three times on 6 Sept 2026)
  "$MUSUBI/.venv/bin/python" - "$MUSUBI/src/musubi_tuner/ltx2_sampling.py" <<'PY'
import py_compile, sys
path, mark = sys.argv[1], "# ainvfx-runpod"
anchor = 'logger.error("Sampling failed for prompt, skipping: %s", exc, exc_info=True)'
src = open(path, encoding="utf-8").read()
if mark not in src:
    lines = src.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip() == anchor]
    if not hits:
        sys.exit("[AINVFX] Warning: trainer: the sampling fix found nothing to change: the fork's code differs")
    for i in reversed(hits):
        pad = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        lines[i + 1:i + 1] = [pad + 'if getattr(args, "gradient_checkpointing", False):  ' + mark,
                              pad + "    transformer.train()  " + mark]
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    py_compile.compile(path, doraise=True)
PY
}
install_trainers() {   # both trainers, train.py and the train command; returns 1 when training cannot work here
  local t0 py
  t0=$(now)
  command -v uv >/dev/null 2>&1 || { warn "trainer: uv is missing (the install of step 2 did not finish)"; return 1; }
  mkdir -p "$ROOT/ainvfx"
  if curl -fsSL --retry 3 "$REPO_RAW/train.py" -o "$ROOT/ainvfx/train.py.new"; then
    mv -f "$ROOT/ainvfx/train.py.new" "$ROOT/ainvfx/train.py"
  else
    rm -f "$ROOT/ainvfx/train.py.new"
    [ -s "$ROOT/ainvfx/train.py" ] || { warn "trainer: train.py could not be downloaded from $REPO_RAW"; return 1; }
  fi
  say "trainer: musubi-tuner ${MUSUBI_COMMIT:0:7} (LTX 2.5, Z-Image, Qwen-Image-Edit) and sd-scripts ${SDSCRIPTS_COMMIT:0:7} (MOSS-Image), each in its own environment"
  install_repo "$MUSUBI" "$MUSUBI_URL" "$MUSUBI_COMMIT" -e . tensorboard qwen-vl-utils || return 1
  patch_fork || return 1
  install_repo "$SDSCRIPTS" "$SDSCRIPTS_URL" "$SDSCRIPTS_COMMIT" -r requirements.txt || return 1
  for py in "$MUSUBI/.venv/bin/python" "$SDSCRIPTS/.venv/bin/python"; do
    "$py" -c 'import sys, torch; ok = torch.cuda.is_available(); print("[AINVFX] trainer:", sys.argv[1], "· torch", torch.__version__, "· GPU", torch.cuda.get_device_name(0) if ok else "NOT VISIBLE"); sys.exit(0 if ok else 1)' "${py%/.venv/bin/python}" \
      || { warn "trainer: PyTorch does not see the GPU from ${py%/.venv/bin/python}"; return 1; }
  done
  printf '#!/usr/bin/env bash\n# ainvfx-runpod: the training command of this pod (README.md, "Training a LoRA")\nexec %q %q "$@"\n' \
    "$MUSUBI/.venv/bin/python" "$ROOT/ainvfx/train.py" > /usr/local/bin/train && chmod +x /usr/local/bin/train
  say "TRAINERS OK in $(secs "$t0" "$(now)" | cut -d. -f1) s · from your computer: python pod.py train recipes"
}

if [ "$MODE" = "models" ]; then
  say "models only (bash $SELF models) · profile $PROFILE · $(date -u +'%F %T') UTC"
elif [ "$MODE" = "trainer" ]; then
  say "trainers only (bash $SELF trainer) · $(date -u +'%F %T') UTC"
  install_trainers || exit 1
  exit 0
else
  say "bootstrap start · profile $PROFILE · ComfyUI $TAG · Python $PY · $(date -u +'%F %T') UTC"
  say "ainvfx-runpod $TOOLKIT_VERSION"
  say "settings: repository $REPO_RAW · torch '$TORCH' from $TORCH_INDEX · models $MODELS_URL"
fi

# A placeholder Runpod did not substitute (no secret in the account) must not reach Hugging Face:
# an invalid token makes it refuse even public files.
if [ -n "${HF_TOKEN:-}" ] && case "$HF_TOKEN" in *"{{"*) true;; *) false;; esac; then
  say "no Runpod secret named huggingface_token in this account: HF_TOKEN ignored"
  unset HF_TOKEN
fi
# The token, checked once: a refused token is dropped (the public files then come without it), a valid one
# names its Hugging Face account, the one that must accept the gated licences.
if [ -n "${HF_TOKEN:-}" ]; then
  WHO=$(curl -s --max-time 15 -w '\n%{http_code}' -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 2>/dev/null)
  case "$(printf '%s\n' "$WHO" | tail -n 1)" in
    200) HF_USER=$(printf '%s\n' "$WHO" | sed '$d' | python3 -c "import json, sys; print(json.load(sys.stdin).get('name', ''))" 2>/dev/null) ;;
    401) warn "Hugging Face refuses this token (401): it is ignored, so the gated files will be skipped. Create a new Read token (huggingface.co, Settings, Access Tokens) and store it again as the Runpod secret huggingface_token"
         unset HF_TOKEN ;;
  esac
fi
if [ -n "${HF_TOKEN:-}" ]; then
  say "HF_TOKEN present${HF_USER:+, Hugging Face account $HF_USER}: the gated files of the profile download once that account has accepted their licence (the repos are named with the models plan)"
else
  say "no HF_TOKEN: the gated files of the profile will be skipped (their repos are named with the models plan); the public files download without it"
fi

if [ "$MODE" != "models" ]; then   # steps 0 to 3; the models mode goes straight to step 4
# ---------------------------------------------------------------- 0. SSH and JupyterLab now
if [ -x /start.sh ] && ! pgrep -f "jupyter lab" >/dev/null 2>&1; then
  say "step 0/5 starting Runpod's /start.sh in the background (SSH, JupyterLab on port 8888)"
  nohup /start.sh >> $ROOT/runpod-start.log 2>&1 &
  START_PID=$!
else
  START_PID=""
fi

# ---------------------------------------------------------------- 1. health check
say "step 1/5 health check"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)
  GPU_NAME=$(echo "$GPU_LINE" | awk -F', ' '{print $1}')
  GPU_MEM=$(echo "$GPU_LINE" | awk -F', ' '{print $2}')
  DRV_FULL=$(echo "$GPU_LINE" | awk -F', ' '{print $3}')
  case "$GPU_MEM" in
    [0-9]*) ;;
    *)  # a MIG slice cannot read the card's memory from its container: its size is in its profile
        # name, as `nvidia-smi -L` lists it ("  MIG 1g.34gb  Device 0: ..."). PyTorch gives the exact VRAM in step 2.
        MIG=$(nvidia-smi -L 2>/dev/null | sed -n 's/^[[:space:]]*MIG \([^[:space:]]*\).*/\1/p' | head -1)
        MIG_GB=$(echo "$MIG" | grep -o '[0-9][0-9]*gb' | head -1 | sed 's/gb$//')
        if [ -n "$MIG_GB" ]; then
          GPU_MEM="MIG slice $MIG, $MIG_GB GB"
        elif [ -n "$MIG" ]; then
          GPU_MEM="MIG slice $MIG (its VRAM: see step 2)"
        else
          GPU_MEM="VRAM not readable here (see step 2)"
        fi ;;
  esac
  say "GPU: $GPU_NAME, $GPU_MEM, $DRV_FULL"
  DRV=$(echo "$DRV_FULL" | cut -d. -f1)
  if [ -n "$DRV" ] && [ "$DRV" -lt 580 ] 2>/dev/null; then
    warn "the driver $DRV is older than 580: CUDA 13 kernels will not run, int8 models will be slow. Terminate this pod and create another."
  fi
else
  warn "nvidia-smi NOT FOUND: no GPU visible. Terminate this pod and create another."
fi
say "CPU: $(nproc) cores · RAM: $(free -g | awk '/Mem:/ {print $2}') GB · disk free on $ROOT: $(df -BG $ROOT | awk 'NR==2 {print $4}')"

if [ "$HEALTHCHECK" = "1" ]; then
  T0=$(now); dd if=/dev/zero of=$ROOT/.probe bs=1M count=2048 oflag=direct status=none 2>/dev/null; T1=$(now)
  WR=$(mbps 2147483648 "$(secs "$T0" "$T1")")
  T0=$(now); dd if=$ROOT/.probe of=/dev/null bs=1M iflag=direct status=none 2>/dev/null; T1=$(now)
  RD=$(mbps 2147483648 "$(secs "$T0" "$T1")")
  rm -f $ROOT/.probe
  say "disk: write $WR MB/s · read $RD MB/s"
  [ "$RD" -lt 300 ] 2>/dev/null && warn "disk read under 300 MB/s: models will load slowly. Consider another pod."
else
  say "disk measurement skipped (AINVFX_HEALTHCHECK=0)"
fi


# ---------------------------------------------------------------- 2. install
say "step 2/5 install (uv, Python $PY, PyTorch from $TORCH_INDEX, ComfyUI $TAG)"
command -v git  >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git)
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || pip install -q uv
fi
say "uv $(uv --version 2>/dev/null | awk '{print $2}')"
if [ ! -x $VENV/bin/python ]; then
  uv venv $VENV --python "$PY" --quiet || { sleep 10; uv venv $VENV --python "$PY" --quiet; } || {
    fail "PYTHON $PY COULD NOT BE INSTALLED on this machine (the lines above). Terminate this pod and create a new one: it runs on another machine."
    hold
  }
fi
# shellcheck disable=SC1091
source $VENV/bin/activate
# The custom nodes of this pod: those custom_nodes.json lists under the profile's names, then AINVFX_CUSTOM_NODES,
# each once. The file comes from the repository release path, as models.json and train.py do.
PROFILE_NODES=""
if curl -fsSL --retry 3 "$REPO_RAW/custom_nodes.json" -o $ROOT/custom_nodes.json.new 2>/dev/null; then
  mv -f $ROOT/custom_nodes.json.new $ROOT/custom_nodes.json
else
  warn "no custom_nodes.json at $REPO_RAW: the profile's own custom nodes are skipped (AINVFX_CUSTOM_NODES still installs)"
fi
rm -f $ROOT/custom_nodes.json.new
if [ -s $ROOT/custom_nodes.json ]; then
  PROFILE_NODES=$(python - $ROOT/custom_nodes.json "$PROFILE" <<'PY' 2>/dev/null
import json, re, sys
lists = {k: v for k, v in json.load(open(sys.argv[1])).items() if not k.startswith("_") and isinstance(v, list)}
names = [p for p in re.split(r"[+,\s]+", sys.argv[2].strip()) if p]
names = list(lists) if "all" in names else names
print(" ".join(url for p in names for url in lists.get(p, [])))
PY
  )
fi
NODES=""
for url in $PROFILE_NODES $CUSTOM_NODES; do
  case " $NODES " in *" $url "*) ;; *) NODES="${NODES:+$NODES }$url" ;; esac
done
[ -n "$NODES" ] && say "custom nodes: $NODES"
# AINVFX_COMFY_TAG=latest: the newest release, read once. The pod keeps the release it read first, so a restart never
# changes ComfyUI in the middle of a session; a new pod reads again. A pinned tag or a branch forgets that choice.
if [ "$TAG" = latest ]; then
  if [ -s $VENV/.ainvfx_comfy_latest ]; then
    TAG=$(cat $VENV/.ainvfx_comfy_latest)
  else
    TAG=$(latest_comfy_tag)
    if [ -z "$TAG" ]; then
      TAG=master
      warn "ComfyUI's newest release could not be read from GitHub: installing the latest commit of master instead"
    else
      printf '%s\n' "$TAG" > $VENV/.ainvfx_comfy_latest
    fi
  fi
  say "ComfyUI: the newest release is $TAG (AINVFX_COMFY_TAG=latest; a tag there pins a release)"
else
  rm -f $VENV/.ainvfx_comfy_latest
fi
# One marker per set of install settings. Runpod restarts a pod whose settings are edited: another ComfyUI tag,
# PyTorch or list of custom nodes then installs again, and the same settings skip the install.
MARK=$VENV/.ainvfx_install_${TAG}_py${PY}_$(printf '%s|%s|%s' "$TORCH" "$TORCH_INDEX" "$NODES" | cksum | cut -d' ' -f1)
if [ ! -f "$MARK" ] || [ ! -f $COMFY/main.py ]; then
  install_torch || {
    fail "PYTORCH COULD NOT BE DOWNLOADED on this machine: the network of this host timed out (the lines above). Your settings are not the cause. Terminate this pod and create a new one, which runs on another machine: python pod.py down, then python pod.py up $PROFILE; or Terminate in the console, then deploy again from the template."
    hold
  }
  # git init + fetch instead of git clone: works in a folder that already holds models (a restart)
  if [ ! -d $COMFY/.git ]; then
    mkdir -p $COMFY
    (cd $COMFY && git init --quiet && git remote add origin "$COMFY_URL") \
      || warn "git init of ComfyUI failed"
  fi
  (cd $COMFY && git fetch --quiet --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG" && git checkout --quiet "$TAG") \
    || (cd $COMFY && git fetch --quiet --depth 1 origin "$TAG" && git checkout --quiet FETCH_HEAD) \
    || (cd $COMFY && git fetch --quiet --tags origin && git checkout --quiet "$TAG") \
    || warn "could not check out ComfyUI $TAG"
  uvi -r $COMFY/requirements.txt || warn "ComfyUI requirements failed"
  # the Manager (ComfyUI's Extensions button): its own package, pinned by ComfyUI's manager_requirements.txt
  if [ -f $COMFY/manager_requirements.txt ]; then
    uvi -r $COMFY/manager_requirements.txt || warn "the Manager could not be installed, so ComfyUI shows no Extensions button. On the pod: uv pip install -r $COMFY/manager_requirements.txt, then restart ComfyUI"
  fi
  # Comfy Agent, Comfy's agent panel (a ComfyUI with agent_requirements.txt: v0.47 and later). Installed whatever
  # AINVFX_COMFY_AGENT says, as the Manager is: ComfyUI loads it only with --enable-agent. The file names a bare
  # comfy-agent, which brings no comfy-cli, and the agent does not start without one: the go-nonfree extra adds
  # comfy-agent-go at the same version and the comfy-cli build it is tested with, as ComfyUI's own log says to install it.
  if [ -f $COMFY/agent_requirements.txt ]; then
    uvi -r $COMFY/agent_requirements.txt "comfy-agent[go-nonfree]" || warn "Comfy Agent could not be installed, so ComfyUI cannot start it. On the pod: uv pip install -r $COMFY/agent_requirements.txt 'comfy-agent[go-nonfree]', then restart ComfyUI"
  fi
  uvi -U huggingface_hub || warn "huggingface_hub install failed: model downloads will fail"
  # the custom nodes (the profile's, then AINVFX_CUSTOM_NODES): cloned into custom_nodes, their requirements installed
  for item in $NODES; do
    split_node "$item"
    name=$(basename "${NODE_URL%.git}")
    if [ ! -d "$COMFY/custom_nodes/$name" ]; then
      if fetch_node "$NODE_URL" "$NODE_REF" "$COMFY/custom_nodes/$name"; then
        say "custom node $name installed (${NODE_REF:-its latest commit})"
      else
        warn "custom node $NODE_URL could not be cloned${NODE_REF:+ at $NODE_REF}"
      fi
    fi
    [ -f "$COMFY/custom_nodes/$name/requirements.txt" ] && (uvi -r "$COMFY/custom_nodes/$name/requirements.txt" \
        || warn "the requirements of $name failed")
  done
  if [ -f $COMFY/main.py ]; then
    if python - <<'PY'
import torch, sys
ok = torch.cuda.is_available()
cu = torch.version.cuda or "0"
try:      # the VRAM as PyTorch sees it, exact on every GPU, a MIG slice included; never fatal
    vram = " · {:.0f} MiB of VRAM".format(torch.cuda.get_device_properties(0).total_memory / 2**20) if ok else ""
except Exception:
    vram = ""
print("[AINVFX] torch", torch.__version__, "cuda", cu, "GPU", (torch.cuda.get_device_name(0) if ok else "NOT VISIBLE") + vram)
if not ok:
    print("[AINVFX] Warning: the GPU is not visible from PyTorch. Terminate this pod and create another.")
    sys.exit(1)
if tuple(int(x) for x in cu.split(".")[:2]) < (13, 0):
    print("[AINVFX] Warning: CUDA", cu, "under 13.0: int8 kernels off, everything slow.")
PY
    then
      date -u +'%F %T' > "$MARK"
    else
      fail "PYTORCH DOES NOT START, OR DOES NOT SEE THE GPU, on this machine (the lines above). Terminate this pod and create a new one: it runs on another machine."
      hold
    fi
  fi
else
  say "install already done ($(cat "$MARK") UTC)"
fi
if [ ! -f $COMFY/main.py ]; then
  fail "COMFYUI IS NOT INSTALLED ($COMFY/main.py missing: the lines above say why). Terminate this pod and create a new one."
  hold
fi
say "ComfyUI $(cd $COMFY 2>/dev/null && git describe --tags 2>/dev/null || echo '?') in $COMFY · environment $VENV"

# ---------------------------------------------------------------- 3. start ComfyUI
say "step 3/5 start ComfyUI on port $PORT"
mkdir -p $COMFY/models/diffusion_models $COMFY/models/text_encoders $COMFY/models/loras \
         $COMFY/models/model_patches $COMFY/models/upscale_models $COMFY/models/latent_upscale_models \
         $COMFY/models/geometry_estimation $COMFY/models/checkpoints $COMFY/models/frame_interpolation \
         $COMFY/input $COMFY/output
# The Manager installs node packs from its Extensions button. ComfyUI listens on 0.0.0.0 for Runpod's proxy, and from such
# an address the Manager installs nothing unless its network_mode is personal_cloud (ComfyUI-Manager's security policy:
# installs need risk level middle+). A pod is a one-off machine for one person, so installs are on by default (Adrien,
# 5 Nov 2026); anyone with the pod's address can then install a node pack on it. The key is set before every start.
MANAGER_CFG=$COMFY/user/__manager/config.ini
mkdir -p "$(dirname "$MANAGER_CFG")"
if [ ! -f "$MANAGER_CFG" ]; then
  printf '[default]\nnetwork_mode = personal_cloud\nsecurity_level = normal\n' > "$MANAGER_CFG"
elif grep -q '^network_mode' "$MANAGER_CFG"; then
  sed -i 's/^network_mode *=.*/network_mode = personal_cloud/' "$MANAGER_CFG"
else
  printf 'network_mode = personal_cloud\n' >> "$MANAGER_CFG"
fi
# ComfyUI's flags. Comfy Agent (--enable-agent) when AINVFX_COMFY_AGENT is 1 and this ComfyUI has it: an older tag
# stops on a flag it does not know. The agent answers a page opened on the pod's own address only (pod.py tunnel).
COMFY_FLAGS=(--listen 0.0.0.0 --port "$PORT" --enable-manager --preview-method auto)
if [ "$COMFY_AGENT" = "1" ]; then
  if [ -f $COMFY/agent_requirements.txt ]; then
    COMFY_FLAGS+=(--enable-agent)
  else
    warn "AINVFX_COMFY_AGENT=1, but ComfyUI $TAG has no Comfy Agent (v0.47.0 and later have it): ComfyUI starts without it"
  fi
fi
if ! curl -fs "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then
  (cd $COMFY && nohup python main.py "${COMFY_FLAGS[@]}" >> $ROOT/comfy.log 2>&1 &)
  for _ in $(seq 1 60); do
    sleep 3
    curl -fs "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1 && break
  done
fi
if curl -fs "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then
  say "COMFYUI UP · $PROXY"
  # the frontend shows the Extensions button only when the Manager reports its own flag (supports_csrf_post)
  if curl -fs "http://127.0.0.1:$PORT/features" 2>/dev/null | grep -q supports_csrf_post; then
    say "MANAGER ON · the Extensions button installs node packs on this pod"
  else
    warn "the Manager did not load, so ComfyUI shows no Extensions button: see /workspace/comfy.log"
  fi
  # the proxy, as a browser sees it: Runpod routes <pod id>-8188 to this container
  if curl -fs --max-time 15 "$PROXY/system_stats" >/dev/null 2>&1; then
    say "PROXY OK · $PROXY answers from outside"
  else
    warn "the proxy address does not answer yet ($PROXY): it can take a minute after COMFYUI UP"
  fi
  # Comfy Agent starts in about 15 s after ComfyUI; its state is the `agent` value of /features.
  case " ${COMFY_FLAGS[*]} " in *" --enable-agent "*)
    AGENT_STATE=""
    for _ in $(seq 1 30); do
      AGENT_STATE=$(curl -fs "http://127.0.0.1:$PORT/features" 2>/dev/null | python -c 'import json, sys
a = json.load(sys.stdin).get("agent") or {}
print(a.get("state", ""), a.get("reason") or "")' 2>/dev/null)
      case "$AGENT_STATE" in ready*|failed*) break ;; esac
      sleep 2
    done
    case "$AGENT_STATE" in
      ready*) say "AGENT ON · Comfy Agent answers a page opened on the pod's own address only: python pod.py tunnel, then http://127.0.0.1:8188" ;;
      *) warn "Comfy Agent did not start (${AGENT_STATE:-no answer}): the lines with [agent-event] in $ROOT/comfy.log say why" ;;
    esac ;;
  esac
else
  warn "ComfyUI did not start within 3 minutes: read $ROOT/comfy.log (JupyterLab or ssh)"
fi
else   # models mode: the environment the first run built
  if [ -f $VENV/bin/activate ]; then
    # shellcheck disable=SC1091
    source $VENV/bin/activate
  else
    warn "no environment in $VENV: this pod never finished its install, so the models cannot be downloaded from here"
    exit 1
  fi
fi   # end of steps 0 to 3

# ---------------------------------------------------------------- 4. models
say "step 4/5 models of profile $PROFILE"
MODELS_JSON=$ROOT/models.json
MODELS_SRC=$(printf '%s' "$MODELS_URL" | sed -E \
  -e 's#^https?://drive\.google\.com/(file/d/|open\?id=)([A-Za-z0-9_-]+).*#https://drive.google.com/uc?export=download\&id=\2#' \
  -e 's#^https?://github\.com/([^/]+)/([^/]+)/blob/#https://raw.githubusercontent.com/\1/\2/#' \
  -e '/dropbox\.com/s#([?&])dl=0#\1dl=1#')   # a share link becomes the file itself
curl -fsSL --retry 3 "$MODELS_SRC" -o "$MODELS_JSON.new" \
  && python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert isinstance(d["profiles"], dict) and isinstance(d["files"], dict)' "$MODELS_JSON.new" 2>/dev/null \
  && mv -f "$MODELS_JSON.new" "$MODELS_JSON"; rm -f "$MODELS_JSON.new"
if [ ! -s "$MODELS_JSON" ]; then
  warn "no models.json at $MODELS_URL (no file, or a web page instead of the file: give a raw link or a share link to the file): no model downloaded. Use the Manager's model library."
else
  mkdir -p "$STAGE"
  # The plan first: which files are missing, their number and their size, so every download line says
  # where it stands. Each missing gated file is checked first (one HEAD request with the token), so a licence
  # not yet accepted is told with its page instead of failing a download. Every row ends with its state:
  # todo, present, notoken (gated, no token), gated (licence not accepted) or missing (path gone).
  LIST=$ROOT/models.list
  GATED_INFO=$ROOT/models.gated   # repo|files|waiting|mode, one line per gated repo of the profile
  python - "$MODELS_JSON" "$PROFILE" "$COMFY/models" "$GATED_INFO" > "$LIST" <<'PY'
import json, os, re, sys, urllib.error, urllib.parse, urllib.request
spec = json.load(open(sys.argv[1]))
files, profiles, root, token = spec["files"], spec["profiles"], sys.argv[3], os.environ.get("HF_TOKEN", "")
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None                 # a redirect to the file's storage already means "allowed"
opener = urllib.request.build_opener(NoRedirect)
def access(repo, path):
    """todo, gated, missing, or todo again when the check itself fails (the download then decides)."""
    req = urllib.request.Request("https://huggingface.co/%s/resolve/main/%s" % (repo, urllib.parse.quote(path)),
                                 method="HEAD", headers={"Authorization": "Bearer " + token} if token else {})
    try:
        opener.open(req, timeout=20).close()
        return "todo"
    except urllib.error.HTTPError as e:
        if 300 <= e.code < 400:
            return "todo"
        if e.code in (401, 403) and e.headers.get("X-Error-Code") == "GatedRepo":
            return "gated"
        if e.code == 404:
            return "missing"
        return "todo"
    except Exception:
        return "todo"
def resolve(name, seen=()):
    out = []
    for item in profiles[name]:
        if item.startswith("@"):
            if item[1:] not in seen:
                out += resolve(item[1:], seen + (name,))
        else:
            out.append(item)
    return out
wanted = [p for p in re.split(r"[+,\s]+", sys.argv[2].strip()) if p]
if "all" in wanted:                                   # all: every profile but those of not_in_all, unless named
    wanted = [p for p in profiles if p not in spec.get("not_in_all", []) or p in wanted]
unknown = [p for p in wanted if p not in profiles and p != "train"]   # train: the trainers, no file at start
if unknown:
    sys.stderr.write("unknown profile(s) ignored: %s (known: %s)\n" % (", ".join(unknown), ", ".join(profiles)))
keys = []
for p in wanted:
    if p not in profiles:
        continue
    for k in resolve(p):
        if k not in keys:
            keys.append(k)
rows = []
for k in keys:
    f = files[k]
    name = os.path.basename(f["path"])
    present = os.path.isfile(os.path.join(root, f["dir"], name)) and os.path.getsize(os.path.join(root, f["dir"], name)) > 0
    gated = bool(f.get("gated"))
    if present:
        state = "present"
    elif gated and not token:
        state = "notoken"
    elif gated:
        state = access(f["repo"], f["path"])
    else:
        state = "todo"
    rows.append([f["repo"], f["path"], f["dir"], "1" if gated else "0", str(f.get("gb", "?")), state, f.get("gb") or 0])
gated_repos = {}
for r in rows:
    if r[3] == "1":
        g = gated_repos.setdefault(r[0], {"n": 0, "wait": 0})
        g["n"] += 1
        if r[5] in ("gated", "notoken"):
            g["wait"] += 1
def approval(repo):
    """auto (approved at once), manual (the authors decide), open, or unknown: the repo's gated field on the API."""
    req = urllib.request.Request("https://huggingface.co/api/models/" + repo,
                                 headers={"Authorization": "Bearer " + token} if token else {})
    try:
        g = json.load(urllib.request.urlopen(req, timeout=20)).get("gated")
    except Exception:
        return "unknown"
    return "auto" if g == "auto" else "manual" if g == "manual" else "open" if g is False else "unknown"
with open(sys.argv[4], "w") as out:
    for repo, g in gated_repos.items():
        out.write("%s|%d|%d|%s\n" % (repo, g["n"], g["wait"], approval(repo) if g["wait"] else "accepted"))
todo = [r for r in rows if r[5] == "todo"]
n_todo = len(todo)
gb_todo = round(sum(r[6] for r in todo), 1)
k, before = 0, 0.0
for r in rows:
    if r[5] == "todo":
        k += 1
        print("|".join(r[:5] + [str(k), str(n_todo), "%.1f" % before, "%.1f" % gb_todo, r[5]]))
        before += r[6]
    else:
        print("|".join(r[:5] + ["", str(n_todo), "", "%.1f" % gb_todo, r[5]]))
PY
  N_ALL=$(grep -c . "$LIST" 2>/dev/null); N_ALL=${N_ALL:-0}
  N_TODO=$(head -1 "$LIST" 2>/dev/null | cut -d'|' -f7); N_TODO=${N_TODO:-0}
  GB_TODO=$(head -1 "$LIST" 2>/dev/null | cut -d'|' -f9); GB_TODO=${GB_TODO:-0}
  # the rest of the plan, by state: present, gated without a token, waiting for a licence, moved
  PLAN_REST=$(awk -F'|' '{n[$10]++} END {s = ""
    if (n["present"]) s = s " · " n["present"] " already present"
    if (n["notoken"]) s = s " · " n["notoken"] " gated, no token"
    if (n["gated"])   s = s " · " n["gated"] " waiting for a licence"
    if (n["missing"]) s = s " · " n["missing"] " moved"
    print s}' "$LIST")
  say "models: $N_ALL files in profile $PROFILE · $N_TODO to download ($GB_TODO GB)$PLAN_REST"
  if [ -s "$GATED_INFO" ]; then   # the gated repos of this profile, by name, and what their licence takes
    while IFS='|' read -r grepo gn gwait gmode; do
      case "$gmode" in
        accepted) say "models: gated repo $grepo · $gn file(s) · licence accepted${HF_USER:+ by $HF_USER}" ;;
        *) say "models: gated repo $grepo · $gn file(s), $gwait waiting · $(mode_text "$gmode") · https://huggingface.co/$grepo" ;;
      esac
    done < "$GATED_INFO"
  fi
  TOTAL=0; DONE=0; BYTES_ALL=0; T_ALL0=$(now); SPEED_JUDGED=0
  while IFS='|' read -r repo path dir _ gb k n_todo gb_before gb_todo state; do
    [ -z "$repo" ] && continue
    TOTAL=$((TOTAL+1))
    name=$(basename "$path")
    dest=$COMFY/models/$dir
    mkdir -p "$dest"
    if [ -s "$dest/$name" ]; then
      DONE=$((DONE+1)); continue
    fi
    case "$state" in
      notoken)
        say "models: SKIPPED $name (gated repo $repo, no HF_TOKEN): https://huggingface.co/$repo"
        SKIPPED=$((SKIPPED+1)); NOTOKEN_REPOS="$NOTOKEN_REPOS $repo"; continue ;;
      gated)
        say "models: WAITING $name · its licence is not accepted yet: https://huggingface.co/$repo"
        WAITING=$((WAITING+1)); NEED_REPOS="$NEED_REPOS $repo"; continue ;;
      missing)
        warn "models: $path is no longer in $repo (moved or renamed): models.json needs an update"
        continue ;;
    esac
    say "models $k/$n_todo · $gb_before of $gb_todo GB done · downloading $name ($gb GB) from $repo"
    T0=$(now)
    if hf download "$repo" "$path" --local-dir "$STAGE" >/dev/null 2>&1 && [ -s "$STAGE/$path" ]; then
      T1=$(now)
      BYTES=$(stat -c %s "$STAGE/$path" 2>/dev/null || echo 0)
      SECS=$(secs "$T0" "$T1" | cut -d. -f1)
      mv -f "$STAGE/$path" "$dest/$name"
      DONE=$((DONE+1)); BYTES_ALL=$((BYTES_ALL+BYTES))
      SPEED=$(mbps "$BYTES" "$(secs "$T0" "$T1")")
      # where we stand: GB done of the plan, percent, and the time left at the average speed so far
      PROGRESS=$(python3 - "$gb_before" "$gb" "$gb_todo" "$BYTES_ALL" "$T_ALL0" "$T1" <<'PY'
import sys
before, gb, total, bytes_all, t0, t1 = [float(x) if x not in ("?", "") else 0.0 for x in sys.argv[1:]]
done = before + gb
pct = int(100 * done / total) if total else 100
avg = bytes_all / 1e6 / max(t1 - t0, 0.001)            # MB/s over every download so far
left = max(total - done, 0.0)
eta = int(left * 1000 / avg) if avg > 0 else 0
when = "done" if left <= 0.05 else ("about %d min %02d s left" % (eta // 60, eta % 60) if eta >= 60 else "about %d s left" % eta)
print("%.1f of %.1f GB (%d%%) · %s" % (done, total, pct, when))
PY
)
      say "models $k/$n_todo · $name in $SECS s · $SPEED MB/s · $PROGRESS"
      # the speed judgement, once, on the first file over 1 GB (small files measure latency, not speed)
      if [ "$SPEED_JUDGED" = "0" ] && [ "$BYTES" -gt 1000000000 ]; then
        SPEED_JUDGED=1
        [ "$SPEED" -lt 50 ] 2>/dev/null && warn "download under 50 MB/s: the models of this profile could take over 20 minutes. Consider another pod."
      fi
    else
      case "$(hf_state "$repo" "$path")" in
        gated)
          say "models: WAITING $name · its licence is not accepted yet: https://huggingface.co/$repo"
          WAITING=$((WAITING+1)); NEED_REPOS="$NEED_REPOS $repo" ;;
        missing)
          warn "download failed: $path is no longer in $repo (moved or renamed): models.json needs an update" ;;
        *)
          warn "download failed: $name from $repo (network): bash $SELF models tries again" ;;
      esac
    fi
  done < "$LIST"
  rm -rf "$STAGE"
  T_ALL1=$(now)
  TOTALS=""
  [ "$BYTES_ALL" -gt 0 ] && TOTALS=" · $((BYTES_ALL/1000000000)) GB downloaded in $(secs "$T_ALL0" "$T_ALL1" | cut -d. -f1) s ($(mbps "$BYTES_ALL" "$(secs "$T_ALL0" "$T_ALL1")") MB/s)"
  SK=""; [ "$SKIPPED" -gt 0 ] 2>/dev/null && SK=" · $SKIPPED skipped (gated, no token)"
  [ "$WAITING" -gt 0 ] 2>/dev/null && SK="$SK · $WAITING waiting for a licence (the pages are listed at the end)"
  say "MODELS DONE $DONE/$TOTAL present$SK · $(du -sh $COMFY/models 2>/dev/null | cut -f1) on disk$TOTALS"
  say "press r in ComfyUI to refresh the model lists"
fi
if [ "$MODE" = "models" ]; then
  access_summary
  sleep 1   # lets the log copy catch up before the prompt returns
  exit 0
fi
if wants_trainer; then
  install_trainers || warn "the trainers are not installed (the lines above say why). ComfyUI works; bash $SELF trainer tries again"
fi

# ---------------------------------------------------------------- 5. self-test, then READY
say "step 5/5 self-test"
SELFTEST_FILES="diffusion_models/moss_image_sft_int8_convrot.safetensors text_encoders/qwen3.5_9b_w4a8_gptq.safetensors vae/flux2-vae_small.safetensors"
MISSING=""
for f in $SELFTEST_FILES; do [ -s "$COMFY/models/$f" ] || MISSING="$MISSING $(basename "$f")"; done
if [ "$SELFTEST" != "1" ]; then
  say "self-test skipped (AINVFX_SELFTEST=$SELFTEST)"
elif [ -n "$MISSING" ]; then
  say "self-test skipped: the test image needs the MOSS-Image files of the image profile, and this pod (profile $PROFILE) lacks$MISSING. Nothing is wrong: add image to the profile for the test image"
elif ! curl -fs "http://127.0.0.1:$PORT/system_stats" >/dev/null 2>&1; then
  warn "self-test skipped: ComfyUI does not answer (read $ROOT/comfy.log)"
else
  python - "$PORT" <<'PY'
# A thank-you poster from MOSS-Image (Apache 2.0): a title, the repository's address and eight VFX stills, placed
# with MOSS-Image's layout prompt (the JSON that the core node MOSSImageLayoutPrompt writes). Sampling settings
# from the official template image_moss_image_t2i_bboxes.
import json, math, sys, time, urllib.request
W = H = 1024
def box(y0, x0, y1, x1):   # 0 to 1000 [y0, x0, y1, x1] -> pixel edges, origin at the canvas centre
    return [math.floor(y0 * H / 1000) - H // 2, math.floor(x0 * W / 1000) - W // 2,
            math.ceil(y1 * H / 1000) - H // 2, math.ceil(x1 * W / 1000) - W // 2]
stills = [
    "a wildfire wall of flames consuming a pine forest at night, swirling embers",
    "a colossal storm wave crashing over a stone lighthouse, spray frozen mid-air",
    "a high-speed macro photograph of an orange juice splash, suspended droplets and pulp on black",
    "a green aurora over a frozen lake, cracked turquoise ice in the foreground",
    "a red sports car racing down a rainy neon-lit city street at night, wet reflections, motion blur",
    "an erupting volcano, a glowing lava river under an ash cloud split by lightning",
    "purple and teal smoke billowing through an abandoned industrial hall, volumetric god rays",
    "a snowy mountain ridge at golden hour, a blizzard of windblown snow, a warm lens flare",
]
def item(label, caption, bbox, text=None, palette=None):   # the key order of MOSSImageLayoutPrompt's output
    it = {"label": label, "caption": caption}
    if text:
        it["text"] = text
    if palette:
        it["palette"] = palette
    it["bbox"] = bbox
    return it
items = [item("text", "A bold white sans-serif title centred across the top of the poster, one line, crisp and perfectly legible",
              box(40, 40, 140, 960), "Thank you for using ainvfx-runpod", ["#FFFFFF"]),
         item("text", "A smaller golden monospace web address centred under the title, crisp and perfectly legible",
              box(150, 220, 195, 780), "github.com/AInVFX/ainvfx-runpod", ["#F5B800"])]
for i, still in enumerate(stills):
    row, col = divmod(i, 4)
    items.append(item("object", "A photorealistic cinematic film still: " + still,
                      box(225 + row * 385, 30 + col * 237, 600 + row * 385, 257 + col * 237)))
layout = json.dumps({"summary": {"caption": (
    "A premium cinematic poster on a deep charcoal background. At the top, a large white title and a golden web address. "
    "Below, a clean grid of eight hyperrealistic film stills of visual effects, two rows of four, separated by thin dark "
    "gutters: fire, an ocean wave, a liquid splash, an aurora over ice, a car in neon rain, a volcano, coloured smoke, "
    "a blizzard. Diverse lighting and palettes, sharp focus, rich detail, high dynamic range.")},
    "items": items, "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}, separators=(",", ":"))
prompt = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "moss_image_sft_int8_convrot.safetensors", "weight_dtype": "default"}},
 "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3.5_9b_w4a8_gptq.safetensors", "type": "moss_image", "device": "default"}},
 "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae_small.safetensors"}},
 "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": layout}},
 "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"}},
 "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": W, "height": H, "batch_size": 1}},
 "7": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 25, "cfg": 2.5, "sampler_name": "er_sde", "scheduler": "simple",
       "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
 "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
 "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ainvfx_selftest", "images": ["8", 0]}},
}
#--- end of the graph
def call(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (sys.argv[1], path), headers={"Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())
t0 = time.time()
try:
    pid = call("/prompt", {"prompt": prompt, "client_id": "ainvfx-bootstrap"})["prompt_id"]
except Exception as e:
    print("[AINVFX] Warning: SELFTEST could not queue the test image:", str(e)[:300]); sys.exit(0)
while time.time() - t0 < 300:
    time.sleep(2)
    try:
        h = call("/history/" + pid).get(pid)
    except Exception:
        h = None
    if h:
        st = h.get("status", {})
        if st.get("status_str") == "error":
            msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
            detail = msgs[-1][1].get("exception_message", "?")[:300] if msgs else "?"
            print("[AINVFX] Warning: SELFTEST failed:", detail); sys.exit(0)
        outs = [i for o in h.get("outputs", {}).values() for i in o.get("images", [])]
        if outs:
            print("[AINVFX] SELFTEST OK · MOSS-Image %d x %d, 25 steps, in %.1f s (models loaded from disk) · output/%s"
                  % (W, H, time.time() - t0, outs[0].get("filename")))
            sys.exit(0)
print("[AINVFX] Warning: SELFTEST did not finish within 5 minutes: read /workspace/comfy.log")
PY
fi

access_summary
# JupyterLab runs only when the pod was created with "Start Jupyter notebook" on (pod.py always asks for it).
# Runpod then sets JUPYTER_PASSWORD, the page's token; the link carries it, so one click opens JupyterLab, and
# pod.py pull reads it from here. Like the ComfyUI address, the line opens the pod to whoever reads it.
if pgrep -f "jupyter-lab|jupyter lab" >/dev/null 2>&1; then
  if [ -n "${JUPYTER_PASSWORD:-}" ]; then JL="JupyterLab $JUPYTER/lab?token=$JUPYTER_PASSWORD"; else JL="JupyterLab $JUPYTER"; fi
else
  JL="JupyterLab off (the pod was created without « Start Jupyter notebook »)"
fi
say "READY · ComfyUI $PROXY · $JL · log $LOG"
say "remember: terminate the pod when you are done"
if [ -n "$START_PID" ]; then
  wait "$START_PID"
fi
sleep infinity
