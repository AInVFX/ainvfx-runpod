# ainvfx-runpod: architecture

This document explains how ainvfx-runpod is built and where each part lives, for anyone who maintains the code. [README.md](README.md) is the user guide. A change to the code updates this file in the same commit.

## 1. What ainvfx-runpod does

ainvfx-runpod sets up ComfyUI and its models on a rented Runpod GPU, then terminates the pod when the work is done, so nothing stays on Runpod and nothing more is billed. Three programs share the work:

- **`pod.py`** runs on the user's computer. It creates the pod through Runpod's API, follows its log until the pod is ready, moves files in and out, and terminates the pod.
- **`bootstrap.sh`** runs on the pod, as the container's start command. It installs ComfyUI, downloads the models, installs the trainers and renders a test image.
- **`train.py`** runs on the pod, as the `train` command. It trains LoRAs in the background, with musubi-tuner or sd-scripts.

Three data files drive them: **`settings.env`** holds every choice the pod makes, **`models.json`** lists every model file, grouped in profiles and training families, and **`custom_nodes.json`** lists the custom nodes each profile installs.

## 2. Words used here and in the code

| Word | Meaning |
|---|---|
| Pod | A Runpod container with a GPU, rented by the second. Its container disk holds everything and is erased when the pod is terminated. |
| Template | The public Runpod template `4i789znkrd` ("AInVFX bootcamp ComfyUI"): the container image, the ports, the environment variables and the start command. Every pod is created from it, in the browser or by `pod.py`. |
| Release | A git tag `vX.Y.Z` of this repository. |
| Release path | `AINVFX_REPO_RAW`: the raw GitHub URL a pod takes `bootstrap.sh`, `models.json` and `train.py` from. The template names `https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/latest`, a branch that the workflow `latest.yml` moves to each published release. |
| Profile | A named set of model files in `models.json`: `image`, `3d`, `video`, `audio`, `train`. `AINVFX_PROFILE` joins several with `+`. |
| Training family | The base files of one kind of training (`zimage`, `qwen_edit`, `moss`, `ltx`), named by role in the `training` part of `models.json`. The first run that needs them downloads them. |
| Recipe | One kind of LoRA in `train.py`: its training family, its data, its trainer and its settings. |
| Run | One training job, written into `ComfyUI/output/train/<run>/`. A chain (`--then`) is one job with several stages, one run each. |
| Record | What `pod.py` keeps about a pod in `~/.ainvfx-runpod/config.json`, under the pod's tag. |
| Tag | The short name commands take for a pod: its profile (`image+3d`) or the name given to `up --name`. |
| Log words | The fixed words `bootstrap.sh` prints at each milestone (`COMFYUI UP`, `AGENT ON`, `MODELS DONE`, `TRAINERS OK`, `READY`, `FAILED`). `pod.py` reacts to them. |
| Tunnel | An SSH port forward from `127.0.0.1:8188` on this computer to ComfyUI on the pod (`pod.py tunnel`). For ComfyUI its requests come from the pod itself, which Comfy Agent requires. |

**One word per action**, in messages and documents:

| Word | For |
|---|---|
| download | a file from the pod to this computer (`pull`, `down`, the captions, a prepared run's files) |
| send | a file from this computer to the pod (`push`, a prepared file edited on the computer) |
| create, terminate | a pod: `up` creates it; `down` terminates it, which stops its billing and erases its disk |
| start, stop | a run: `train <recipe>` starts it, `train stop` stops it; Ctrl+C stops a wait or the display |
| continue | a run or a command that keeps going |

`push` and `pull` stay as command names; the sentences that explain them say *sends* and *downloads*.

## 3. The big picture

```
YOUR COMPUTER                        RUNPOD                             THE POD
pod.py                               api.runpod.io                      start command (from the template):
  settings.env + settings.local.env    REST v2: catalog, create,          curl $AINVFX_REPO_RAW/bootstrap.sh
  models.json (disk size)              status, terminate, log stream      bash bootstrap.sh
  ~/.ainvfx-runpod/config.json         GraphQL: host maintenance,           models.json, train.py from the same folder
                                       account credit                       ComfyUI on port 8188
                                     proxy https://<id>-8188 ---------->  ComfyUI (log copy, /upload/image, /history)
                                     proxy https://<id>-8888 ---------->  JupyterLab (pull, push --dataset, push URL)
                                                                          musubi-tuner, sd-scripts, `train` (profile train)
```

`pod.py` sends the settings as the pod's environment variables, and Runpod merges them with the template's, key by key. A browser deploy gets the template's values. Both paths then run the same `bootstrap.sh`, so they give the same pod.

## 4. Design rules

- **`pod.py` is one file, standard library only, Python 3.8 or newer**, on Windows, macOS and Linux. A participant clones the repository and runs it, with nothing to install. CI checks the Python 3.8 syntax (vermin) and runs the pod tests on Python 3.8.
- **`bootstrap.sh` is one file.** Its Python helpers are inline heredocs, so a pod needs one download to start.
- **An optional step never stops a pod.** A slow disk, a gated file without a licence, a failed custom node, failed trainers or a failed test image give a `Warning:` line, and the pod still reaches `READY`. Only a pod that cannot work (no Python, no PyTorch, no GPU from PyTorch, no ComfyUI) prints `FAILED` and holds: it stays up, so its log can be read.
- **Every step can run again.** An install marker per set of install settings (ComfyUI tag, Python, PyTorch, custom nodes), files already present, one marker per trainer commit: a restarted pod skips what it has. `bash bootstrap.sh models` and `bash bootstrap.sh trainer` repeat one step on a live pod.
- **`pod.py` reads the log.** Every bootstrap line starts with `[AINVFX]`. The log words are fixed, because `pod.py` and the tests react to them: a changed word changes `bootstrap.sh`, `pod.py` and `tests/test_pod.py` in the same commit. The trainers end on `TRAINERS OK`, never on a line containing `READY`, because `pod.py` stops following on that word.
- **One place per value.** A setting lives in `settings.env`, a model in `models.json`, a recipe in `train.py`, a trainer pin in `bootstrap.sh`. Where a copy must exist (the defaults in `bootstrap.sh`, the tables of README.md), `tests/test_repo.py` checks that it agrees.
- **No price is written anywhere.** `up` reads every price in Runpod's catalog at each launch, and reads the catalog again at each try of a `--retry` wait. The pod's own rate comes from the pod once it runs. The most `up` takes on its own for a replacement GPU is also read there: the Secure price of the day of the dearest GPU that the course's profiles name (`price_cap`). `--max-price` or `AINVFX_MAX_PRICE` sets a ceiling of one's own. A catalog that prices none of those GPUs gives no ceiling, and `up` then takes no replacement without a choice.
- **Secrets stay out of files and logs.** The API key lives in `~/.ainvfx-runpod/config.json` (readable by its owner only) or in `RUNPOD_API_KEY`. The Hugging Face token is a Runpod secret: the pod receives a reference, which Runpod resolves when the pod starts. One deliberate exception: the `READY` line carries JupyterLab's token, so that `pull`, `push --dataset`, `push --to` and `push URL` can use JupyterLab. The pod's address therefore stays private. A push download sends the pod's `HF_TOKEN` to huggingface.co only, and drops it on a redirect to a storage host.
- **Messages, never tracebacks.** A user error ends in one sentence that says what to do. `AINVFX_DEBUG=1` shows the trace.
- **Plain words.** Messages and documents use short sentences, one idea each: many users read English as a second language.

## 5. The life of a pod

1. **`up`** reads `settings.env`, then `settings.local.env`, then `--set`. It reads `models.json` and `custom_nodes.json` where the pod will (`AINVFX_REPO_RAW`): the profiles it accepts, the disk, the custom nodes it announces. It reads the GPU catalog, proposes a machine and numbers the others in stock (README, "How `up` picks a GPU") and creates the pod through REST v2 with the template and those values.
2. It reads the host's maintenance window through GraphQL, and replaces a host under maintenance or due within 24 hours (`AINVFX_MAINT_HOURS`).
3. The container starts. The template's start command fetches `bootstrap.sh` from `AINVFX_REPO_RAW` (the template sets the branch `latest`; the command's own fallback is `main`) and runs it. If GitHub cannot be reached, it runs Runpod's own `/start.sh`, so SSH and JupyterLab still start.
4. **`bootstrap.sh`** runs its steps (section 6). Meanwhile `pod.py` follows Runpod's log stream (`GET /pods/{id}/logs`, Server-Sent Events). The stream can stay open without delivering the last lines, so `pod.py` reopens it every 60 seconds a few seconds back, and reads the pod's own copy of the log through the ComfyUI proxy every 15 seconds. It stops on `READY` or `FAILED`, and warns when no container has started 8 minutes after creation.
5. The user works. **`push`** sends files to ComfyUI's `/upload/image`; with `--dataset`, through JupyterLab's contents API, in 8 MiB chunks written to a `.part` file and renamed at the end; with `--to FOLDER` (or `--lora`), the same way into ComfyUI's `models/FOLDER`; with a web address (a Hugging Face file page or `hf://` address turned into its download link first), the pod downloads by itself, into the input folder, the dataset or the model folder: `pod.py` starts a kernel in the pod's JupyterLab, sends it the source of its own download functions over the kernel's WebSocket, prints what the kernel prints, then removes the kernel. **`pull`** walks the output folder through JupyterLab, or falls back to the files ComfyUI's history lists.
6. **`down`** downloads, terminates, then reports the pod's cost and the credit left. Terminating erases the pod's disk, so the download tries three times what was not downloaded (`pull_before_down`); with a file still missing, `down` asks first, and `--when-done` keeps the pod. With `--when-done`, it first waits for the training run in progress on the pod to end (section 7). Every command first forgets the records of pods gone from the account.

## 6. What `bootstrap.sh` does

| Step | Work | Log words |
|---|---|---|
| 0 | Runpod's `/start.sh` in the background: SSH and JupyterLab. Skipped when JupyterLab already runs (a second run on a live pod) | |
| 1 | Health check: the GPU, its memory and driver (580 or newer), CPU, RAM, free disk, disk write and read speed (`AINVFX_HEALTHCHECK`) | `Warning:` on a bad value |
| 2 | uv, Python `AINVFX_PYTHON` in `/workspace/venv`, PyTorch from `AINVFX_TORCH_INDEX` (PyPI as a second route for stable CUDA 13.0), ComfyUI at `AINVFX_COMFY_TAG` (`latest`, the default, is the highest `vX.Y.Z` tag of ComfyUI's repository, read with `git ls-remote` and kept in the environment's folder, so a restart installs the same release; git init and a shallow fetch, so a folder that already holds models works), its requirements and the Manager's, Comfy Agent when the tag names it (`agent_requirements.txt` plus the `go-nonfree` extra, which brings the comfy-cli the agent needs), `huggingface_hub`, the custom nodes (those `custom_nodes.json` lists for the profile, then `AINVFX_CUSTOM_NODES`; each at its latest commit, or at the tag, branch or commit of `URL@REF`), then a PyTorch check on the GPU | `FAILED` when Python, PyTorch or ComfyUI cannot work |
| 3 | ComfyUI on port 8188, then one request through the public proxy. With `AINVFX_COMFY_AGENT=1` and a tag that has the agent, ComfyUI starts with `--enable-agent`, and the step waits up to a minute for the `agent` state of `/features` | `COMFYUI UP`, `PROXY OK`, `AGENT ON` |
| 4 | The models plan: every file of the profile with its state (to download, present, gated without a token, waiting for a licence, moved). Then each file through `hf download` into a staging folder, moved into place when complete, with the time left | `MODELS DONE`, `WAITING`, `SKIPPED` |
| 4b | With `train`: both trainers, the fork's sampling fix, `train.py` and the `train` command (section 7) | `TRAINERS OK` |
| 5 | The self-test: one MOSS-Image poster through ComfyUI's API, core nodes only, skipped without the image profile's MOSS-Image files | `SELFTEST OK` |
| end | The gated files still missing, each with its page; then the ComfyUI and JupyterLab links | `ACTION NEEDED`, `READY` |

**Why this container image.** The template uses `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, the image of Runpod's own PyTorch template. Runpod keeps it on its hosts, so the container starts within seconds; another image is fetched from Docker Hub at the host's speed. Its PyTorch and CUDA toolkit are not used: `bootstrap.sh` installs PyTorch built for CUDA 13.0, which carries its own CUDA libraries.

**Why the log sits in ComfyUI's input folder.** `/workspace/ComfyUI/input/ainvfx/bootstrap.log` is served by ComfyUI at `/view?filename=bootstrap.log&subfolder=ainvfx&type=input`, so `pod.py` can read it when Runpod's log stream stays silent.

**A placeholder token.** A pod deployed without the `huggingface_token` secret receives the literal text `{{ RUNPOD_SECRET_huggingface_token }}`. `bootstrap.sh` and `train.py` drop it: Hugging Face refuses even public files to an invalid token.

## 7. Training

**The trainers** (`install_trainers` in `bootstrap.sh`). musubi-tuner in AkaneTendo25's fork trains LTX 2.5, Z-Image and Qwen-Image-Edit; sd-scripts trains MOSS-Image. Each sits at a pinned commit (`MUSUBI_COMMIT`, `SDSCRIPTS_COMMIT`) in its own Python 3.12 environment, with PyTorch 2.8.0 for CUDA 12.8, the build the recipes were proven on. Two environments, because sd-scripts pins a transformers release that the fork does not accept. ComfyUI's environment (Python 3.13, CUDA 13.0) is never touched: every uv call names its environment. `patch_fork` fixes one known bug of the fork at that commit: a failed training sample left the model in evaluation mode, so the next step ran without gradient checkpointing and out of memory.

**A run** (`train.py`).

1. `train <recipe> <run> --dataset ...` checks everything before any GPU time: the dataset's folders, files, captions and pairs (`check_blocks`), the frames each clip gives (`check_clips`), the sample prompts (`make_prompts`), the base files (`ensure_models`: downloaded once into `ComfyUI/models`, with a disk check first). `check_clips` reads each clip's container with PyAV, which the trainer's environment holds, and counts as the trainer does: frames dropped to reach the block's rate only when the source's rate, rounded up, is more than 1 away from it; lengths of 8k + 1 frames; `head` keeps a clip only when it is long enough, `full` keeps it whole up to `max_frames`. A clip without its caption stops the check: the trainer opens each clip's caption while caching and stops on a missing one, while it leaves out an image without one.
2. It writes the job record `ComfyUI/output/train/.job.json`, asks ComfyUI to free the GPU (`/free`), starts itself in the background in a new session (`train _run`), then follows the log.
3. The background process runs each stage's commands in order: the trainer's caching scripts (musubi-tuner), then `accelerate launch` of the training script, given the three values it otherwise warns about. The commands run in `trainer_env`: Python's SyntaxWarning, about the libraries' own code, is silenced, and output is unbuffered, so `train.log` follows the run in order. sd-scripts gets `--console_log_simple`: one line per log record, without colours. Every 30 seconds (`BEAT`) the process marks the job record with the time (`beat`), which shows that the run is alive, and during the training it publishes the new checkpoints (`publish`): Z-Image's converted for ComfyUI once untouched for 15 seconds, LTX's `.comfy.safetensors` copies, the others as they are, each linked under `ComfyUI/models/loras/train/<run>/`. In the same loop, `sample_sheet` makes `sample_sheet.jpg` again when the samples changed, and once more at the end (`sample_grid`, `sheet_steps`, `sample_picture`, `make_sheet`): Pillow and PyAV come with the trainer's environment. A sheet that cannot be made writes one `[AINVFX]` line, once, and never fails the run.
4. `log` and `status` read the job record and the run's `train.log`. On screen the log is a view (`LogView`): every `[AINVFX]` line, the caches, the steps every `total / 15` steps rounded (and at least every 10 minutes of the run's clock), each round of samples and each checkpoint, every WARNING, ERROR and CRITICAL record once, a line without a level that says a warning or an error, a traceback whole after the hidden lines before it, and the hidden lines before a `FAILED` line. It reads Python's logging format (musubi-tuner), records wrapped by the rich library (sd-scripts without `--console_log_simple`), bars updated after a carriage return, and a record written on the line of a bar. `log --all` prints `train.log` as written. `stop` signals the whole process group: SIGTERM, then SIGKILL after 30 seconds.
5. `pod.py down --when-done` reads the job record from outside the pod. It stops at once, and terminates nothing, when no run is in progress; else it asks, then checks the run once a minute (`wait_for_run`), and downloads the new files at its first check, then every `PULL_EVERY` seconds (300) while the run continues; a download that fails never ends the wait. When the run has ended, the pod is terminated only after a whole pull: `pull_before_down` tries `PULL_TRIES` times (3) what was not downloaded, and keeps a pod whose files were not all downloaded, or whose JupyterLab does not answer, the only way to a run's files. ComfyUI serves its output folder, so the record comes through the proxy as the bootstrap log does: `/view?filename=.job.json&subfolder=train&type=output` (`read_run`). A run is in progress while the record's `state` is `starting` or `running` and the record keeps changing. A record that stands still for 300 seconds (`RUN_STALE`) is of a run whose process stopped without writing how it ended, after a pod restart (`run_in_progress`). An answer 404 means "no run" only when ComfyUI answers `/system_stats`; any other failed look is tried again, and the wait ends when Runpod says the pod is gone. `pod.py` reads the record's `state`, `stage`, `beat` and each stage's `name`: a change to them changes `train.py`, `pod.py` and both test modules in the same commit.

**A prepared run** (`train prep`, `write_prep`). `train prep` takes the words of a run after `prep`, and runs every check of step 1. It writes each stage's `dataset.toml` and the first stage's `prompts.txt` (a chain has one prompts file) into the run folders, with `.prep.json`, the words it was given. It shows the settings (`show_settings`) and both files in full (`show_file`), and starts nothing: no base file, no GPU memory. A run whose folders hold only those files (`PREPARED`) reads them in place of writing them, checks them again, and shows both before `ensure_models`. A run given other words than its `.prep.json` stops. The run deletes `.prep.json` when it starts. Every command ends with a `Next:` line (`next_line`); through `python pod.py train`, `pod.py` holds the pod's Next line back (`TrainOutput.release`) and prints it after its own work.

**Captions** (`caption_model`, `caption_files`). The model is called in one place: `caption_model` returns `ask(messages)`, and the tests give a stand-in. While the model loads, `DropDocCheck` drops the lines of transformers' documentation check (`utils/auto_docstring.py` prints them with `print`), and only those. The instruction (`CAPTION_PROMPTS`) asks for one or two short sentences that start with the subject and say only what is seen. With `--avoid`, a system message tells the model never to use the words. `avoided_in` checks each caption for them: whole words, any case, the plain plural; `caption_faults` checks the rules a test can see: a caption that starts with what the picture is (`OPENING`) or states an absence (`ABSENCE`). A caption that breaks either is rewritten once, in one request (`rewrite_request`); one that still does is written whole and named at the end. No code deletes a word from a caption.

**Files sent to the pod** (`send_tries`). Every file sent (`push`, `push --dataset`, `push --to`, the captions and run files that `train` sends) is tried `TRIES` times (3), `SEND_RETRY` seconds apart (5), with a line for each try that fails; after the last, the command stops with the reason and says to type it again, which skips the files already sent. The pod's address is asked `TRIES` times before `pod.py` concludes (`pod_answers`, `jupyter_reach`). A pod that `pod.py` saw at `READY` (`up`, `logs`, or a JupyterLab token read from its log) is marked in its record (`seen_ready`): when it does not answer, the connection is lost for now (`pod_silent`); one never seen at `READY` is still starting. `ApiError` always gives a reason in words (`plain_failure`, and the code's name for an answer without text).

**Files between the pod and the computer** (`pod.py`). The computer's copies are in `outputs/<pod name>/`, in the pod's own layout: `dataset/<NAME>/...` for captions, `train/<run>/` for a run's two files. They are the one place to edit on the computer, and an edit made there replaces the pod's file. After `train caption`, `download_captions` downloads every caption of the dataset into `outputs/<pod name>/dataset/<NAME>/`; the folder that `push --dataset` sent is never written. After `train prep`, `download_prepared` downloads both files into `outputs/<pod name>/train/<run>/`. The pod's record keeps the fingerprint of each file downloaded (`digest`: the SHA-256 of the cleaned text), which tells the files edited on the computer since. Before `train caption`, `train prep` and a run, `send_captions` sends the captions edited on the computer; before a run, `send_prepared` sends the run's files edited there. A file not edited on the computer is left alone on both sides, so an edit made on the pod stays. `pull` also downloads the text files of `/workspace/dataset/` (`pull_dataset_texts`): it reads again a file not edited on the computer, and keeps one that was. A run's `sample_sheet.jpg` is read again at every pull and written when it changed, whatever its size; a line names its place on the computer.

A recipe is data (`RECIPES`): argument lists with `{name}` placeholders, filled per run (`fill`). `--steps`, `--lr`, `--rank`, `--audio-lr`, `--audio-rank` and `--from` edit those lists (`set_flag`, `with_rank`); the two sound options exist only for the recipes that train a sound LoRA (`has_sound`: `ltx_av`, `ltx_mix`), and `show_settings` shows both sets. `train caption` writes captions with Qwen3-VL-8B-Instruct (downloaded at first use, 17.6 GB). The model reads pictures only. In a mixed dataset it describes a clip with a sound track with the sound prompt, which guesses what is heard from what is seen (`caption_prompt`), and a silent clip with the video prompt; it writes nothing for a sound file, and lists those for captions written by hand.

**The mixed recipe** (`ltx_mix`) reads one block per kind of file (`mix_parts`, `mixed_blocks`): `images/`, `clips/` and `audio/`, or one folder listed by its files' extensions, as the trainer lists it. Each block has its own cache. The trainer's audio sampler (`AudioProbabilityIndexSampler`, `audio_quota_sampler.py`) takes each item once per pass over the data: `--audio_batch_probability` orders the steps, and the share of steps with sound is the share of items with sound, counted with `num_repeats`. So `sound_repeats` repeats the blocks with sound, up to 10 times, until `SOUND_SHARE` (30%) of the steps have sound, and `mix_share` states the share before any GPU time. The sampler raises an error when no batch has sound, so no sound stops the check. In `av` mode the trainer's sound cache counts a clip without a sound track as failed and trains it as a step without sound; `check_clips` names such clips first. A block of sound files in an `av` run gets a virtual video latent from the trainer, the fix of its pinned commit. A sound file without its caption stops the check, as a clip does.

## 8. Where files go

On the user's computer:

| Path | What |
|---|---|
| `~/.ainvfx-runpod/config.json` | The API key, the data center preferences and the pod records: per pod, whether it was seen at `READY`, and the fingerprints of the captions and of a prepared run's files as downloaded |
| `settings.local.env` | The user's own settings, next to `settings.env`, ignored by git |
| `outputs/<pod name>/` | What `pull` downloads (`AINVFX_OUTPUTS` moves it) |
| `outputs/<pod name>/dataset/<NAME>/` | The captions and dataset configs of the pod's datasets, with the pod's sub-folders: read and edit the captions here |
| `outputs/<pod name>/train/<run>/` | Each run's files: README.md, « What a run leaves », lists them. After `train prep`, its `dataset.toml` and `prompts.txt`, to edit before the run |

On the pod:

| Path | What |
|---|---|
| `/tmp/ainvfx-bootstrap.sh` | The bootstrap that runs; `models` and `trainer` call it again |
| `/workspace/venv` | ComfyUI's Python environment, with its install marker |
| `/workspace/ComfyUI` | ComfyUI, its models, input and output folders |
| `/workspace/ComfyUI/input/ainvfx/bootstrap.log` | The log (linked as `/workspace/ainvfx-bootstrap.log`) |
| `/workspace/comfy.log`, `/workspace/runpod-start.log` | The logs of ComfyUI and of Runpod's `/start.sh` |
| `/workspace/models.json` | This pod's models list, which `train.py` also reads |
| `/workspace/musubi-tuner`, `/workspace/sd-scripts` | The trainers, each with its `.venv` |
| `/workspace/ainvfx/train.py`, `/usr/local/bin/train` | The training command |
| `/workspace/dataset/<name>` | The datasets; the trainers' caches go to `/workspace/cache` |
| `/workspace/ComfyUI/output/train/<run>` | Each run: its `train.log`, checkpoints, `sample/`, `sample_sheet.jpg` and loss logs. `train prep` writes its `dataset.toml`, `prompts.txt` and `.prep.json` there first. `.job.json` and `.job.log`, in `train/`, describe the last job |

## 9. Code map

### `pod.py`, in file order

| Part | Main functions | Notes |
|---|---|---|
| Constants | `VERSION`, `TEMPLATE_ID`, `PROFILES`, the `AINVFX_*` tuning numbers | Every delay and limit can be changed by an environment variable, which the tests use |
| Settings and models | `read_env_file`, `load_settings`, `parse_profiles`, `fetch_json`, `read_models`, `read_nodes`, `profile_names`, `profile_nodes`, `profile_spec` | `profile_names` adds `train` to a list's profiles; `profile_spec` sizes the disk |
| Config and records | `load_config`, `save_config`, `restrict`, `remember_pod` | `restrict` makes the config file private, on Windows too |
| HTTP | `request`, `rp` (REST v2), `graphql`, `ApiError`, `plain_failure` | A 429 is retried five times (Retry-After, or 2 to 32 seconds) |
| Pods and names | `get_pod`, `list_pods`, `which_pod`, `forget_gone`, `named_for` | A name matches exactly |
| GPU choice | `read_catalogs`, `make_offers`, `fits_profile`, `pick_candidates`, `alternatives`, `show_offers`, `choose`, `wait_for_stock` | `choose` takes the proposed GPU or another by its number; `--retry` reads the catalog every 15 seconds |
| Host and money | `pod_machine`, `maintenance_of`, `host_check`, `account_money` | The two GraphQL reads |
| Logs | `log_stream`, `follow_logs`, `ImagePull` | `ImagePull` turns Docker's layer lines into one progress line |
| Creation | `create_pod`, `try_create` | |
| Commands | `cmd_setup`, `cmd_up`, `ready_next`, `cmd_status`, `cmd_logs`, `cmd_open`, `cmd_push`, `cmd_pull`, `cmd_down`, `cmd_list`, `cmd_ssh`, `port_taken`, `tunnel_command`, `local_answers`, `cmd_tunnel`, `cmd_train`, `cmd_doctor` | `cmd_tunnel` runs ssh as a child process, waits until ComfyUI answers through it, and ends it on Ctrl+C |
| Files | `pod_answers`, `pod_silent`, `seen_ready`, `jupyter_tree`, `digest`, `jupyter_reach`, `jupyter_link`, `send_tries`, `jupyter_read`, `write_if_changed`, `keep_record`, `option_values`, `dataset_names`, `dataset_top`, `download_captions`, `send_captions`, `jupyter_upload`, `push_dataset`, `model_folder`, `push_to_models`, `push_models`, `history_files`, `fetch_to`, `pull`, `pull_dataset_texts`, `tensorboard_next` | Downloads go through a `.part` file; a text file is written only when it changed |
| A training run, seen from outside the pod | `read_run`, `run_in_progress`, `run_label`, `wait_for_run`, `pull_before_down` | `down --when-done`: one read of the job record a minute, a pull every 5 minutes; then the pull before the termination, which must be whole |
| Push from a web address | `is_web`, `hf_url`, `index_links`, `frame_split`, `frames_in_range`, `hf_host`, `HfRedirect`, `open_url`, `remote_push`, `remote_code`, `ws_connect`, `ws_send`, `ws_messages`, `kernel_run`, `push_url` | `index_links` to `remote_push` run on the pod as well: `remote_code` sends their source |
| Train from this computer | `TRAIN_WORDS`, `run_names`, `pod_output_file`, `download_prepared`, `send_prepared`, `TRAIN_ALIVE`, `TRAIN_CODE`, `train_code`, `show_text`, `TrainOutput`, `train_target`, `exit_status`, `cmd_train` | The pod's `train` runs in a kernel through `kernel_run(on_text=, keep_running=True)`, its output shown as it comes. Ctrl+C removes the kernel, which stops the command as in the pod's terminal; a broken link (`LinkBroken`) leaves the kernel, so the command continues; a training run, in a session of its own, outlives both |
| Entry | `main` | argparse; `train` and every word after it skip it, so `train --help` reaches the pod |

### `bootstrap.sh`, in file order

The header (steps, variables, modes), then the settings and paths, the helpers (`say`, `warn`, `fail`, `hold`, `uvi`, `install_torch`, `hf_state`, `access_summary`, then `latest_comfy_tag`, `split_node` and `fetch_node`), the trainers (`install_repo`, `patch_fork`, `install_trainers`, with their pins), the modes (`models`, `trainer`), the token check, steps 0 to 5 (step 2 reads `custom_nodes.json` before its install marker), and `READY`.

### `train.py`, in file order

The paths, the recipes (`COMMON`, the `LTX_*` parts with why the LTX base loads in fp8, `RECIPES`, `DATA`, `CAPTION_PROMPTS`, `AVOID_RULE`, `REWRITE`), the helpers (`as_typed`, `say`, `die`, `next_line`, `dataset_name`), the job record, the base files, the datasets (`make_config` with a mixed dataset's `mix_parts`, `sound_repeats` and `mixed_blocks`; `check_blocks` with `mix_share`; the clips' check: `clip_probe`, `frames_at`, `frames_kept`, `check_clips`), the sample prompts (`PROMPTS_HEAD`, `prompt_lines`, `make_prompts`), a run (`parse_stages`, `stage_commands`, `trainer_env`, `publish`, the sample sheet: `sample_grid`, `sheet_steps`, `sample_picture`, `make_sheet`, `sample_sheet`; `show_file`, `show_settings`, `write_prep`, `cmd_train`, `run_job`, `run_stage`, `follow`, `report_end`), the log on screen (`LogView` and its patterns), the other commands (`cmd_log`, `cmd_status`, `cmd_stop`, `cmd_recipes`), the captions (`caption_targets`, `caption_prompt`, `clean_caption`, `avoided_in`, `caption_faults`, `rewrite_request`, `model_on_disk`, `DropDocCheck`, `caption_model`, `word_report`, `caption_files`, `cmd_caption`), then `main`.

### Data files

- **`custom_nodes.json`**: per profile name, the git URLs of its custom nodes; `_about` documents the file.
- **`models.json`**: `profiles` (lists of file keys; `@name` includes another profile; `train` is not one: it installs the trainers), `training` (per family, a file key per role), `files` (per key: `repo`, `path`, `dir` under `ComfyUI/models`, `gb`, and `gated` when the repository needs a token).
- **`settings.env`**: one commented `AINVFX_*` line per setting. An empty value means the template's value, or `bootstrap.sh`'s default.

## 10. Tests

```bash
python -m unittest discover -s tests                    # every test: about 10 minutes, nothing billed
python -m unittest discover -s tests -p "test_repo.py"  # about a second: the files agree with each other
python tests/shard.py 2 6                               # part 2 of 6 of every test, as CI runs it
```

| Module | What it proves | Needs |
|---|---|---|
| `test_pod.py` | `Helpers`: the pure functions (settings files, profiles and the disk rule on a fixed list of models, offers and prices, maintenance windows, names and records, log parsing, dataset plans, a run in progress and one that stopped, the Next line held back for the end). `EndToEnd`: every command against a fake Runpod API (REST v2, GraphQL, the catalog, a log stream that behaves as the real one), a fake ComfyUI and a fake JupyterLab, run through subprocess with `HOME` in a temporary folder (`tunnel` against a stand-in `ssh` first on `PATH`, which serves `/system_stats` on the forwarded port); the fake JupyterLab can fail a write, and the pod's address a few requests, with an empty answer. Each test's docstring names the incident it reproduces | Python 3.8 or newer |
| `test_train.py` | `train.py` against fake trainers in a temporary `/workspace`: recipes and their base files, dataset configs and checks, the clips' lengths (with a stand-in for PyAV), sample prompts, stages, a run end to end, a chain, a mixed dataset and a mixed run, a MOSS-Image run, a failure, `stop`, captions in a dry run (a mixed folder's included) and through a stand-in caption model (`--avoid`, the caption rules, the documentation check's lines dropped), `train prep` and a run from its edited files, the Next lines, README's recipe table, the view of a run's log on two whole real logs (`tests/logs`, a moss run and an ltx_mix run) and on a log written as on a pod, and the sample sheet | Python 3.11 or newer (skipped below); the sheet's picture needs Pillow (skipped without it) |
| `test_repo.py` | The files agree: `models.json` is whole, `pod.py` knows every profile, README's tables match `models.json` and `settings.env`, `bootstrap.sh`'s defaults match `settings.env`, the self-test's files are in the image profile, `bootstrap.sh` turns a Google Drive, Dropbox or GitHub share link into the same file link as `pod.py`, `bootstrap.sh` installs Comfy Agent with its comfy-cli and starts ComfyUI with `--enable-agent` only when asked and when the tag has it (both blocks run in bash), `custom_nodes.json` names known profiles, `bootstrap.sh` installs the custom nodes `pod.py` announces, reads ComfyUI's newest release from a list of tags, reads a custom node's pin and fetches a node at its latest commit or at its pin (three functions run in bash, the last against a local repository); CI's parts hold every test once; `pod.py` reads the record of a training run as `train.py` writes it; README's option tables name every option of `train.py` | Python 3.8 or newer (`sed` for the last test) |

**CI** (`.github/workflows/tests.yml`) runs on every push and pull request: pyflakes, shellcheck and vermin; the whole suite on Python 3.12 and 3.14, each in six parts side by side; the pod and repository tests on Python 3.8, in five parts. `tests/shard.py` makes the parts: it reads `tests/durations.json`, the seconds each test took in one whole run, places the longest tests first, each in the part that is the shortest so far, and counts a test the file does not know as the median. In one piece the suite took 10 minutes on GitHub's machines; each part takes about 100 seconds. `python tests/shard.py --record` runs every test and writes the file again.

**What only a pod can test.** `bootstrap.sh` runs only on a real pod (shellcheck checks it statically), and the real trainers only on a GPU. When a change touches them, run this on an RTX PRO 6000 pod before the release, with the branch's address in `AINVFX_REPO_RAW`:

1. `python pod.py up image+train --set AINVFX_REPO_RAW=https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/<branch>`: the log reaches `TRAINERS OK`, `SELFTEST OK` and `READY`.
2. `train recipes`, then a 10-image dataset through `push --dataset`, then `train caption --avoid` with one word: no caption uses it, and the captions are downloaded into `outputs/<pod name>/dataset/`; one edited there reaches the pod at the next `train` command.
3. `train prep zimage t1 --dataset <it> --steps 250`, an edit of both files on the computer, then `train zimage t1 --dataset <it> --steps 250`: the edits reach the run, and its log on screen shows the lines that matter (`train log --all` every line). Then `train moss m1 --steps 250`, and a two-pair `ltx_iclora` run of 250 steps; each LoRA loads in ComfyUI, and each run's folder holds `sample_sheet.jpg`.
4. During the last run, `python pod.py down --when-done`: it waits for the run's end, downloads the runs, then terminates the pod.

## 11. How to make common changes

- **Add a model to a profile.** Add the file to `files` in `models.json` (repo, path, folder, the size read on Hugging Face, `gated` when needed), then name it in the profile. Then run `python3 tests/readme_profiles.py`: it rewrites the sizes and disks of README's Profiles table from `models.json`, and you commit both files together. No test holds a size of `models.json`: the disk rule is tested on a fixed list of its own.
- **Add a profile.** `profiles` in `models.json`, and its custom nodes in `custom_nodes.json` when it needs any. A course profile also takes `PROFILES` and `PROFILE_ORDER` in `pod.py` (its memory and GPU) and a row in README's Profiles table; a profile in a fork needs no code: `up` accepts it and rents the image profile's GPU.
- **Add a custom node to a profile.** Its git URL under the profile's name in `custom_nodes.json`. Run the course files that need it on a pod first.
- **Pin the course to one ComfyUI version**, or return to `latest`. `AINVFX_COMFY_TAG` in `settings.env`, the default in `bootstrap.sh` and README's settings table (the tests check all three), then the template's `AINVFX_COMFY_TAG`. Run the course files on a pod first.
- **Pin a custom node.** `URL@REF` in `custom_nodes.json`, with a tag, a branch or a commit as `REF`.
- **Add a setting.** A commented line in `settings.env`, its default in `bootstrap.sh`, a row in README's settings table.
- **Add a recipe.** An entry in `RECIPES`, a training family in `models.json` when it needs new base files, a fake script in `test_train.py` when it calls a new training script, and a row in README's recipe table.
- **Move a trainer.** `MUSUBI_COMMIT` or `SDSCRIPTS_COMMIT` in `bootstrap.sh`. Check that `patch_fork` still finds its anchor. A running pod reinstalls with `bash /tmp/ainvfx-bootstrap.sh trainer`.
- **Change a log word.** `bootstrap.sh`, `pod.py` and the fake logs at the top of `tests/test_pod.py`, in one commit.

## 12. Releases and the template

A release is a tag. The template names the branch `latest`, which the workflow `.github/workflows/latest.yml` moves to each published release: new pods run the newest release, and a change on `main` reaches no pod before the next release. The template never needs an edit for a release.

1. Set `VERSION` in `pod.py` and `TOOLKIT_VERSION` in `bootstrap.sh` (the tests check that they agree). Run the tests, and the pod check of section 10 when `bootstrap.sh` or `train.py` changed.
2. Commit, then tag and push `main` and the tag together, so that both arrive or neither does, and publish the release:

   ```bash
   git tag -a vX.Y.Z -m 'ainvfx-runpod X.Y.Z'
   git push --atomic origin main vX.Y.Z
   gh release create vX.Y.Z --verify-tag --latest --title 'ainvfx-runpod X.Y.Z' --notes-file <notes>
   ```

3. Publishing runs `latest.yml`. It checks that the tag, `pod.py` and `bootstrap.sh` name the same version, runs the fast tests, then points `latest` at the tag. New pods follow within about 5 minutes (GitHub's cache of raw files); the log's first line names the release. Update the template's README field when the profiles, sizes or defaults changed (the console holds that field; the REST API does not).

A published tag never moves: a fix is the next patch release. Only `latest` moves. To go back to an earlier release (1.3.2 or later), run the workflow by hand: Actions, latest, Run workflow, with that tag.

**The template's settings.**

| Field | Value |
|---|---|
| Name | AInVFX bootcamp ComfyUI |
| Container image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` |
| Container disk | 200 GB: any single profile fits; `up` sizes the disk for a combination |
| Ports | `8188/http` (ComfyUI), `8888/http` (JupyterLab), `22/tcp` (SSH) |
| CUDA versions | 13.0 and newer (extend the list when Runpod adds one) |
| Environment | `AINVFX_PROFILE=image`, `AINVFX_COMFY_TAG=latest`, `AINVFX_REPO_RAW=https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/latest`, `HF_TOKEN={{ RUNPOD_SECRET_huggingface_token }}` |

The start command fetches `bootstrap.sh` from `AINVFX_REPO_RAW`, and falls back to Runpod's `/start.sh` when GitHub cannot be reached:

```bash
bash -c "curl -fsSL --retry 5 --retry-delay 3 ${AINVFX_REPO_RAW:-https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/main}/bootstrap.sh -o /tmp/ainvfx-bootstrap.sh && bash /tmp/ainvfx-bootstrap.sh || /start.sh"
```

The variable appears once, so the command works whether Runpod runs it directly or through a shell first.

## 13. Known limits and planned work

- **GraphQL, for two reads.** `pod.py` reads the pod's host with its maintenance window (`MACHINE_QUERY`) and the account's credit (`MONEY_QUERY`) through Runpod's GraphQL API, because REST v2 offers neither: its specification (`https://api.runpod.io/v2/openapi.json`, version 2.0.0, read on 29 October 2026) has no maintenance window, no balance and no spend rate. Runpod's own CLI shows the same GraphQL fields (`clientBalance`, `currentSpendPerHr` in `runpodctl user`). Runpod deprecates GraphQL for integrators in early 2027. When GraphQL stops answering, `pod.py` keeps working: `up` skips the host check and the credit line, and `test_up_and_down_work_without_graphql` proves it. Move both reads to REST v2 once Runpod adds them there.
- **`push URL` reads plain folder pages only.** A folder page must list its files as links, as Apache and nginx write them. A share page drawn by a script (a Google Drive or Dropbox folder) lists nothing, and subfolders are not followed. The WebSocket client in `pod.py` holds only what a kernel needs: text frames, ping and close.
- **The LTX trainer renders a step's samples twice** when a pass over the dataset ends on a step that renders samples (the fork's `training/training_loop.py` renders at the end of each pass, and `should_sample_images` in `training/sampling_prompts.py` accepts any step that is a multiple of `--sample_every_n_steps`, whatever the pass). The second render is named by its pass (`e000039`) and equals the first. No option of the trainer skips it, and the trainer's code is not patched: the files stay, and the sample sheet leaves them out.
- **The log on screen reads sd-scripts' warnings by their words.** With `--console_log_simple`, sd-scripts writes each record's text without its level, so a warning shows only when its text says a warning or an error. musubi-tuner's records keep their level.
- **`--from` loads without a strict check.** Both trainers load the starting weights with `strict=False`: weights of another recipe load nothing, and only the log line `load network weights` says so. Another rank fails, since the shapes differ.
- **The `ltx_mix` recipe** reads its clips with `frame_extraction = "full"`, which decodes each clip whole before it keeps up to `max_frames`: a long clip costs time and memory.
- **FLUX 3 Image Klein** has no recipe: neither pinned trainer supports it.
- **`down --when-done` runs on the user's computer**, which must stay on and online: the download comes before the termination, and only that computer can download. On a pod whose `train.py` is older than 1.6.1, the job record carries no `beat`: the wait believes the record, and cannot tell a run that died.
- **Whether the caption model obeys `--avoid`** shows only on a pod: the tests give a stand-in model. A caption that still uses a word after one rewrite is named, to edit by hand.
- **A lost connection ends `python pod.py train` on the computer**, while the command continues on the pod: `python pod.py train log` follows a run again. `pod.py` does not connect again by itself.
- **ComfyUI and the custom nodes follow their newest versions.** With `AINVFX_COMFY_TAG=latest`, a new pod installs ComfyUI's newest release on the day it comes out, and each custom node at the latest commit of its default branch: nobody has tested that pair on a pod before. A class that must not move pins both: a tag in `AINVFX_COMFY_TAG`, `URL@REF` for a node. When GitHub's tags cannot be read, the pod installs ComfyUI's `master` and says so.
- **Comfy Agent answers the pod's own address only.** The `comfy-agent` package refuses any request whose peer or `Host` is not a loopback address, or that carries a proxy's forwarded headers (`_from_this_machine` in its `host.py`, 0.1.6). Runpod's proxy fails all three, so the agent is off by default and `pod.py tunnel` reaches it. With the flag on, a page opened on the proxy address still shows the Agent button. On Linux the agent records its sandbox rules without enforcing them (its start log), and ComfyUI runs it without the asset system (`--enable-assets`), so its media and asset tools refuse their calls.
- **The pod's address is its only protection.** ComfyUI has no login, and the log it serves holds JupyterLab's token. ComfyUI's own origin check refuses a click from another site, which is why the console's Connect button can show an empty 403 page: kept on purpose.
