<p align="center">
  <a href="https://www.ainvfx.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://www.ainvfx.com/assets/images/logo.webp"><img src="https://www.ainvfx.com/assets/images/logo-light.png" alt="AInVFX" height="40"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.runpod.io/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://cdn.prod.website-files.com/69ce570adca53340abab8376/69f047dba6113c1d43463ddd_logo-white.svg"><img src="https://cdn.prod.website-files.com/69ce570adca53340abab8376/69f047c6e55021705127c8da_runpod-logo-black.svg" alt="Runpod" height="40"></picture></a>
</p>

# ainvfx-runpod

Rent a GPU on [Runpod](https://www.runpod.io/), run [ComfyUI](https://github.com/Comfy-Org/ComfyUI) on it with the right models, train your own LoRAs, download your results, terminate. From the browser, or from one script on Windows, macOS or Linux. A **LoRA** is a small add-on file that teaches a model a style, a character, an object or an effect.

Built by [AInVFX](https://www.ainvfx.com/) for its [Generative AI Bootcamp for Film and TV](https://www.ainvfx.com/bootcamp/), with Runpod as the bootcamp's GPU infrastructure partner. Anyone may use it: the ComfyUI version, the models and the training recipes are plain files you can change.

## How it works

A **pod** is a Linux machine with a GPU, rented by the second. You create it from the AInVFX template. The pod then installs ComfyUI and the models of the **profile** you chose: the set of models for one block of the course. You open ComfyUI in your browser at `https://<pod id>-8188.proxy.runpod.net`, work, download your results and terminate the pod. Nothing stays on Runpod, so you pay only for the hours you work.

There are two ways to create a pod. Both give the same machine.

| | You need | You do |
|---|---|---|
| **Browser** | a Runpod account with credit | open the template's deploy page, pick a GPU, deploy, read the log until `READY` |
| **Script** | the same, plus Python 3.8 or newer and Git | `python pod.py up image`, then `open`, `pull`, `down` |

**No Runpod account yet?** Create it through [our referral link](https://www.runpod.io/?ref=iad0yzht), and sign up with Google. Once you add 10 USD of credit, Runpod adds a bonus to your account: 5 USD in Europe, elsewhere a random amount from 5 to 500 USD. Runpod also gives AInVFX a small credit, a share of what you spend for six months, which pays for the pods this toolkit is tested on. It costs you nothing more, and it is a simple way to say thank you. The rules are on [Runpod's referral page](https://docs.runpod.io/accounts-billing/referrals).

## Quick start, browser

1. Open [the AInVFX template](https://console.runpod.io/deploy?template=4i789znkrd&ref=iad0yzht).
2. Pick the GPU: **RTX 5090** for the `image` and `3d` profiles, **RTX PRO 6000** (96 GB) for `video` and `train`. If it is out of stock, pick another GPU with as much memory. Community Cloud (machines owned by third parties) is cheaper and often in stock, but its pods can fail to start.
3. For another profile, set `AINVFX_PROFILE` under Environment variables (for example `image+3d`). The template's 200 GB **Container Disk** holds any single profile; for a combination, raise it to the size given in [Profiles](#profiles).
4. Click **Deploy On-Demand**. The pod appears under Pods; its **Logs** button shows the install.
5. Wait for the line `READY`, 5 to 15 minutes after creation depending on the data center. Then open ComfyUI from the pod's **Connect** button, or at the address above. The `READY` line also gives the JupyterLab link.
6. When you are done, download your results (the Assets panel in ComfyUI), then **Terminate** the pod. Stop is not enough: a stopped pod can keep billing storage.

## Quick start, script

```bash
git clone https://github.com/AInVFX/ainvfx-runpod
cd ainvfx-runpod
python pod.py setup              # once: your Runpod API key, nearest data centers, SSH key (optional)
python pod.py setup --hf-token   # optional: your Hugging Face token, for the gated models
python pod.py up image           # creates the pod, follows its log until READY
python pod.py open               # opens ComfyUI in your browser
python pod.py pull               # downloads the pod's output folder into outputs/<pod name>/
python pod.py down               # downloads, then terminates: billing stops
```

`pod.py` uses Python's standard library only, so there is nothing to install. On your computer you need:

- **Python 3.8 or newer.** Windows: [python.org](https://www.python.org/downloads/) or `winget install Python.Python.3.12`. macOS and Linux usually have it (`python3 --version`).
- **Git**, to clone and update this repository. GitHub's "Download ZIP" button works too.
- **A Runpod API key.** In the console: Account, Credentials, API Keys, Create API Key. Choose *Restricted*, set **api.runpod.io/graphql** to **Read / Write** and leave **api.runpod.ai** on **None**. `setup` stores the key in `~/.ainvfx-runpod/config.json`, readable by your account only. Never paste it in a chat or a slide. `setup` asks for this key first; a Hugging Face token (it starts with `hf_`) goes in with `setup --hf-token`, and `setup` says so if you paste one at the key prompt.
- **`ssh`**, optional: only `pod.py ssh` and `pod.py tunnel` use it.

## Commands

| Command | What it does |
|---|---|
| `setup` | Stores the API key, guesses your nearest data centers from your clock, registers your SSH key. `--hf-token` stores your Hugging Face token; `--region EU --country FR` sets the data centers to try first |
| `up <profiles>` | Creates a pod and follows its log until `READY` ([How `up` picks a GPU](#how-up-picks-a-gpu)) |
| `status [pod]` | GPU, data center, cost so far, credit left, addresses, last log lines |
| `logs [pod]` | Follows the log again until `READY` |
| `open [pod]` | Opens ComfyUI in your browser |
| `push [pod] FILES` | Sends files into ComfyUI's input folder. `--dataset NAME` sends files and folders into `/workspace/dataset/NAME`, for training |
| `push --lora [pod] FILE` | Puts a model file into ComfyUI's `models/loras`, from your computer or a web address. `--to FOLDER` names any other model folder: `vae`, `diffusion_models`, `text_encoders`, `checkpoints`, `upscale_models`... ([Models to a pod](#models-to-a-pod)) |
| `push [pod] URL` | The pod downloads a web address itself: one file, or every file that a folder page lists. `--frames 480-600` keeps the frames of that range, `--into NAME` names the folder under ComfyUI's input. With `--dataset NAME`, the files go to `/workspace/dataset/NAME` |
| `pull [pod]` | Downloads every new file of the pod's output folder into `outputs/<pod name>/`, and the text files of its datasets (captions and dataset configs) into `outputs/<pod name>/dataset/` |
| `down [pod]` | Downloads, terminates, then gives the pod's cost and the credit left. A file that is not downloaded is tried three times; if one is still missing, `down` asks before it terminates. `--all` for every pod recorded here, `--no-pull` to skip the download, `--when-done` to wait first for the training run in progress on the pod, its new files downloaded at once, then every 5 minutes ([A first run](#a-first-run)) |
| `ssh [pod]` | A terminal on the pod |
| `tunnel [pod]` | Makes the pod's ComfyUI answer at `http://127.0.0.1:8188` on your computer, through SSH, until Ctrl+C. Tools that need a local address use it: comfy-mcp, and [Comfy Agent](#comfy-agent). `--port 8190` when your own ComfyUI already uses 8188. It needs `ssh`, the SSH key that `setup` registers, and a pod with a public SSH port, as Secure Cloud pods have |
| `train [pod] ...` | Runs the pod's own `train` command from your computer, with the same words: `train caption`, `train prep`, `train <recipe>`, `train log`, `train status`, `train stop` ([Training a LoRA](#training-a-lora)). Its output shows here, then the files that `train caption` and `train prep` wrote are downloaded. A run's log shows the lines that matter; `train log --all` shows every line. Ctrl+C acts as in the pod's terminal, and a run that has started continues; if the connection drops, the command continues on the pod |
| `list` | Every pod of your account, and which ones this computer knows |
| `doctor` | Checks Python, ssh, the API key and the settings |

`[pod]` is the profile, the name given to `up --name`, the pod's name or its id, matched exactly: `image` is the pod of `up image`, never the pod of `up image+3d`. You can leave it out when one pod is recorded. Ctrl+C while a log is followed stops the following only: the pod keeps running until `down`. `python pod.py --help` lists every option. Each command ends with a `Next:` line: the command to type next, and why.

**Several pods at once.** `up video+train --name jar-lora` creates a second pod, known here as `jar-lora`. A pod created from the console or from another computer is attached by its first command (`python pod.py status <name or id>`).

## Profiles

A profile is a set of models in [`models.json`](models.json), with the custom nodes [`custom_nodes.json`](custom_nodes.json) lists under its name. `train` is the exception: it installs the trainers, and each run downloads its own base files. Join several with `+` (`up image+3d`), or ask for `all`, which leaves out `ltxbf16`. A profile downloads only its own files: `video` does not include `image`.

| Profile | Contents | GPU `up` rents | Models | Container disk |
|---|---|---|---|---|
| `image` | Z-Image, Qwen-Image-Edit, ControlNet, SAM 3.1, BiRefNet, SeedVR2, the Qwen-Image-2512 panorama set, FLUX 3 Image Klein, MOSS-Image and its colour and depth control | RTX 5090 (32 GB) | 118 GB | 170 GB |
| `3d` | TRELLIS.2, Pixal3D, TripoSplat and Idol, SAM 3D Body, MoGe, BiRefNet | RTX 5090 | 36 GB | 100 GB |
| `video` | LTX 2.5 and its IC-LoRAs (LoRAs that follow a reference video: ainvfx-fluid and LTX Ripple among them), the temporal upscaler (twice the frame rate, the third stage of Lightricks' DFR), the distilled LoRA (the second stage of a two-stage render, when the full model makes the first), SDPose (the pose reader for union control), SeedVR2 7B fp16, RIFE | RTX PRO 6000 (96 GB) | 113 GB | 170 GB |
| `audio` | ACE-Step 1.5, a music model: a song or an instrumental track from a description and lyrics, with its two text encoders and its VAE | RTX 5090 | 10 GB | 100 GB |
| `ltxbf16` | LTX 2.5's dev model and its text encoder in bf16, the full-precision files (`video` has them in int8), with the two VAEs; beside `video`: `up video+ltxbf16`. Not in `all` | RTX PRO 6000 | 70 GB | 120 GB |
| `train` | the two trainers ([Training a LoRA](#training-a-lora)) | RTX PRO 6000 | none at start, up to 70 GB per run | 190 GB |
| `image+3d` | | RTX 5090 | 152 GB | 210 GB |
| `image+video` | | RTX PRO 6000 | 231 GB | 300 GB |
| `image+video+audio` | | RTX PRO 6000 | 241 GB | 310 GB |
| `image+train` | | RTX PRO 6000 | 118 GB, then up to 70 GB per run | 320 GB |
| `video+train` | | RTX PRO 6000 | 113 GB, then up to 68 GB per run | 310 GB |
| `video+ltxbf16` | | RTX PRO 6000 | 182 GB | 240 GB |
| `image+video+ltxbf16` | | RTX PRO 6000 | 300 GB | 380 GB |
| `all` | | RTX PRO 6000 | 275 GB, then up to 68 GB per run | 500 GB |

A combination rents the GPU of its largest profile. The disk is 115% of the models plus 30 GB for the environment, rounded up to 10 GB and never under 100 GB. With `train`, it counts the largest recipe's base files, plus 70 GB for the trainers, the caption model, caches and checkpoints. `up` computes the disk from the list the pod will download, yours included, and prints it before it creates anything; `--disk` overrides it.

**The custom nodes of a profile.** [`custom_nodes.json`](custom_nodes.json) lists, under a profile's name, the git URLs of the custom nodes that profile installs at start, each with its `requirements.txt`. A combination installs those of each of its profiles, and `AINVFX_CUSTOM_NODES` adds more. A profile lists the packs its models need in the course's graphs: `video` installs Lightricks' ComfyUI-LTXVideo, for the LTX 2.5 IC-LoRA graphs (Tiled Fusion, SDR to HDR, motion track). Each custom node installs at its latest commit; `URL@REF` pins a tag, a branch or a commit, in `custom_nodes.json` and in `AINVFX_CUSTOM_NODES` alike (`https://github.com/kijai/ComfyUI-KJNodes@2a64f59`). `up` prints the profile's custom nodes before it creates the pod.

## Your own settings

Every choice the pod makes is one line of [`settings.env`](settings.env). The values are sent to the pod as environment variables, and `bootstrap.sh` reads them there. From the browser, set the same variables in the Environment variables section of the deploy page. Change nothing and you get the course's pod.

Three ways to change a value, from the most lasting to the most temporary:

1. **`settings.local.env`**, a file you create next to `settings.env`, with the same `KEY=value` lines. Each key there replaces the same key of `settings.env`. Git ignores it, so `git pull` never touches it. Do not edit `settings.env` itself: `git pull` would stop on your change.
2. **`up --set AINVFX_KEY=VALUE`**, repeatable, for one pod: `python pod.py up image --set AINVFX_COMFY_TAG=v0.48.1` pins that pod to one ComfyUI release.
3. **`up --models-url URL`**, a shortcut for `--set AINVFX_MODELS_URL=URL`.

`up` prints every value that differs from `settings.env` before it creates the pod, and `doctor` shows them all. Values with spaces need no quotes; lines starting with `#` are comments.

| Variable | Default | What it sets |
|---|---|---|
| `AINVFX_PROFILE` | `image` | The profiles to download. `up <profiles>` sets it for you |
| `AINVFX_COMFY_TAG` | `latest` | The ComfyUI release. `latest`: the newest release, read once when the pod installs (a restart keeps it; a new pod reads again). A git tag pins a release (`v0.48.1`); a branch works too (`master` for the latest commit) |
| `AINVFX_PYTHON` | `3.13` | The Python of the pod's environment, installed by uv |
| `AINVFX_TORCH` | `torch torchvision torchaudio` | The PyTorch packages, with pip flags if wanted (`--pre ...` for nightlies) |
| `AINVFX_TORCH_INDEX` | `https://download.pytorch.org/whl/cu130` | The wheel index PyTorch comes from (`.../whl/nightly/cu130` for nightlies) |
| `AINVFX_MODELS_URL` | the `models.json` of `AINVFX_REPO_RAW` | Your own list of models (below) |
| `AINVFX_CUSTOM_NODES` | none | Git URLs separated by spaces, beside those `custom_nodes.json` lists for the profile; each is cloned into `custom_nodes` at its latest commit (`URL@REF` pins a tag, a branch or a commit) and its `requirements.txt` installed |
| `AINVFX_HEALTHCHECK` | `1` | `0` skips the disk speed test at start |
| `AINVFX_SELFTEST` | `1` | `0` skips the test image at the end (`up --no-selftest` does the same). It needs the `image` profile |
| `AINVFX_COMFY_AGENT` | `0` | `1` starts ComfyUI with Comfy Agent (`--enable-agent`), which you open through `pod.py tunnel` ([Comfy Agent](#comfy-agent)). `0` starts ComfyUI without it |
| `AINVFX_REPO_RAW` | the release path the template names | Repository release path: the raw GitHub URL the pod takes its files from. The template names `.../ainvfx-runpod/latest`, the newest release; a release tag, a branch or a fork works too (below) |

**Your own list of models.** Copy [`models.json`](models.json) and keep its shape. In `profiles`, each profile names its entries (`@image` inside a profile means "everything of image, plus"). In `files`, each entry gives the Hugging Face `repo`, the `path` of the file in it, the `dir` under `ComfyUI/models` where it goes, its size in `gb`, and `gated: true` when the repository needs a token. Put the file where the pod can download it: a fork of this repository, a GitHub Gist (its Raw button gives the address), or a Google Drive, Dropbox or GitHub share link open to anyone with the link. Then set `AINVFX_MODELS_URL` in `settings.local.env`, or give `--models-url` for one pod. `up` reads your list before it creates the pod, and stops if the link gives a web page instead of the file. Its profiles are the ones `up` accepts; for their custom nodes, use `AINVFX_CUSTOM_NODES`, or a fork's `custom_nodes.json`. For a file needed once, the pod's terminal is enough: `cd /workspace/ComfyUI/models/<folder> && hf download <repo> <path> --local-dir .`

**The repository release path.** `AINVFX_REPO_RAW` is the raw GitHub URL the pod takes `bootstrap.sh`, `models.json`, `custom_nodes.json` and `train.py` from. The template names `https://raw.githubusercontent.com/AInVFX/ainvfx-runpod/latest`: the branch `latest`, which a GitHub workflow moves to each published release. New pods therefore run the newest release, and a change on `main` reaches no pod before the next release. GitHub keeps these files in its cache for up to 5 minutes, so a pod started just after a release can still get the previous one; the log's first lines name the release it runs. A models list of your own needs only `AINVFX_MODELS_URL`. To run one release, a branch or a fork, give its path: `--set AINVFX_REPO_RAW=https://raw.githubusercontent.com/<owner>/ainvfx-runpod/<tag or branch>`. `up` reads `models.json` and `custom_nodes.json` from the same path, as the pod will.

**Profiles of your own.** A fork can add profiles: a list of files in `models.json`, its custom nodes in `custom_nodes.json`, under the same name. With the fork's path in `AINVFX_REPO_RAW` (in `settings.local.env`, or with `--set`), `up texture` downloads that profile's files and installs its custom nodes. A profile that `pod.py` does not know rents the image profile's GPU, an RTX 5090 with 32 GB; take another from the table `up` shows, or with `--gpu`.

## The Manager

ComfyUI's **Extensions** button opens the Manager, which installs node packs and models on the running pod. The pod turns installs on before ComfyUI starts: it sets the Manager's `network_mode` to `personal_cloud` in `ComfyUI/user/__manager/config.ini`. ComfyUI listens on every address so that Runpod's proxy can reach it, and from such an address the Manager installs nothing in its default `public` mode. A pack installed this way lives on that pod only: the next pod starts clean, and `AINVFX_CUSTOM_NODES`, or a profile's line in `custom_nodes.json`, installs packs on every pod you start with it. Anyone who has the pod's address can also install a pack on it, so keep the address to yourself and terminate the pod after your session. The log says `MANAGER ON` once the Manager has loaded.

## Comfy Agent

**Comfy Agent** is Comfy's own AI agent: a chat panel in ComfyUI, behind the **Agent** button at the top right. You describe a workflow in words; it builds or changes the graph on the canvas, checks it, and runs it once you approve. Every pod installs it: the `comfy-agent` package that ComfyUI names in `agent_requirements.txt`, with its `go-nonfree` extra, which brings the comfy-cli build the agent needs. It is off by default (`AINVFX_COMFY_AGENT=0`), for two reasons:

- **It answers only the pod's own address.** The agent refuses every request that does not come from the machine ComfyUI runs on. On the proxy address, `https://<pod id>-8188.proxy.runpod.net`, the Agent button would open, and every request after the sign-in would be refused (`403`, `agent_loopback_only`). `python pod.py tunnel` forwards the pod's ComfyUI to `http://127.0.0.1:8188` on your computer through SSH, and for ComfyUI those requests come from the pod itself.
- **It needs your Comfy account**, signed in inside the panel, with access to the agent. The conversation goes through Comfy's online service and is paid in Comfy credits; the graphs run on the pod's GPU.

To use it:

1. `python pod.py up image --set AINVFX_COMFY_AGENT=1`, or the line `AINVFX_COMFY_AGENT=1` in `settings.local.env` for every pod. The pod reads the value when it starts. The log says `AGENT ON` after `COMFYUI UP`.
2. `python pod.py tunnel`, in a terminal that you leave open.
3. Open `http://127.0.0.1:8188`, click **Agent**, accept Comfy's terms and sign in.

On Linux the agent's own sandbox is not enforced (its log says so at start), so on a pod it acts with ComfyUI's rights. Terminate the pod after a session with the agent.

## The Hugging Face token

Some repositories are **gated**: Hugging Face serves their files only to an account that has accepted their licence. They are marked `gated: true` in `models.json`: FLUX 3 Image Klein in `image`, and LTX 2.5 and Lightricks' IC-LoRAs in `video` and in the LTX training recipes. They need a free Hugging Face account, the licence accepted on each model's page ("Agree and access repository"), and a token of type Read (Settings, Access Tokens).

- `python pod.py setup --hf-token` stores the token on Runpod as the secret `huggingface_token`, never on your computer. From the console: Account, Credentials, Secrets, same name.
- Each pod receives `HF_TOKEN={{ RUNPOD_SECRET_huggingface_token }}`, which Runpod replaces with the value when the pod starts. Without that secret, the pod skips the gated files, and nothing else breaks.
- The log names the Hugging Face account of the token, lists each gated repository with how its licence is approved (at once, or by its authors), and ends with the page of every file still waiting.

## Files in and out

- **Workflows** (`.json`): drag them onto the ComfyUI canvas.
- **Images and videos in**: the upload button of a Load Image or Load Video node, or `python pod.py push file1 file2`.
- **Files from a web address**: `python pod.py push URL`. The pod downloads them itself, so nothing passes through your own connection ([Files from a web address](#files-from-a-web-address)).
- **A training dataset in**: `python pod.py push --dataset NAME FOLDER` ([Training a LoRA](#training-a-lora)).
- **Captions out**: after `python pod.py train caption NAME`, into `outputs/<pod name>/dataset/NAME/`, with the pod's sub-folders. Edit them there: the next `python pod.py train` command sends the captions you edited to the pod, where they replace the pod's. `pull` and `down` also download the text files of every dataset (captions and dataset configs, never images or clips) into `outputs/<pod name>/dataset/`, and keep a file you edited there.
- **A model file in**, at the last minute: `python pod.py push --lora FILE` or `--to FOLDER`, from your computer or a web address ([Models to a pod](#models-to-a-pod)).
- **A training run out**: `python pod.py pull` or `down` downloads the run's folder into `outputs/<pod name>/train/<run>/`: its LoRA files, samples, sample sheet and loss logs ([What a run leaves](#what-a-run-leaves)).
- **Results out**: the Assets panel in ComfyUI, or `python pod.py pull`. It downloads every file of the pod's output folder that you do not have yet, subfolders kept: images, videos, 3D files, and files a node saves without showing them, such as a trained LoRA. Results go to `outputs/<pod name>/` next to the script, or to the folder named in the `AINVFX_OUTPUTS` environment variable. Without JupyterLab, `pull` gets only the files that ComfyUI's history lists. `down` runs the same pull first.
- **Many files at once**: JupyterLab, from the link of the `READY` line. Its terminal is under File, New, Terminal.

### Files from a web address

```bash
python pod.py push https://example.org/plates/shot_010.exr                                   # one file, into input/
python pod.py push https://example.org/plates/shot_010/                                      # a folder page: every file it lists, into input/shot_010/
python pod.py push https://example.org/plates/shot_010/ --frames 480-600 --into shot_010     # only frames 480 to 600, into input/shot_010/
```

- **A file's address** gives that file. A Google Drive, Dropbox or GitHub share link of one file works too.
- **A folder's address** gives every file the page lists, not its subfolders. The page must be a plain list of links, as web servers write for a folder. A share page drawn by a script (a Drive or Dropbox folder) lists nothing: send its files one by one, or as local files.
- **`--frames FIRST-LAST`** keeps the frames of that range. `push` finds the frame number in the file names: the last number before the extension, in the largest set of names that differ only by that number. It names the sequence it found (`shot_####.exr`). When the names carry no such numbering, it says so and sends nothing: run the command again without `--frames` to send the whole folder.
- **`--into NAME`** names the folder under ComfyUI's input. Without it, a folder keeps its own name and a single file goes to the top of the input folder.
- **Run it again** after an interruption: files already there with the same size are skipped.
- The download runs through the pod's JupyterLab, so the pod must be `READY`.
- **A Hugging Face file** works too: its page (`.../blob/main/...`), its download link (`.../resolve/main/...`) or `hf://owner/repo/path`.

### Models to a pod

`--to FOLDER` puts model files into that folder of ComfyUI's `models`, and `--lora` is short for `--to loras`. A file on your computer is sent through the pod's JupyterLab; a web address is downloaded by the pod itself. With a pod's name, the options come first: `python pod.py push --lora my-pod FILE`.

```bash
python pod.py push --lora outputs/my-pod/train/mychar_v1/mychar_v1.comfy.safetensors      # a LoRA you trained
python pod.py push --lora https://huggingface.co/AInVFX/ainvfx-fluid/blob/main/ltx-2.5/ainvfx-fluid.safetensors
python pod.py push --to vae hf://Comfy-Org/MOSS-Image/vae/flux2-vae.safetensors
python pod.py push --to diffusion_models https://example.org/models/my_model.safetensors
```

- **The folder** is one of ComfyUI's own: `loras`, `vae`, `diffusion_models`, `text_encoders`, `checkpoints`, `upscale_models`, `controlnet`, `latent_upscale_models`, `clip_vision` and the others of its `models` folder. `lora`, `checkpoint`, `diffusion_model`, `unet`, `text_encoder` and `clip` name them too. A custom node's own folder works (`--to sam3`), with a note; one subfolder too (`--to loras/ltx`).
- **A web address** can be a file, a Hugging Face file page or download link, `hf://owner/repo/path` (`hf://datasets/owner/repo/path` for a dataset, `@revision` after the repository for another branch), or a Google Drive, Dropbox or GitHub share link of one file. The file keeps its name.
- **A gated Hugging Face file** is downloaded when your token is stored (`setup --hf-token`) and its licence is accepted on that account. The pod sends the token to huggingface.co only.
- **A file from your computer** is sent at the speed of your connection, with a progress line every 10 seconds: megabytes sent, speed, time left. A web address is faster, since the pod downloads it itself.
- **Run it again** after an interruption: a file already there with the same size is skipped.
- **Then, in ComfyUI**, press R: the file appears in its loader's list.

## Training a LoRA

The `train` profile makes the pod a training machine too. After ComfyUI, it installs two trainers, each at one tested commit and in its own environment: [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) in [AkaneTendo25's fork](https://github.com/AkaneTendo25/musubi-tuner), the one that trains LTX 2.5, and [sd-scripts](https://github.com/kohya-ss/sd-scripts) for MOSS-Image. Then it adds the `train` command to the pod. No base model is downloaded at start: the first run of a recipe downloads that recipe's files, once.

| Recipe | It learns | Dataset | Base files | Steps · learning rate · rank |
|---|---|---|---|---|
| `zimage` | a style, a character or an object, on Z-Image Base | images | 21 GB | 1,500 · 1e-4 · 32 |
| `qwen_edit` | one edit, on Qwen-Image-Edit-2511 | image pairs | 58 GB | 1,250 · 5e-5 · 16 |
| `moss` | a style, a character or an object, on MOSS-Image Base | images | 20 GB | 1,500 · 1e-4 · 16 |
| `ltx` | a style or a motion, on LTX 2.5 | clips | 70 GB | 1,500 · 1e-4 · 32 |
| `ltx_images` | a look, on LTX 2.5, from still images | images | 70 GB | 1,500 · 1e-4 · 32 |
| `ltx_iclora` | a control video turned into a result (an IC-LoRA) | clip pairs | 70 GB | 2,000 · 1e-4 · 32 |
| `ltx_av` | the picture and the sound together, on LTX 2.5 | clips with sound | 70 GB | 1,500 · 1e-4 · 32 |
| `ltx_mix` | the look, the motion and the sound together, on LTX 2.5 | stills, clips and sound files | 70 GB | 1,500 · 1e-4 · 32 |

A dataset is one folder. **Images**: each image with its caption, a `.txt` file of the same name. **Clips**: each clip with its caption. The trainer reads each clip at 25 fps and takes its first 121 frames: it leaves out a shorter clip ([Clips of several lengths](#clips-of-several-lengths)). Files of any size and shape go in one folder ([Sizes and lengths](#sizes-and-lengths)). **Pairs**: a `targets` folder (the results, with their captions) and a `control` folder (what the model is given: the image to edit, or the control clip), with the same file names. **Stills, clips and sound**: up to three sub-folders, `images/`, `clips/` and `audio/` ([Stills, clips and sound in one run](#stills-clips-and-sound-in-one-run)).

### A first run

On your computer, in the toolkit's folder:

```bash
python pod.py up train                                       # or image+train, to test the LoRA with the course's image models
python pod.py push --dataset mychar mychar/                  # the folder's files go to /workspace/dataset/mychar on the pod
python pod.py train caption mychar --trigger mychr           # a caption for every image or clip that has none
python pod.py train prep zimage mychar_v1 --dataset mychar   # the checks, then the run's two files; nothing starts
python pod.py train zimage mychar_v1 --dataset mychar        # the run, in the background; its log follows on screen
python pod.py down --when-done                               # in a second terminal: downloads during the run, then terminates
```

Each command ends with a `Next:` line that names the next one. `python pod.py train` runs the pod's `train` command through its JupyterLab, with the same words. In a terminal on the pod (JupyterLab, from the link of the `READY` line: File, New, Terminal), type them without `python pod.py`: the rest of this guide writes them that way. If the connection drops, the command continues on the pod: do not run it again; `python pod.py train log` shows its log again.

- **The captions.** `train caption` writes them on the pod and shows each one whole. Each caption starts with its subject and says only what is seen, in one or two short sentences. A caption that starts with what the picture is (« The image shows ») or says what is absent (« No visible people ») is rewritten once, and named at the end when it still does. Then they are downloaded into `outputs/<pod name>/dataset/mychar/`; your own folder `mychar/` is never written. Read every caption: the caption model makes mistakes, and a wrong word is learned like the others. Edit a caption there, in `outputs`: the next `python pod.py train` command (`caption`, `prep` or a run) sends the captions you edited to the pod, where they replace the pod's. In a terminal on the pod, the captions are beside their files, under `/workspace/dataset/mychar`.
- **Words to avoid.** `train caption` ends with the words found in most captions. A word that describes the style goes in `--avoid`: `train caption mychar --trigger mychr --avoid "watercolor,brush" --overwrite`. The caption model is told never to use those words. A caption that still uses one is rewritten once, and named at the end when it still does: edit it by hand. For `ltx_av`, `--audio` adds what is heard to each clip's caption: the caption model hears nothing and guesses the sound from the picture, so read those lines too.
- **The run's two files.** `train prep` takes the words of the run after `prep`. It runs the run's checks, shows its settings (steps, learning rate, rank, alpha), then shows `dataset.toml` (the dataset config) and `prompts.txt` (the sample prompts) in full, and downloads both into `outputs/<pod name>/train/<run>/`. Nothing starts. By default, `prompts.txt` holds two of your captions, then the recipe's own subject with your trigger. Edit the files there: the run sends the files you changed to the pod, where they replace the pod's. It checks both files again, and shows them before it starts. In a terminal on the pod, edit them under `ComfyUI/output/train/<run>/`.
- **During the run**, the log shows the lines that matter: the caches, the steps with their loss about fifteen times a run, each round of samples, each checkpoint, and every warning and error once. `python pod.py train log --all` shows every line, and the run's `train.log` keeps them all. Ctrl+C stops the display, never the run. `python pod.py train log` shows it again, `python pod.py train status` shows its state, `python pod.py train stop` stops it, after asking. Run no workflow in ComfyUI meanwhile: the run needs the GPU's memory.
- **Every 250 steps**, a checkpoint and test images (samples) are written into `ComfyUI/output/train/<run>/`, and the checkpoint appears in ComfyUI's LoRA list under `train/<run>/` (press r in ComfyUI to refresh it). After each round of samples, `sample_sheet.jpg` is made again in the same folder: every sample of the run on one picture, a row for each sample prompt and a column for each step. Judge the samples, not the loss curve: stop when they stop improving.
- **At the end**, `python pod.py pull` or `down` downloads the run with the rest of the output folder. An LTX checkpoint weighs about 0.65 GB in each of its two formats. On another pod, `python pod.py push --lora <its .comfy.safetensors file>` puts it back into ComfyUI's LoRA list.
- **To stop paying when the run ends**, once the run has started, leave `python pod.py down --when-done` running on your computer, in a second terminal. It checks the run once a minute. It downloads the new files of the output folder at once, then every 5 minutes: the samples, the checkpoints, the loss logs and the datasets' captions arrive as the run makes them. When the run has ended, it downloads what is left, then terminates the pod. If a file is still not downloaded after three tries, it keeps the pod, which keeps billing, and names the file: terminating would erase it. `python pod.py down` then tries again, and asks before it terminates without that file. Your computer must stay on, awake and online until then. Ctrl+C stops the wait and leaves the pod running. A run that failed or was stopped ends the wait too, so stop the wait before you stop a run to start another. When a pod restarts, its run's process stops without writing how it ended: the wait sees it after 5 minutes without an update of the run's record.
- **The loss as a curve.** In the toolkit's folder, run `uvx tensorboard --logdir outputs`, then open http://localhost:6006. `uvx` comes with [uv](https://docs.astral.sh/uv/getting-started/installation/) and runs TensorBoard without installing it into your Python: `pip install tensorboard` stops on a Python that the system manages. The samples are in `outputs/<pod name>/train/<run>/sample/`, and all of them on one picture in `sample_sheet.jpg` beside it.

### What a run leaves

On your computer, after `pull` or `down`, in the toolkit's folder:

```
outputs/<pod name>/
  dataset/<dataset>/still_01.txt ...         the captions, as the pod holds them
  train/<run>/
    dataset.toml                             what the trainer read: folders, size, repeats
    prompts.txt                              the sample prompts and their settings
    train.log                                everything the trainer printed
    logs/<date>/network_train/events.out...  the loss curves, for TensorBoard
    sample/                                  the samples
    sample_sheet.jpg                         every sample on one picture
    <run>-step00000250.safetensors ...       a checkpoint every 250 steps
    <run>.safetensors                        the final file
    LTX recipes only:
    <run>-step00000250.comfy.safetensors ... each checkpoint again, in the key names ComfyUI reads
    <run>.comfy.safetensors                  the final file for ComfyUI
    <run>-step00000250.json ... <run>.json   a small record beside each saved file
```

- **A sample's name** is `<run>_<step>_<prompt>_<date and time>_<seed>`: `_000250_` is step 250, `e000000` the samples before the first step, `00` to `02` the prompt's place in `prompts.txt`, `42` the seed. An LTX sample is three files: the picture (`.mp4`), the sound (`.wav`) and both (`_av.mp4`).
- **The sample sheet** has a row for each sample prompt, in the order of `prompts.txt`, and a column for each round of samples, its step above it; of a clip, the middle frame. Past 12 rounds it shows 12, evenly spaced, with the first and the last. It carries the IPTC label of AI-generated pictures in its metadata.
- **The final file holds the same weights as the last checkpoint** when the steps are a multiple of 250: both trainers save that checkpoint once its step is done, then the final file, with no step between. With `moss`, the final file loads in ComfyUI as it is; with the LTX recipes, load the `.comfy.safetensors` copy.
- **The LTX trainer renders a step's samples twice** when a pass over the dataset ends on a step that renders samples: at the last step of a run whose steps are a multiple of 250, and at other rounds when a pass ends on such a step (with 10, 25, 50 or 125 files a pass, at every round). The second render is named by its pass (`e000039`): the same pictures, which the sample sheet leaves out. The trainer has no option to skip it, so the files stay. It costs the time of one round of samples, about 4.5 minutes for `ltx_mix`.
- **The JSON records** (LTX recipes only) give the step, the pass over the dataset (`epoch`), the time, the loss of that step (`loss`, with `loss_video`, and `loss_audio` when the step had sound), `loss_avg` and the learning rate (`lr`). `loss_avg` is the average of the last loss at each step of one pass. The record of the last checkpoint is written before that step's loss enters the average, and the final file's after it: so their `loss_avg` differs a little, and their `loss` is the same.
- **A LoRA file carries its recipe** in its header: base model, rank, alpha, learning rate, steps and dataset folder. A `moss` file also holds the text of every caption (`ss_tag_frequency`): keep that in mind before you share one.

### Options of a run

| Option | What it does |
|---|---|
| `--dataset NAME` | a folder of `/workspace/dataset`; or `--dataset FILE.toml`, a dataset config for several folders or other settings |
| `--steps N` | the number of training steps |
| `--lr X` | the learning rate: how fast the LoRA learns (the picture's, in `ltx_av` and `ltx_mix`) |
| `--rank N` | the LoRA's rank (its size); alpha changes by the same factor, so the learning speed stays the same (the picture's, in `ltx_av` and `ltx_mix`) |
| `--audio-lr X` | `ltx_av` and `ltx_mix`: the sound's learning rate ([The sound's own settings](#stills-clips-and-sound-in-one-run)) |
| `--audio-rank N` | `ltx_av` and `ltx_mix`: the sound's rank; its alpha changes by the same factor |
| `--from RUN` | start from the final LoRA of an earlier run of the same recipe and rank, or from one of its checkpoints by file name; with `--steps`. The trainer's log line `load network weights` lists any key that did not load |
| `--trigger WORD` | the trigger word of the third sample prompt, when the captions do not start with it |
| `--then RUN [options]` | another stage after this one, in the same background run |

The other `train` commands take these:

| Option | What it does |
|---|---|
| `--trigger WORD` | `train caption`: the trigger word at the start of every caption |
| `--avoid "word,word"` | `train caption`: words the captions must not use, such as those that describe the style |
| `--overwrite` | `train caption`: write every caption again, also those already written |
| `--audio` | `train caption`: with each clip's caption, what is heard (for `ltx_av`) |
| `--max-words N` | `train caption`: the most words a caption may have, the trigger word left out (40) |
| `--dry-run` | `train caption`: list the files to caption, and write nothing |
| `--all` | `train log`: every line of the run's log, as the trainer wrote it |
| `--yes` | `train stop`: stop without the question |

`train prep` takes the same options, and shows the settings they give. A chain has one prompts file, the first stage's: every stage renders its samples from it. A chain of three stages, here the three resolutions of an IC-LoRA, each stage starting from the one before:

```bash
train ltx_iclora fx_s1 --dataset fx/low.toml \
  --then fx_s2 --from fx_s1 --steps 1000 --lr 5e-5 --dataset fx/mid.toml \
  --then fx --from fx_s2 --steps 500 --lr 2e-5 --dataset fx/high.toml
```

The musubi-tuner recipes repeat settings proven on RTX PRO 6000 pods; `ltx_mix` follows the trainer's guide for mixed audio and video training, with the settings of `ltx_av`. The `moss` recipe follows the MOSS-Image guide of sd-scripts. Both run to the end on an RTX PRO 6000: `moss` makes about 1.4 steps a second on 1024 x 768 images; `ltx_mix` takes about 5.7 seconds a step on 121-frame clips at 960 x 544 with their sound, and about 3.2 seconds on average when half the steps are stills; its model in fp8 takes 22.4 GB once loaded and 27 GB at the first step. Before the first step, the trainer renders the sample prompts once: about 75 seconds a clip. The base file is the dev model in bf16 (42 GB): the trainer turns its frozen weights to fp8 as it loads them (`--fp8_base --fp8_scaled`, as in the trainer's own guide) and computes in bf16, since the 22 billion weights alone would take about 44 GB in bf16. FLUX 3 Image Klein has no recipe: neither trainer supports it yet.

### Sizes and lengths

`train` writes each run's dataset config from its recipe, so a folder of files needs no setting. A recipe's size and length are where our runs start, proven on RTX PRO 6000 pods: the trainer takes others.

| Recipe | It trains at | Clips |
|---|---|---|
| `zimage`, `qwen_edit` | 1024 x 1024 | |
| `moss` | 1024 x 1024, with 1,024 pixels at most on a side | |
| `ltx_images` | 1024 x 576 | |
| `ltx`, `ltx_av` | 960 x 544 | the first 121 frames, read at 25 fps |
| `ltx_iclora` | 1024 x 576, its control clip at half that | the first 121 frames, read at 25 fps |
| `ltx_mix` | 960 x 544 | whole, up to 121 frames, read at 25 fps |

- **A size is a number of pixels, and each file keeps its shape.** The trainer sorts the files into buckets: sizes of about that many pixels, one per shape, landscape, portrait or square. A file goes to the bucket nearest its shape, is resized to fill it, then cropped at the centre. With `ltx`, a 16:9 clip trains at 960 x 544, a 9:16 clip at 544 x 960 and a 4:3 clip at 832 x 608. So one folder holds files of any size and shape, and you crop none.
- **A file smaller than its bucket is enlarged**, and trains soft. Use files at the training size or larger.
- **A clip filmed faster than 25 fps loses frames**: from 50 fps, the trainer keeps every second frame. A clip at 24 fps is read as it is.

To train at another size, length or frame rate, edit the run's `dataset.toml` between `train prep` and the run, or give a copy of it with `--dataset`. Three settings do it:

| Setting | What it takes |
|---|---|
| `resolution` | the size, as a width and a height. The trainer rounds each bucket down to multiples of 32 on LTX 2.5 (64 for `ltx_iclora`) and of 16 on Z-Image and Qwen-Image-Edit |
| `target_frames` | the clips' length, as 8k + 1 frames: `[33]`, `[121]`, `[321]`. A shorter clip is left out. For `ltx_iclora`, give `reference_frames` the same number |
| `target_fps` | the frame rate the clips are read at, as a decimal. With `50.0`, clips filmed at 50 fps are read as they are, and train at that rate. Use one `[[datasets]]` block per frame rate, each with its own `cache_directory` |

The GPU's memory limits a size. A clip costs (width / 32) x (height / 32) x ((frames - 1) / 8 + 1) tokens: 8,160 at 960 x 544 x 121. Our recipes stay near 8,000, so a larger frame takes shorter clips: 1920 x 1088 x 33 costs 10,200. The chain of [Options of a run](#options-of-a-run) trains three such sizes, one after the other.

### Clips of several lengths

The trainer reads every clip at 25 frames per second: from a clip filmed at 50 fps, it keeps every second frame. The `ltx`, `ltx_av` and `ltx_iclora` recipes take the first 121 frames of each clip (4.8 seconds) and leave out a shorter clip, and the trainer's log does not say so. So before any GPU time, `train` reads the length of every clip. It says how many clips the trainer will leave out, names the first ones with their frames at 25 fps, and stops when no clip is long enough. A clip filmed slower than 24 fps is a special case: the trainer keeps every frame, numbers them at 25 fps and stops at number 121, so from a 16 fps clip it reads 78 frames. These recipes then leave that clip out, whatever its length, and `train` says so. A clip without its caption stops it too, since the trainer would stop on that clip.

To keep shorter clips with `ltx` or `ltx_av`, have each clip read whole, up to 121 frames. Save this dataset config as `/workspace/dataset/mychar_full.toml`, with your folder's name in it, then give it to the run: `train ltx mychar_v1 --dataset mychar_full.toml`.

```toml
[general]
caption_extension = ".txt"
enable_bucket = true
resolution = [960, 544]
batch_size = 1

[[datasets]]
video_directory = "/workspace/dataset/mychar"
cache_directory = "/workspace/cache/ltx/mychar_full"
frame_extraction = "full"
max_frames = 121
target_fps = 25.0
num_repeats = 1
```

Each clip then gives all its frames up to 121, rounded down to a length of 8k + 1 frames, the lengths LTX's video encoder takes: 97 stays 97, 100 becomes 97. The trainer decodes each clip whole before it keeps the start, so cut a long clip first. The `ltx_mix` recipe reads its clips this way.

### Stills, clips and sound in one run

The `ltx_mix` recipe trains the look, the motion and the sound of a subject in one run. Put each kind of file in its own sub-folder of the dataset folder, each file with its caption. Each sub-folder is optional:

| Sub-folder | Files | What they teach |
|---|---|---|
| `images/` | stills | the look; a still teaches the sound nothing |
| `clips/` | clips of any length, with or without a sound track | the motion, and the sound when the clip has one |
| `audio/` | sound files: `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, `.aac`, `.opus` or `.wma` | the sound alone |

Any mix works: stills and clips, clips and sound files, stills and sound files, or all three. A dataset folder without these sub-folders works too: `train` sorts its files by kind. Each file then needs its own name, since a still and a clip of the same name would share one caption.

```bash
python pod.py push --dataset mysubject mysubject/     # mysubject/images, mysubject/clips, mysubject/audio
train ltx_mix mysubject_v1 --dataset mysubject        # in a terminal on the pod
```

Before any GPU time, `train` checks the mix:

- **The share of steps with sound.** In each pass over the dataset, the trainer takes every file once, so the share of steps with sound is the share of files with sound. Many stills slow the sound down. The trainer's guide aims at 30 to 50% of steps with sound. `train` repeats the clips and the sound files, up to 10 times in each pass, until at least 30% of the steps have sound, and writes the repeats in the run's `dataset.toml` (`num_repeats`). `--audio_batch_probability 0.4` then spreads the steps with sound through each pass.
- **A clip without a sound track** trains the picture only. The trainer's sound cache counts it as failed (`No audio stream found`), so `train` names those clips first.
- **The sound's own settings.** `ltx_av` and `ltx_mix` train two LoRAs in one file: the picture's at rank 32, alpha 32 and a learning rate of 1e-4, the sound's at rank 16, alpha 16 and 5e-5, lower because the sound learns faster than the picture (the trainer's guide). `--lr` and `--rank` change the picture's; `--audio-lr` and `--audio-rank` change the sound's, its alpha following its rank. The trainer gives the sound's settings to every module whose name contains `audio_`, the two attentions between picture and sound included. `train prep` shows both sets before anything starts.
- **No sound at all** stops the run, since the recipe trains the sound too. For the picture alone, train `ltx_images` on the stills, then `ltx` on the clips with `--from` the first run.
- **A file without its caption**: a still is left out; a clip or a sound file stops the run, since the trainer would stop on it.
- **Clips of any length** count: the recipe reads each clip whole, up to 121 frames ([Clips of several lengths](#clips-of-several-lengths)).

**Captions.** `train caption mysubject --trigger mysbj` gives each kind its own prompt: a still is described as an image, a clip with a sound track with what is seen and what is heard, a silent clip with what is seen. The caption model sees pictures and hears nothing: for a clip, it guesses what is heard from what it sees, so read every line about sound. It writes nothing for a sound file. `train caption` lists those, and you write each caption yourself, in a `.txt` of the same name: the trigger word, then what is heard (a voice and its words, a place, a noise).

## How `up` picks a GPU

1. It reads Runpod's catalog: every GPU type in stock on hosts with CUDA 13.0 or newer (driver 580 or newer, which the course's int8 models need).
2. It tries the profile's GPU on **Secure Cloud** (Runpod's own data centers), nearest first: your country, then your region, then the other region. Your country comes from your computer's clock (`America/Toronto` gives Canada); `setup --region EU --country FR` changes it.
3. When that GPU has no stock, it proposes the cheapest GPU in stock that fits the profile: the profile's memory (32 GB for `image` and `3d`, 96 GB for `video` and `train`), a Blackwell chip or newer, and never a 1g MIG slice (the smallest share of a larger GPU: one was seven times slower than an RTX 5090 in our tests). On its own, it never takes a GPU that costs more than the course's dearest one, the RTX PRO 6000, at its price of the day in Runpod's catalog. No price is written in the toolkit: `up` reads them all at each launch. `--max-price` sets a ceiling of your own.
4. Below the GPUs that fit, it lists up to six others in stock, Blackwell first, then cheapest: whole GPUs with 32 GB or more that miss the profile's rule, such as an RTX 5090 for `video` or an H100, each with what it misses. `up` creates one only when you choose it.
5. It creates a pod only where the catalog shows stock, and always names the data center: left to choose, Runpod twice placed a pod on a host that was being removed.
6. Right after creation, it checks the host. A host with maintenance under way, or due within 24 hours, is terminated at once (a few seconds billed), and the next machine is tried.

Before it asks you to confirm, `up` shows your credit and how many hours it buys at the proposed price. Every GPU of the table has a number: Enter creates the proposed one, a number creates that GPU instead. When nothing that fits is free, a number takes another GPU; Enter stops, or waits with `--retry`. `--gpu NAME` takes one GPU from the list, by its short name (`"RTX PRO 4500 SE"`) or full id; repeat it to accept several, tried in the order given. `--community` also considers Community Cloud.

**Waiting for a GPU.** With `--retry`, `up` waits instead of stopping when nothing that fits is free: one question first, whose answer can also be a number from the table. It reads the catalog every 15 seconds (`AINVFX_RETRY_EVERY`) and creates the first fitting GPU that frees up: one pod, never more. Ctrl+C ends the wait, and nothing bills before a pod exists.

```bash
python pod.py up image+video --gpu B200 --gpu B300 --retry
```

## What the log says

The template's start command runs [`bootstrap.sh`](bootstrap.sh). Every line it writes starts with `[AINVFX]`. Before it, `up` shows Runpod's own system log as `[RUNPOD]` lines: the host downloading the image, then starting the container. These words mark the steps:

| The log says | It means |
|---|---|
| `COMFYUI UP`, then `PROXY OK` | ComfyUI runs and answers at its public address. The models still download |
| `AGENT ON` | With `AINVFX_COMFY_AGENT=1`: Comfy Agent is ready. Open it through `python pod.py tunnel` ([Comfy Agent](#comfy-agent)) |
| `MODELS DONE` | Every file of the profile is on the pod, with the total time and speed |
| `TRAINERS OK` | With `train`: the trainers and the `train` command are ready |
| `SELFTEST OK` | MOSS-Image made a test image: a thank-you poster with this repository's address. It needs the `image` profile |
| `READY` | The pod is ready. The line gives the ComfyUI and JupyterLab links |
| `Warning:` | Something is wrong or slow, such as an old driver or a slow disk. The line says what to do |
| `ACTION NEEDED` | Gated files were not downloaded (below) |
| `FAILED` | The pod cannot work on that machine. It stays up so the log can be read, and it bills |

The log is also written to `/workspace/ComfyUI/input/ainvfx/bootstrap.log`, so the pod serves it at its ComfyUI address too. [ARCHITECTURE.md](ARCHITECTURE.md) describes every step.

**A training run's log.** A run writes everything its trainer prints into `train.log`, in the run's folder: each step twice, every request to Hugging Face, a progress bar for each sample. On screen, `train` and `train log` show the lines that matter: every `[AINVFX]` line, each cache with its length, the steps with their loss (`avr_loss`) about fifteen times a run and at least every 10 minutes, one line for each round of samples and each checkpoint, every warning and error once, and the end. When a run fails, its traceback shows whole, after the lines before it. `train log --all` shows every line, as the trainer wrote them.

## When something goes wrong

- **`FAILED` in the log.** The pod cannot work on that machine: Python, PyTorch or ComfyUI could not be installed, or PyTorch cannot see the GPU. The line says which. Terminate the pod and create another (`python pod.py down`, then `up`): it lands on another machine. `up` stops on that line.
- **`ACTION NEEDED` in the log.** Some gated files were not downloaded. Logged in to Hugging Face with the account the log names, click "Agree and access repository" on each page listed. Then download them on the same pod: `bash /tmp/ainvfx-bootstrap.sh models`, in JupyterLab's terminal or after `python pod.py ssh`. A pod without a token needs one first (`setup --hf-token`), then a new pod.
- **A file does not go through.** `push`, `push --dataset` and the `train` commands that send your edits try each file three times, 5 seconds apart, and say so at each try. After the third, the message names the file and the reason: type the same command again, and the files already sent are skipped. When a pod that reached `READY` does not answer three times, the message says that the connection to the pod is lost for now: check your network, then type the command again; `python pod.py status` shows the pod.
- **The trainers did not install.** The log says why. `bash /tmp/ainvfx-bootstrap.sh trainer` tries again on the same pod.
- **No container after 8 minutes.** `up` prints a warning: the host is still downloading the image, or does not respond. The pod bills meanwhile. Run `python pod.py down`, then `up` again, usually in another data center.
- **A blank "403" page from the Connect button.** Press Enter in the address bar. ComfyUI refuses a page opened by a click from another site (a protection against sites that would control it), never an address typed or opened by `pod.py open`.
- **GitHub unreachable at start.** The start command falls back to Runpod's own `/start.sh`: the pod still starts SSH and JupyterLab, so you can read the error.
- **Any other error after the pod exists.** `pod.py` prints a message that names the pod, never a traceback. `python pod.py list` shows your pods, `down` terminates one. `AINVFX_DEBUG=1` prints the full trace for a bug report.

## Security

- ComfyUI has no login, and its proxy address is public: the pod id is its only protection. The log, served at that address, holds JupyterLab's token. Keep the address to yourself, and terminate the pod when you are done.
- Community Cloud runs on machines owned by third parties. Keep client material on Secure Cloud, or on your own computer.
- Comfy Agent, when you turn it on, answers only requests made on the pod itself: `pod.py tunnel` reaches it through SSH, with your key. Code that runs on the pod can reach it too, and anyone with the pod's address can install a node pack there (the Manager). Terminate the pod after a session with the agent.
- The API key is in one file readable by your account only (`chmod 600`, or an `icacls` grant on Windows). `RUNPOD_API_KEY` in the environment takes precedence, so you can avoid the file entirely.
- The Hugging Face token stays on Runpod as a secret; pods receive it when they start.
- Nothing survives termination: `down` downloads your results first.

## Updating

```bash
git pull
```

A pod created after the update uses the new values; a running pod keeps its own. Prices change: `up` always shows the live price, and [Runpod's pricing page](https://docs.runpod.io/pods/pricing) lists them all.

## Contributing

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the code is built, how to test it without a Runpod account (`python -m unittest discover -s tests`) and how a release is made. Bugs and questions: [the issues page](https://github.com/AInVFX/ainvfx-runpod/issues), or [the AInVFX Discord](https://discord.gg/6CKSa3b5ks).

## Credits and licence

Maintained by [AInVFX](https://www.ainvfx.com/) for its [Generative AI Bootcamp for Film and TV](https://www.ainvfx.com/bootcamp/) and open to everyone, in partnership with [Runpod](https://www.runpod.io/). Not affiliated with [Comfy Org](https://www.comfy.org/): [ComfyUI](https://github.com/Comfy-Org/ComfyUI) is theirs, under the [GPL-3.0 licence](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE). The models come from their authors on [Hugging Face](https://huggingface.co/), each under its own licence (see the repository named in [`models.json`](models.json)). The trainers keep their own licences: musubi-tuner and sd-scripts are Apache 2.0. The Runpod logo belongs to Runpod and the AInVFX logo to AInVFX. This code is released under the [Apache License 2.0](LICENSE).
