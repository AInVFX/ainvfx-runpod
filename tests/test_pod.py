#!/usr/bin/env python3
"""Tests for pod.py. Standard library only: nothing reaches Runpod, nothing is billed, and the real
~/.ainvfx-runpod is untouched (the end-to-end tests run with HOME in a temporary folder).

    python -m unittest discover tests      # from the repository root

`Helpers` are unit tests of the pure functions. `EndToEnd` starts a fake Runpod API (REST v2, the GraphQL
host and credit queries, the GPU catalog), a fake ComfyUI and a fake JupyterLab on 127.0.0.1, and runs the real
commands through subprocess, as a user would. The fake log stream behaves as the real one was seen to: events
carry their time as id, a `since` cursor is exclusive at one-second resolution, the stream stays open with
keepalives, and the lines after SELFTEST OK never arrive on a live connection (only a fresh request serves
them). Each test's docstring names the incident it reproduces.
"""
import base64, hashlib, itertools, json, os, re, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, unittest
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
POD_PY = os.path.join(ROOT, "pod.py")
sys.path.insert(0, ROOT)
import pod  # noqa: E402  (the module under test; importing it has no side effect)

# No size of the course's models.json is written in these tests: the list changes with every release. The disk rule is
# tested on RULE_MODELS, a fixed list whose expected disks are worked out by hand (Helpers.test_the_disk_rule); the
# end-to-end tests compare what `up` prints with profile_spec on the list it reads (expected_disk_line); test_repo
# checks the README's Profiles table against models.json.
RULE_MODELS = {
    "profiles": {"image": ["a", "shared"], "3d": ["small"], "video": ["v", "shared"]},
    "files": {"a": {"gb": 100}, "shared": {"gb": 20}, "small": {"gb": 5}, "v": {"gb": 60}, "t1": {"gb": 30}, "t2": {"gb": 40}},
    "training": {"one": {"model": "t1", "vae": "shared"}, "two": {"model": "t2"}},
}


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def expected_disk_line(profiles, models=None):
    """The line `up` prints for these profiles and the disk it asks Runpod for, from the models list it reads."""
    spec = pod.profile_spec(profiles, models)
    return ("profile {}: about {} GB of models, a {} GB container disk".format(spec["label"], spec["gb"], spec["disk"]),
            spec["disk"])
BOOT = [  # the scripted bootstrap log: (seconds after creation, line)
    (0, "[AINVFX] bootstrap start · profile image · ComfyUI v0.39.0"),
    (0, "[AINVFX] no HF_TOKEN: the gated files (LTX, video sessions) will be skipped; the image models need none"),
    (1, "[AINVFX] step 0/5 starting Runpod's /start.sh in the background (SSH, JupyterLab on port 8888)"),
    (1, "[AINVFX] step 1/5 health check"),
    (1, "[AINVFX] GPU: NVIDIA GeForce RTX 5090, 32607 MiB, 610.43.02"),
    (2, "[AINVFX] disk: write 4284 MB/s · read 4306 MB/s"),
    (2, "[AINVFX] step 2/5 install (uv, Python 3.13, PyTorch cu130, ComfyUI v0.39.0)"),
    (3, "[AINVFX] ComfyUI v0.39.0 in /workspace/ComfyUI · environment /workspace/venv"),
    (3, "[AINVFX] step 3/5 start ComfyUI on port 8188"),
    (4, "[AINVFX] COMFYUI UP · https://fakepod1-8188.proxy.runpod.net"),
    (4, "[AINVFX] PROXY OK · https://fakepod1-8188.proxy.runpod.net answers from outside"),
    (4, "[AINVFX] step 4/5 models of profile image"),
    (5, "[AINVFX] models: 14 files in profile image · 14 to download (62.9 GB) · 0 already present or skipped"),
    (5, "[AINVFX] models 1/14 · 0.0 of 62.9 GB done · downloading z_image_turbo_int8_convrot.safetensors (6.2 GB) from Comfy-Org/z_image_turbo"),
    (5, "[AINVFX] models 1/14 · z_image_turbo_int8_convrot.safetensors in 10 s · 600 MB/s · 6.2 of 62.9 GB (9%) · about 1 min 34 s left"),
    (6, "[AINVFX] MODELS DONE 14/14 present · 59G on disk · 59 GB downloaded in 91 s (650 MB/s)"),
    (6, "[AINVFX] step 5/5 self-test"),
    (7, "[AINVFX] SELFTEST OK · MOSS-Image 1024 x 1024, 25 steps, in 38.0 s (models loaded from disk) · output/ainvfx_selftest_00001_.png"),
    (7, "[AINVFX] READY · ComfyUI https://fakepod1-8188.proxy.runpod.net · JupyterLab https://fakepod1-8888.proxy.runpod.net/lab?token=faketoken · log /workspace/ComfyUI/input/ainvfx/bootstrap.log"),
    (7, "[AINVFX] remember: terminate the pod when you are done"),
]
# bootstrap.sh on a host whose network times out on every PyTorch route (seen on 6 Oct 2026):
# the log stops at a FAILED line and the pod stays up; READY never comes.
BOOT_FAILED = BOOT[:7] + [
    (3, "[AINVFX] Warning: PyTorch download from https://download.pytorch.org/whl/cu130 failed (the lines above name the file)"),
    (3, "[AINVFX] PyTorch: trying PyPI (attempt 1 of 2): the same CUDA 13.0 build, with the NVIDIA libraries from PyPI"),
    (4, "[AINVFX] PyTorch: trying PyPI (attempt 2 of 2): the same CUDA 13.0 build, with the NVIDIA libraries from PyPI"),
    (4, "[AINVFX] FAILED: PYTORCH COULD NOT BE DOWNLOADED on this machine: the network of this host timed out (the lines above)."),
    (4, "[AINVFX] the pod stays up so this log can be read, and it bills until you terminate it"),
]
# Runpod's own system log, as seen on a real pod on 5 October 2026: the host fetches the image one
# Docker layer at a time (many "<layer> Extracting" lines), then starts the container. PULL_START
# lines are scripted from creation; PULL_END lines from the container start (STATE["pull_seconds"]).
PULL_START = [
    (0, "create container runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"),
    (0, "1.0.2-cu1281-torch280-ubuntu2404 Pulling from runpod/pytorch"),
    (0, "38e4c3f3c358 Pulling fs layer"), (0, "a1b2c3d4e5f6 Pulling fs layer"), (0, "0123456789ab Pulling fs layer"),
    (1, "0123456789ab Already exists"), (1, "38e4c3f3c358 Downloading"), (1, "a1b2c3d4e5f6 Downloading"),
    (2, "38e4c3f3c358 Extracting"), (3, "38e4c3f3c358 Extracting"), (4, "38e4c3f3c358 Extracting"),
    (5, "a1b2c3d4e5f6 Download complete"), (6, "38e4c3f3c358 Extracting"),
]
PULL_END = [
    (-2, "38e4c3f3c358 Pull complete"), (-1, "a1b2c3d4e5f6 Extracting"), (-1, "a1b2c3d4e5f6 Pull complete"),
    (-1, "Status: Downloaded newer image for runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"),
    (0, "start container for runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404: begin"),
]
STEP = 0.4            # one scripted second of pod time = 0.4 real seconds
LIVE_LIMIT = 17       # BOOT lines from this index on (SELFTEST OK, READY) are never sent on a live connection
NEVER_LIVE = {l for _, l in BOOT[LIVE_LIMIT:]}
STATE = {"pods": {}, "posts": [], "logs_403": False, "no_proxy_log": False, "uploads": [], "count": 0,
         "no_5090": False, "maint_dcs": set(), "maint_community": False, "graphql_down": False,
         "full_dcs": set(), "pro6000_dcs": None, "balance": 212.40,
         "catalog_reads": 0,      # GET /v2/catalog/gpus on Secure Cloud so far (--retry)
         "schedule": {},          # GPU id -> [(first read, data centers with stock), ...]: see stock_now()
         "pull_seconds": 0,       # scripted seconds the image pull lasts before the container starts
         "history_3d": False,     # the history also reports a GLB under "3d", and a temp preview
         "outfiles": None,        # the pod's output folder as {relative path: bytes}; None = JupyterLab off
         "refuse": {},            # {relative path: how many more downloads of that file fail (-1: every one)}
         "put_fail": {},          # {path under JupyterLab's root: how many more writes of it answer 502, empty (-1: all)}
         "blips": 0,              # how many more requests through the pod's address answer 502 with an empty body
         "logs_hang_for": 0}      # real seconds after creation during which the logs route sends nothing, not even headers


def stock_now(gid, default):
    """The Secure data centers with stock for one GPU type at this catalog read. STATE["schedule"] maps a GPU id
    to [(first read, data centers), ...]: the last step reached wins, so a GPU can come into stock, or move,
    while `up --retry` waits. A GPU type not in it keeps its usual stock."""
    plan = STATE.get("schedule", {}).get(gid)
    if plan is None:
        return default
    dcs = ()
    for first_read, step in plan:
        if STATE["catalog_reads"] >= first_read:
            dcs = step
    return tuple((d, "LOW") for d in dcs)


def fake_catalog(cloud):
    """GET /v2/catalog/gpus for one cloud, in the shape read from Runpod on 7 October 2026: Secure stock
    lists its data centers, Community stock comes with none. STATE["no_5090"] reproduces that morning:
    no RTX 5090 on Secure Cloud anywhere, some on Community. The B200 (prices of 19 October 2026) has no
    stock unless STATE["schedule"] gives it some."""
    def gpu(gid, name, mem, p_secure, p_comm, secure_dcs=(), community=False):
        secure_dcs = stock_now(gid, secure_dcs)
        e = {"id": gid, "name": name, "memory": mem, "manufacturer": "NVIDIA",
             "price": {"secure": p_secure, "community": p_comm}}
        if cloud == "SECURE":
            e["availability"] = "LOW" if any(lvl != "NONE" for _, lvl in secure_dcs) else "NONE"
            if secure_dcs:
                e["dataCenters"] = [{"id": d, "name": d, "availability": lvl} for d, lvl in secure_dcs]
        else:
            e["availability"] = "LOW" if community else "NONE"
        return e
    rtx5090_dcs = () if STATE["no_5090"] else (("EU-CZ-1", "LOW"), ("US-TX-3", "HIGH"), ("CA-MTL-1", "LOW"), ("EUR-NO-1", "NONE"))
    return [
        gpu("NVIDIA GeForce RTX 5090", "RTX 5090", 32, 1.19, 0.69, rtx5090_dcs, community=True),
        gpu("NVIDIA GeForce RTX 4090", "RTX 4090", 24, 0.74, 0.34, (("CA-MTL-1", "HIGH"),), community=True),
        gpu("NVIDIA H100 80GB HBM3", "H100 SXM", 80, 3.49, 2.69, (("CA-MTL-1", "LOW"),)),
        gpu("NVIDIA RTX PRO 4500 Blackwell Server Edition", "RTX PRO 4500 SE", 32, 0.72, 0.5, (("US-KS-2", "LOW"),)),
        gpu("NVIDIA B300 SXM6 AC MIG 1g.34gb", "B300 MIG 34GB", 34, 0.5, 0.5, (("US-WA-2", "LOW"),)),
        gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", "PRO 6000 MIG 24GB", 24, 0.59, 0.5, (("US-PA-1", "LOW"),)),
        gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000", 96, 2.49, 1.69,
            STATE.get("pro6000_dcs") or (("US-NC-2", "LOW"), ("CA-MTL-1", "LOW"), ("EU-CZ-1", "LOW"))),
        gpu("NVIDIA B300 SXM6 AC", "B300", 288, 7.89, 6.94, (("EU-NL-1", "LOW"),)),
        gpu("NVIDIA B200", "B200", 180, 7.99, 5.98),
    ]


REMOVED_NOTE = ("This server will be removed from the platform to make room for more hardware. "
                "Please note that ALL DATA WILL BE LOST.")


# `tunnel`'s stand-in for ssh (tests write it with this Python as its interpreter)
FAKE_SSH = """import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
with open(os.environ["FAKE_SSH_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
args, seconds = sys.argv[1:], float(os.environ.get("FAKE_SSH_SECONDS", "3"))
if "-L" in args and seconds > 0:
    class Stats(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"{}" if self.path == "/system_stats" else b"not found"
            self.send_response(200 if self.path == "/system_stats" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", int(args[args.index("-L") + 1].split(":")[0])), Stats)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(seconds)
sys.exit(int(os.environ.get("FAKE_SSH_CODE", "0")))
"""


def pod_seconds(pod):
    return (time.time() - pod["t0"]) / STEP


def container_started(pod):
    return pod_seconds(pod) >= STATE["pull_seconds"]


def all_events(pod):
    """Every scripted (second, source, line) of this pod, in order."""
    pull = STATE["pull_seconds"]
    ev = [(s, "system", l) for s, l in PULL_START if pull] + [(pull + s, "system", l) for s, l in PULL_END if pull]
    ev += [(pull + s, "container", l) for s, l in (STATE.get("boot") or BOOT)]
    return sorted(ev, key=lambda e: e[0])


def visible_events(pod):
    return [e for e in all_events(pod) if e[0] <= pod_seconds(pod)]


def visible_lines(pod):
    """The container lines written so far, as (second, line): what the pod's own log copy holds."""
    return [(s, l) for s, src, l in visible_events(pod) if src == "container"]


def pod_of(path):
    for pid, p in STATE["pods"].items():
        if "/" + pid in path:
            return pid, p
    return None, None


class QuietServer(ThreadingHTTPServer):
    """The fake server. socketserver prints a traceback for any error in a request thread; a connection that
    the client closed while the fake still wrote (BrokenPipeError, or ConnectionResetError when the client's
    side has already reset it: seen with Python 3.14 on Ubuntu, 16 and 19 Oct 2026) is normal here, not a
    failure, so it prints nothing. Every other error still prints its traceback."""
    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def ts_of(sec):
    base = datetime(2026, 10, 5, 3, 36, 57, tzinfo=timezone.utc)
    return (base + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%SZ")


WEB_FILES = dict([("shot_%04d.exr" % n, bytes([n % 256]) * (2000 + n)) for n in range(98, 104)] + [("notes.txt", b"notes")])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def problem(self, code, detail):
        self.send_json(code, {"title": "error", "status": code, "detail": detail})

    def empty(self, code):
        """An error with no text at all, as a proxy can answer when the pod behind it does not."""
        self.send_response(code); self.send_header("Content-Length", "0"); self.end_headers()

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ------------------------------------------------------------- fake Runpod API v2
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path
        if p.startswith("/web/"):
            return self.web(p)
        if "/8888/api/kernels/" in p and (self.headers.get("Upgrade") or "").lower() == "websocket":
            return self.fake_kernel()
        if p.startswith("/proxy/"):
            return self.proxy_get(p, q)
        if p.startswith("/files/"):          # a models list served as a raw file
            body = STATE["files"].get(p)
            if body is None:
                return self.problem(404, "no such file")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if p == "/v2/slow":                 # answers after 3 s: a host that does not respond
            time.sleep(3)
            return self.send_json(200, {"slow": True})
        if self.headers.get("Authorization") != "Bearer fake-key":
            return self.problem(401, "bad key")
        if p == "/v2/pods":
            pods = [self.view_of(pod) for pod in STATE["pods"].values() if not pod["deleted"]]
            return self.send_json(200, {"pods": pods, "pagination": {"nextCursor": None}})
        if p.startswith("/v2/pods/") and p.endswith("/logs"):
            pid, pod = pod_of(p)
            return self.logs(q, pod) if pod and not pod["deleted"] else self.problem(404, "pod not found")
        if p.startswith("/v2/pods/"):
            pid, pod = pod_of(p)
            if not pod or pod["deleted"]:
                return self.problem(404, "pod not found")
            return self.send_json(200, self.view_of(pod))
        if p == "/v2/catalog/gpus":
            cloud = q.get("cloud", ["SECURE"])[0]
            if cloud == "SECURE":
                STATE["catalog_reads"] += 1
            return self.send_json(200, {"gpus": fake_catalog(cloud)})
        if p == "/v2/account/secrets":
            return self.send_json(200, {"secrets": []})
        if p == "/v2/account/ssh-keys":
            return self.send_json(200, {"keys": []})
        return self.problem(404, "no route " + p)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/graphql":
            return self.graphql()
        if u.path.startswith("/proxy/") and u.path.endswith("/8888/api/kernels"):
            self.body()
            if STATE["outfiles"] is None or self.headers.get("Authorization") != "token faketoken":
                return self.problem(403, "Forbidden")
            STATE["kernels"].append("started")
            return self.send_json(201, {"id": "k1", "name": "python3"})
        if u.path.startswith("/proxy/") and u.path.endswith("/upload/image"):
            STATE["uploads"].append(len(self.body()))
            return self.send_json(200, {"name": "x.png", "subfolder": "", "type": "input"})
        if self.headers.get("Authorization") != "Bearer fake-key":
            return self.problem(401, "bad key")
        if u.path == "/v2/pods":
            body = json.loads(self.body())
            STATE["posts"].append(body)
            if body.get("dataCenterIds") == ["EU-CZ-1"]:
                return self.problem(400, "no capacity in EU-CZ-1")   # the first candidate fails: the loop must go on
            if (body.get("dataCenterIds") or [None])[0] in STATE.get("full_dcs", ()):
                return self.problem(400, "There are no instances currently available")
            pod = self.new_pod(body["name"], body["gpu"]["id"], (body.get("dataCenterIds") or ["?"])[0])
            pod["cloud"] = body.get("cloud") or "SECURE"
            return self.send_json(201, self.view_of(pod))
        return self.problem(404, "no route")

    def graphql(self):
        """The one GraphQL query pod.py sends: the pod's host and its maintenance window. A host in a data
        center of STATE["maint_dcs"] (or any Community host with STATE["maint_community"]) is the host of
        5 and 7 October 2026: maintenance started days ago, ends in months, the server is being removed."""
        query = json.loads(self.body() or b"{}").get("query", "")
        if self.headers.get("Authorization") != "Bearer fake-key":
            return self.send_json(200, {"errors": [{"message": "Unauthorized"}], "data": {"pod": None}})
        if STATE["graphql_down"]:
            return self.problem(503, "unavailable")
        if "myself" in query:            # the credit and the spend rate
            running = [p for p in STATE["pods"].values() if not p.get("deleted")]
            return self.send_json(200, {"data": {"myself": {"clientBalance": STATE["balance"],
                                                            "currentSpendPerHr": round(sum(p["cost"] for p in running), 2)}}})
        m = re.search(r'podId:\s*"([^"]+)"', query)
        pod = STATE["pods"].get(m.group(1)) if m else None
        if not pod:
            return self.send_json(200, {"data": {"pod": None}})
        machine = {"podHostId": pod["id"] + "-host", "dataCenterId": None if pod["dataCenterId"] == "?" else pod["dataCenterId"],
                   "location": "somewhere", "maintenanceStart": None, "maintenanceEnd": None, "maintenanceNote": None}
        if pod["dataCenterId"] in STATE["maint_dcs"] or (pod.get("cloud") == "COMMUNITY" and STATE["maint_community"]):
            now = datetime.now(timezone.utc)
            machine.update(maintenanceStart=(now - timedelta(days=8)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                           maintenanceEnd=(now + timedelta(days=172)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                           maintenanceNote=REMOVED_NOTE)
        return self.send_json(200, {"data": {"pod": {"id": pod["id"], "machine": machine}}})

    @staticmethod
    def new_pod(name, gpu, dc):
        STATE["count"] += 1
        pid = "fakepod{}".format(STATE["count"])
        cost = {"NVIDIA GeForce RTX 5090": 1.19, "NVIDIA RTX PRO 6000 Blackwell Server Edition": 2.49}.get(gpu, 0.72)
        pod = {"id": pid, "name": name, "cost": cost, "gpu": {"id": gpu, "count": 1}, "dataCenterId": dc,
               "cudaVersion": "13.3", "createdAt": ts_of(0), "template": None,
               "ssh": {"direct": {"host": "81.27.69.177", "port": 32554, "username": "root"}},
               "runtime": {"gpus": [{"util": 0, "memoryUtil": 0}]}, "t0": time.time(), "deleted": False}
        STATE["pods"][pid] = pod
        return pod

    @staticmethod
    def view_of(pod):
        v = {k: val for k, val in pod.items() if k not in ("t0", "deleted", "cloud")}
        v["status"] = "RUNNING" if pod_seconds(pod) >= 1 else "STARTING"
        if not container_started(pod):
            v["runtime"] = None              # no container reported yet: image pull, create or boot
        if pod_seconds(pod) < 2:
            v["dataCenterId"] = None         # the scheduler reports it a few seconds after RUNNING
        return v

    def do_PUT(self):
        if self.path.startswith("/proxy/") and "/8888/" in self.path:
            return self.jupyter_write("PUT")
        self.body()
        return self.send_json(200, {"keys": []})

    def do_PATCH(self):
        return self.jupyter_write("PATCH")

    def do_DELETE(self):
        if self.path.startswith("/proxy/") and "/8888/api/kernels/" in self.path:
            STATE["kernels"].append("removed")
            self.send_response(204); self.send_header("Content-Length", "0"); self.end_headers()
            return
        if self.path.startswith("/proxy/") and "/8888/" in self.path:
            return self.jupyter_write("DELETE")
        if self.headers.get("Authorization") != "Bearer fake-key":
            return self.problem(401, "bad key")
        pid, pod = pod_of(self.path)
        if not pod:
            return self.problem(404, "pod not found")
        pod["deleted"] = True
        self.send_response(204)
        self.end_headers()

    def logs(self, q, pod):
        if STATE["logs_403"]:
            return self.problem(403, "this key cannot read logs")
        while time.time() - pod["t0"] < STATE["logs_hang_for"]:
            time.sleep(0.1)                        # a host that does not answer: no headers at all
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        since = q.get("since", [None])[0]
        tail = int(q.get("tail", ["100"])[0])
        source = q.get("source", [None])[0]
        events = [e for e in all_events(pod) if not source or e[1] == source]
        if since:
            # exclusive at second resolution, like the real cursor
            start = [i for i, e in enumerate(events) if ts_of(e[0]) > since]
            idx = start[0] if start else len([e for e in events if e[0] <= pod_seconds(pod)])
        else:
            idx = max(0, len([e for e in events if e[0] <= pod_seconds(pod)]) - tail)
        backlog = len([e for e in events if e[0] <= pod_seconds(pod)])   # what the stored log holds at connection time
        deadline, last_keepalive = time.time() + 60, time.time()
        while time.time() < deadline:
            vis = [e for e in events if e[0] <= pod_seconds(pod)]
            while idx < len(vis):
                s, src, line = vis[idx]
                if line in NEVER_LIVE and idx >= backlog:
                    break                          # written after SELFTEST OK: never delivered live
                ev = "id: {}\ndata: {}\n\n".format(ts_of(s), json.dumps({"ts": ts_of(s), "source": src, "line": line}))
                try:
                    self.wfile.write(ev.encode()); self.wfile.flush()
                except ConnectionError:            # the client closed the stream: pod.py does it on purpose
                    return
                idx += 1
            if time.time() - last_keepalive > 1:   # keepalives defeat an idle timeout
                last_keepalive = time.time()
                try:
                    self.wfile.write(b": keepalive\n\n"); self.wfile.flush()
                except ConnectionError:
                    return
            time.sleep(0.1)

    # ------------------------------------------------------------- fake ComfyUI behind the proxy
    def proxy_get(self, p, q):
        if STATE["blips"]:                                  # the pod's address fails for a moment
            STATE["blips"] -= 1
            return self.empty(502)
        pid, pod = pod_of(p)
        up = pod and not pod["deleted"] and pod_seconds(pod) >= STATE["pull_seconds"] + 4
        if not up:
            return self.problem(502, "no comfy yet")
        if "/%d/" % 8888 in p:
            return self.jupyter_get(p)
        if p.endswith("/system_stats"):
            return self.send_json(200, {"system": {"comfyui_version": "0.39.0"}})
        if p.endswith("/history"):
            done = pod_seconds(pod) >= STATE["pull_seconds"] + 7
            hist = {"p1": {"outputs": {"9": {"images": [{"filename": "ainvfx_selftest_00001_.png",
                                        "subfolder": "", "type": "output"}]}}, "status": {"completed": True}}}
            if STATE["history_3d"]:      # the shape of ComfyUI 0.42.1's Save 3D (Advanced) and a temp preview
                hist["p2"] = {"outputs": {"12": {"3d": [{"filename": "D6_E2_mesh_00001_.glb", "subfolder": "BTC2",
                                                         "type": "output"}],
                                                 "camera_info": [{"position": [0, 1, 2]}], "model_3d_info": []},
                                          "7": {"images": [{"filename": "ComfyUI_temp_00001_.png", "subfolder": "",
                                                            "type": "temp"}]}},
                              "status": {"completed": True}}
            return self.send_json(200, hist if done else {})
        if p.endswith("/view"):
            if q.get("type") == ["input"] and q.get("filename") == ["bootstrap.log"] and q.get("subfolder") == ["ainvfx"]:
                if STATE["no_proxy_log"]:
                    return self.problem(404, "no such file")
                data = "\n".join(l for _, l in visible_lines(pod)).encode()
            elif q.get("type") == ["output"] and q.get("filename") == [".job.json"] and q.get("subfolder") == ["train"]:
                runs = STATE["runs"]                # the run's record at each look, the last one for good: a record,
                run = runs.pop(0) if len(runs) > 1 else runs[0] if runs else None   # None (no file), "down" (no ComfyUI)
                if not isinstance(run, dict):
                    return self.problem(502 if run else 404, "bad gateway" if run else "no such file")
                data = json.dumps(run).encode()
            else:
                data = b"\x89PNG fake image bytes"
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data); return
        return self.problem(404, "no route")

    def web(self, p):
        """A small web site for `push URL`: /web/shot/ is a folder page as a web server writes it (a parent link, sort
        links, a subfolder, a link to another site, six numbered frames, one other file); /web/plain/ lists two files
        without numbers; every other path under them is a file of WEB_FILES."""
        if p in ("/web/shot", "/web/plain"):                          # as a web server does: the folder's address ends with /
            self.send_response(301); self.send_header("Location", p + "/"); self.send_header("Content-Length", "0")
            self.end_headers(); return
        if p == "/web/shot/":
            links = ['<a href="../">Parent Directory</a>', '<a href="?C=N;O=D">Name</a>', '<a href="sub/">sub/</a>',
                     '<a href="https://example.org/elsewhere.exr">elsewhere</a>']
            links += ['<a href="{0}">{0}</a>'.format(n) for n in sorted(WEB_FILES) if "/" not in n]
            page = "<html><body><h1>Index of /web/shot</h1>" + "<br>".join(links) + "</body></html>"
        elif p == "/web/plain/":
            page = '<html><body><a href="alpha.png">alpha.png</a> <a href="beta.png">beta.png</a></body></html>'
        else:
            data = WEB_FILES.get(p.split("/web/", 1)[1].split("/", 1)[-1])
            if data is None:
                return self.problem(404, "no such file")
            STATE["web_gets"].append(p)
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data); return
        data = page.encode()
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)

    def fake_kernel(self):
        """The kernel channel of a fake JupyterLab: the WebSocket handshake, a message for another client (to be
        ignored), a ping, then the one execute_request run for real by a Python subprocess, its output as a stream
        message, an error message when it fails, and idle."""
        if self.headers.get("Authorization") != "token faketoken":
            return self.problem(403, "Forbidden")
        accept = base64.b64encode(hashlib.sha1((self.headers["Sec-WebSocket-Key"] +
                                                "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        self.send_response(101); self.send_header("Upgrade", "websocket"); self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept); self.end_headers()

        def read_frame():
            b0, b1 = self.rfile.read(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self.rfile.read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self.rfile.read(8))[0]
            mask = self.rfile.read(4)
            return b0 & 0x0F, bytes(b ^ mask[i % 4] for i, b in enumerate(self.rfile.read(n)))

        def frame(data, opcode=0x1):
            n = len(data)
            size = bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n) if n < 65536 else bytes([127]) + struct.pack(">Q", n)
            self.wfile.write(bytes([0x80 | opcode]) + size + data); self.wfile.flush()

        def send(kind, parent, content):
            frame(json.dumps({"msg_type": kind, "parent_header": {"msg_id": parent}, "content": content}).encode())
        _, data = read_frame()
        msg = json.loads(data.decode())
        mid = msg["header"]["msg_id"]
        send("status", "another-client", {"execution_state": "idle"})
        frame(b"hello", 0x9)
        r = subprocess.run([sys.executable, "-c", msg["content"]["code"]], capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)                   # a kernel has no terminal
        opcode, pong = read_frame()
        STATE["kernels"].append("pong" if (opcode, pong) == (0xA, b"hello") else "no pong")
        if r.stdout:
            send("stream", mid, {"name": "stdout", "text": r.stdout})
        if r.returncode:
            send("error", mid, {"ename": "RuntimeError", "evalue": r.stderr.strip().splitlines()[-1], "traceback": [r.stderr]})
        send("status", mid, {"execution_state": "idle"})
        self.close_connection = True

    def jupyter_get(self, p):
        """A fake JupyterLab with its root at /, as Runpod starts it: the contents API (one folder per request) and
        the raw files handler, behind the token of the READY line."""
        files = STATE["outfiles"]
        if files is None:
            return self.problem(404, "no jupyter")
        if self.headers.get("Authorization") != "token faketoken":
            return self.problem(403, "Forbidden")
        root = "workspace/ComfyUI/output"
        rest = urllib.parse.unquote(p.split("/8888/", 1)[1])
        if rest.startswith("api/contents/"):
            path = rest[len("api/contents/"):].strip("/")
            if path in STATE["jdirs"] or path in STATE["jfs"] or path.startswith("workspace/dataset"):
                return self.jfs_get(path)
            if not (path == root or path.startswith(root + "/")):
                return self.problem(404, "No such file or directory: " + path)
            sub = path[len(root):].strip("/")
            prefix = sub + "/" if sub else ""
            entries, dirs = [], set()
            for rel, data in files.items():
                if not rel.startswith(prefix):
                    continue
                tail = rel[len(prefix):]
                if "/" in tail:
                    dirs.add(tail.split("/")[0])
                else:
                    entries.append({"name": tail, "path": root + "/" + rel, "type": "file", "size": len(data)})
            entries += [{"name": n, "path": root + "/" + prefix + n, "type": "directory", "size": None} for n in sorted(dirs)]
            if sub and not entries:
                return self.problem(404, "No such file or directory: " + path)
            return self.send_json(200, {"name": path.split("/")[-1], "path": path, "type": "directory", "content": entries})
        if rest.startswith("files/"):
            path = rest[len("files/"):]
            if path in STATE["jfs"]:                       # a file written through the contents API
                data = bytes(STATE["jfs"][path])
                self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
                self.wfile.write(data); return
            rel = path[len(root) + 1:] if path.startswith(root + "/") else None
            if rel not in files:
                return self.problem(404, "no such file")
            left = STATE["refuse"].get(rel, 0)
            if left:                                       # this download fails; the listing still names the file
                STATE["refuse"][rel] = left - 1 if left > 0 else left
                return self.problem(500, "the file did not come")
            data = files[rel]
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data); return
        return self.problem(404, "no route")

    def jupyter_write(self, method):
        """The writes of JupyterLab's contents API that a dataset upload makes: PUT a folder, or a file (in chunks: 1
        starts it, -1 ends it), PATCH a new path (a rename, refused over an existing file), DELETE a file."""
        if self.headers.get("Authorization") != "token faketoken":
            return self.problem(403, "Forbidden")
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path.split("/8888/", 1)[1])
        path = path[len("api/contents/"):].strip("/")
        jfs, jdirs = STATE["jfs"], STATE["jdirs"]
        if method == "DELETE":
            if path not in jfs:
                return self.problem(404, "No such file: " + path)
            del jfs[path]
            self.send_response(204)
            self.end_headers()
            return
        model = json.loads(self.body() or b"{}")
        left = STATE["put_fail"].get(path, 0)
        if left and method == "PUT":                        # this write fails, with no text; the file is not written
            STATE["put_fail"][path] = left - 1 if left > 0 else left
            return self.empty(502)
        if method == "PATCH":
            new = model["path"].strip("/")
            if path not in jfs:
                return self.problem(404, "No such file: " + path)
            if new in jfs:
                return self.problem(409, "File already exists: " + new)
            jfs[new] = jfs.pop(path)
            return self.send_json(200, {"path": new, "type": "file"})
        if any(x.startswith(".") for x in path.split("/")):     # as JupyterLab: no hidden file or folder
            return self.problem(400, "Cannot create file or directory " + path)
        if (path.rsplit("/", 1)[0] if "/" in path else "") not in jdirs:
            return self.problem(404, "No such directory for " + path)
        if model.get("type") == "directory":
            jdirs.add(path)
            return self.send_json(201, {"path": path, "type": "directory"})
        data = base64.b64decode(model["content"])
        if model.get("chunk") in (None, 1):
            jfs[path] = bytearray(data)
        elif path in jfs:
            jfs[path] += data
        else:
            return self.problem(400, "a chunk without its start: " + path)
        return self.send_json(201, {"path": path, "type": "file"})

    def jfs_get(self, path):
        jfs, jdirs = STATE["jfs"], STATE["jdirs"]
        if path in jfs:
            return self.send_json(200, {"name": path.rsplit("/", 1)[-1], "path": path, "type": "file",
                                        "size": len(jfs[path])})
        if path not in jdirs:
            return self.problem(404, "No such file or directory: " + path)
        pre = path + "/" if path else ""
        kids = [{"name": d[len(pre):], "path": d, "type": "directory", "size": None} for d in sorted(jdirs)
                if d.startswith(pre) and d != path and "/" not in d[len(pre):]]
        kids += [{"name": f[len(pre):], "path": f, "type": "file", "size": len(b)} for f, b in sorted(jfs.items())
                 if f.startswith(pre) and "/" not in f[len(pre):]]
        return self.send_json(200, {"name": path.rsplit("/", 1)[-1], "path": path, "type": "directory", "content": kids})


# ----------------------------------------------------------------------------- unit tests
class Helpers(unittest.TestCase):
    def test_country_and_region_of_data_center_ids(self):
        self.assertEqual((pod.region_of("CA-MTL-1"), pod.country_of("CA-MTL-1")), ("NA", "CA"))
        self.assertEqual((pod.region_of("US-TX-3"), pod.country_of("US-TX-3")), ("NA", "US"))
        self.assertEqual((pod.region_of("EU-FR-1"), pod.country_of("EU-FR-1")), ("EU", "FR"))
        self.assertEqual((pod.region_of("EUR-IS-2"), pod.country_of("EUR-IS-2")), ("EU", "IS"))
        self.assertEqual(pod.region_of("AP-JP-1"), "OTHER")

    def test_data_centers_sorted_country_then_region(self):
        dcs = ["EU-CZ-1", "US-TX-3", "CA-MTL-1", "EUR-IS-2", "CA-MTL-3", "US-CA-2", "AP-JP-1"]
        self.assertEqual(sorted(dcs, key=lambda d: pod.dc_order(d, "NA", "CA")),
                         ["CA-MTL-1", "CA-MTL-3", "US-TX-3", "US-CA-2", "EU-CZ-1", "EUR-IS-2", "AP-JP-1"])
        self.assertEqual(sorted(dcs, key=lambda d: pod.dc_order(d, "EU", "IS"))[:2], ["EUR-IS-2", "EU-CZ-1"])
        self.assertEqual(sorted(dcs, key=lambda d: pod.dc_order(d, "EU", ""))[:2], ["EU-CZ-1", "EUR-IS-2"])

    def test_place_guessed_from_the_time_zone(self):
        for zone, expected in (("America/Toronto", ("NA", "CA")), ("America/Montreal", ("NA", "CA")),
                               ("America/Chicago", ("NA", "US")), ("Europe/Paris", ("EU", "FR")),
                               ("Europe/Berlin", ("EU", "")), ("Eastern Standard Time", ("NA", "US"))):
            os.environ["TZ"] = zone
            self.assertEqual(pod.local_place(), expected, zone)
        os.environ.pop("TZ", None)

    def test_a_run_in_progress(self):
        """A run is in progress while its record says so and keeps moving. A record that stands still longer than
        RUN_STALE is of a run that died; one without the mark of life is believed; an ended run, or no record, is not
        in progress."""
        run = {"state": "running", "beat": 1.0, "stage": 1, "stages": [{"name": "jar_a"}, {"name": "jar_b"}]}
        self.assertTrue(pod.run_in_progress(run, pod.RUN_STALE))
        self.assertFalse(pod.run_in_progress(run, pod.RUN_STALE + 1))
        self.assertTrue(pod.run_in_progress({"state": "starting"}, 100 * pod.RUN_STALE))
        for ended in ({}, {"state": "done", "beat": 1.0}, {"state": "failed"}, {"state": "stopped"}):
            self.assertFalse(pod.run_in_progress(ended, 0), ended)
        self.assertEqual(pod.run_label(run), "jar_b, stage 2 of 2")
        self.assertEqual(pod.run_label({"stages": [{"name": "jar"}]}), "jar")
        self.assertEqual(pod.run_label({}), "?")

    def test_resume_point_is_a_few_seconds_before_the_event(self):
        self.assertEqual(pod.resume_point("2026-10-05T03:40:12.123Z"), "2026-10-05T03:40:07Z")
        self.assertEqual(pod.resume_point("2026-10-05T03:40:12Z", seconds=60), "2026-10-05T03:39:12Z")
        self.assertIsNone(pod.resume_point(None))
        self.assertIsNone(pod.resume_point("not a time"))

    def test_parse_time(self):
        t = pod.parse_time("2026-10-05T01:56:56.833Z")
        self.assertEqual((t.year, t.hour, t.tzinfo is not None), (2026, 1, True))
        self.assertIsNone(pod.parse_time("?"))

    def test_api_error_reads_problem_json_and_hints(self):
        e = pod.ApiError(403, json.dumps({"title": "Forbidden", "status": 403, "detail": "no access"}), "u")
        self.assertEqual(e.detail, "no access")
        self.assertIn("api.runpod.io/graphql", e.hint())
        self.assertIn("Credentials", pod.ApiError(401, "nope", "u").hint())
        self.assertIn("balance", pod.ApiError(402, "", "u").hint())
        self.assertEqual(pod.ApiError(418, "teapot", "u").hint(), "")

    def test_pod_json_parsing(self):
        p = {"status": "RUNNING", "cost": 0.99, "gpu": {"id": "NVIDIA GeForce RTX 5090"}, "dataCenterId": "EUR-IS-2",
             "ssh": {"direct": {"host": "81.27.69.177", "port": 32554, "username": "root"}, "proxy": {}}}
        self.assertEqual(pod.pod_status(p), "RUNNING")
        self.assertEqual(pod.pod_summary(p), ("NVIDIA GeForce RTX 5090", "EUR-IS-2", 0.99))
        self.assertEqual(pod.pod_ssh(p), ("direct", "81.27.69.177", 32554, "root"))
        self.assertEqual(pod.pod_ssh({})[0], None)

    def test_settings_file_parsing(self):
        d = tempfile.mkdtemp(prefix="ainvfx-settings-")
        f = os.path.join(d, "settings.env")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write("# comment\nAINVFX_COMFY_TAG=master\nAINVFX_TORCH=\"--pre torch torchvision\"\n"
                     "AINVFX_SELFTEST=\nOTHER=1\n  AINVFX_PYTHON = 3.14 \n")
        old, old_local = pod.SETTINGS, pod.SETTINGS_LOCAL
        pod.SETTINGS, pod.SETTINGS_LOCAL = pod.Path(f), pod.Path(d) / "settings.local.env"
        try:
            self.assertEqual(pod.load_settings(), {"AINVFX_COMFY_TAG": "master", "AINVFX_TORCH": "--pre torch torchvision",
                                                   "AINVFX_PYTHON": "3.14"})
            with open(pod.SETTINGS_LOCAL, "w", encoding="utf-8") as fh:   # the local file wins, key by key
                fh.write("AINVFX_COMFY_TAG=v0.38.2\nAINVFX_MODELS_URL=https://example.org/mine/models.json\n")
            self.assertEqual(pod.load_settings(), {"AINVFX_COMFY_TAG": "v0.38.2", "AINVFX_TORCH": "--pre torch torchvision",
                                                   "AINVFX_PYTHON": "3.14",
                                                   "AINVFX_MODELS_URL": "https://example.org/mine/models.json"})
            pod.SETTINGS = pod.Path(d) / "missing.env"
            self.assertEqual(pod.load_settings(), {"AINVFX_COMFY_TAG": "v0.38.2",
                                                   "AINVFX_MODELS_URL": "https://example.org/mine/models.json"})
            pod.SETTINGS_LOCAL = pod.Path(d) / "missing.local.env"
            self.assertEqual(pod.load_settings(), {})
        finally:
            pod.SETTINGS, pod.SETTINGS_LOCAL = old, old_local
            shutil.rmtree(d, ignore_errors=True)

    def test_image_pull_counts_layer_lines(self):
        pull = pod.ImagePull()
        self.assertTrue(pull.feed("38e4c3f3c358 Extracting"))
        self.assertTrue(pull.feed("38e4c3f3c358 Extracting"))        # repeats of the same layer count once
        self.assertTrue(pull.feed("a1b2c3d4e5f6 Pull complete"))
        self.assertTrue(pull.feed("0123456789ab Already exists"))
        self.assertTrue(pull.feed("fedcba987654 Downloading"))
        self.assertFalse(pull.feed("start container for runpod/pytorch: begin"))
        self.assertFalse(pull.feed("[AINVFX] step 1/5 health check"))
        self.assertEqual(pull.counts(), (4, 2, 1, 1))
        self.assertIn("4 layers · 2 done · 1 extracting · 1 downloading", pull.summary())

    def test_an_error_always_gives_a_reason(self):
        """19 Nov 2026: a file sent to a pod failed with « sending still_19.jpg failed: » and nothing after the colon: an
        HTTP error with an empty body. Every error now gives a reason in words, and a hint shows on a line of its own
        only when there is one."""
        e = pod.ApiError(502, "", "https://abc-8888.proxy.runpod.net/api/contents/x")
        self.assertEqual(e.detail, "error 502 (Bad Gateway), with no explanation")
        self.assertEqual(e.explain(), str(e), "no hint: no empty line after the message")
        self.assertEqual(pod.ApiError(0, "", "u").detail, "no answer")
        self.assertEqual(pod.ApiError(0, "  ", "u").detail, "no answer")
        self.assertEqual(pod.plain_failure(OSError()), "no answer (OSError)")
        self.assertEqual(pod.plain_failure(""), "no answer")
        self.assertTrue(pod.plain_failure(ConnectionRefusedError(111, "Connection refused")).startswith(
            "the connection was refused (ConnectionRefusedError: "))
        self.assertTrue(pod.plain_failure(BrokenPipeError()).startswith("the connection was closed before the answer"))
        hint = pod.ApiError(0, "no answer", "https://abc-8188.proxy.runpod.net/system_stats").hint()
        self.assertIn("abc-8188.proxy.runpod.net", hint)
        self.assertNotIn("api.runpod.io", hint, "a pod's address is not Runpod's API")
        self.assertIn("api.runpod.io", pod.ApiError(0, "no answer", pod.API + "/pods").hint())
        import socket as sk
        srv = sk.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)

        def close_at_once():                              # a server that takes the request and answers nothing
            conn, _ = srv.accept()
            conn.recv(65536)
            conn.close()
        threading.Thread(target=close_at_once, daemon=True).start()
        with self.assertRaises(pod.ApiError) as cm:
            pod.request("GET", "http://127.0.0.1:{}/x".format(srv.getsockname()[1]), timeout=10)
        srv.close()
        self.assertEqual(cm.exception.code, 0)
        self.assertTrue(cm.exception.detail.startswith("the connection was closed before the answer"), cm.exception.detail)

    def test_api_error_timeout_hint(self):
        e = pod.ApiError(0, "timed out after 30 s (no answer)", "u")
        self.assertTrue(e.timed_out)
        self.assertIn("did not answer in time", e.hint())
        self.assertFalse(pod.ApiError(0, "[Errno -2] Name or service not known", "u").timed_out)

    def test_newer_gpu_rule(self):
        """Blackwell or newer: the RTX 50 series, RTX PRO Blackwell, B200, B300 and their MIG slices."""
        for g in ("NVIDIA GeForce RTX 5090", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA RTX PRO 4500 Blackwell",
                  "NVIDIA B300 SXM6 AC MIG 1g.34gb", "NVIDIA B200", "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb"):
            self.assertTrue(pod.newer_gpu({"id": g}), g)
        for g in ("NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA RTX 6000 Ada Generation", "NVIDIA RTX 5000 Ada Generation",
                  "NVIDIA GeForce RTX 4090", "NVIDIA A100-SXM4-80GB", "AMD Instinct MI300X OAM", "Tesla V100-PCIE-16GB",
                  "NVIDIA L40S", "NVIDIA RTX A6000"):
            self.assertFalse(pod.newer_gpu({"id": g}), g)

    def test_duration_and_spent(self):
        self.assertEqual(pod.fmt_duration(0.004), "under a minute")
        self.assertEqual(pod.fmt_duration(0.75), "45 min")
        self.assertEqual(pod.fmt_duration(2.5), "2 h 30 min")
        from datetime import timedelta as td
        p = {"cost": 1.19, "createdAt": (datetime.now(timezone.utc) - td(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")}
        hours, usd, price = pod.pod_spent(p)
        self.assertAlmostEqual(hours, 2.0, places=2)
        self.assertAlmostEqual(usd, 2.38, places=2)
        self.assertIsNone(pod.pod_spent({"cost": None, "createdAt": p["createdAt"]}))

    def test_maintenance_window(self):
        """The host of 7 Oct 2026: maintenance from 29 Sep 2026 to 28 Mar 2027, server being removed."""
        now = datetime(2026, 10, 7, 13, 0, tzinfo=timezone.utc)
        removed = {"maintenanceStart": "2026-09-29T15:17:00.000Z", "maintenanceEnd": "2027-03-28T15:17:00.000Z",
                   "maintenanceNote": REMOVED_NOTE}
        text = pod.maintenance_of(removed, now)
        self.assertIn("since 29 Sep 2026 15:17 UTC, until 28 Mar 2027 15:17 UTC", text)
        self.assertIn("removed from the platform", text)
        self.assertIsNone(pod.maintenance_of({"maintenanceStart": None, "maintenanceEnd": None}, now))
        self.assertIsNone(pod.maintenance_of({}, now))
        self.assertIsNone(pod.maintenance_of({"maintenanceStart": "2026-09-01T00:00:00Z",
                                              "maintenanceEnd": "2026-09-02T00:00:00Z"}, now), "a window that is over")
        self.assertIsNone(pod.maintenance_of({"maintenanceStart": "2026-10-10T00:00:00Z"}, now), "three days ahead")
        self.assertIn("from 07 Oct 2026 15:00 UTC", pod.maintenance_of({"maintenanceStart": "2026-10-07T15:00:00Z"}, now))
        ms = int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertIn("since 01 Oct 2026", pod.maintenance_of({"maintenanceStart": ms}, now), "epoch milliseconds")
        self.assertIsNotNone(pod.maintenance_of({"maintenanceStart": "next week"}, now), "unreadable: refused")

    def test_offers_and_gpu_names(self):
        cat = {"SECURE": [
            {"id": "NVIDIA GeForce RTX 5090", "name": "RTX 5090", "memory": 32, "price": {"secure": 0.99, "community": 0.69},
             "availability": "NONE"},
            {"id": "NVIDIA RTX PRO 4500 Blackwell Server Edition", "name": "RTX PRO 4500 SE", "memory": 32,
             "price": {"secure": 0.72}, "availability": "LOW", "dataCenters": [{"id": "US-KS-2", "availability": "LOW"}]},
            {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "name": "RTX PRO 6000", "memory": 96,
             "price": {"secure": 2.09}, "availability": "LOW"}],          # Secure stock with no data center: skipped
            "COMMUNITY": [{"id": "NVIDIA GeForce RTX 5090", "name": "RTX 5090", "memory": 32,
                           "price": {"secure": 0.99, "community": 0.69}, "availability": "LOW"}]}
        cat["SECURE"].append({"id": "NVIDIA B300 SXM6 AC MIG 1g.34gb", "name": "B300 MIG 34GB", "memory": 34,
                              "price": {"secure": 0.5}, "availability": "LOW",
                              "dataCenters": [{"id": "US-WA-2", "availability": "LOW"}]})
        offers = pod.make_offers(cat, "NA", "CA")
        self.assertEqual([(o["name"], o["cloud"], o["dcs"], o["slice"]) for o in offers],
                         [("B300 MIG 34GB", "SECURE", ["US-WA-2"], True), ("RTX 5090", "COMMUNITY", [], False),
                          ("RTX PRO 4500 SE", "SECURE", ["US-KS-2"], False)])
        self.assertEqual([o["name"] for o in offers if pod.fits_profile(o, 32)], ["RTX 5090", "RTX PRO 4500 SE"])
        self.assertEqual([o["name"] for o in offers if pod.fits_profile(o, 96)], [])
        cat["SECURE"].pop()
        both = cat["SECURE"] + cat["COMMUNITY"]
        self.assertEqual(pod.find_gpu(both, "NVIDIA GeForce RTX 5090")["id"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(pod.find_gpu(both, "rtx pro 4500 se")["id"], "NVIDIA RTX PRO 4500 Blackwell Server Edition")
        self.assertIs(pod.find_gpu(both, "5090"), cat["SECURE"][0], "one GPU type in two clouds is one match")
        with self.assertRaises(SystemExit):
            pod.find_gpu(both, "RTX PRO")            # two GPU types
        with self.assertRaises(SystemExit):
            pod.find_gpu(both, "GTX 1080")           # none

    def test_several_gpus_named_and_the_retry_ceiling(self):
        """`--gpu B300 --gpu B200` tries the B300 first, although the B200 costs less: the order given wins.
        Without --gpu, nothing above max_price follows the profile's GPU. The price ceiling of a --retry wait is
        the dearest GPU named, or max_price without --gpu."""
        cat = {"SECURE": [
            {"id": "NVIDIA B200", "name": "B200", "memory": 180, "price": {"secure": 7.99, "community": 5.98},
             "availability": "LOW", "dataCenters": [{"id": "US-TX-3", "availability": "LOW"}]},
            {"id": "NVIDIA B300 SXM6 AC", "name": "B300", "memory": 288, "price": {"secure": 8.99, "community": 6.94},
             "availability": "LOW", "dataCenters": [{"id": "EU-NL-1", "availability": "LOW"}]},
            {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "name": "RTX PRO 6000", "memory": 96,
             "price": {"secure": 2.49, "community": 1.69}, "availability": "LOW",
             "dataCenters": [{"id": "US-NC-1", "availability": "LOW"}]}]}
        b200, b300, pro = cat["SECURE"]
        spec = {"vram": 96, "gpu": pro["id"]}
        cands = pod.pick_candidates(cat, [b300, b200], True, spec, "NA", "CA", 2.5)[3]
        self.assertEqual([o["name"] for o in cands], ["B300", "B200"])
        offers, fits, preferred, cands = pod.pick_candidates(cat, [pro], False, spec, "NA", "CA", 2.5)
        self.assertEqual(preferred["name"], "RTX PRO 6000")
        self.assertEqual([o["name"] for o in cands], ["RTX PRO 6000"], "the B200 and the B300 cost more than 2.50 USD")
        self.assertEqual([o["name"] for o in fits], ["RTX PRO 6000", "B200", "B300"])
        self.assertEqual(pod.retry_cap([b200, b300], True, False, 2.5), 8.99)
        self.assertEqual(pod.retry_cap([b200], True, True, 2.5), 7.99, "Community is cheaper: the ceiling stays the Secure price")
        self.assertEqual(pod.retry_cap([pro], False, False, 2.5), 2.5)
        self.assertEqual(pod.retry_cap([pro], False, False, 2.0), 2.49, "the profile's GPU is taken above max_price")
        self.assertIsNone(pod.retry_cap([{"id": "x", "name": "x"}], True, False, 2.5))

    def test_the_price_ceiling_follows_the_catalog(self):
        """Runpod's catalog of 12 Nov 2026 lists the RTX PRO 6000 at 2.69 USD (2.49 on 10 Nov) and the RTX 5090 at 1.39
        (1.19 on 29 Oct): the fixed ceiling of 2.50 USD fell below the video profile's own GPU, and `up image` no longer fell back on it. The
        ceiling is now read in the catalog: the Secure price of the dearest GPU the course's profiles name. A ceiling
        of one's own (--max-price, AINVFX_MAX_PRICE) wins; a catalog without those GPUs gives none, and then nothing
        but the profile's GPU is taken without a choice."""
        pro = {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "name": "RTX PRO 6000", "memory": 96,
               "price": {"secure": 2.69, "community": 1.69}, "availability": "LOW",
               "dataCenters": [{"id": "EUR-IS-2", "availability": "LOW"}]}
        wk = {"id": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "name": "RTX PRO 6000 WK", "memory": 96,
              "price": {"secure": 2.79, "community": 1.69}, "availability": "LOW",
              "dataCenters": [{"id": "US-WA-1", "availability": "LOW"}]}
        r5090 = {"id": "NVIDIA GeForce RTX 5090", "name": "RTX 5090", "memory": 32, "price": {"secure": 1.39, "community": 0.69},
                 "availability": "NONE"}
        secure = [pro, wk, r5090]
        self.assertEqual(pod.price_cap(secure), 2.69)
        self.assertEqual(pod.price_cap(secure, 0), 2.69, "0 is no ceiling of one's own")
        self.assertEqual(pod.price_cap(secure, 3.5), 3.5)
        self.assertEqual(pod.price_cap([dict(pro, price={"secure": 3.05})]), 3.05, "tomorrow's price, with no change here")
        self.assertIsNone(pod.price_cap([wk]))
        self.assertIsNone(pod.price_cap([dict(pro, price={})]))
        self.assertEqual(pod.MAX_PRICE, 0, "no price is written in pod.py")
        cat = {"SECURE": secure}
        image = {"vram": 32, "gpu": r5090["id"]}
        cands = pod.pick_candidates(cat, [r5090], False, image, "NA", "CA", pod.price_cap(secure))[3]
        self.assertEqual([o["name"] for o in cands], ["RTX PRO 6000"], "image falls back on the PRO 6000 at its price of the day")
        self.assertEqual(pod.pick_candidates(cat, [r5090], False, image, "NA", "CA", 2.5)[3], [], "what the fixed 2.50 did")
        self.assertEqual(pod.pick_candidates(cat, [r5090], False, image, "NA", "CA", None)[3], [])
        self.assertEqual(pod.retry_cap([pro], False, False, None), 2.69)
        self.assertIsNone(pod.retry_cap([{"id": "x", "name": "x"}], False, False, None))

    def test_two_commands_keep_each_others_pods(self):
        """Two `up` started at once from one machine (7 Oct 2026): both records must survive."""
        d = tempfile.mkdtemp(prefix="ainvfx-cfg-")
        old = (pod.CONFIG_DIR, pod.CONFIG)
        pod.CONFIG_DIR, pod.CONFIG = pod.Path(d), pod.Path(d) / "config.json"
        try:
            a, b = pod.load_config(), pod.load_config()        # both read the file before either writes
            pod.remember_pod(a, "test10", {"id": "p10"})
            pod.remember_pod(b, "test11", {"id": "p11"})
            self.assertEqual(sorted(pod.load_config()["pods"]), ["test10", "test11"])
            pod.remember_pod(a, "test10", None)
            self.assertEqual(sorted(pod.load_config()["pods"]), ["test11"])
        finally:
            pod.CONFIG_DIR, pod.CONFIG = old
            shutil.rmtree(d, ignore_errors=True)

    def test_combined_profiles(self):
        """Atomic profiles that combine. The GPU follows the profile that needs the most VRAM (the disk: test_the_disk_rule);
        `all` is every profile but those the models list keeps out of it (not_in_all), which come when named; an
        unknown profile is refused."""
        self.assertEqual(pod.parse_profiles("image"), ["image"])
        self.assertEqual(pod.parse_profiles("3d+image"), ["image", "3d"])
        self.assertEqual(pod.parse_profiles("image, video,train"), ["image", "video", "train"])
        self.assertEqual(pod.parse_profiles("all"), ["image", "3d", "video", "audio", "ltxbf16", "train"])
        self.assertEqual(pod.parse_profiles("all", None, ["ltxbf16"]), ["image", "3d", "video", "audio", "train"])
        self.assertEqual(pod.parse_profiles("all+ltxbf16", None, ["ltxbf16"]),
                         ["image", "3d", "video", "audio", "train", "ltxbf16"])
        self.assertEqual(pod.parse_profiles("audio+video+image"), ["image", "video", "audio"])
        self.assertEqual(pod.parse_profiles("ltxbf16+video"), ["video", "ltxbf16"])
        self.assertEqual(pod.profile_spec(["video", "ltxbf16"])["gpu"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        self.assertEqual(pod.profile_spec(["image"])["gpu"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(pod.profile_spec(["audio"])["gpu"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(pod.profile_spec(["image", "video", "audio"])["gpu"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        self.assertEqual(pod.profile_spec(["image", "3d"])["gpu"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(pod.profile_spec(["image", "video"])["gpu"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        self.assertEqual(pod.profile_spec(["image", "video"])["vram"], 96)
        self.assertEqual(pod.profile_spec(["image", "3d", "video", "train"])["label"], "image+3d+video+train")
        with self.assertRaises(SystemExit):
            pod.parse_profiles("nope+3d")

    def test_profiles_of_a_models_list_of_your_own(self):
        """A fork's models list adds profiles: they come after the course's four, train included, rent the image
        profile's GPU, and bring the custom nodes custom_nodes.json lists under each profile's name, each once."""
        models = {"profiles": {"image": ["a"], "texture": ["t"]}, "files": {"a": {"gb": 10}, "t": {"gb": 5}}}
        nodes = {"image": ["https://e.x/kj"], "texture": ["https://e.x/kj", "https://e.x/tex"]}
        names = pod.profile_names(models)
        self.assertEqual(names, ["image", "texture", "train"])
        self.assertEqual(pod.parse_profiles("texture+image", names), ["image", "texture"])
        self.assertEqual(pod.parse_profiles("all", names), ["image", "train", "texture"])
        spec = pod.profile_spec(["texture"], models)
        self.assertEqual((spec["gpu"], spec["vram"]), (pod.OTHER_PROFILE["gpu"], 32))
        self.assertEqual(pod.profile_nodes(["texture"], nodes), ["https://e.x/kj", "https://e.x/tex"])
        self.assertEqual(pod.profile_nodes(["image", "texture"], nodes), ["https://e.x/kj", "https://e.x/tex"])
        self.assertEqual(pod.profile_spec(["image", "train"], models)["vram"], 96, "train: the trainers' GPU")
        with self.assertRaises(SystemExit):
            pod.parse_profiles("texture")      # the course's list has no texture profile

    def test_alternatives_beside_the_gpus_that_fit(self):
        """Beside the GPUs that fit: whole GPUs of 32 GB or more, Blackwell first, then cheapest, each GPU type once,
        ALT_ROWS at most; never a 1g MIG slice, never under 32 GB, never a GPU already listed."""
        def o(gid, vram, price, newer, cloud="SECURE", small=False):
            return {"id": gid, "name": gid, "vram": vram, "price": price, "newer": newer, "cloud": cloud,
                    "slice": small, "dcs": ["X"]}
        offers = [o("4090", 24, 0.34, False), o("A40", 48, 0.59, False), o("5090", 32, 0.69, True, "COMMUNITY"),
                  o("4500", 32, 0.72, True), o("5090", 32, 1.19, True), o("H100", 80, 2.89, False),
                  o("MIG", 34, 0.5, True, small=True), o("PRO6000", 96, 2.49, True)]
        self.assertEqual([(r["id"], r["cloud"]) for r in pod.alternatives(offers, {"PRO6000"})],
                         [("5090", "COMMUNITY"), ("4500", "SECURE"), ("A40", "SECURE"), ("H100", "SECURE")])
        many = [o("g%d" % i, 48, i, True) for i in range(pod.ALT_ROWS + 2)]
        self.assertEqual(len(pod.alternatives(many, set())), pod.ALT_ROWS)

    def test_the_disk_rule(self):
        """115% of the models plus 30 GB, rounded up to 10 GB, never under 100 GB. A file in two profiles counts once.
        With train: the largest family of training files, less the files the profiles already hold, and 70 GB more.
        On RULE_MODELS, whose sizes never change: each expected value is worked out in its comment."""
        def spec(*names, models=RULE_MODELS):
            s = pod.profile_spec(list(names), models)
            return s["gb"], s["disk"]
        self.assertEqual(spec("image"), (120, 170))            # 100 + 20 = 120; 120 x 1.15 + 30 = 168, rounded up to 170
        self.assertEqual(spec("3d"), (5, 100))                 # 5 x 1.15 + 30 = 35.75: never under 100
        self.assertEqual(spec("image", "video"), (180, 240))   # `shared` once: 180 x 1.15 + 30 = 237 -> 240 (twice: 260)
        self.assertEqual(spec("train"), (50, 160))             # family one, 30 + 20 = 50: 57.5 + 30 + 70 = 157.5 -> 160
        self.assertEqual(spec("video", "train"), (120, 240))   # 80, then family two, 40 (one less `shared` is 30): 238 -> 240
        self.assertEqual(spec("image", "3d", "video", "train"), (225, 360))   # 185 + 40: 258.75 + 100 = 358.75 -> 360
        self.assertEqual(spec("image", models=dict(RULE_MODELS, training={})), spec("image"), "training files count only with train")
        inc = dict(RULE_MODELS, profiles=dict(RULE_MODELS["profiles"], video=["@image", "v"]))
        self.assertEqual(spec("video", models=inc), (180, 240), "@image includes the image profile")
        self.assertEqual(spec("image", "video", models=inc), (180, 240), "an included file counts once")
        self.assertEqual(pod.TRAIN_RESERVE_GB, 70, "the reserve README.md states")

    def test_every_combination_of_the_real_list(self):
        """The course's models.json, with no size written here: every disk is a multiple of 10 and at least 100 GB,
        and a combination needs at least the disk of each of its profiles and at most their sum."""
        names = list(pod.PROFILE_ORDER)
        for n in range(1, len(names) + 1):
            for combo in itertools.combinations(names, n):
                disk = pod.profile_spec(list(combo))["disk"]
                parts = [pod.profile_spec([p])["disk"] for p in combo]
                self.assertEqual(disk % 10, 0, combo)
                self.assertGreaterEqual(disk, 100, combo)
                self.assertGreaterEqual(disk, max(parts), combo)
                self.assertLessEqual(disk, sum(parts), combo)

    def test_history_files_takes_every_key_but_temp(self):
        """The 3D saves report under "3d"; temp previews and non-file values are left out; one entry per file."""
        h = {"p1": {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]},
                                "12": {"3d": [{"filename": "m.glb", "subfolder": "BTC2", "type": "output"}],
                                       "camera_info": [{"position": [0, 1, 2]}]},
                                "7": {"images": [{"filename": "t.png", "subfolder": "", "type": "temp"}]},
                                "8": {"text": ["Vertices: 12"]}}},
             "p2": {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]},
                                "5": {"latents": [{"filename": "l.latent", "subfolder": "latents"}]}}}}
        self.assertEqual(pod.history_files(h), [("", "a.png"), ("BTC2", "m.glb"), ("latents", "l.latent")])
        self.assertEqual(pod.history_files({}), [])
        self.assertEqual(pod.history_files(None), [])

    def test_folder_pages_and_frame_ranges(self):
        """`push URL`: a folder page gives its own files, each once, and no parent, subfolder, sort or foreign link; a
        frame range is found by the last number of the names, before the extension (clip.mp4 has none); the largest
        sequence wins; a folder without a sequence says so with pattern None."""
        html = ('<a href="../">Parent</a><a href="?C=N;O=D">Name</a><a href="05_4a_00480.exr">a</a>'
                '<a href="/t/05_4a/linear_hd/05_4a_00481.exr">b</a><a href="sub/">sub</a><a href=\'my%20file.exr\'>c</a>'
                '<a href="https://other.org/x.exr">o</a><a href="05_4a_00480.exr">again</a><a href=".hidden">h</a>')
        base = "https://media.example.org/t/05_4a/linear_hd/"
        want = [("05_4a_00480.exr", base + "05_4a_00480.exr"), ("05_4a_00481.exr", base + "05_4a_00481.exr"),
                ("my file.exr", base + "my%20file.exr")]
        self.assertEqual(pod.index_links(base, html), want)
        self.assertEqual(pod.index_links(base[:-1], html), want, "a folder address without its last slash")
        self.assertEqual(pod.frame_split("05_4a_00480.exr"), ("05_4a_", 480, 5, ".exr"))
        self.assertEqual(pod.frame_split("plate.0012.exr"), ("plate.", 12, 4, ".exr"))
        self.assertEqual(pod.frame_split("frame7"), ("frame", 7, 1, ""))
        self.assertIsNone(pod.frame_split("clip.mp4"))
        self.assertIsNone(pod.frame_split("readme.txt"))
        names = ["05_4a_%05d.exr" % n for n in range(470, 610)] + ["notes.txt", "v2_001.png", "v2_002.png", "clip.mp4"]
        got, pattern, lo, hi = pod.frames_in_range(names, 480, 600)
        self.assertEqual((len(got), got[0], got[-1], pattern, lo, hi), (121, "05_4a_00480.exr", "05_4a_00600.exr",
                                                                         "05_4a_#####.exr", 470, 609))
        self.assertEqual(pod.frames_in_range(names, 700, 800), ([], "05_4a_#####.exr", 470, 609))
        self.assertEqual(pod.frames_in_range(["alpha.png", "beta.png", "take1.mov"], 1, 9), ([], None, 0, 0))
        compile(pod.remote_code("https://x/y/", "/tmp/in", "plate", (480, 600)), "remote", "exec")

    def test_jupyter_token_and_safe_paths(self):
        ready = ("[AINVFX] READY · ComfyUI https://x-8188.proxy.runpod.net · JupyterLab "
                 "https://x-8888.proxy.runpod.net/lab?token=abc123 · log /workspace/ComfyUI/input/ainvfx/bootstrap.log")
        self.assertEqual(pod.jupyter_token(["[AINVFX] step 5/5", ready]), "abc123")
        self.assertIsNone(pod.jupyter_token(["[AINVFX] READY · ComfyUI https://x · JupyterLab off"]))
        self.assertIsNone(pod.jupyter_token([]))
        self.assertEqual(pod.safe_rel("BTC2/D6_E2_mesh_00001_.glb"), "BTC2/D6_E2_mesh_00001_.glb")
        self.assertEqual(pod.safe_rel("a\\b.png"), "a/b.png")
        for bad in ("../x.png", "BTC2/../../x", "/etc/passwd", "C:/x.png", ""):
            self.assertIsNone(pod.safe_rel(bad), bad)

    def test_dataset_plan_and_text(self):
        """A dataset folder's files keep their subfolders; hidden files and system clutter stay behind; captions
        lose a BOM and their CRs."""
        d = tempfile.mkdtemp(prefix="ainvfx-plan-")
        try:
            for rel in ("targets/a.png", "targets/a.txt", "control/a.png", ".DS_Store", "__MACOSX/x.png", ".git/c"):
                os.makedirs(os.path.dirname(os.path.join(d, rel)) or d, exist_ok=True)
                open(os.path.join(d, rel), "wb").close()
            plan = [rel for _, rel in pod.dataset_plan([pod.Path(d)])]
            self.assertEqual(plan, ["control/a.png", "targets/a.png", "targets/a.txt"])
        finally:
            shutil.rmtree(d)
        self.assertEqual(pod.clean_text(b"\xef\xbb\xbfword, a\r\nb\rc"), b"word, a\nb\nc")

    def test_training_room_on_the_disk(self):
        """`train` downloads nothing at start; its disk holds the largest family of training files and the reserve."""
        spec = pod.profile_spec(["train"], RULE_MODELS)
        self.assertEqual((spec["gb"], spec["disk"], spec["vram"]), (50, 160, 96))
        models = pod.read_models()
        largest = max(sum(models["files"][k]["gb"] for k in set(fam.values())) for fam in models["training"].values())
        self.assertEqual(pod.profile_spec(["train"])["gb"], round(largest), "the course's list: its largest family")

    def test_profiles(self):
        self.assertEqual(sorted(pod.PROFILES), ["3d", "audio", "image", "ltxbf16", "train", "video"])

    def test_names_match_exactly(self):
        """`up` names a pod ainvfx-<profiles>-<MMDD-HHMM>, or ainvfx-<profiles>-<its --name>: only those match."""
        self.assertTrue(pod.named_for("ainvfx-image-1024-1500", "image"))
        self.assertTrue(pod.named_for("ainvfx-image-3d-video-1024-1400", "image-3d-video"))
        self.assertFalse(pod.named_for("ainvfx-image-3d-video-1024-1400", "image"), "the partial match of 24 Oct 2026")
        self.assertTrue(pod.named_for("ainvfx-train-jar-lora", "jar-lora"))
        self.assertTrue(pod.named_for("ainvfx-image-3d-jar", "jar"))
        self.assertFalse(pod.named_for("ainvfx-train-jar-lora", "train"))
        self.assertFalse(pod.named_for("ainvfx-3d-image-1024-1500", "3d-image"), "an order `up` never writes")
        self.assertFalse(pod.named_for("ainvfx-image-console", "image"))


# ----------------------------------------------------------------------------- end to end
    @unittest.skipIf(os.name == "nt", "the kernel code runs on a Linux pod")
    def test_train_code_runs_the_pods_train_and_gives_its_exit_code(self):
        """The code a pod's kernel runs for `python pod.py train`, run here against a stand-in train: a character cut
        between two writes arrives whole, signs of life come during a silence and never show, a progress bar passes,
        and the exit code comes back (a signal as 128 + N). A pod without train says so, with code 2."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        fake = os.path.join(tmp, "train")
        with open(fake, "w") as f:
            f.write("#!%s\nimport os, signal, sys, time\nout = sys.stdout.buffer\nargs = sys.argv[1:]\n"
                    "if args[:1] == ['sig']:\n    os.kill(os.getpid(), signal.SIGTERM)\n"
                    "out.write(b'args: ' + ' '.join(args).encode() + b'\\n'); out.flush()\n"
                    "out.write('caf\\u00e9\\n'.encode()[:4]); out.flush(); time.sleep(0.8)\n"
                    "out.write('caf\\u00e9\\n'.encode()[4:]); out.write(b' 50%%\\r 100%%\\r'); out.flush()\n"
                    "sys.exit(3 if args[:1] == ['fail'] else 0)\n" % sys.executable)
        os.chmod(fake, 0o755)

        def run(words, exe=fake):
            r = subprocess.run([sys.executable, "-c", pod.train_code(words, exe=exe, alive=0.2)], capture_output=True,
                               timeout=60, stdin=subprocess.DEVNULL)
            raw, shown = r.stdout.decode("utf-8"), []
            out = pod.TrainOutput(shown.append)
            for k in range(0, len(raw), 5):                      # in small pieces, as stream messages may come
                out.feed(raw[k:k + 5])
            out.finish()
            return raw, "".join(shown), out.code
        raw, shown, code = run(["caption", "my data", "--trigger", "x"])
        self.assertEqual(code, 0, raw)
        self.assertGreater(raw.count("\x1e"), 1, "signs of life during the silence")
        self.assertEqual(shown, "args: caption my data --trigger x\ncaf\u00e9\n 50%\r 100%\r\n")
        self.assertEqual(run(["fail"])[2], 3)
        self.assertEqual(pod.exit_status(run(["sig"])[2]), 128 + signal.SIGTERM)
        raw, shown, code = run(["log"], exe=os.path.join(tmp, "absent"))
        self.assertEqual(code, 2, raw)
        self.assertIn("This pod has no train command", shown)

    def test_a_broken_link_leaves_the_pods_train_running(self):
        """kernel_run(keep_running=True), as `python pod.py train` calls it: a link that breaks leaves the kernel on the
        pod, so the command goes on there; Ctrl+C removes it, as it stops a command in the pod's terminal. Without
        keep_running (push from a web address), a broken link removes it too."""
        from unittest import mock
        calls = []

        def fake_request(method, url, **kw):
            calls.append(method)
            return {"id": "k1"} if method == "POST" else {}

        def broken(sock):
            raise ConnectionError("the connection closed")
            yield                                                # a generator, as ws_messages is

        def ctrl_c(sock):
            raise KeyboardInterrupt
            yield
        with mock.patch.object(pod, "comfy_alive", return_value=True), \
                mock.patch.object(pod, "proxy_log", return_value=["READY · https://p-8888.proxy/lab?token=t"]), \
                mock.patch.object(pod, "request", side_effect=fake_request), \
                mock.patch.object(pod, "ws_connect", return_value=mock.Mock()), mock.patch.object(pod, "ws_send"):
            with mock.patch.object(pod, "ws_messages", side_effect=broken):
                with self.assertRaises(pod.LinkBroken) as cm:
                    pod.kernel_run({"id": "p"}, "code", None, on_text=lambda t: None, keep_running=True)
                self.assertTrue(cm.exception.started)
                self.assertEqual(calls, ["POST"], "the kernel stays")
                calls.clear()
                with self.assertRaises(pod.LinkBroken):
                    pod.kernel_run({"id": "p"}, "code", lambda line: None)
                self.assertEqual(calls, ["POST", "DELETE"])
            calls.clear()
            with mock.patch.object(pod, "ws_connect", side_effect=OSError("no route")):     # before the code is sent
                with self.assertRaises(pod.LinkBroken) as cm:
                    pod.kernel_run({"id": "p"}, "code", None, on_text=lambda t: None, keep_running=True)
                self.assertFalse(cm.exception.started)
                self.assertEqual(calls, ["POST", "DELETE"], "a kernel that never got the code is removed")
            calls.clear()
            with mock.patch.object(pod, "ws_messages", side_effect=ctrl_c):
                with self.assertRaises(KeyboardInterrupt):
                    pod.kernel_run({"id": "p"}, "code", None, on_text=lambda t: None, keep_running=True)
                self.assertEqual(calls, ["POST", "DELETE"], "Ctrl+C removes the kernel")

    def test_train_takes_its_pod_from_its_first_word(self):
        """`python pod.py train`: a first word that names a pod recorded here (its tag, with + or -, its name or its id)
        picks that pod; any other first word (a recipe, a command, --help) goes to the pod's train command as it is."""
        pods = {"image-train": {"id": "abc123", "name": "ainvfx-image-train-1"}, "train": {"id": "def456", "name": "t2"}}
        self.assertEqual(pod.train_target(pods, ["image+train", "caption", "d"]), ("image+train", ["caption", "d"]))
        self.assertEqual(pod.train_target(pods, ["train", "ltx_mix", "r"]), ("train", ["ltx_mix", "r"]))
        self.assertEqual(pod.train_target(pods, ["def456", "log"]), ("def456", ["log"]))
        self.assertEqual(pod.train_target(pods, ["ltx_mix", "r"]), (None, ["ltx_mix", "r"]))
        self.assertEqual(pod.train_target(pods, ["--help"]), (None, ["--help"]))
        self.assertEqual(pod.train_target({}, []), (None, []))

    def test_train_output_holds_the_next_line_for_the_end(self):
        """The pod's last line names the next command: it is held back, so that what pod.py does after the command comes
        before it. A Next line followed by more output was not the last one: it shows in its place."""
        shown = []
        out = pod.TrainOutput(shown.append)
        out.feed("a line\nNext:  python pod.py train log   (follows it)\n\x1eainvfx-exit 0\n")
        out.finish()
        self.assertEqual(("".join(shown), out.code), ("a line\n", 0))
        out.release()
        self.assertEqual("".join(shown), "a line\nNext:  python pod.py train log   (follows it)\n")
        shown.clear()
        out = pod.TrainOutput(shown.append)
        out.feed("Next:  python pod.py down --when-done   (x)\n")
        out.feed("[AINVFX] the log\n")
        self.assertEqual("".join(shown), "Next:  python pod.py down --when-done   (x)\n[AINVFX] the log\n")

    def test_train_output_shows_progress_and_keeps_the_exit_code_apart(self):
        """The pod's train output comes in pieces: a progress line that ends with \\r shows as soon as it ends, the signs
        of life (\\x1e) never show, and the exit code is read even when its line comes in two pieces."""
        shown = []
        out = pod.TrainOutput(shown.append)
        out.feed("caching\n 10%\r 20")
        self.assertEqual("".join(shown), "caching\n 10%\r")
        out.feed("%\r\x1e\x1edone\n\x1eainvfx-ex")
        out.feed("it 3\n")
        out.finish()
        self.assertEqual("".join(shown), "caching\n 10%\r 20%\rdone\n")
        self.assertEqual(out.code, 3)
        shown.clear()
        out = pod.TrainOutput(shown.append)
        out.feed("50%\r\x1eainvfx-exit 0\n")                    # output that ends on a progress bar
        out.finish()
        self.assertEqual("".join(shown), "50%\r\n", "what follows starts on a new line")


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = QuietServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        STATE.update({"pods": {}, "posts": [], "logs_403": False, "no_proxy_log": False, "uploads": [], "count": 0,
                      "pull_seconds": 0, "logs_hang_for": 0, "boot": None, "no_5090": False, "maint_dcs": set(),
                      "maint_community": False, "graphql_down": False, "full_dcs": set(), "pro6000_dcs": None,
                      "balance": 212.40, "files": {}, "catalog_reads": 0, "schedule": {},
                      "history_3d": False, "outfiles": None, "refuse": {}, "put_fail": {}, "blips": 0, "jfs": {}, "jdirs": {"", "workspace"}, "kernels": [], "web_gets": [], "runs": []})
        self.home = tempfile.mkdtemp(prefix="ainvfx-test-")
        self.env = dict(os.environ, HOME=self.home, USERPROFILE=self.home, TZ="America/Toronto", RUNPOD_API_KEY="fake-key",
                        AINVFX_OUTPUTS=os.path.join(self.home, "outputs"),
                        AINVFX_API_BASE="http://127.0.0.1:{}/v2".format(self.port),
                        AINVFX_PROXY_FMT="http://127.0.0.1:%d/proxy/{id}/{port}" % self.port,
                        AINVFX_STREAM_MAX_AGE="4", AINVFX_PROXY_POLL="3", AINVFX_STATUS_POLL="3",
                        AINVFX_PULL_SUMMARY="2", AINVFX_HEARTBEAT="4", AINVFX_STALL_MINUTES="0.1",
                        AINVFX_STREAM_IDLE="2", AINVFX_HOST_WAIT="3", AINVFX_SEND_RETRY="0",
                        AINVFX_GRAPHQL="http://127.0.0.1:{}/graphql".format(self.port),
                        AINVFX_SETTINGS=os.path.join(self.home, "settings.env"))
        with open(self.env["AINVFX_SETTINGS"], "w", encoding="utf-8") as f:
            f.write("AINVFX_COMFY_TAG=v0.39.0\nAINVFX_SELFTEST=0\n")

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def run_pod(self, *cmd, timeout=120, input=None):
        """pod.py run as a user would, with `input` as what is typed. Without it, nothing is typed: the command reads an
        empty input, never the terminal the tests run in, where a question would wait for an answer."""
        r = subprocess.run([sys.executable, POD_PY] + list(cmd), capture_output=True, text=True, env=self.env, timeout=timeout,
                           input="" if input is None else input)
        return r.stdout + r.stderr, r.returncode

    def test_setup_names_a_hugging_face_token_given_as_the_runpod_key(self):
        """A Hugging Face token at the Runpod key prompt: setup says what it is and where it goes, and stores nothing."""
        out, rc = self.run_pod("setup", "-y", "--key", "hf_" + "a" * 34)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("Hugging Face token", out, out)
        self.assertIn("setup --hf-token", out, out)
        cfg = os.path.join(self.env["HOME"], ".ainvfx-runpod", "config.json")
        self.assertFalse(os.path.exists(cfg) and "hf_" in read_text(cfg), "the token is not stored")

    def whole_session(self):
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        self.assertIn("North America, CA first", out, out)
        out, rc = self.run_pod("doctor")
        self.assertIn("North America, CA first", out, out)
        self.assertIn("4i789znkrd", out, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertIn("in stock in North America: CA-MTL-1, US-TX-3", out, out)
        self.assertIn("elsewhere: EU-CZ-1", out, out)
        self.assertEqual(STATE["posts"][0].get("templateId"), "4i789znkrd")
        self.assertEqual(STATE["posts"][0].get("dataCenterIds"), ["CA-MTL-1"], "the country comes first")
        sent = STATE["posts"][0].get("env") or {}
        self.assertEqual(sent.get("AINVFX_PROFILE"), "image")
        self.assertEqual(sent.get("AINVFX_SELFTEST"), "0", "settings.env values travel with the pod")
        self.assertEqual(sent.get("AINVFX_COMFY_TAG"), "v0.39.0")
        self.assertIn("SELFTEST OK", out, out)
        self.assertIn("READY", out, "READY must be printed although the live stream never delivers it")
        self.assertNotIn("Still working", out, "`up` must return on READY, not on its deadline")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("status")
        self.assertIn("answers", out, out)
        self.assertIn("READY", out, "status reads the pod's own copy of the log")
        out, rc = self.run_pod("pull")
        self.assertIn("1 file(s) new", out, out)
        img = os.path.join(self.home, "in.png")
        with open(img, "wb") as f:
            f.write(b"\x89PNG test")
        out, rc = self.run_pod("push", img)
        self.assertTrue(STATE["uploads"], out)
        self.assertIn("-> input/", out, out)
        out, rc = self.run_pod("list")
        self.assertIn("fakepod1", out, out)
        self.assertIn("here: `image`", out, out)
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)
        self.assertIn("Nothing bills", out, out)

    def test_pull_takes_every_file_of_the_output_folder(self):
        """The GLB that ComfyUI reports under "3d", and a file that only the folder holds (a trained LoRA), come
        back; the placeholder does not; a second pull fetches nothing; JupyterLab off, the history still brings the GLB."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["history_3d"] = True
        STATE["outfiles"] = {"ainvfx_selftest_00001_.png": b"\x89PNG fake image bytes",
                             "BTC2/D6_E2_mesh_00001_.glb": b"glTF fake mesh",
                             "loras/jar/jar_lora_000250.safetensors": b"fake lora weights",
                             "_output_images_will_be_put_here": b""}
        self.assertTrue(out.rstrip().endswith("Next:  python pod.py open   (opens ComfyUI in your browser)"), out)
        out, rc = self.run_pod("pull")
        self.assertEqual(rc, 0, out)
        self.assertIn("3 file(s) new", out, out)
        self.assertNotIn("Next:", out, out)
        self.assertNotIn("JupyterLab did not answer", out, out)
        got = {os.path.relpath(os.path.join(r, f), os.path.join(self.home, "outputs")).replace(os.sep, "/").split("/", 1)[1]
               for r, _, fs in os.walk(os.path.join(self.home, "outputs")) for f in fs}
        self.assertEqual(got, {"ainvfx_selftest_00001_.png", "BTC2/D6_E2_mesh_00001_.glb",
                               "loras/jar/jar_lora_000250.safetensors"}, out)
        out, rc = self.run_pod("pull")
        self.assertIn("0 file(s) new", out, out)
        STATE["outfiles"] = None                                    # JupyterLab off: the history alone
        shutil.rmtree(os.path.join(self.home, "outputs"))
        out, rc = self.run_pod("pull")
        self.assertIn("2 file(s) new", out, out)
        self.assertIn("D6_E2_mesh_00001_.glb", out, out)
        self.assertNotIn("ComfyUI_temp", out, out)
        self.assertIn("JupyterLab did not answer", out, out)
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_down_when_done_waits_for_the_run(self):
        """`down --when-done` asks first, then waits while the run's record says in progress, through a look that the
        pod does not answer and a change of stage. It downloads the files already made at its first look, without
        waiting 5 minutes; when the run has ended it downloads the rest, then terminates. A run whose record
        stands still is of a run whose process stopped: the same end. With no run in progress it stops, and terminates nothing."""
        self.env.update(AINVFX_RUN_POLL="1", AINVFX_RUN_STALE="2")
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        for profile in ("image", "3d"):
            out, rc = self.run_pod("up", profile, "-y", "--wait", "1", timeout=90)
            self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("down", "--all", "--when-done", "-y")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("name that pod, without --all", out, out)
        ended = {"state": "done", "stage": 0, "stages": [{"name": "jar"}]}
        for runs, said in (([], "no training run in progress on"), ([ended], "jar has ended (done)")):
            STATE["runs"] = runs                                      # no record on the pod, then an ended run's
            out, rc = self.run_pod("down", "image", "--when-done", "-y")
            self.assertNotEqual(rc, 0, out)
            self.assertIn(said, out, out)
            self.assertIn("`python pod.py down` terminates now", out, out)
            self.assertFalse(STATE["pods"]["fakepod1"].get("deleted"), out)

        def run(state, stage, beat):
            return {"state": state, "stage": stage, "beat": beat, "stages": [{"name": "jar_a"}, {"name": "jar_b"}]}
        STATE["runs"] = [run("running", 0, 1.0)]
        out, rc = self.run_pod("down", "image", "--when-done", input="n\n")
        self.assertIn("when its training run ends? The disk is erased", out, out)
        self.assertIn("Kept running", out, out)
        STATE["outfiles"] = {"train/jar_b/jar_b.safetensors": b"fake lora weights"}
        STATE["runs"] = [run("running", 0, 1.0), run("running", 0, 1.5), "down", run("running", 1, 2.0), run("done", 1, 3.0)]
        out, rc = self.run_pod("down", "image", "--when-done", "-y", timeout=60)
        self.assertEqual(rc, 0, out)
        steps = ["Waiting for the training run", "jar_a, stage 1 of 2: in progress", "jar_b.safetensors",
                 "the pod does not answer", "jar_b, stage 2 of 2: in progress",
                 "The run jar_b, stage 2 of 2 has ended (done).", "file(s) downloaded into", "Terminated"]
        self.assertEqual(sorted(steps, key=out.index), steps, out)
        self.assertTrue(STATE["pods"]["fakepod1"].get("deleted"), out)
        self.assertIn("jar_b.safetensors", [f for _, _, fs in os.walk(os.path.join(self.home, "outputs")) for f in fs], out)
        STATE["runs"] = [run("running", 0, 7.0)]                      # the record never moves again
        out, rc = self.run_pod("down", "3d", "--when-done", "-y", timeout=60)
        self.assertEqual(rc, 0, out)
        self.assertIn("has not updated its record for 2 s", out, out)
        self.assertTrue(STATE["pods"]["fakepod2"].get("deleted"), out)

    def test_down_when_done_pulls_the_files_as_the_run_makes_them(self):
        """`down --when-done` waits for the run, so it also brings the run's files as they come (samples, checkpoints,
        the loss logs), every AINVFX_PULL_EVERY seconds. A sample written on the pod during the run is here before the
        run ends; then the pod is terminated."""
        self.env.update(AINVFX_RUN_POLL="1", AINVFX_RUN_STALE="60", AINVFX_PULL_EVERY="0")
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {"train/jar/sample/jar_step0.png": b"the first sample"}
        STATE["runs"] = [{"state": "running", "stage": 0, "beat": float(i), "stages": [{"name": "jar"}]} for i in range(8)]
        STATE["runs"].append({"state": "done", "stage": 0, "beat": 9.0, "stages": [{"name": "jar"}]})
        proc = subprocess.Popen([sys.executable, POD_PY, "down", "image", "--when-done", "-y"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=self.env)
        outputs = os.path.join(self.home, "outputs")

        def here(name):
            return name in [f for _, _, fs in os.walk(outputs) for f in fs]
        deadline = time.time() + 30
        while not here("jar_step0.png") and time.time() < deadline:
            time.sleep(0.1)
        self.assertTrue(here("jar_step0.png"), "the first sample comes during the wait")
        STATE["outfiles"]["train/jar/sample/jar_step250.png"] = b"a later sample"      # written on the pod meanwhile
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, out)
        steps = ["new files downloaded now, then every 1 min", "jar_step0.png", "jar_step250.png", "The run jar has ended (done).",
                 "Terminated"]
        self.assertEqual(sorted(steps, key=out.index), steps, out)
        self.assertTrue(here("jar_step250.png"), out)
        self.assertTrue(STATE["pods"]["fakepod1"].get("deleted"), out)
        last = out.rstrip().splitlines()[-1]
        self.assertTrue(last.startswith("Next:  uvx tensorboard --logdir "), out)
        self.assertIn(os.path.join("train", "jar", "sample"), last, out)

    def test_down_keeps_a_pod_whose_files_did_not_all_come(self):
        """Terminating a pod erases its disk, so the pull that comes first tries again what did not come, three times
        in all. After a training run, a pod whose files did not all come is kept, and says so; so is one whose
        JupyterLab does not answer, the only way to a run's files. Plain `down` then asks first, and no answer keeps
        the pod; -y terminates without them. A file that this computer cannot write (a folder stands in its place)
        is skipped like one that the pod does not give, and stops nothing."""
        self.env.update(AINVFX_RUN_POLL="1", AINVFX_RUN_STALE="60", AINVFX_PULL_EVERY="600", AINVFX_PULL_RETRY="0")
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        for profile in ("image", "3d", "video"):
            out, rc = self.run_pod("up", profile, "-y", "--wait", "1", timeout=90)
            self.assertEqual(rc, 0, out)
        lora, sample = "train/jar/jar.safetensors", "train/jar/sample/jar_step0.png"
        STATE["outfiles"] = {lora: b"fake lora weights", sample: b"a sample"}
        outputs = os.path.join(self.home, "outputs")

        def ended():
            return [{"state": state, "stage": 0, "beat": beat, "stages": [{"name": "jar"}]}
                    for state, beat in (("running", 1.0), ("done", 2.0))]

        def here():
            return sorted(f for _, _, fs in os.walk(outputs) for f in fs)
        STATE["runs"], STATE["refuse"] = ended(), {lora: 2}           # the LoRA comes at the third try
        out, rc = self.run_pod("down", "image", "--when-done", "-y", timeout=60)
        self.assertEqual(rc, 0, out)
        steps = ["skipped " + lora, "try 2 of 3", "try 3 of 3", "jar.safetensors  (", "3 file(s) downloaded into", "Terminated"]
        self.assertEqual(sorted(steps, key=out.index), steps, out)
        self.assertLessEqual({"jar.safetensors", "jar_step0.png"}, set(here()), out)
        self.assertTrue(STATE["pods"]["fakepod1"].get("deleted"), out)
        shutil.rmtree(outputs)
        STATE["runs"], STATE["refuse"] = ended(), {lora: -1}          # the LoRA never comes: the pod is kept
        out, rc = self.run_pod("down", "3d", "--when-done", "-y", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("Not downloaded from", out, out)
        self.assertIn(lora + ". The pod keeps running and billing", out, out)
        self.assertNotIn("Terminated", out, out)
        self.assertFalse(STATE["pods"]["fakepod2"].get("deleted"), out)
        self.assertIn("jar_step0.png", here(), "what came stays here: " + out)
        self.assertNotIn("jar.safetensors", here(), out)
        out, rc = self.run_pod("down", "3d", input="\n", timeout=60)  # yes to `down`, then no word on the missing file
        self.assertIn("without them? They are erased with the pod", out, out)
        self.assertIn("Kept running", out, out)
        self.assertFalse(STATE["pods"]["fakepod2"].get("deleted"), out)
        STATE["refuse"] = {}                                          # the pod gives the file; this computer cannot write it
        folder = [d for d in os.listdir(outputs) if os.path.isdir(os.path.join(outputs, d, "train"))][0]
        os.makedirs(os.path.join(outputs, folder, *lora.split("/")))
        out, rc = self.run_pod("down", "3d", "-y", timeout=60)
        self.assertEqual(rc, 0, out)
        steps = ["skipped " + lora, "Not downloaded from", "Terminated"]
        self.assertEqual(sorted(steps, key=out.index), steps, out)
        self.assertNotIn("unexpected error", out, out)
        self.assertTrue(STATE["pods"]["fakepod2"].get("deleted"), out)
        self.assertEqual([f for f in here() if f.endswith(".part")], [], "no half file stays: " + out)
        STATE["runs"], STATE["outfiles"] = ended(), None              # JupyterLab off after a run: nothing came
        out, rc = self.run_pod("down", "video", "--when-done", "-y", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the output folder (the pod's JupyterLab did not answer)", out, out)
        self.assertFalse(STATE["pods"]["fakepod3"].get("deleted"), out)
        out, rc = self.run_pod("down", "video", "-y", timeout=60)     # plain down: as before, with its own words
        self.assertEqual(rc, 0, out)
        self.assertIn("JupyterLab did not answer", out, out)
        self.assertTrue(STATE["pods"]["fakepod3"].get("deleted"), out)

    def test_push_dataset_names_two_arguments_given_the_other_way_round(self):
        """`push --dataset` takes the name first, then the folder. A folder given first is named, with the command the
        right way round, before any lookup; a folder that does not exist says where the name goes."""
        folder = os.path.join(self.home, "mysubject")
        os.makedirs(folder)
        out, rc = self.run_pod("push", "--dataset", folder, "mysubject/")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the dataset's name first, then your folder", out, out)
        self.assertIn("python pod.py push --dataset mysubject " + folder, out, out)
        out, rc = self.run_pod("push", "--dataset", "mysubject", os.path.join(self.home, "nowhere"))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("file not found", out, out)
        self.assertIn("the name comes first, then your folder", out, out)

    def test_train_runs_the_pods_train_command_from_here(self):
        """`python pod.py train ...` runs the pod's own train command with the same words, through JupyterLab: the code
        runs for real in the fake kernel, against a stand-in train command. Its output shows here, without the signs of
        life or the exit line; its exit code comes back; --help reaches the pod's command; a first word that names a
        recorded pod picks that pod; `train stop` asks here first, then passes --yes; a pod without train says so."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        fake = os.path.join(self.home, "train")
        with open(fake, "w") as f:
            f.write("#!%s\nimport sys\nprint('args:', ' '.join(sys.argv[1:]))\nprint(' 50%%', end='\\r')\n"
                    "print('Next:  python pod.py train later   (why)')\n"
                    "sys.exit(3 if sys.argv[1:2] == ['fail'] else 0)\n" % sys.executable)
        os.chmod(fake, 0o755)
        self.env["AINVFX_POD_TRAIN"] = fake
        out, rc = self.run_pod("train", "caption", "mydata", "--trigger", "myword")
        self.assertEqual(rc, 0, out)
        self.assertIn("args: caption mydata --trigger myword", out, out)
        self.assertNotIn("ainvfx-exit", out, out)
        self.assertNotIn("\x1e", out, out)
        self.assertEqual(out.rstrip().splitlines()[-1], "Next:  python pod.py train later   (why)", out)
        out, rc = self.run_pod("train", "fail")
        self.assertEqual(rc, 3, out)
        out, rc = self.run_pod("train", "--help")
        self.assertIn("args: --help", out, out)
        out, rc = self.run_pod("train", "image", "recipes")
        self.assertIn("args: recipes", out, out)
        out, rc = self.run_pod("train", "stop", input="n\n")
        self.assertNotIn("args:", out, out)
        self.assertIn("Nothing stopped", out, out)
        out, rc = self.run_pod("train", "stop", input="y\n")
        self.assertIn("args: stop --yes", out, out)
        self.env["AINVFX_POD_TRAIN"] = os.path.join(self.home, "no-train")
        out, rc = self.run_pod("train", "log")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("no train command", out, out)

    def test_train_caption_downloads_the_captions(self):
        """After python pod.py train caption, every caption of the dataset is downloaded into
        outputs/<pod>/dataset/<n>/, with the pod's sub-folders, and nowhere else: the folder sent by push --dataset is
        never written. One statement says where they are. A caption edited there goes to the pod before the next train
        command and replaces the pod's; one edited on the pod alone is left there, and pull downloads it; pull keeps a
        caption edited here."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        ds = os.path.join(self.home, "oldspace")
        os.makedirs(os.path.join(ds, "images"))
        mine = {"images/a.png": b"\x89PNGa", "images/b.png": b"\x89PNGb", "images/c.png": b"\x89PNGc",
                "images/b.txt": b"w, the pod's b\r\n", "images/c.txt": b"w, my own c\n"}
        for rel, data in mine.items():
            with open(os.path.join(ds, rel), "wb") as f:
                f.write(data)
        out, rc = self.run_pod("push", "--dataset", "oldspace", ds)
        self.assertEqual(rc, 0, out)
        cfg = json.loads(read_text(os.path.join(self.home, ".ainvfx-runpod", "config.json")))
        self.assertNotIn("datasets", cfg["pods"]["image"], "the folder sent is not recorded")
        top = "workspace/dataset/oldspace/images/"
        for stem in "abc":                                           # what train caption wrote on the pod
            STATE["jfs"][top + stem + ".txt"] = bytearray(b"w, the pod's " + stem.encode() + b"\n")
        fake = os.path.join(self.home, "train")
        with open(fake, "w") as f:
            f.write("#!%s\nimport sys\nprint('args:', ' '.join(sys.argv[1:]))\n"
                    "print('Next:  python pod.py train later   (why)')\n" % sys.executable)
        os.chmod(fake, 0o755)
        self.env["AINVFX_POD_TRAIN"] = fake
        out, rc = self.run_pod("train", "caption", "oldspace/images", "--trigger", "w", "--avoid", "scene")
        self.assertEqual(rc, 0, out)
        copy = os.path.join(self.home, "outputs", STATE["pods"]["fakepod1"]["name"], "dataset", "oldspace")

        def here(rel, data=None):
            with open(os.path.join(copy, rel), "rb" if data is None else "wb") as f:
                return f.read() if data is None else f.write(data)
        self.assertEqual([here("images/" + x + ".txt") for x in "abc"], [b"w, the pod's " + x.encode() + b"\n" for x in "abc"], out)
        self.assertEqual(sorted(os.listdir(os.path.join(ds, "images"))), ["a.png", "b.png", "b.txt", "c.png", "c.txt"],
                         "the folder sent is never written")
        with open(os.path.join(ds, "images", "c.txt"), "rb") as f:
            self.assertEqual(f.read(), b"w, my own c\n")
        self.assertIn("3 caption(s) downloaded into {}. Read each one before training, and edit it there".format(copy), out)
        self.assertNotIn("beside", out)
        self.assertEqual(out.rstrip().splitlines()[-1], "Next:  python pod.py train later   (why)", out)
        here("images/c.txt", b"w, my own c, edited here\r\n")       # edited on this computer, as Notepad saves it
        STATE["jfs"][top + "a.txt"] = bytearray(b"w, the pod's A\n")    # edited in JupyterLab, same size
        out, rc = self.run_pod("pull")
        self.assertEqual(rc, 0, out)
        self.assertEqual((here("images/a.txt"), here("images/c.txt")), (b"w, the pod's A\n", b"w, my own c, edited here\r\n"),
                         "pull downloads the caption edited on the pod and keeps the one edited here")
        out, rc = self.run_pod("train", "prep", "moss", "r1", "--dataset", "oldspace")
        self.assertEqual(rc, 0, out)
        self.assertEqual(bytes(STATE["jfs"][top + "c.txt"]), b"w, my own c, edited here\n", out)
        self.assertEqual(bytes(STATE["jfs"][top + "a.txt"]), b"w, the pod's A\n", "a caption not edited here stays on the pod")
        self.assertLess(out.index("1 caption(s) edited on this computer sent to the pod: c.txt"), out.index("args: prep moss r1"))
        out, rc = self.run_pod("train", "moss", "r1", "--dataset", "oldspace")
        self.assertNotIn("sent to the pod", out, "nothing changed since: nothing is sent again")
        here("images/b.txt", b"w, b edited here\n")
        out, rc = self.run_pod("train", "caption", "oldspace", "--trigger", "w")
        self.assertEqual(bytes(STATE["jfs"][top + "b.txt"]), b"w, b edited here\n", out)
        self.assertIn("1 caption(s) edited on this computer sent to the pod: b.txt", out)
        out, rc = self.run_pod("train", "caption", "mine.toml", "--trigger", "w")
        self.assertIn("mine.toml is a dataset config: no caption downloaded", out, out)
        STATE["jdirs"].add("workspace/dataset/other")
        STATE["jfs"]["workspace/dataset/other/z.txt"] = bytearray(b"w, z\n")
        out, rc = self.run_pod("train", "caption", "other", "--trigger", "w")
        self.assertIn("1 caption(s) downloaded into " + os.path.join(os.path.dirname(copy), "other"), out, out)
        out, rc = self.run_pod("pull")
        self.assertEqual(rc, 0, out)
        got = {os.path.relpath(os.path.join(r, f), os.path.join(self.home, "outputs")).replace(os.sep, "/").split("/", 1)[1]
               for r, _, fs in os.walk(os.path.join(self.home, "outputs")) for f in fs}
        self.assertEqual(got, {"dataset/oldspace/images/a.txt", "dataset/oldspace/images/b.txt", "ainvfx_selftest_00001_.png",
                               "dataset/oldspace/images/c.txt", "dataset/other/z.txt"}, out)
        self.assertNotIn("Next:  uvx tensorboard", out, "no run's files here yet")
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_prep_downloads_the_runs_files_and_the_run_sends_an_edit(self):
        """After python pod.py train prep, dataset.toml and prompts.txt come into outputs/<pod>/train/<run>/. Before the
        run, a file changed here goes back to the pod, cleaned, and replaces the pod's, even one changed there too; an
        unchanged one does not; pull keeps an edit made here."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {"train/p1/dataset.toml": b"[general]\nresolution = [960, 544]\n",
                             "train/p1/prompts.txt": b"# head\na prompt\n"}
        fake = os.path.join(self.home, "train")
        with open(fake, "w") as f:
            f.write("#!%s\nimport sys\nprint('args:', ' '.join(sys.argv[1:]))\n"
                    "print('Next:  python pod.py train ltx_mix p1 --dataset oldspace   (why)')\n" % sys.executable)
        os.chmod(fake, 0o755)
        self.env["AINVFX_POD_TRAIN"] = fake
        out, rc = self.run_pod("train", "prep", "ltx_mix", "p1", "--dataset", "oldspace")
        self.assertEqual(rc, 0, out)
        here = os.path.join(self.home, "outputs", STATE["pods"]["fakepod1"]["name"], "train", "p1")
        self.assertEqual(sorted(os.listdir(here)), ["dataset.toml", "prompts.txt"], out)
        self.assertIn("dataset.toml and prompts.txt downloaded into " + here, out)
        self.assertTrue(out.rstrip().splitlines()[-1].startswith("Next:  python pod.py train ltx_mix p1"), out)
        with open(os.path.join(here, "prompts.txt"), "wb") as f:
            f.write(b"# head\r\nmy prompt\r\n")                    # edited here, as Notepad saves it
        out, rc = self.run_pod("pull")
        with open(os.path.join(here, "prompts.txt"), "rb") as f:
            self.assertEqual(f.read(), b"# head\r\nmy prompt\r\n", "pull keeps an edit made here")
        for d in ("workspace/ComfyUI", "workspace/ComfyUI/output", "workspace/ComfyUI/output/train",
                  "workspace/ComfyUI/output/train/p1"):
            STATE["jdirs"].add(d)
        STATE["put_fail"] = {"workspace/ComfyUI/output/train/p1/prompts.txt": 1}   # the send fails once, then goes
        out, rc = self.run_pod("train", "ltx_mix", "p1", "--dataset", "oldspace")
        self.assertEqual(rc, 0, out)
        self.assertIn("sending train/p1/prompts.txt failed (error 502 (Bad Gateway), with no explanation): try 2 of 3", out)
        sent = "workspace/ComfyUI/output/train/p1/"
        self.assertEqual(bytes(STATE["jfs"][sent + "prompts.txt"]), b"# head\nmy prompt\n", out)
        self.assertNotIn(sent + "dataset.toml", STATE["jfs"], out)
        self.assertLess(out.index("sent to the pod: " + os.path.join(here, "prompts.txt")), out.index("args: ltx_mix p1"))
        with open(os.path.join(here, "dataset.toml"), "wb") as f:
            f.write(b"[general]\nresolution = [512, 512]\n")
        STATE["outfiles"]["train/p1/dataset.toml"] = b"[general]\nresolution = [768, 432]\n"   # and on the pod
        out, rc = self.run_pod("train", "ltx_mix", "p1", "--dataset", "oldspace")
        self.assertEqual(rc, 0, out)
        self.assertEqual(bytes(STATE["jfs"][sent + "dataset.toml"]), b"[general]\nresolution = [512, 512]\n", out)
        self.assertLess(out.index("sent to the pod: " + os.path.join(here, "dataset.toml")), out.index("args: ltx_mix p1"))
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_push_from_a_web_address(self):
        """`push URL`: the pod downloads by itself. The code that pod.py sends runs for real in the fake kernel, against
        a folder page of the fake site. A file's address gives that file; a folder's address gives every file it lists
        (not its parent, its subfolder or a foreign link) in a folder of its name, or of --into; --frames keeps the
        frames of the range; a second run downloads nothing again; a range outside the sequence and a folder without
        numbers each say what was found and write nothing; each run removes its kernel; a ping is answered."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        inp = os.path.join(self.home, "pod_input")
        self.env.update(AINVFX_POD_INPUT=inp, AINVFX_POD_DATASET=os.path.join(self.home, "pod_dataset"))
        site = "http://127.0.0.1:%d/web/" % self.port

        def listing(*parts):
            return sorted(os.listdir(os.path.join(inp, *parts)))
        out, rc = self.run_pod("push", site + "shot/shot_0100.exr")
        self.assertEqual(rc, 0, out)
        self.assertEqual(listing(), ["shot_0100.exr"], out)
        self.assertIn("1 file(s) downloaded, 0 unchanged", out, out)
        out, rc = self.run_pod("push", site + "shot/", "--frames", "100-102", "--into", "plate")
        self.assertEqual(rc, 0, out)
        self.assertEqual(listing("plate"), ["shot_0100.exr", "shot_0101.exr", "shot_0102.exr"], out)
        self.assertIn("shot_####.exr: frames 100 to 102, 3 files", out, out)
        with open(os.path.join(inp, "plate", "shot_0101.exr"), "rb") as f:
            self.assertEqual(f.read(), WEB_FILES["shot_0101.exr"])
        before = len(STATE["web_gets"])
        out, rc = self.run_pod("push", "image", site + "shot/", "--frames", "100-102", "--into", "plate")
        self.assertEqual(rc, 0, out)
        self.assertIn("0 file(s) downloaded, 3 unchanged", out, out)
        self.assertEqual(len(STATE["web_gets"]), before + 3, "the second run opens each file for its size, and reads no more")
        out, rc = self.run_pod("push", site + "shot")                # the whole folder, under its own name
        self.assertEqual(rc, 0, out)
        self.assertEqual(listing("shot"), sorted(WEB_FILES), out)
        self.assertEqual([p for p in os.listdir(os.path.join(inp, "shot")) if p.endswith(".part")], [])
        out, rc = self.run_pod("push", site + "shot/", "--frames", "480-600")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("no frame from 480 to 600 in this folder: shot_####.exr runs from 98 to 103", out, out)
        out, rc = self.run_pod("push", site + "plain/", "--frames", "1-5", "--into", "stills")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("without --frames", out, out)
        self.assertFalse(os.path.exists(os.path.join(inp, "stills")), "nothing is written when the range cannot apply")
        out, rc = self.run_pod("push", site + "shot/shot_0100.exr", "--frames", "1-5")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("this address is one file", out, out)
        out, rc = self.run_pod("push", "--dataset", "liquids", site + "plain/")
        self.assertNotEqual(rc, 0, out)                              # the fake site has no alpha.png: the files fail, and it says so
        self.assertIn("did not arrive", out, out)
        out, rc = self.run_pod("push", site + "shot/", "x.png")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("one web address", out, out)
        out, rc = self.run_pod("push", site + "shot/", "--frames", "600-480")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("--frames takes a first and a last frame number", out, out)
        ks = STATE["kernels"]
        self.assertEqual(ks.count("started"), ks.count("removed"), ks)
        self.assertEqual(ks.count("pong"), ks.count("started"), ks)
        self.assertNotIn("no pong", ks)
        self.assertGreater(ks.count("started"), 6, ks)

    def test_push_a_model_into_comfyuis_folders(self):
        """`push --to FOLDER` and `push --lora`: a local file goes up through JupyterLab into ComfyUI's models/FOLDER, in
        chunks, renamed at the end; a second push skips it; an alias names ComfyUI's own folder; a web address is
        downloaded by the pod into that folder; a custom node's folder is accepted with a note; a folder, a path out of
        models/, custom_nodes and the options of the other pushes are refused."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        models = os.path.join(self.home, "pod_models")
        self.env.update(AINVFX_POD_MODELS=models, AINVFX_UPLOAD_CHUNK="64")
        site = "http://127.0.0.1:%d/web/" % self.port
        lora = os.path.join(self.home, "jar_v1-step00000250.comfy.safetensors")
        with open(lora, "wb") as f:
            f.write(bytes(range(256)) + b"L" * 44)
        out, rc = self.run_pod("push", "--lora", lora)
        self.assertEqual(rc, 0, out)
        jfs, top = STATE["jfs"], "workspace/ComfyUI/models/"
        self.assertEqual(bytes(jfs[top + "loras/jar_v1-step00000250.comfy.safetensors"]), bytes(range(256)) + b"L" * 44)
        self.assertEqual([p for p in jfs if p.endswith(".part")], [], "the chunks are renamed over the name")
        self.assertIn("1 file(s) sent, 0 unchanged", out, out)
        self.assertIn("press R to refresh the model lists", out, out)
        out, rc = self.run_pod("push", "--to", "lora", "image", lora)          # an alias, the pod named, the file there
        self.assertEqual(rc, 0, out)
        self.assertIn("0 file(s) sent, 1 unchanged", out, out)
        out, rc = self.run_pod("push", "--to", "vae", site + "shot/shot_0100.exr")
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(os.listdir(os.path.join(models, "vae"))), ["shot_0100.exr"], out)
        with open(os.path.join(models, "vae", "shot_0100.exr"), "rb") as f:
            self.assertEqual(f.read(), WEB_FILES["shot_0100.exr"])
        out, rc = self.run_pod("push", "--to", "sam3", lora)                    # a custom node's own folder
        self.assertEqual(rc, 0, out)
        self.assertIn("not one of ComfyUI's own model folders", out, out)
        self.assertIn(top + "sam3/jar_v1-step00000250.comfy.safetensors", jfs)
        for cmd, says in ((("--to", "../input", lora), "--to takes a folder"),
                          (("--to", "custom_nodes", lora), "AINVFX_CUSTOM_NODES"),
                          (("--lora", self.home), "is a folder"),
                          (("--lora", "--frames", "1-2", site + "shot/"), "--frames go with the other pushes"),
                          (("--lora", "--dataset", "x", lora), "--dataset, --into and --frames"),
                          (("--lora", site + "shot/shot_0100.exr", lora), "one web address")):
            out, rc = self.run_pod("push", *cmd)
            self.assertNotEqual(rc, 0, out)
            self.assertIn(says, out, out)

    def test_push_dataset_through_jupyterlab(self):
        """A training dataset goes up through JupyterLab: subfolders kept, captions without BOM nor CR, a large file
        in chunks then renamed over its name (no .part left), hidden files left behind; a second push sends the
        captions again and skips the unchanged images; a folder without --dataset is refused."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        ds = os.path.join(self.home, "mychar")
        for sub in ("targets", "control", ".git"):
            os.makedirs(os.path.join(ds, sub))
        files = {"targets/a.png": b"\x89PNG" + b"t" * 40, "targets/a.txt": b"\xef\xbb\xbfmychr, a test\r\nline two\r\n",
                 "control/a.png": b"\x89PNG" + b"c" * 300, ".DS_Store": b"x", ".git/config": b"x"}
        for rel, data in files.items():
            with open(os.path.join(ds, rel), "wb") as f:
                f.write(data)
        self.env["AINVFX_UPLOAD_CHUNK"] = "64"
        out, rc = self.run_pod("push", ds)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("--dataset NAME", out, out)
        out, rc = self.run_pod("push", "--dataset", "mychar", ds)
        self.assertEqual(rc, 0, out)
        jfs, top = STATE["jfs"], "workspace/dataset/mychar/"
        self.assertEqual(sorted(jfs), [top + "control/a.png", top + "targets/a.png", top + "targets/a.txt"], out)
        self.assertEqual(bytes(jfs[top + "targets/a.txt"]), b"mychr, a test\nline two\n")
        self.assertEqual(bytes(jfs[top + "control/a.png"]), files["control/a.png"], "the chunks join in order")
        self.assertIn("3 file(s) sent, 0 unchanged", out, out)
        self.assertIn("train caption mychar --trigger", out, out)
        out, rc = self.run_pod("push", "--dataset", "mychar", ds)
        self.assertIn("1 file(s) sent, 2 unchanged", out, out)
        ready = os.path.join(self.home, "ready")                     # every image has its caption: the run comes next
        os.makedirs(ready)
        for rel, data in (("x.png", b"\x89PNG"), ("x.txt", b"mychr, a test\n")):
            with open(os.path.join(ready, rel), "wb") as f:
                f.write(data)
        out, rc = self.run_pod("push", "--dataset", "ready", ready)
        self.assertEqual(rc, 0, out)
        self.assertTrue(out.rstrip().splitlines()[-1].startswith("Next:  python pod.py train prep <recipe> <run> "
                                                                  "--dataset ready   ("), out)
        out, rc = self.run_pod("push", "--dataset", "../up", ds)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("folder name", out, out)
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_a_file_sent_to_the_pod_is_tried_three_times(self):
        """19 Nov 2026: push --dataset stopped at its 16th file, on an error with no text (« sending still_19.jpg
        failed: »), on a pod that was READY. Each file sent is now tried three times, with a line for each try that
        fails. After three failures the message names the file, gives the reason, and says to type the command again,
        which skips the files already sent. push --lora works the same way."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        ds = os.path.join(self.home, "stills")
        os.makedirs(ds)
        for n in (17, 18, 19):
            with open(os.path.join(ds, "still_%d.jpg" % n), "wb") as f:
                f.write(b"\xff\xd8" + bytes([n]) * 50)
        top = "workspace/dataset/stills/"
        STATE["put_fail"] = {top + "still_18.jpg": 1}               # fails once, then goes
        out, rc = self.run_pod("push", "--dataset", "stills", ds)
        self.assertEqual(rc, 0, out)
        self.assertIn("  sending still_18.jpg failed (error 502 (Bad Gateway), with no explanation): try 2 of 3\n", out)
        self.assertIn("3 file(s) sent, 0 unchanged", out)
        self.assertEqual(sorted(STATE["jfs"]), [top + "still_17.jpg", top + "still_18.jpg", top + "still_19.jpg"], out)
        with open(os.path.join(ds, "still_19.jpg"), "ab") as f:
            f.write(b"more")                                         # a new size: it goes again
        with open(os.path.join(ds, "still_20.jpg"), "wb") as f:
            f.write(b"\xff\xd8 the last one")
        STATE["put_fail"] = {top + "still_19.jpg": 3}               # fails three times
        out, rc = self.run_pod("push", "--dataset", "stills", ds)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("try 2 of 3", out)
        self.assertIn("try 3 of 3", out)
        self.assertIn("ERROR: sending still_19.jpg failed 3 times: error 502 (Bad Gateway), with no explanation. Type the "
                      "same command again: it skips the files already sent.", out)
        self.assertFalse([line for line in out.splitlines() if line.rstrip().endswith(":")], out)
        self.assertEqual(len(STATE["jfs"][top + "still_19.jpg"]), 52, "the file that failed is left as it was")
        out, rc = self.run_pod("push", "--dataset", "stills", ds)    # the same command again
        self.assertEqual(rc, 0, out)
        self.assertIn("2 file(s) sent, 2 unchanged", out)
        lora = os.path.join(self.home, "mine.safetensors")
        with open(lora, "wb") as f:
            f.write(b"lora weights" * 10)
        STATE["put_fail"] = {"workspace/ComfyUI/models/loras/mine.safetensors": 1}
        out, rc = self.run_pod("push", "--lora", lora)
        self.assertEqual(rc, 0, out)
        self.assertIn("  sending mine.safetensors failed (error 502 (Bad Gateway), with no explanation): try 2 of 3", out)
        self.assertEqual(bytes(STATE["jfs"]["workspace/ComfyUI/models/loras/mine.safetensors"]), b"lora weights" * 10)
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_a_ready_pod_that_does_not_answer_lost_its_connection(self):
        """19 Nov 2026: right after a failed push, the same command said « the pod does not answer yet: wait for READY »,
        about a pod that was READY: its address had failed once. The address is now asked three times before
        concluding. A pod seen at READY that still does not answer has lost its connection, and the message says so;
        « wait for READY » stays for a pod never seen at READY."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {}                                       # JupyterLab answers
        ds = os.path.join(self.home, "stills")
        os.makedirs(ds)
        with open(os.path.join(ds, "still_01.jpg"), "wb") as f:
            f.write(b"\xff\xd8 a still")
        STATE["blips"] = 1                                           # the address fails once
        out, rc = self.run_pod("push", "--dataset", "stills", ds)
        self.assertEqual(rc, 0, out)
        self.assertIn("1 file(s) sent", out)
        STATE["blips"] = 3                                           # three times: every try
        out, rc = self.run_pod("push", "--dataset", "stills", ds)
        self.assertNotEqual(rc, 0, out)
        name = STATE["pods"]["fakepod1"]["name"]
        self.assertIn("ERROR: the pod {} reached READY, and its address did not answer 3 times: the connection to the pod "
                      "is lost for now.".format(name), out)
        self.assertNotIn("wait for READY", out)
        cfg_path = os.path.join(self.home, ".ainvfx-runpod", "config.json")
        cfg = json.loads(read_text(cfg_path))
        for rec in cfg["pods"].values():
            rec.pop("ready", None)                                   # a pod this computer never saw at READY
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        STATE["blips"] = 3
        out, rc = self.run_pod("push", "--dataset", "stills", ds)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the pod does not answer yet: wait for READY", out)
        STATE["blips"] = 0
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_a_sample_sheet_made_again_is_downloaded_again(self):
        """train.py makes the sample sheet again after each round of samples, under the same name and perhaps the same
        size: each pull reads it again, and downloads it when it changed. The message names its place here."""
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        STATE["outfiles"] = {"train/r1/sample_sheet.jpg": b"sheet at step 0", "train/r1/r1.safetensors": b"weights"}
        out, rc = self.run_pod("pull")
        self.assertEqual(rc, 0, out)
        here = os.path.join(self.home, "outputs", STATE["pods"]["fakepod1"]["name"], "train", "r1", "sample_sheet.jpg")
        self.assertIn("The sample sheet of r1: " + here, out)
        STATE["outfiles"]["train/r1/sample_sheet.jpg"] = b"sheet at step 1"            # made again, the same size
        out, rc = self.run_pod("pull")
        self.assertIn("1 file(s) new", out)
        self.assertEqual(read_text(here), "sheet at step 1")
        out, rc = self.run_pod("pull")
        self.assertIn("0 file(s) new", out, "unchanged: not counted again")
        out, rc = self.run_pod("down", "-y")
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)

    def test_whole_session_with_both_log_sources(self):
        """The live stream keeps its keepalives and never delivers READY; the pod's copy does."""
        self.whole_session()

    def test_whole_session_when_the_pods_log_copy_is_unavailable(self):
        """Only the API stream: READY must come from a reopened connection, a few seconds back."""
        STATE["no_proxy_log"] = True
        self.whole_session()

    def test_whole_session_when_the_key_cannot_read_logs(self):
        """The logs endpoint answers 403: READY must come through the pod's own copy of the log."""
        STATE["logs_403"] = True
        self.whole_session()

    def test_request_timeout_is_a_message_not_a_traceback(self):
        """A server that accepts the request and never answers: an ApiError, code 0, flagged as a timeout."""
        with self.assertRaises(pod.ApiError) as cm:
            pod.request("GET", "http://127.0.0.1:{}/v2/slow".format(self.port), timeout=1)
        self.assertEqual(cm.exception.code, 0)
        self.assertTrue(cm.exception.timed_out, cm.exception.detail)

    def test_up_shows_the_image_download_and_warns_on_a_stalled_container(self):
        """The host fetches the image for 40 scripted seconds (16 real): the terminal must show the
        download, then the stall warning (STALL_MINUTES is 0.1 here), then READY once the container runs."""
        STATE["pull_seconds"] = 40
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("[RUNPOD] create container runpod/pytorch", out, out)
        self.assertIn("the host is downloading the pod's image", out, out)
        self.assertIn("[RUNPOD] image download: 3 layers", out, out)
        self.assertIn("Warning: no container", out, out)
        self.assertIn("3 done · 0 extracting · 0 downloading", out, "the final summary once every layer is done")
        self.assertIn("[RUNPOD] start container for runpod/pytorch", out, out)
        self.assertIn("[AINVFX] step 1/5 health check", out, out)
        self.assertIn("READY", out, out)
        self.assertEqual(out.count("the host is downloading the pod's image"), 1, "the explanation is printed once")
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_up_survives_a_log_stream_that_does_not_answer(self):
        """The logs route sends nothing for the first 12 s of the pod (`up` reaches it after about 9 s,
        the stream timeout is 2 s here): once a traceback, now a [RUNPOD] line, then the normal follow."""
        STATE["logs_hang_for"] = 12
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("the log stream did not answer", out, out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_several_pods_at_once(self):
        """Two training pods by name, one pod attached from the account, down --all."""
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "train", "--name", "jar-lora", "-y", "--wait", "1", timeout=90)
        self.assertIn("READY", out, out)
        self.assertEqual(STATE["posts"][-1]["name"], "ainvfx-train-jar-lora")
        out, rc = self.run_pod("up", "train", "--name", "bottle-lora", "-y", "--wait", "1", timeout=90)
        self.assertIn("READY", out, out)
        out, rc = self.run_pod("up", "train", "--name", "jar-lora", "-y")
        self.assertIn("already exists as `jar-lora`", out, out)
        out, rc = self.run_pod("status")
        self.assertNotEqual(rc, 0, "two pods recorded: the command must ask which one")
        self.assertIn("jar-lora", out, out)
        out, rc = self.run_pod("status", "bottle-lora")
        self.assertIn("`bottle-lora`", out, out)
        out, rc = self.run_pod("status", "ainvfx-train-jar-lora")
        self.assertIn("`jar-lora`", out, "a pod name resolves to its tag")
        Handler.new_pod("ainvfx-image-console", "NVIDIA GeForce RTX 5090", "CA-MTL-1")   # created from the console
        out, rc = self.run_pod("list")
        self.assertIn("not recorded here", out, out)
        out, rc = self.run_pod("status", "fakepod3")
        self.assertIn("attached to ainvfx-image-console", out, out)
        out, rc = self.run_pod("list")
        self.assertIn("here: `ainvfx-image-console`", out, out)
        out, rc = self.run_pod("down", "--all", "-y")
        self.assertEqual([p["deleted"] for p in STATE["pods"].values()], [True, True, True], out)
        self.assertIn("Nothing bills", out, out)

    def test_no_stock_proposes_the_cheapest_secure_fit_and_never_any_host(self):
        """7 Oct 2026: no RTX 5090 on Secure Cloud. `up` must not create one there: it lists the GPUs in
        stock that fit the image profile, cheapest first, and creates the cheapest. Since a Community pod
        never started (9 Oct 2026), Community Cloud is left out unless --community is
        given, so the replacement is the Secure RTX PRO 4500 SE, not the cheaper Community RTX 5090. It
        leaves out 24 GB and 1g MIG slices, offers Hopper by number only, and never picks on its own what
        costs more than the ceiling: the RTX PRO 6000's price in the catalog, 2.49 USD here."""
        STATE["no_5090"] = True
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("in stock in North America: none right now", out, out)
        self.assertIn("(not considered: add --community)", out, out)
        self.assertIn("never creates a pod where the catalog shows no stock", out, out)
        self.assertIn("Replacement: RTX PRO 4500 SE (32 GB of VRAM, 0.72 USD per hour, Secure Cloud, US-KS-2)", out, out)
        self.assertNotIn("Community Cloud, a host Runpod picks", out, "Community offers are not listed without --community")
        self.assertIn("add --community to include it", out, out)
        self.assertNotIn("B300 MIG", out, "a 1g slice is never listed: 111 s self-test against 16 s (7 Oct 2026)")
        self.assertIn("above 2.49 USD: by number or --gpu", out, "the B300 is listed, never picked on its own")
        self.assertNotIn("RTX 4090", out, "24 GB: does not fit the image profile")
        self.assertRegex(out, r"H100 SXM .*not Blackwell: untested with the course's models", "Hopper: by number only")
        self.assertNotIn("PRO 6000 MIG 24GB", out, out)
        self.assertRegex(out, r" 2  RTX PRO 6000 ", "every GPU of the table has its number")
        self.assertEqual([(p["gpu"]["id"], p["cloud"], p.get("dataCenterIds")) for p in STATE["posts"]],
                         [("NVIDIA RTX PRO 4500 Blackwell Server Edition", "SECURE", ["US-KS-2"])], out)
        self.assertIn("host checked: no maintenance planned", out, out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_video_without_a_pro_6000_offers_a_5090_taken_by_its_number(self):
        """6 Nov 2026: no RTX PRO 6000 in stock, and the wait never ended (session 11). `up video` lists what fits
        (the B300, above the ceiling: the catalog's 2.49 USD) and, by number only, other GPUs in stock: the RTX 5090 among them, marked below
        96 GB. Its number creates it, and nothing else; no answer creates nothing."""
        STATE["schedule"] = {"NVIDIA RTX PRO 6000 Blackwell Server Edition": [(0, ())]}
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--wait", "1", input="3\n", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("Also in stock, created only if you choose it:", out, out)
        self.assertRegex(out, r" 3  RTX 5090 .*below 96 GB of VRAM", out)
        self.assertIn("Take one of these? [a number, or Enter for nothing]", out, out)
        self.assertEqual([p["gpu"]["id"] for p in STATE["posts"]], ["NVIDIA GeForce RTX 5090"], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")
        out, rc = self.run_pod("up", "video", "--wait", "1", timeout=60)
        self.assertIn("ERROR: nothing in stock fits the video profile at 2.49 USD per hour or less", out, out)
        self.assertEqual(len(STATE["posts"]), 1, "no answer: nothing created")

    def test_a_profile_of_your_own_with_its_custom_nodes(self):
        """Rafael's request (6 Nov 2026): a fork adds a profile with its models and its custom nodes. With the
        fork's release path (AINVFX_REPO_RAW), `up texture` reads the fork's models.json and custom_nodes.json, as
        the pod will: it takes the profile, names its custom nodes before creating the pod, rents the image
        profile's GPU and sends the profile to the pod, whose bootstrap.sh installs them."""
        fork = os.path.join(self.home, "fork")
        os.makedirs(fork)
        with open(os.path.join(fork, "models.json"), "w", encoding="utf-8") as f:
            json.dump({"profiles": {"image": ["a"], "texture": ["t"]},
                       "files": {"a": {"repo": "r/a", "path": "a.safetensors", "dir": "checkpoints", "gb": 2},
                                 "t": {"repo": "r/t", "path": "t.safetensors", "dir": "checkpoints", "gb": 3}}}, f)
        with open(os.path.join(fork, "custom_nodes.json"), "w", encoding="utf-8") as f:
            json.dump({"texture": ["https://github.com/example/ComfyUI-Texture"]}, f)
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "texture", "--set", "AINVFX_REPO_RAW=" + pod.Path(fork).as_uri(), "-y",
                               "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("custom nodes of the profile: https://github.com/example/ComfyUI-Texture", out, out)
        self.assertEqual([(p["gpu"]["id"], p["env"]["AINVFX_PROFILE"]) for p in STATE["posts"]],
                         [("NVIDIA GeForce RTX 5090", "texture")], out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")
        out, rc = self.run_pod("up", "texture", "-y")
        self.assertIn("unknown profile(s): texture", out, "the course's list has no texture profile")

    def test_community_cloud_only_with_the_flag(self):
        """With --community: the Community RTX 5090 at 0.69 is the cheapest fit and
        is created with no data center named (Runpod picks the host)."""
        STATE["no_5090"] = True
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "--community", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        self.assertNotIn("not considered", out, out)
        self.assertIn("Replacement: RTX 5090 (32 GB of VRAM, 0.69 USD per hour, Community Cloud, a host Runpod picks)", out, out)
        self.assertIn("RTX PRO 4500 SE", out, out)
        self.assertEqual([(p["gpu"]["id"], p["cloud"], p.get("dataCenterIds")) for p in STATE["posts"]],
                         [("NVIDIA GeForce RTX 5090", "COMMUNITY", None)], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_local_settings_and_command_line_overrides(self):
        """A models.json of one's own (a participant's question, 9 Oct 2026). settings.local.env replaces
        settings.env key by key and survives `git pull`; `--models-url` and `--set` replace a value for
        one pod; a `--set` without an AINVFX_ key creates nothing."""
        self.run_pod("setup", "-y")
        with open(os.path.join(os.path.dirname(POD_PY), "models.json"), "rb") as f:
            course = f.read()
        STATE["files"].update({"/files/mine/models.json": course, "/files/gist/models.json": course})
        mine = "http://127.0.0.1:{}/files/mine/models.json".format(self.port)
        with open(os.path.join(self.home, "settings.local.env"), "w", encoding="utf-8") as f:
            f.write("# mine\nAINVFX_MODELS_URL={}\nAINVFX_CUSTOM_NODES=https://github.com/kijai/ComfyUI-KJNodes\n".format(mine))
        out, rc = self.run_pod("doctor")
        self.assertIn("settings.local.env", out, out)
        self.assertIn("AINVFX_MODELS_URL", out, out)
        self.assertIn("(settings.local.env)", out, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertIn("models list: {} (your own, not the course's)".format(mine), out, out)
        self.assertIn("AINVFX_CUSTOM_NODES: https://github.com/kijai/ComfyUI-KJNodes (yours)", out, out)
        sent = STATE["posts"][0].get("env") or {}
        self.assertEqual(sent.get("AINVFX_MODELS_URL"), mine)
        self.assertEqual(sent.get("AINVFX_CUSTOM_NODES"), "https://github.com/kijai/ComfyUI-KJNodes")
        self.assertEqual(sent.get("AINVFX_COMFY_TAG"), "v0.39.0", "settings.env still provides the rest")
        self.assertIn("READY", out, out)
        self.run_pod("down", "-y")
        gist = "http://127.0.0.1:{}/files/gist/models.json".format(self.port)
        out, rc = self.run_pod("up", "image", "--name", "second", "--models-url", gist, "--set", "AINVFX_COMFY_TAG=master",
                               "-y", "--wait", "1", timeout=90)
        sent = STATE["posts"][1].get("env") or {}
        self.assertEqual(sent.get("AINVFX_MODELS_URL"), gist, "--models-url wins over settings.local.env")
        self.assertEqual(sent.get("AINVFX_COMFY_TAG"), "master")
        self.assertIn("AINVFX_COMFY_TAG: master (yours)", out, out)
        self.assertIn("READY", out, out)
        self.run_pod("down", "second", "-y", "--no-pull")
        out, rc = self.run_pod("up", "image", "--set", "HF_TOKEN=abc", "-y", "--wait", "1", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("--set takes AINVFX_KEY=value", out, out)
        self.assertEqual(len(STATE["posts"]), 2, "nothing created")

    def test_a_model_file_going_up_shows_its_progress(self):
        """A model file larger than one request goes up in chunks, and `push --to` says how far it is: megabytes sent,
        speed and time left."""
        self.env.update(AINVFX_UPLOAD_CHUNK="1024", AINVFX_UPLOAD_NOTE="0")
        out, rc = self.run_pod("setup", "-y")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        big = os.path.join(self.home, "big.safetensors")
        with open(big, "wb") as f:
            f.write(os.urandom(5000))
        out, rc = self.run_pod("push", "--lora", big)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"MB/s · about .+ left")
        self.assertIn("1 file(s) sent", out)

    def test_hugging_face_addresses_and_model_folders(self):
        """A Hugging Face file page becomes its download address, as does hf://[datasets/]owner/repo[@revision]/path;
        other addresses stay as they are. The token goes to Hugging Face's own site only, never to its storage
        hosts, and a redirect away from it drops the token. Folder names: ComfyUI's own, and the aliases."""
        page = "https://huggingface.co/AInVFX/ainvfx-fluid/blob/main/ltx-2.5/ainvfx-fluid.safetensors"
        file = page.replace("/blob/", "/resolve/")
        self.assertEqual(pod.hf_url(page), file)
        self.assertEqual(pod.hf_url(file), file)
        self.assertEqual(pod.hf_url(file + "?download=true"), file + "?download=true")
        self.assertEqual(pod.hf_url("hf://AInVFX/ainvfx-fluid/ltx-2.5/ainvfx-fluid.safetensors"), file)
        self.assertEqual(pod.hf_url("hf://Lightricks/LTX-2.5@v1.0/loras/a.safetensors"),
                         "https://huggingface.co/Lightricks/LTX-2.5/resolve/v1.0/loras/a.safetensors")
        self.assertEqual(pod.hf_url("hf://datasets/AInVFX/ainvfx-fluid/README.md"),
                         "https://huggingface.co/datasets/AInVFX/ainvfx-fluid/resolve/main/README.md")
        self.assertEqual(pod.hf_url("https://huggingface.co/datasets/AInVFX/ainvfx-fluid/blob/main/clips/a.mp4"),
                         "https://huggingface.co/datasets/AInVFX/ainvfx-fluid/resolve/main/clips/a.mp4")
        for other in ("https://example.org/me/repo/blob/main/x.safetensors", "https://github.com/me/r/blob/main/m.json"):
            self.assertEqual(pod.hf_url(other), other)
        self.assertTrue(pod.is_web("hf://a/b/c.safetensors") and pod.is_web(page))
        self.assertFalse(pod.is_web("hf_lora.safetensors"))
        self.assertTrue(pod.hf_host(file) and pod.hf_host("https://hf.co/a/b/resolve/main/c"))
        for host in ("https://cas-bridge.xethub.hf.co/x?sig=1", "https://cdn-lfs.hf.co/x", "http://127.0.0.1:9/web/"):
            self.assertFalse(pod.hf_host(host), host)
        req = urllib.request.Request(file, headers={"Authorization": "Bearer hf_x"})
        away = pod.HfRedirect().redirect_request(req, None, 302, "Found", {}, "https://cas-bridge.xethub.hf.co/x?sig=1")
        self.assertIsNone(away.get_header("Authorization"))
        stay = pod.HfRedirect().redirect_request(req, None, 307, "Moved", {}, "https://huggingface.co/a/b/resolve/main/c")
        self.assertEqual(stay.get_header("Authorization"), "Bearer hf_x")
        self.assertEqual(pod.FOLDER_ALIASES["lora"], "loras")
        self.assertEqual(pod.FOLDER_ALIASES["unet"], "diffusion_models")
        self.assertTrue(set(pod.FOLDER_ALIASES.values()) <= set(pod.MODEL_FOLDERS))

    def test_own_models_list(self):
        """A pod of 13 Oct 2026 with a Google Drive link: a share link becomes the file's own
        link, the disk follows your list, and a web page stops `up` before anything is created."""
        self.assertEqual(pod.direct_url("https://drive.google.com/file/d/1DUMJh6QWX3P2ZF60qHHcb1DkY5sf4jsh/view?usp=sharing"),
                         "https://drive.google.com/uc?export=download&id=1DUMJh6QWX3P2ZF60qHHcb1DkY5sf4jsh")
        self.assertEqual(pod.direct_url("https://github.com/me/ainvfx-runpod/blob/main/models.json"),
                         "https://raw.githubusercontent.com/me/ainvfx-runpod/main/models.json")
        self.assertEqual(pod.direct_url("https://www.dropbox.com/scl/fi/abc/models.json?rlkey=x&dl=0"),
                         "https://www.dropbox.com/scl/fi/abc/models.json?rlkey=x&dl=1")
        self.assertEqual(pod.direct_url(pod.DEFAULT_MODELS_URL), pod.DEFAULT_MODELS_URL)
        with open(os.path.join(os.path.dirname(POD_PY), "models.json"), encoding="utf-8") as f:
            lst = json.load(f)
        lst["profiles"]["image"] = ["z_image_turbo", "z_image_turbo_text_encoder", "z_image_vae", "z_image_full"]
        STATE["files"].update({"/files/zimage.json": json.dumps(lst).encode(),
                               "/files/page.html": b"<!DOCTYPE html><html><body>Google Drive</body></html>"})
        base = "http://127.0.0.1:{}/files/".format(self.port)
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "--models-url", base + "page.html", "-y", "--wait", "1", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("not the JSON itself", out, out)
        self.assertEqual(len(STATE["posts"]), 0, "nothing created")
        typo = dict(lst, profiles=dict(lst["profiles"], image=["z_image_turbo", "z_image_vea"]))
        STATE["files"]["/files/typo.json"] = json.dumps(typo).encode()
        out, rc = self.run_pod("up", "image", "--models-url", base + "typo.json", "-y", "--wait", "1", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("names files that are not in its files list: z_image_vea", out, out)
        self.assertEqual(len(STATE["posts"]), 0, "nothing created")
        out, rc = self.run_pod("up", "image", "--models-url", base + "zimage.json", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        line, disk = expected_disk_line(["image"], lst)
        self.assertIn(line, out, out)
        self.assertEqual(STATE["posts"][0].get("disk"), disk, out)
        self.assertLess(disk, pod.profile_spec(["image"])["disk"], "the disk follows your list, not the course's")
        self.assertIn("READY", out, out)
        self.run_pod("down", "-y", "--no-pull")

    def test_a_host_under_maintenance_is_terminated_and_the_next_gpu_tried(self):
        """The host of 5 and 7 Oct 2026 (maintenance under way, server being removed), on the first two
        candidates: each pod is terminated at once and `up` goes on to the next GPU that fits."""
        STATE["no_5090"] = True
        STATE["maint_dcs"] = {"US-KS-2"}
        STATE["maint_community"] = True
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "--community", "-y", "--wait", "1", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("REFUSED: its host has maintenance since", out, out)
        self.assertIn("removed from the platform", out, out)
        self.assertEqual(out.count("terminated at once"), 2, out)
        self.assertEqual([(p["gpu"]["id"], p["cloud"], p.get("dataCenterIds")) for p in STATE["posts"]],
                         [("NVIDIA GeForce RTX 5090", "COMMUNITY", None),
                          ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "SECURE", ["US-KS-2"]),
                          ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE", ["CA-MTL-1"])], out)
        self.assertEqual([STATE["pods"][p]["deleted"] for p in ("fakepod1", "fakepod2", "fakepod3")], [True, True, False], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_up_with_a_combined_profile(self):
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image+3d", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        line, disk = expected_disk_line(["image", "3d"])
        self.assertIn(line, out, out)
        self.assertEqual(STATE["posts"][0].get("disk"), disk, out)
        self.assertEqual((STATE["posts"][0].get("env") or {}).get("AINVFX_PROFILE"), "image+3d", out)
        self.assertEqual(STATE["posts"][0]["gpu"]["id"], "NVIDIA GeForce RTX 5090", out)
        self.assertIn("READY", out, out)
        out, rc = self.run_pod("down", "image+3d", "-y", "--no-pull")
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("up", "nope+3d", "-y", "--wait", "1", timeout=30)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("unknown profile(s): nope", out, out)

    def test_money_lines(self):
        """The price in the question, the credit and the hours it buys before it, then
        what the pod cost, the other pods still running with their price, and the credit left after down."""
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "--wait", "1", input="n\n", timeout=60)
        self.assertIn("Your Runpod credit: 212.40 USD, about 178 hours of RTX 5090 at 1.19 USD per hour.", out, out)
        self.assertIn("Create a RTX 5090 at 1.19 USD per hour, with a {} GB disk, billed from creation? [Y/n, or a number from the list]".format(
            pod.profile_spec(["image"])["disk"]), out, out)
        self.assertEqual(len(STATE["posts"]), 0, "answered n: nothing created")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertIn("READY", out, out)
        Handler.new_pod("ainvfx-video-other", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "US-NC-2")
        out, rc = self.run_pod("up", "image", "--name", "second", "--wait", "1", input="n\n", timeout=60)
        self.assertIn("your account already spends 3.68 USD per hour.", out, out)
        out, rc = self.run_pod("down", "image", "-y", "--no-pull")
        self.assertRegex(out, r"Terminated: ainvfx-image-\S+\. It ran [^.]+ at 1\.19 USD per hour: about \d+\.\d\d USD spent\.")
        self.assertIn("Attention: 1 other pod(s) still running, 2.49 USD per hour in total:", out, out)
        self.assertIn("- ainvfx-video-other (", out, out)
        self.assertIn("Credit left on Runpod: 212.40 USD (the last minutes may still be deducted).", out, out)
        STATE["balance"] = 2.0
        out, rc = self.run_pod("up", "image", "--wait", "1", input="n\n", timeout=60)
        self.assertIn("That is under 3 hours", out, out)

    def test_up_and_down_work_without_graphql(self):
        """GraphQL gone, as Runpod plans for integrators in early 2027 (REST v2 has no host maintenance window and
        no credit): `up` creates the pod, says the host check was skipped, prints no credit line and reaches
        READY; `status` and `down` still work."""
        STATE["graphql_down"] = True
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertEqual(rc, 0, out)
        self.assertIn("host check skipped: the GraphQL API did not answer", out, out)
        self.assertNotIn("Your Runpod credit", out, out)
        self.assertIn("READY", out, out)
        out, rc = self.run_pod("status")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("credit left", out.lower(), out)
        out, rc = self.run_pod("down", "-y", "--no-pull")
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"Terminated: ainvfx-image-\S+\.")
        self.assertNotIn("credit left", out.lower(), out)
        self.assertNotIn("Traceback", out, out)

    def test_every_data_center_with_stock_is_tried(self):
        """Ten pods created in the same minutes: the first seven data centers listed for the RTX PRO 6000
        are full by the time this one asks, the eighth has a GPU. An earlier version stopped after six."""
        dcs = ["CA-MTL-1", "CA-MTL-3", "US-CA-2", "US-GA-1", "US-IL-1", "US-NC-2", "US-TX-3", "EUR-IS-1"]
        STATE["pro6000_dcs"] = tuple((d, "LOW") for d in dcs)
        STATE["full_dcs"] = set(dcs[:7])
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        self.assertEqual([p.get("dataCenterIds") for p in STATE["posts"]], [[d] for d in dcs], out)
        self.assertIn("created on SECURE EUR-IS-1", out, out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_gpu_named_on_the_command_line(self):
        """--gpu takes the short name from the list, in any case; with no stock for it, nothing is created and
        the GPUs in stock are listed with the command; a name that matches several GPU types is refused."""
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "--gpu", "rtx pro 4500 se", "-y", "--wait", "1", timeout=90)
        self.assertEqual((STATE["posts"][0]["gpu"]["id"], STATE["posts"][0]["dataCenterIds"]),
                         ("NVIDIA RTX PRO 4500 Blackwell Server Edition", ["US-KS-2"]), out)
        self.assertIn("READY", out, out)
        self.run_pod("down", "-y")
        STATE["no_5090"] = True
        out, rc = self.run_pod("up", "image", "--gpu", "RTX 5090", "-y", "--wait", "1", timeout=60)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("No RTX 5090 in stock right now on Secure Cloud", out, out)
        self.assertIn('python pod.py up image --gpu "RTX PRO 4500 SE"', out, out)
        self.assertNotIn("B300 MIG", out, out)
        self.assertEqual(len(STATE["posts"]), 1, "nothing created when the GPU named has no stock")
        out, rc = self.run_pod("up", "image", "--gpu", "RTX PRO", "-y")
        self.assertIn("matches several GPU types", out, out)
        self.assertEqual(len(STATE["posts"]), 1, out)
        out, rc = self.run_pod("up", "image", "--gpu", "B300 MIG 34GB", "-y", "--wait", "1", timeout=90)
        self.assertEqual((STATE["posts"][1]["gpu"]["id"], STATE["posts"][1]["dataCenterIds"]),
                         ("NVIDIA B300 SXM6 AC MIG 1g.34gb", ["US-WA-2"]), "a 1g slice named with --gpu is still created")
        self.assertIn("READY", out, out)
        self.run_pod("down", "-y")

    def test_a_pod_missing_here_is_found_by_its_short_name(self):
        """`down test10` when this machine lost the record of `up image --name test10` (7 Oct 2026), and
        `down image` for a pod of the default tag: both find the pod in the account and terminate it."""
        self.run_pod("setup", "-y")
        Handler.new_pod("ainvfx-image-test10", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        Handler.new_pod("ainvfx-image-1007-1250", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        out, rc = self.run_pod("down", "test10", "-y", "--no-pull")
        self.assertIn("attached to ainvfx-image-test10", out, out)
        self.assertTrue(STATE["pods"]["fakepod1"]["deleted"], out)
        self.assertEqual(rc, 0, out)
        out, rc = self.run_pod("down", "image", "-y", "--no-pull")
        self.assertIn("attached to ainvfx-image-1007-1250", out, out)
        self.assertTrue(STATE["pods"]["fakepod2"]["deleted"], out)
        self.assertEqual(rc, 0, out)

    def recorded(self, pods, replace=False):
        """Write pod records into this test's configuration, as `up` or an attach would (replace: only these)."""
        path = os.path.join(self.home, ".ainvfx-runpod", "config.json")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["pods"] = {} if replace else cfg.get("pods") or {}
        cfg["pods"].update(pods)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        return path

    def test_records_of_terminated_pods_are_forgotten(self):
        """Seven records, one pod alive (the others terminated from the console or
        elsewhere). A command without a name forgets the gone ones and takes the live one."""
        self.run_pod("setup", "-y")
        live = Handler.new_pod("ainvfx-image-3d-video-1021-2016", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "CA-MTL-3")
        path = self.recorded({
            "image-3d-video": {"id": live["id"], "name": live["name"], "profile": "image-3d-video", "created": ""},
            "image": {"id": "gone1", "name": "ainvfx-image-video-1019-2157", "profile": "image", "created": ""},
            "MySecondPod": {"id": "gone2", "name": "ainvfx-image-MySecondPod", "profile": "image", "created": ""}})
        out, rc = self.run_pod("status")
        self.assertIn("forgot 2 pod(s) no longer on Runpod", out, out)
        self.assertNotIn("several pods recorded", out, out)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(sorted(json.load(f)["pods"]), ["image-3d-video"])

    def test_list_forgets_records_of_terminated_pods(self):
        self.run_pod("setup", "-y")
        live = Handler.new_pod("ainvfx-image-1021-0900", "NVIDIA GeForce RTX 5090", "CA-MTL-1")
        path = self.recorded({"image": {"id": live["id"], "name": live["name"], "profile": "image", "created": ""},
                              "CST_B200_01": {"id": "gone3", "name": "ainvfx-image-video-CST_B200_01",
                                              "profile": "image-video", "created": ""}})
        out, rc = self.run_pod("list")
        self.assertEqual(rc, 0, out)
        self.assertIn("here: `image`", out, out)
        self.assertIn("Forgot 1 record(s) of pods no longer on Runpod: ainvfx-image-video-CST_B200_01.", out, out)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(sorted(json.load(f)["pods"]), ["image"])

    def test_two_live_pods_still_ask_for_a_name(self):
        self.run_pod("setup", "-y")
        a = Handler.new_pod("ainvfx-image-1021-0900", "NVIDIA GeForce RTX 5090", "CA-MTL-1")
        b = Handler.new_pod("ainvfx-video-1021-0910", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "CA-MTL-3")
        self.recorded({"image": {"id": a["id"], "name": a["name"], "profile": "image", "created": ""},
                       "video": {"id": b["id"], "name": b["name"], "profile": "video", "created": ""},
                       "old": {"id": "gone4", "name": "ainvfx-image-old", "profile": "image", "created": ""}})
        out, rc = self.run_pod("status")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("forgot 1 pod(s) no longer on Runpod: ainvfx-image-old", out, out)
        self.assertIn("several pods recorded, name one: image (ainvfx-image-1021-0900)  video (ainvfx-video-1021-0910)", out, out)

    def test_a_pod_is_recorded_once(self):
        """One record per pod (24 Oct 2026: a second record of one pod made `pull` ask which one). A pod attached by
        its id is recorded under its full name; naming it later by its profile uses that record, never a second
        one. A double record written by 1.1.0 is merged when the file is read. A wrong path stops `push` first."""
        self.run_pod("setup", "-y")
        live = Handler.new_pod("ainvfx-image-1024-1135", "NVIDIA GeForce RTX 5090", "CA-MTL-1")
        live["t0"] -= 60                                       # booted: its ComfyUI answers
        img = os.path.join(self.home, "overlay.png")
        with open(img, "wb") as f:
            f.write(b"\x89PNG test")
        out, rc = self.run_pod("push", "image", os.path.join(self.home, "missing.png"))
        self.assertIn("file not found", out, out)
        self.assertNotIn("attached", out, "a wrong path stops the command before any pod lookup")
        out, rc = self.run_pod("status", live["id"])
        self.assertIn("attached to ainvfx-image-1024-1135 (fakepod1) as `ainvfx-image-1024-1135`", out, out)
        out, rc = self.run_pod("push", "image", img)
        self.assertEqual(rc, 0, out)
        self.assertIn("using ainvfx-image-1024-1135 (fakepod1), recorded here as `ainvfx-image-1024-1135`", out, out)
        path = self.recorded({})
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)["pods"]["ainvfx-image-1024-1135"]
        self.recorded({"image": dict(rec)})                    # the double record 1.1.0 wrote
        out, rc = self.run_pod("pull")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("several pods recorded", out, out)
        out, rc = self.run_pod("list")
        self.assertIn("here: `ainvfx-image-1024-1135`", out, out)
        out, rc = self.run_pod("down", "-y", "--no-pull")
        self.assertEqual(rc, 0, out)
        self.assertTrue(live["deleted"], out)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["pods"], {}, "no record left behind")

    def test_a_name_matches_exactly_and_a_gone_pod_is_forgotten(self):
        """24 Oct 2026, on 1.1.1: `ssh image` stopped on HTTP 404, from the record of a pod terminated earlier; once
        that record was forgotten, `image` reached the pod of `up image+3d+video` by a partial match. Records of
        gone pods are forgotten before any lookup, and a name matches its own pod only, here or in the account."""
        self.run_pod("setup", "-y")
        combo = Handler.new_pod("ainvfx-image-3d-video-1024-1400", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "CA-MTL-3")
        self.recorded({"image": {"id": "gone5", "name": "ainvfx-image-3d-video-1024-1135", "profile": "image", "created": ""},
                       "image-3d-video": {"id": combo["id"], "name": combo["name"], "profile": "image+3d+video", "created": ""}})
        out, rc = self.run_pod("status", "image")
        self.assertNotEqual(rc, 0, out)
        self.assertNotIn("HTTP 404", out, out)
        self.assertIn("forgot 1 pod(s) no longer on Runpod: ainvfx-image-3d-video-1024-1135", out, out)
        self.assertIn("no pod 'image' recorded here or in your account", out, out)
        out, rc = self.run_pod("status", "image")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("no pod 'image' recorded here or in your account", out, "never the pod of image+3d+video")
        out, rc = self.run_pod("status", "image+3d+video")
        self.assertIn("`image-3d-video` · ainvfx-image-3d-video-1024-1400", out, out)
        solo = Handler.new_pod("ainvfx-image-1024-1500", "NVIDIA GeForce RTX 5090", "CA-MTL-1")
        named = Handler.new_pod("ainvfx-image-3d-jar", "NVIDIA GeForce RTX 5090", "CA-MTL-1")
        self.recorded({}, replace=True)                        # another machine: nothing recorded
        for ref, want, tag in (("image", solo, "image"), ("image+3d+video", combo, "image-3d-video"), ("jar", named, "jar")):
            out, rc = self.run_pod("status", ref)
            self.assertIn("attached to {} ({}) as `{}`".format(want["name"], want["id"], tag), out, out)
        out, rc = self.run_pod("status", "image-3d")
        self.assertIn("no pod 'image-3d' recorded here or in your account", out, "`jar` is not the default image+3d pod")

    def test_up_stops_on_a_failed_line(self):
        """bootstrap.sh 5.4 prints FAILED when the pod cannot work (here PyTorch out of reach on every route):
        `up` must stop on that line, say what to do, and exit non-zero, instead of waiting for READY."""
        STATE["boot"] = BOOT_FAILED
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "image", "-y", "--wait", "1", timeout=90)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("[AINVFX] FAILED: PYTORCH COULD NOT BE DOWNLOADED", out, out)
        self.assertIn("Terminate it and create another", out, out)
        self.assertNotIn("Still working", out, "`up` must stop on FAILED, not on its deadline")
        self.assertNotIn("[AINVFX] READY", out, out)
        self.assertNotEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_several_gpus_named(self):
        """`--gpu B200 --gpu B300` tries those two only, in the order given. With neither in stock, nothing
        is created; with the B300 alone in stock, the B300 is. One --gpu holding two names is refused with a hint."""
        STATE["schedule"] = {"NVIDIA B300 SXM6 AC": [(0, ())]}
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--gpu", "B200", "--gpu", "b300", "-y", "--wait", "1", timeout=60)
        self.assertNotIn("Traceback", out, out)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("B200: availability NONE on Secure Cloud", out, out)
        self.assertIn("B300: availability NONE on Secure Cloud", out, out)
        self.assertIn("price per hour: 7.99 USD Secure, 5.98 USD Community", out, out)
        self.assertIn("No B200 or B300 in stock right now on Secure Cloud.", out, out)
        self.assertIn('To take one:  python pod.py up video --gpu "RTX PRO 6000"', out, out)
        self.assertIn("ERROR: nothing created.", out, out)
        self.assertEqual(STATE["posts"], [], out)
        STATE["schedule"] = {}
        out, rc = self.run_pod("up", "video", "--gpu", "B200", "--gpu", "B300", "-y", "--wait", "1", timeout=90)
        self.assertEqual([(p["gpu"]["id"], p.get("dataCenterIds")) for p in STATE["posts"]],
                         [("NVIDIA B300 SXM6 AC", ["EU-NL-1"])], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")
        out, rc = self.run_pod("up", "video", "--gpu", "B200 B300", "-y")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("For several GPUs, repeat --gpu: --gpu B200 --gpu B300.", out, out)
        self.assertEqual(len(STATE["posts"]), 1, out)

    def test_retry_waits_until_a_named_gpu_is_free(self):
        """19 Oct 2026: no B200 and no B300 on Secure Cloud. `up --gpu B200 --gpu B300 --retry` asks once, before
        the wait, then reads the catalog again until the B200 comes into stock (at the fourth read here), and
        creates it there: one pod, then the usual follow until READY."""
        STATE["schedule"] = {"NVIDIA B300 SXM6 AC": [(0, ())], "NVIDIA B200": [(4, ("US-TX-3",))]}
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--gpu", "B200", "--gpu", "B300", "--retry", "--wait", "1",
                               input="y\n", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertNotIn("ERROR", out, out)
        self.assertIn("No B200 or B300 in stock right now on Secure Cloud.", out, out)
        self.assertIn("Your Runpod credit: 212.40 USD, about 26 hours at 7.99 USD per hour, the highest price this "
                      "wait accepts.", out, out)
        self.assertRegex(out, r"Wait, then create the first B200 or B300 free \(up to 7\.99 USD per hour, a \d+ GB disk, "
                              r"billed from creation\)\? \[Y/n, or a number from the list\]")
        self.assertEqual(out.count("[Y/n"), 1, "one question, before the wait")
        self.assertIn("Waiting on Secure Cloud for B200 or B300. Every 1 s, `up` reads the catalog and creates the "
                      "first one free.", out, out)
        self.assertIn("still waiting: 1 read in under a minute, none free", out, out)
        self.assertIn("B200 free on Secure Cloud (US-TX-3): creating it", out, out)
        self.assertIn("The wait took under a minute (3 reads).", out, out)
        self.assertEqual([(p["gpu"]["id"], p.get("dataCenterIds")) for p in STATE["posts"]],
                         [("NVIDIA B200", ["US-TX-3"])], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_retry_goes_on_when_the_machine_is_taken_in_the_meantime(self):
        """A B200 shows in the catalog, but its machine is gone by the time `up` asks for it (the 400 of
        19 Oct 2026: There are no longer any instances available): the wait goes on, and the next free
        machine is created. One pod, never more."""
        STATE["schedule"] = {"NVIDIA B200": [(3, ("US-GA-1",)), (5, ("US-TX-3",))]}
        STATE["full_dcs"] = {"US-GA-1"}
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--gpu", "B200", "--retry", "-y", "--wait", "1", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertNotIn("[Y/n]", out, "-y: no question at all")
        self.assertIn("SECURE US-GA-1: no machine (400", out, out)
        self.assertIn("taken in the meantime: still waiting", out, out)
        self.assertEqual([p.get("dataCenterIds") for p in STATE["posts"]], [["US-GA-1"], ["US-GA-1"], ["US-TX-3"]], out)
        self.assertEqual([p["deleted"] for p in STATE["pods"].values()], [False], "one pod, never more")
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_retry_without_gpu_keeps_the_price_ceiling(self):
        """`up video --retry` with no RTX PRO 6000 free and a B300 in stock at 7.89 USD per hour: the B300 is
        never created, since `up` takes nothing above its ceiling (the catalog's 2.49 USD) on its own. The RTX PRO 6000 is, once it
        comes back (the third read here)."""
        STATE["schedule"] = {"NVIDIA RTX PRO 6000 Blackwell Server Edition": [(3, ("US-NC-2",))]}
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--retry", "-y", "--wait", "1", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn('To take one above 2.49 USD per hour:  python pod.py up video --gpu "B300"', out, out)
        self.assertIn("Waiting on Secure Cloud for RTX PRO 6000, or any GPU that fits the video profile at up to "
                      "2.49 USD per hour.", out, out)
        self.assertIn("RTX PRO 6000 free on Secure Cloud (US-NC-2): creating it", out, out)
        self.assertEqual([p["gpu"]["id"] for p in STATE["posts"]], ["NVIDIA RTX PRO 6000 Blackwell Server Edition"], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_retry_after_a_failed_first_attempt_asks_no_second_question(self):
        """The RTX PRO 6000 is in stock at the first read, but each machine is taken before `up` asks for it.
        With --retry, the one question is the usual one, with a line on what --retry will do; the wait that
        follows creates the pod without asking again."""
        full = ("US-NC-2", "CA-MTL-1", "EU-CZ-1")
        STATE["schedule"] = {"NVIDIA RTX PRO 6000 Blackwell Server Edition": [(0, full), (3, ("US-TX-3",))]}
        STATE["full_dcs"] = set(full)
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--retry", "--wait", "1", input="y\n", timeout=120)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("With --retry: if none can be created now, `up` reads the catalog every 1 s and creates the first "
                      "one free, at up to 2.49 USD per hour, without asking again.", out, out)
        self.assertIn("Create a RTX PRO 6000 at 2.49 USD per hour", out, out)
        self.assertEqual(out.count("[Y/n"), 1, out)
        self.assertIn("None could be created now: waiting, as --retry asks.", out, out)
        self.assertEqual(len(STATE["posts"]), 7, "three full data centers twice, then US-TX-3")
        self.assertEqual(STATE["posts"][-1].get("dataCenterIds"), ["US-TX-3"], out)
        self.assertEqual([p["deleted"] for p in STATE["pods"].values()], [False], out)
        self.assertIn("READY", out, out)
        self.assertEqual(rc, 0, out)
        self.run_pod("down", "-y")

    def test_retry_asks_once_and_no_means_nothing(self):
        STATE["schedule"] = {"NVIDIA B300 SXM6 AC": [(0, ())]}
        self.run_pod("setup", "-y")
        out, rc = self.run_pod("up", "video", "--gpu", "B200", "--retry", input="n\n", timeout=60)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("Wait, then create the first B200 free (up to 7.99 USD per hour", out, out)
        self.assertIn("Nothing created.", out, out)
        self.assertNotIn("Waiting on", out, out)
        self.assertEqual(STATE["posts"], [], out)
        self.assertEqual(rc, 0, out)

    def test_retry_stops_when_another_up_takes_the_name(self):
        """A wait can last hours. When another `up` creates a pod under the same name in the meantime (here
        `up video --gpu "RTX PRO 6000"` in a second terminal), the wait stops when its GPU comes into stock,
        instead of creating a second pod that would bill unnoticed."""
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        waiting = subprocess.Popen([sys.executable, POD_PY, "up", "video", "--gpu", "B200", "--retry", "-y", "--wait", "1"],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   env=self.env)
        deadline = time.time() + 60
        while STATE["catalog_reads"] < 2 and time.time() < deadline:
            time.sleep(0.1)
        out, rc = self.run_pod("up", "video", "--gpu", "RTX PRO 6000", "-y", "--wait", "1", timeout=90)
        self.assertIn("READY", out, out)
        STATE["schedule"] = {"NVIDIA B200": [(0, ("US-TX-3",))]}
        out, _ = waiting.communicate(timeout=60)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("a pod was recorded as `video` while this wait ran", out, out)
        self.assertNotEqual(waiting.returncode, 0, out)
        self.assertEqual([p["gpu"]["id"] for p in STATE["posts"]], ["NVIDIA RTX PRO 6000 Blackwell Server Edition"], out)
        self.run_pod("down", "-y")

    @unittest.skipIf(os.name == "nt", "Ctrl+C reaches the process as SIGINT on Linux and macOS only")
    def test_retry_stops_on_ctrl_c(self):
        """Ctrl+C during the wait: a message, exit code 130, no pod."""
        self.env.update(AINVFX_RETRY_EVERY="1", AINVFX_RETRY_NOTE="0")
        self.run_pod("setup", "-y")
        proc = subprocess.Popen([sys.executable, POD_PY, "up", "video", "--gpu", "B200", "--retry", "-y"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env=self.env)
        deadline = time.time() + 60
        while STATE["catalog_reads"] < 3 and time.time() < deadline:
            time.sleep(0.1)
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=30)
        self.assertNotIn("Traceback", out, out)
        self.assertIn("Stopped waiting after", out, out)
        self.assertIn("this wait created no pod.", out, out)
        self.assertEqual(proc.returncode, 130, out)
        self.assertEqual(STATE["posts"], [], out)

    def tunnel_env(self, seconds, code=0):
        """A stand-in ssh first on PATH: it records its arguments and, for -L, serves ComfyUI's /system_stats on the
        local port for `seconds`, as a tunnel to a pod would, then ends with `code`. A free port for the tunnel."""
        bindir = os.path.join(self.home, "bin")
        os.makedirs(bindir, exist_ok=True)
        for name, body in (("ssh", FAKE_SSH), ("ssh-keygen", "import sys\nsys.exit(0)\n")):   # setup looks for both
            with open(os.path.join(bindir, name), "w", encoding="utf-8") as f:
                f.write("#!" + sys.executable + "\n" + body)
            os.chmod(os.path.join(bindir, name), 0o755)
        self.env.update(PATH=bindir + os.pathsep + os.environ.get("PATH", ""), AINVFX_TUNNEL_WAIT="10",
                        FAKE_SSH_LOG=os.path.join(self.home, "ssh.log"), FAKE_SSH_SECONDS=str(seconds),
                        FAKE_SSH_CODE=str(code))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def ssh_calls(self):
        path = os.path.join(self.home, "ssh.log")
        if not os.path.exists(path):
            return []
        return [json.loads(l) for l in read_text(path).splitlines()]

    def test_tunnel_forwards_comfyui_to_this_computer_until_ctrl_c(self):
        """`tunnel` opens ssh -N -L <port>:127.0.0.1:8188 to the pod's public SSH port, with the key setup
        registered, waits until ComfyUI answers through it, and says at which address. Ctrl+C closes the tunnel
        (ssh ends) and leaves the pod running."""
        os.makedirs(os.path.join(self.home, ".ssh"))
        for name, text in (("id_ed25519", "a private key\n"), ("id_ed25519.pub", "ssh-ed25519 AAAAC3Nza1test tests\n")):
            with open(os.path.join(self.home, ".ssh", name), "w", encoding="utf-8") as f:
                f.write(text)
        port = self.tunnel_env(seconds=60)
        out, rc = self.run_pod("setup", "-y")
        self.assertIn("public key registered", out, out)
        Handler.new_pod("ainvfx-image-agent", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        proc = subprocess.Popen([sys.executable, POD_PY, "tunnel", "fakepod1", "--port", str(port)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env=self.env)
        out, deadline = "", time.time() + 30
        while "answers at" not in out and time.time() < deadline:
            out += proc.stdout.readline()
        self.assertIn("ComfyUI answers at http://127.0.0.1:{} on this computer until Ctrl+C".format(port), out, out)
        (call,) = self.ssh_calls()
        self.assertEqual(call[:3], ["-N", "-L", "{}:127.0.0.1:8188".format(port)], call)
        self.assertEqual(call[call.index("-p") + 1], "32554", call)
        self.assertEqual(call[-1], "root@81.27.69.177", call)
        self.assertIn("ExitOnForwardFailure=yes", call, "a port already taken must end ssh, never leave it running")
        self.assertEqual(call[call.index("-i") + 1], os.path.join(self.home, ".ssh", "id_ed25519"), call)
        proc.send_signal(signal.SIGINT)
        rest, _ = proc.communicate(timeout=30)
        self.assertIn("Tunnel closed. The pod keeps running", rest, out + rest)
        self.assertEqual(proc.returncode, 0, out + rest)
        self.assertFalse(STATE["pods"]["fakepod1"]["deleted"], "Ctrl+C never terminates the pod")
        with self.assertRaises(OSError, msg="the stand-in ssh ended with the tunnel"):
            socket.create_connection(("127.0.0.1", port), timeout=2).close()

    def test_tunnel_refuses_a_port_already_used_here(self):
        """Your own ComfyUI on 8188: `tunnel` names the port and the command with another one, and starts no ssh."""
        self.run_pod("setup", "-y")
        Handler.new_pod("ainvfx-image-agent", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        port = self.tunnel_env(seconds=5)
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", port))
            busy.listen(1)
            out, rc = self.run_pod("tunnel", "fakepod1", "--port", str(port))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("port {} is already used on this computer".format(port), out, out)
        self.assertIn("python pod.py tunnel fakepod1 --port {}".format(port + 2), out, out)
        self.assertEqual(self.ssh_calls(), [], out)

    def test_tunnel_explains_a_pod_without_a_public_ssh_port(self):
        """Runpod's SSH proxy is a shell only: a pod that has nothing else gets a sentence, not an ssh that fails."""
        self.run_pod("setup", "-y")
        pod = Handler.new_pod("ainvfx-image-agent", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        pod["ssh"] = {"proxy": {"host": "ssh.runpod.io", "port": 22, "username": "fakepod1-64412a84"}}
        port = self.tunnel_env(seconds=5)
        out, rc = self.run_pod("tunnel", "fakepod1", "--port", str(port))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("this pod has no public SSH port", out, out)
        self.assertEqual(self.ssh_calls(), [], out)

    def test_tunnel_reports_an_ssh_that_ends_at_once(self):
        """A key the pod refuses: ssh ends at once with 255. `tunnel` says so, with what to do, and fails."""
        self.run_pod("setup", "-y")
        Handler.new_pod("ainvfx-image-agent", "NVIDIA GeForce RTX 5090", "EU-CZ-1")
        port = self.tunnel_env(seconds=0, code=255)
        out, rc = self.run_pod("tunnel", "fakepod1", "--port", str(port))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("the tunnel closed (ssh ended with code 255)", out, out)
        self.assertNotIn("answers at", out, out)
        self.assertNotIn("Traceback", out, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
