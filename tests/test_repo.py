#!/usr/bin/env python3
"""Tests that the repository's files agree with each other. Standard library only, Python 3.8 or newer, no network.

    python -m unittest discover -s tests      # from the repository root

A value written in two files drifts when only one of them changes: a default in settings.env and in bootstrap.sh, a
size in models.json and in README.md, a model file in models.json and in the self-test, the share-link rule in pod.py
and in bootstrap.sh, the record of a training run in train.py and in pod.py. Each test names one such pair, so a change that forgets the other file fails here, before any pod
is created.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pod  # noqa: E402  (the module under test; importing it has no side effect)


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


MODELS = json.loads(read("models.json"))
NODES = json.loads(read("custom_nodes.json"))
BOOTSTRAP = read("bootstrap.sh")
README = read("README.md")
FIX = ": run python3 tests/readme_profiles.py, then commit README.md with models.json"
SETTINGS = dict(re.findall(r"^(AINVFX_\w+)=(.*)$", read("settings.env"), re.M))   # every key, empty ones included


def table(heading):
    """The rows of the first table under a README heading, as lists of cells (backticks kept), header row left out."""
    rows = []
    for line in README.split("\n## " + heading + "\n", 1)[1].splitlines():
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            break
    return rows[2:]


def keys_of(profiles):
    """The files a set of profiles downloads at start, each once, @ includes followed as bootstrap.sh follows them."""
    out = []

    def walk(name, seen=()):
        for item in MODELS["profiles"].get(name, []):   # train: the trainers, no file at start
            if item.startswith("@"):
                if item[1:] not in seen:
                    walk(item[1:], seen + (name,))
            elif item not in out:
                out.append(item)
    for p in profiles:
        walk(p)
    return out


def gb(keys):
    return sum(MODELS["files"][k]["gb"] for k in keys)


class Repo(unittest.TestCase):
    def test_the_models_list_is_whole(self):
        """Every entry names a file, every file is used, and every file gives its repo, path, folder and size."""
        files = MODELS["files"]
        for name, items in MODELS["profiles"].items():
            for item in items:
                self.assertIn(item[1:] if item.startswith("@") else item,
                              MODELS["profiles"] if item.startswith("@") else files, "profile " + name)
        for family, roles in MODELS["training"].items():
            for role, key in roles.items():
                self.assertIn(key, files, "training family {} ({})".format(family, role))
        used = set(keys_of(MODELS["profiles"])) | {k for roles in MODELS["training"].values() for k in roles.values()}
        self.assertEqual(sorted(set(files) - used), [], "files that no profile and no training family uses")
        for key, f in files.items():
            self.assertTrue(f.get("repo") and f.get("path") and f.get("dir"), key)
            self.assertGreater(f.get("gb") or 0, 0, key)
            self.assertIsInstance(f.get("gated", False), bool, key)

    def test_pod_py_knows_every_profile(self):
        """The course's profiles: those of models.json, and train, the trainers, which no list names."""
        self.assertNotIn("train", MODELS["profiles"])
        self.assertEqual(sorted(pod.PROFILES), sorted(pod.profile_names(MODELS)))
        self.assertEqual(sorted(pod.PROFILE_ORDER), sorted(pod.profile_names(MODELS)))

    def test_not_in_all_names_profiles_of_the_list(self):
        """The profiles that `all` leaves out exist, and `all` on the course's list leaves them out."""
        out = MODELS.get("not_in_all") or []
        self.assertTrue(all(p in MODELS["profiles"] for p in out), out)
        every = pod.parse_profiles("all", pod.profile_names(MODELS), out)
        self.assertFalse(set(out) & set(every))

    def test_custom_nodes_name_profiles_and_git_urls(self):
        """custom_nodes.json lists, under a profile's name, git URLs that bootstrap.sh clones: each once, never a
        profile the course does not have."""
        for name, urls in NODES.items():
            if name.startswith("_"):
                continue
            self.assertIn(name, pod.profile_names(MODELS), "custom_nodes.json names an unknown profile")
            self.assertIsInstance(urls, list, name)
            self.assertEqual(len(urls), len(set(urls)), name + ": a custom node listed twice")
            for url in urls:
                self.assertRegex(url, r"^https://\S+$", name)

    def test_bootstrap_sh_installs_the_custom_nodes_pod_py_announces(self):
        """`up` prints the profile's custom nodes before it creates the pod; bootstrap.sh installs them on the pod.
        Both read custom_nodes.json the same way: by profile name, `all` for every profile, each URL once."""
        block = BOOTSTRAP.split("PROFILE_NODES=$(python - ", 1)[1].split("<<'PY' 2>/dev/null\n", 1)[1].split("\nPY\n", 1)[0]
        lists = {"_about": "x", "video": ["https://e.x/a", "https://e.x/b"], "texture": ["https://e.x/b", "https://e.x/c"]}
        names = ["image", "video", "texture"]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(lists, f)
        try:
            for label in ("image", "video", "video+texture", "all"):
                out = subprocess.run([sys.executable, "-c", block, f.name, label], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
                once = [u for i, u in enumerate(out) if u not in out[:i]]   # bootstrap.sh then keeps each URL once
                announced = pod.profile_nodes(pod.parse_profiles(label, names), pod.read_nodes(pod.Path(f.name).as_uri()))
                self.assertEqual(once, announced, label)
        finally:
            os.unlink(f.name)

    def test_the_readme_profile_table_matches_models_json(self):
        """README.md's Profiles table gives the sizes and the disk that `up` computes from models.json."""
        rows = table("Profiles")
        self.assertTrue(rows)
        for cells in rows:
            label = cells[0].strip("`")
            profiles = pod.parse_profiles(label, None, MODELS.get("not_in_all") or ())
            spec, keys = pod.profile_spec(profiles, MODELS), keys_of(profiles)
            start = round(gb(keys))
            self.assertIn("{} GB".format(start) if start else "none at start", cells[-2], label + FIX)
            if "train" in profiles:
                per_run = round(max(gb(set(fam.values()) - set(keys)) for fam in MODELS["training"].values()))
                self.assertIn("up to {} GB per run".format(per_run), cells[-2], label + FIX)
            self.assertEqual(cells[-1], "{} GB".format(spec["disk"]), label + FIX)
            self.assertIn("5090" if "5090" in spec["gpu"] else "PRO 6000", cells[2], label)

    def test_settings_env_and_bootstrap_sh_have_the_same_defaults(self):
        """bootstrap.sh's own defaults serve a pod deployed without the variables: they are settings.env's values."""
        self.assertEqual(sorted(set(re.findall(r"\$\{(AINVFX_\w+)", BOOTSTRAP))), sorted(SETTINGS),
                         "the AINVFX_ variables that bootstrap.sh reads are those of settings.env")
        for key, default in re.findall(r"\$\{(AINVFX_\w+):-([^}$]*)\}", BOOTSTRAP):
            if SETTINGS[key]:
                self.assertEqual(default, SETTINGS[key], key)

    def test_bootstrap_sh_states_the_release_of_pod_py(self):
        """bootstrap.sh logs the release it belongs to: pod.py's VERSION. Both default to the branch latest."""
        self.assertEqual(re.search(r'^TOOLKIT_VERSION="([^"]+)"', BOOTSTRAP, re.M).group(1), pod.VERSION)
        self.assertIn("${AINVFX_REPO_RAW:-" + pod.REPO_RAW + "}", BOOTSTRAP)

    def test_the_readme_lists_every_setting_with_its_default(self):
        rows = {cells[0].strip("`"): cells[1] for cells in table("Your own settings")}
        self.assertEqual(sorted(rows), sorted(SETTINGS))
        for key, value in SETTINGS.items():
            if value:
                self.assertEqual(rows[key], "`{}`".format(value), key)

    def test_the_self_test_files_are_in_the_image_profile(self):
        """The test image loads three files by name: a file renamed in models.json would skip it on every pod."""
        names = re.search(r'^SELFTEST_FILES="([^"]+)"', BOOTSTRAP, re.M).group(1).split()
        image = {"{}/{}".format(MODELS["files"][k]["dir"], os.path.basename(MODELS["files"][k]["path"]))
                 for k in keys_of(["image"])}
        for name in names:
            self.assertIn(name, image)


    @unittest.skipUnless(shutil.which("sed"), "needs sed, as on the pod")
    def test_pod_py_reads_a_run_as_train_py_records_it(self):
        """`down --when-done` reads from outside the pod the record train.py keeps of its run: the same file, the same
        states of a run in progress, and several marks of life missed before a run counts as dead."""
        train = read("train.py")
        self.assertIn('RUNS = COMFY / "output" / "train"', train)
        self.assertIn('JOB = RUNS / ".job.json"', train)
        self.assertEqual(pod.RUN_VIEW, "/view?filename=.job.json&subfolder=train&type=output")
        active = re.search(r"^ACTIVE = \((.*)\)", train, re.M).group(1)
        self.assertEqual(tuple(re.findall(r'"(\w+)"', active)), pod.RUN_ACTIVE)
        beat = float(re.search(r'^BEAT = float\(os\.environ\.get\("AINVFX_BEAT", "(\d+)"\)\)', train, re.M).group(1))
        self.assertGreaterEqual(pod.RUN_STALE, 5 * beat, "a run is not called dead for one late mark")

    def test_the_readme_names_every_option_of_train(self):
        """Every option that train.py's commands take has its row in README's option tables, under « Options of a run »;
        an option kept only to explain that it is gone (--prompts) has none."""
        source = read("train.py")
        options = set(re.findall(r'add_argument\((?:"-\w", )?"(--[\w-]+)"', source))
        options |= set(re.findall(r'a == "(--[\w-]+)"', source))          # --then, read before argparse
        gone = set(re.findall(r'add_argument\("(--[\w-]+)"[^\n]*argparse\.SUPPRESS', source))
        part = README.split("\n### Options of a run\n", 1)[1].split("\n### ", 1)[0]
        rows = set(re.findall(r"^\| `(--[\w-]+)", part, re.M))
        self.assertTrue(options and gone == {"--prompts"}, (options, gone))
        self.assertEqual(sorted(options - gone - rows), [], "options of train.py without a row in README")
        self.assertEqual(sorted(rows - options), [], "rows of README for options train.py does not take")

    def test_bootstrap_sh_reads_a_share_link_as_pod_py_does(self):
        """A models list on Google Drive, Dropbox or GitHub: pod.py reads it to size the disk, then the pod downloads
        it. Both turn the share link into the same link to the file itself."""
        block = BOOTSTRAP.split("MODELS_SRC=", 1)[1].split("a share link becomes the file itself", 1)[0]
        exprs = re.findall(r"-e '([^']*)'", block)
        self.assertEqual(len(exprs), 3, block)
        args = ["sed", "-E"] + [part for e in exprs for part in ("-e", e)]
        for url in ("https://drive.google.com/file/d/1DUMJh6QWX3P2ZF60qHHcb1DkY5sf4jsh/view?usp=sharing",
                    "https://drive.google.com/open?id=1DUMJh6QWX3P2ZF60qHHcb1DkY5sf4jsh",
                    "https://drive.google.com/uc?export=download&id=1DUMJh6QWX3P2ZF60qHHcb1DkY5sf4jsh",
                    "https://github.com/me/ainvfx-runpod/blob/main/models.json",
                    "https://www.dropbox.com/scl/fi/abc/models.json?rlkey=x&dl=0",
                    "https://gist.githubusercontent.com/me/abc/raw/models.json",
                    pod.DEFAULT_MODELS_URL):
            out = subprocess.run(args, input=url, stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
            self.assertEqual(out.strip(), pod.direct_url(url), url)

    def bash(self, script):
        return subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, check=True)

    def test_bootstrap_sh_starts_comfy_agent_only_when_asked_and_present(self):
        """AINVFX_COMFY_AGENT=1 adds --enable-agent when the ComfyUI tag has Comfy Agent (its agent_requirements.txt);
        0 starts ComfyUI with 1.10.2's flags; a tag without the agent never gets the flag, which it would refuse."""
        block = "COMFY_FLAGS=(" + BOOTSTRAP.split("\nCOMFY_FLAGS=(", 1)[1].split("\nif ! curl", 1)[0]
        flags = ["--listen", "0.0.0.0", "--port", "8188", "--enable-manager", "--preview-method", "auto"]
        for agent, has_file, extra in (("1", True, ["--enable-agent"]), ("1", False, []), ("0", True, [])):
            comfy = tempfile.mkdtemp(prefix="ainvfx-comfy-")
            try:
                if has_file:
                    with open(os.path.join(comfy, "agent_requirements.txt"), "w") as f:
                        f.write("comfy-agent\n")
                r = self.bash('warn() { echo "Warning: $*" >&2; }\nPORT=8188\nCOMFY=%s\nTAG=v0.46.4\nCOMFY_AGENT=%s\n'
                              '%s\nprintf "%%s\\n" "${COMFY_FLAGS[@]}"\n' % (comfy, agent, block))
            finally:
                shutil.rmtree(comfy)
            self.assertEqual(r.stdout.split(), flags + extra, (agent, has_file))
            self.assertEqual("has no Comfy Agent" in r.stderr, agent == "1" and not has_file, r.stderr)

    def test_bootstrap_sh_installs_comfy_agent_with_its_comfy_cli(self):
        """A ComfyUI with agent_requirements.txt gets Comfy Agent and its go-nonfree extra in one install: the bare
        package brings no comfy-cli, and the agent does not start without it. A ComfyUI without the file gets nothing."""
        block = BOOTSTRAP.split("\n  if [ -f $COMFY/agent_requirements.txt ]; then\n", 1)[1].split("\n  fi\n", 1)[0]
        block = "if [ -f $COMFY/agent_requirements.txt ]; then\n" + block + "\nfi\n"
        for has_file in (True, False):
            comfy = tempfile.mkdtemp(prefix="ainvfx-comfy-")
            try:
                if has_file:
                    with open(os.path.join(comfy, "agent_requirements.txt"), "w") as f:
                        f.write("comfy-agent\n")
                r = self.bash('uvi() { printf "%%s\\n" "$@"; }\nwarn() { echo "Warning: $*"; }\nCOMFY=%s\n%s' % (comfy, block))
            finally:
                shutil.rmtree(comfy)
            expected = ["-r", comfy + "/agent_requirements.txt", "comfy-agent[go-nonfree]"] if has_file else []
            self.assertEqual(r.stdout.split("\n")[:-1] if r.stdout else [], expected, has_file)

    def function_of(self, name):
        """One function of bootstrap.sh, as text, to run alone in bash."""
        return name + "() {" + BOOTSTRAP.split("\n" + name + "() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"

    def test_bootstrap_sh_reads_the_newest_comfyui_release(self):
        """AINVFX_COMFY_TAG=latest installs the highest vX.Y.Z tag of ComfyUI's repository. 0.100.0 comes after 0.99.9.
        A release candidate, a tag without its v and the tag `latest` never count. With GitHub out of reach the
        function prints nothing, and the pod then says so and installs master."""
        script = "COMFY_URL=x\n" + self.function_of("latest_comfy_tag") + "latest_comfy_tag\n"
        tags = ["v0.9.2", "v0.48.0", "v0.48.1", "v0.48.1-rc1", "latest", "v0.100.0-beta", "0.50.0", "v0.47.5"]

        def newest(names):
            listing = "".join("{:040x}\trefs/tags/{}\n".format(n + 1, t) for n, t in enumerate(names))
            return subprocess.run(["bash", "-c", 'git() { printf "%s" "$LISTING"; }\n' + script], stdout=subprocess.PIPE,
                                  env=dict(os.environ, LISTING=listing), universal_newlines=True, check=True).stdout.strip()
        self.assertEqual(newest(tags), "v0.48.1")
        self.assertEqual(newest(tags + ["v0.99.9", "v0.100.0"]), "v0.100.0")
        self.assertEqual(newest(["latest", "v1.0.0-rc2"]), "")
        self.assertEqual(self.bash("git() { return 128; }\n" + script).stdout.strip(), "")
        self.assertIn('TAG="${AINVFX_COMFY_TAG:-latest}"', BOOTSTRAP)

    def test_bootstrap_sh_reads_a_custom_node_pin(self):
        """A custom node is a git URL, or URL@REF to pin a tag, a branch or a commit. An @ that belongs to the URL (an
        SSH address, a user name before the host) is no pin."""
        script = self.function_of("split_node") + 'split_node "$1"; printf "%s\\n%s\\n" "$NODE_URL" "$NODE_REF"'
        for item, url, ref in (
                ("https://github.com/kijai/ComfyUI-KJNodes", "https://github.com/kijai/ComfyUI-KJNodes", ""),
                ("https://github.com/kijai/ComfyUI-KJNodes@2a64f59", "https://github.com/kijai/ComfyUI-KJNodes", "2a64f59"),
                ("https://github.com/kijai/ComfyUI-KJNodes.git@v1.5.6", "https://github.com/kijai/ComfyUI-KJNodes.git", "v1.5.6"),
                ("git@github.com:kijai/ComfyUI-KJNodes.git", "git@github.com:kijai/ComfyUI-KJNodes.git", ""),
                ("https://me@example.org/me/nodes", "https://me@example.org/me/nodes", ""),
                ("https://github.com/kijai/ComfyUI-KJNodes@", "https://github.com/kijai/ComfyUI-KJNodes@", "")):
            out = subprocess.run(["bash", "-c", script, "bash", item], stdout=subprocess.PIPE, universal_newlines=True,
                                 check=True).stdout.split("\n")
            self.assertEqual(out[:2], [url, ref], item)

    def test_bootstrap_sh_fetches_a_custom_node_at_its_latest_commit_or_at_its_pin(self):
        """Without a pin a custom node comes at the latest commit of its default branch; with URL@REF, at that tag,
        branch or commit, a short hash included. A pin the repository does not have leaves no folder behind, so the
        pod warns and a restart tries again."""
        work = tempfile.mkdtemp(prefix="ainvfx-node-")
        try:
            src = os.path.join(work, "src")
            os.mkdir(src)
            git = "git -c user.name=t -c user.email=t@example.org -c init.defaultBranch=main -C " + shlex.quote(src)
            self.bash("{0} init --quiet && echo one > {1}/v && {0} add v && {0} commit --quiet -m one && {0} tag v1 && "
                      "echo two > {1}/v && {0} commit --quiet -am two".format(git, shlex.quote(src)))
            first = self.bash(git + " rev-parse --short v1").stdout.strip()
            script = self.function_of("fetch_node") + 'fetch_node "$1" "$2" "$3"; echo "rc=$?"'
            for ref, expected in (("", "two"), ("v1", "one"), ("main", "two"), (first, "one")):
                dest = os.path.join(work, "node-" + (ref or "latest"))
                r = subprocess.run(["bash", "-c", script, "bash", src, ref, dest], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, universal_newlines=True, check=True)
                self.assertIn("rc=0", r.stdout, r.stderr)
                with open(os.path.join(dest, "v")) as f:
                    self.assertEqual(f.read().strip(), expected, ref)
            dest = os.path.join(work, "node-missing")
            r = subprocess.run(["bash", "-c", script, "bash", src, "no-such-tag", dest], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, universal_newlines=True, check=True)
            self.assertIn("rc=1", r.stdout)
            self.assertFalse(os.path.exists(dest))
        finally:
            shutil.rmtree(work)

    def test_ci_runs_every_test_once_across_its_parts(self):
        """CI runs the tests in parts, side by side (tests/shard.py). Each job of tests.yml lists the parts 1 to N and
        asks shard.py for N; shard.py's parts hold every test exactly once, whatever their number."""
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import shard
        workflow = read(".github/workflows/tests.yml")
        jobs = re.findall(r"part: \[([\d, ]+)\].*?shard\.py \$\{\{ matrix\.part \}\} (\d+)([ \w]*)\n", workflow, re.S)
        self.assertEqual(len(jobs), 2, "the two test jobs of tests.yml run through tests/shard.py")
        for listed, count, modules in jobs:
            self.assertEqual([int(n) for n in listed.split(",")], list(range(1, int(count) + 1)), modules)
            modules = modules.split()
            if not modules and sys.version_info < (3, 11):
                continue    # test_train.py needs Python 3.11: the job on Python 3.8 names its two modules
            ids = shard.test_ids(modules)
            for parts in (1, int(count), int(count) + 3):
                split, total = shard.plan(ids, parts)
                self.assertEqual(sorted(i for p in split for i in p), sorted(ids), (modules, parts))
                self.assertEqual(len(split), parts)
            known = shard.read_durations()
            self.assertGreater(len([i for i in ids if i in known]), len(ids) // 2,
                               "tests/durations.json knows too few tests: run python tests/shard.py --record")


if __name__ == "__main__":
    unittest.main()
