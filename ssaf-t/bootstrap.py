#!/usr/bin/env python3
"""One command that makes an SSAF-T run possible: environment, sources, host wiring, verification.

Standard library only, so any python3 runs it -- the environment it is about to build does not exist
yet.

    bootstrap.py [--dataset PATH] [--prefix DIR] [--host auto|claude|codex]
                 [--scope auto|user|project] [--workdir DIR] [--gpu | --no-gpu]
                 [--ssaft-source DIR_OR_URL] [--copy] [--check] [--json]

Five steps, every one of them idempotent -- re-running this is also how an installation is updated:

  1 preflight    git, uv, and an NVIDIA driver unless --no-gpu
  2 source       clone or update SSAF-T with --recurse-submodules. CeLLMan is NEVER fetched on its
                 own: SSAF-T pins the CeLLMan commit it was tested against, so taking the submodule
                 is what keeps the annotation bundle and the package in step, and it leaves exactly
                 one CeLLMan clone on disk, which is what the agents' helper lookup needs.
  3 environment  uv venv (Python 3.11) + SSAF-T; on a GPU host the pinned CUDA 13 lock, which is the
                 only verified stack
  4 wiring       the run-ssaft skill, CeLLMan's two annotate skills and two agents, and the
                 read-only cellman-kg MCP server, registered with the host
  5 verify       ssaft and its C extension import, helper.py answers, the skill is on disk where the
                 host looks for it

Ends with a READY block naming the skill to invoke, or exits non-zero having printed the one thing
to fix.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

SSAFT_GIT = "https://github.com/pnucolab/SSAF-T.git"
SKILL = "run-ssaft"

# CeLLMan ships two annotation skills and two agents, and all four are needed: an ordinary run is a
# 3-judge ensemble, where annotate-lead owns the run and spawns three annotate-expert judges, and a
# run given a reference answer-key switches to annotate-reference-mode. Wiring only annotate-mode and
# annotate-expert -- as the first version of this skill did -- silently turns the ensemble off.
CELLMAN_SKILLS = ("annotate-mode", "annotate-reference-mode")
CELLMAN_AGENTS = ("annotate-lead", "annotate-expert")

# What CeLLMan's helper needs on top of what SSAF-T already installs. Its own requirements.txt is NOT
# applied on top of SSAF-T's: it pins pynndescent<0.6 while SSAF-T's verified GPU lock pins ==0.6.0,
# so running both in sequence silently downgrades half the stack. Only genuinely missing modules are
# installed here, and nothing is ever downgraded.
CELLMAN_IMPORTS = {"anndata": "anndata", "scanpy": "scanpy", "igraph": "python-igraph",
                   "leidenalg": "leidenalg", "numpy": "numpy", "scipy": "scipy",
                   "pandas": "pandas", "pynndescent": "pynndescent"}

# Extra wheel indexes for the GPU stack: cuml / cugraph / cuvs and the CUDA 13 torch build are not on
# plain PyPI.
GPU_INDEXES = ["--index-strategy", "unsafe-best-match",
               "--extra-index-url", "https://pypi.nvidia.com",
               "--extra-index-url", "https://download.pytorch.org/whl/cu128"]

PROBE = r"""
import importlib, json, sys
out = {"python": sys.version.split()[0]}
for mod in MODS:
    try:
        out[mod] = getattr(importlib.import_module(mod), "__version__", "ok")
    except Exception as e:
        out[mod] = "MISSING: %s: %s" % (type(e).__name__, str(e)[:160])
print(json.dumps(out))
"""


# ------------------------------------------------------------------------------------------ output
class Fail(SystemExit):
    """One thing that has to be fixed. The message is the whole report.

    `facts` is for the failures nobody can write a fix line for in advance -- a platform this
    script was never run on, a toolchain that does not exist for this architecture. The caller of
    this script is an LLM; what it needs then is not a guess at the answer but what was tried and
    what came back, so it can work the problem. Everything in `facts` is measured here, never
    inferred."""

    def __init__(self, what: str, fix: str = "", facts: dict | None = None):
        self.what, self.fix, self.facts = what, fix, facts or {}
        super().__init__(1)


_steps: list[str] = []


def say(msg: str) -> None:
    _steps.append(msg)
    print(msg, flush=True)


def run(cmd, log: Path | None = None, cwd=None, env=None, check=True):
    cmd = [str(c) for c in cmd]
    if log is None:
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    with open(log, "a") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if check and r.returncode != 0:
        raise Fail(f"{cmd[0]} failed: {' '.join(cmd)}", f"the full output is in {log}")
    return r


# --------------------------------------------------------------------------------------- 1 preflight
def have_gpu() -> bool:
    if not shutil.which("nvidia-smi"):
        return False
    return run(["nvidia-smi", "-L"]).returncode == 0


# conda-forge's toolchain, per platform. The package name carries the architecture, so a single
# hard-coded "gxx_linux-64" is wrong on an aarch64 machine -- which is what an Apple-silicon VM or
# an ARM server is. The binary it installs is prefixed by the target triple, so it is found by
# glob rather than by guessing the triple.
CONDA_CXX = {
    ("linux", "x86_64"):  ("gxx_linux-64", "*-g++"),
    ("linux", "aarch64"): ("gxx_linux-aarch64", "*-g++"),
    ("linux", "arm64"):   ("gxx_linux-aarch64", "*-g++"),
    ("darwin", "x86_64"): ("clangxx_osx-64", "*-clang++"),
    ("darwin", "arm64"):  ("clangxx_osx-arm64", "*-clang++"),
}

MICROMAMBA_URL = "https://micro.mamba.pm/api/micromamba/{plat}/latest"
MICROMAMBA_PLATFORM = {
    ("linux", "x86_64"): "linux-64", ("linux", "aarch64"): "linux-aarch64",
    ("linux", "arm64"): "linux-aarch64",
    ("darwin", "x86_64"): "osx-64", ("darwin", "arm64"): "osx-arm64",
}


def _plat() -> tuple[str, str]:
    m = platform.machine().lower()
    return sys.platform, {"amd64": "x86_64", "aarch64": "aarch64", "arm64": "arm64"}.get(m, m)


def apple_clang() -> str | None:
    """A compiler Apple already installed but did not put on PATH.

    `xcode-select --install` leaves clang++ under the Command Line Tools or inside Xcode, and a
    shell that has never been told about it finds nothing on PATH. Worth looking before deciding
    the machine has no compiler and installing a second one."""
    if sys.platform != "darwin":
        return None
    r = run(["xcode-select", "-p"], None, check=False)
    roots = [Path(r.stdout.strip())] if r.returncode == 0 and r.stdout.strip() else []
    roots += [Path("/Library/Developer/CommandLineTools"),
              Path("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain")]
    for root in roots:
        for c in (root / "usr" / "bin" / "clang++", root / "Toolchains" /
                  "XcodeDefault.xctoolchain" / "usr" / "bin" / "clang++"):
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)
    return None


def mamba_cli(prefix: Path, log: Path) -> str | None:
    """A conda-family executable, fetching micromamba into the prefix if there is none.

    micromamba is one static binary with no installer and no root, which is why it is the one
    worth fetching: the alternative is asking the user to install a package manager so that we
    can install a compiler so that we can install SSAF-T."""
    for name in ("micromamba", "mamba", "conda"):
        found = shutil.which(name)
        if found:
            return found
    env_exe = os.environ.get("MAMBA_EXE")
    if env_exe and Path(env_exe).exists():
        return env_exe
    plat = MICROMAMBA_PLATFORM.get(_plat())
    if not plat:
        return None
    dest = prefix / "bin" / "micromamba"
    if dest.exists():
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = MICROMAMBA_URL.format(plat=plat)
    say(f"[1/5] fetching micromamba from {url} to build a compiler")
    try:
        import tarfile
        import urllib.request
        with urllib.request.urlopen(url, timeout=120) as r, \
                tempfile.NamedTemporaryFile(suffix=".tar.bz2", delete=False) as fh:
            shutil.copyfileobj(r, fh)
            tmp = Path(fh.name)
        with tarfile.open(tmp, "r:bz2") as tf:
            member = tf.extractfile("bin/micromamba")
            if member is None:
                return None
            dest.write_bytes(member.read())
        tmp.unlink(missing_ok=True)
        dest.chmod(0o755)
        return str(dest)
    except Exception as e:                                        # noqa: BLE001
        with open(log, "a") as fh:
            fh.write(f"micromamba fetch failed: {e}\n")
        return None


def cxx_facts(prefix: Path, log: Path) -> dict:
    """What is true about this machine's compiler situation, measured now.

    Handed to the caller when the known-good route fails, because at that point this script has
    run out of things it was taught and the caller has not."""
    tail = ""
    if log.exists():
        tail = "\n".join(log.read_text(errors="ignore").splitlines()[-25:])
    osname, arch = _plat()
    return {
        "platform": osname,
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "compilers_on_path": {c: shutil.which(c) for c in ("c++", "g++", "clang++", "cc", "gcc")},
        "CXX_env": os.environ.get("CXX"),
        "package_managers_on_path": {m: shutil.which(m) for m in
                                     ("micromamba", "mamba", "conda", "pixi", "brew", "apt",
                                      "dnf", "yum", "zypper", "pacman", "xcode-select")},
        "tried_conda_package": (CONDA_CXX.get((osname, arch)) or [None])[0],
        "tried_micromamba_platform": MICROMAMBA_PLATFORM.get((osname, arch)),
        "toolchain_prefix": str(prefix / "toolchain"),
        "toolchain_prefix_exists": (prefix / "toolchain").exists(),
        "log_tail": tail,
    }


def conda_install(prefix: Path, log: Path, packages: list[str]) -> bool:
    """Put conda-forge packages into the prefix's own toolchain environment.

    One environment for every build prerequisite, so a second one costs a solve and not another
    copy of a package manager. Nothing goes outside the prefix and nothing needs root."""
    mamba = mamba_cli(prefix, log)
    if not mamba:
        return False
    toolchain = prefix / "toolchain"
    verb = "install" if (toolchain / "conda-meta").is_dir() else "create"
    return run([mamba, verb, "-y", "-p", str(toolchain), "-c", "conda-forge", *packages],
               log, check=False).returncode == 0


def find_tool(name: str, prefix: Path) -> str | None:
    """A build tool on PATH, or the copy this script installed into its own prefix.

    PATH alone is not enough in a later session. A host application may hand its extensions a
    deliberately narrow PATH -- Qoka prepends only its own directories and drops the login shell's
    -- so a `uv` that was fetched into the prefix on install day is invisible the next time, and
    `--repair` would fail on a machine where everything is in fact present."""
    found = shutil.which(name)
    if found:
        return found
    cand = prefix / "toolchain" / "bin" / name
    return str(cand) if cand.exists() else None


def install_tool(name: str, prefix: Path, log: Path) -> str | None:
    """A build prerequisite that is simply a program, fetched rather than described to the user.

    `git` and `uv` are in the same class as the compiler: needed to build, irrelevant to any
    number in the output. Handing someone a `curl ... | sh` line is the framework stopping one
    step short of its job."""
    hit = prefix / "toolchain" / "bin" / name
    if hit.exists():
        return str(hit)
    say(f"[1/5] {name} is not on PATH; installing it into {prefix / 'toolchain'} (no root)")
    if not conda_install(prefix, log, [name]):
        return None
    return str(hit) if hit.exists() else None


def install_cxx(prefix: Path, log: Path) -> str | None:
    """Install a C++ compiler for this machine, without root, and return its path.

    Nothing here is handed to the user to paste. A compiler is a build prerequisite, not a
    package version -- it does not change a single number in the output -- so installing one
    into our own prefix is the framework doing its job, not it taking a liberty with the
    environment. It goes under the prefix, not into the system, so nothing outside is touched."""
    found = apple_clang()
    if found:
        say(f"[1/5] using the compiler Apple already installed: {found}")
        return found
    spec = CONDA_CXX.get(_plat())
    if not spec:
        return None
    package, pattern = spec
    toolchain = prefix / "toolchain"
    hit = sorted(toolchain.glob(f"bin/{pattern}"))
    if not hit:
        say(f"[1/5] no C++ compiler on this machine; installing {package} into {toolchain} "
            f"(a few minutes, no root, nothing outside the prefix)")
        if not conda_install(prefix, log, [package]):
            return None
        hit = sorted(toolchain.glob(f"bin/{pattern}"))
    return str(hit[0]) if hit else None


def have_cxx() -> bool:
    """SSAF-T's meson project declares project('ssaft', 'cpp'), so installing it compiles C++.
    Without a compiler the install dies deep inside the build with a meson error, which is not the
    one clear thing this script promises to print."""
    cxx = os.environ.get("CXX")
    if cxx:
        return bool(shutil.which(cxx) or Path(cxx).exists())
    return any(shutil.which(c) for c in ("c++", "g++", "clang++"))


def preflight(gpu: bool, dataset: Path | None, prefix: Path, log: Path) -> dict:
    for tool in ("git", "uv"):
        if shutil.which(tool):
            continue
        got = install_tool(tool, prefix, log)
        if not got:
            raise Fail(f"{tool} is not on PATH and could not be installed",
                       f"a build prerequisite, so this one is yours: {tool} affects no result, "
                       f"and how this machine gets it is your call. Put it under {prefix}, or use "
                       f"whatever package manager the facts below show is available, then re-run "
                       f"this script. Do not change any Python package version to work around it.",
                       cxx_facts(prefix, log))
        # Everything after this looks the tool up through PATH, including uv's own subprocesses.
        os.environ["PATH"] = f"{Path(got).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        say(f"[1/5] {tool}: {got}")
    if not have_cxx():
        # Install it rather than printing the command. A compiler is a build prerequisite that
        # affects no result, so there is nothing for the user to decide here, and handing them a
        # line to paste is the framework giving up halfway.
        cxx = install_cxx(prefix, log)
        if not cxx:
            if sys.platform == "darwin":
                # The last resort on macOS is Apple's own installer, and it is a GUI dialog. Open
                # it here rather than printing the command: the user clicks Install, which is the
                # only part of this that genuinely needs them.
                run(["xcode-select", "--install"], log, check=False)
                raise Fail("no C++ compiler was found, and conda-forge's could not be installed",
                           "macOS has just been asked to install Apple's Command Line Tools -- a "
                           "system dialog should be on screen. Tell the user to click Install, "
                           "and re-run this script once it finishes; nothing already done is "
                           "lost. If no dialog appeared, or they would rather not, the facts "
                           "below are yours to work from -- a compiler is a build prerequisite "
                           "and how you get one is your call.",
                           cxx_facts(prefix, log))
            raise Fail("no C++ compiler was found, and the route this script knows -- "
                       "conda-forge's toolchain, installed into its own prefix -- did not work "
                       "here",
                       "work this one out from the facts below rather than reporting it. A "
                       "compiler is a build prerequisite: it changes no number in the output, so "
                       "how you get one is your call, unlike package versions. Install it under "
                       f"{prefix} rather than into the system, prove it works by compiling "
                       "something trivial with it, then re-run this script with CXX set to it. "
                       "Do not touch requirements-lock.txt or install any Python package to get "
                       "past this -- that is the other kind of problem and it is not yours.",
                       cxx_facts(prefix, log))
        os.environ["CXX"] = cxx                 # build_env copies os.environ, so meson sees it
        cc = cxx.replace("clang++", "clang").replace("g++", "gcc")
        if shutil.which(cc) or Path(cc).exists():
            os.environ.setdefault("CC", cc)
        say(f"[1/5] C++ compiler: {cxx}")
    if gpu and not have_gpu():
        raise Fail("no NVIDIA GPU is visible (nvidia-smi found nothing)",
                   "install the CUDA 13 driver, or re-run with --no-gpu to build a CPU-only "
                   "environment -- full datasets are impractically slow that way")
    if dataset is not None and not dataset.exists():
        raise Fail(f"the dataset path does not exist: {dataset}",
                   "check the path; it is the raw vendor output directory, not a file")
    say(f"[1/5] preflight ok -- git, uv, C++{', NVIDIA GPU' if gpu else ', CPU only'}")
    return {"gpu": gpu, "avx512": _has_avx512()}


def _has_avx512() -> bool:
    """The C extension is built without SIMD on x86_64 CPUs that lack AVX-512."""
    if platform.machine() not in ("x86_64", "AMD64"):
        return True                        # the flag only means anything on x86_64
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return True


# ------------------------------------------------------------------------------------------ 2 source
def get_source(prefix: Path, source: str, log: Path) -> Path:
    """The SSAF-T checkout, with CeLLMan present as its pinned submodule."""
    if Path(source).is_dir():
        src = Path(source).resolve()
        if not (src / "pyproject.toml").exists():
            raise Fail(f"{src} is not an SSAF-T checkout (no pyproject.toml)")
        run(["git", "submodule", "update", "--init", "--recursive"], log, cwd=src, check=False)
        say(f"[2/5] source: using the local checkout {src}")
    else:
        src = prefix / "SSAF-T"
        if (src / ".git").exists():
            # A managed prefix we own, so a hard reset onto the remote is the update: anything
            # local here was put there by a previous run of this script.
            run(["git", "-C", src, "fetch", "--depth", "1", "origin", "HEAD"], log, check=False)
            run(["git", "-C", src, "reset", "--hard", "FETCH_HEAD"], log, check=False)
            run(["git", "-C", src, "submodule", "update", "--init", "--recursive", "--depth", "1"], log)
            say(f"[2/5] source: updated {src}")
        else:
            run(["git", "clone", "--depth", "1", "--recurse-submodules", "--shallow-submodules",
                 source, src], log)
            say(f"[2/5] source: cloned {source} -> {src}")
    helper = src / "CeLLMan" / "scripts" / "helper.py"
    if not helper.exists():
        raise Fail("the CeLLMan submodule is empty",
                   f"run: git -C {src} submodule update --init --recursive")
    return src


# ------------------------------------------------------------------------------------- 3 environment
def probe(py: Path, mods) -> dict:
    r = run([py, "-c", "MODS = %r\n" % (list(mods),) + PROBE])
    if r.returncode != 0 or not r.stdout.strip():
        return {"_error": (r.stderr or r.stdout)[-1500:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


# A CPU install used to pin NOTHING: `uv pip install <src>` with no lock and no constraints. That
# is not "the newest of everything", it is an unconstrained solve, and it goes wrong in two ways at
# once. It picks versions nobody has run together -- pynndescent 0.8.0, which returns its kNN graph
# as a scipy sparse ARRAY that the locked scanpy 1.11.5 then calls .getnnz() on, crashing every
# CPU clustering run -- and it backtracks to absurd ones to settle conflicts, observed on a real
# install as s3fs 0.2.0 and six 1.7.3 where the lock says 2026.4.0 and 1.17.0. A GPU host could
# never hit either, because it installs the lock. So a CPU host constrains to that same lock, minus
# the packages that only exist on a CUDA machine.
CUDA_ONLY = ("nvidia-", "cuda", "cupy", "cudf", "cuml", "cugraph", "cuvs", "rapids",
             "pylibraft", "raft-", "rmm-", "dask-cuda", "torch", "triton")
# The handful whose versions decide whether clustering works at all, for the narrower second try.
CPU_CORE = ("numpy", "scipy", "scikit-learn", "scanpy", "anndata", "pynndescent")


def lock_pins(src: Path) -> list[str]:
    """Every `name==version` in the GPU lock that can exist on a CPU-only machine."""
    lock = src / "requirements-lock.txt"
    if not lock.exists():
        return []
    pins = []
    for line in lock.read_text().splitlines():
        line = line.split("#", 1)[0].split(";", 1)[0].strip()
        if "==" not in line or line.startswith("-"):
            continue
        name = line.split("==", 1)[0].strip().lower()
        if not any(m in name for m in CUDA_ONLY):
            pins.append(line)
    return pins


def write_constraints(pins: list[str], path: Path) -> Path | None:
    if not pins:
        return None
    path.write_text("\n".join(pins) + "\n")
    return path


def build_env(prefix: Path, src: Path, gpu: bool, avx512: bool, log: Path) -> Path:
    uv = find_tool("uv", prefix)
    venv = prefix / "env"
    py = venv / "bin" / "python"
    if not py.exists():
        run([uv, "venv", venv, "--python", "3.11"], log)
    env = dict(os.environ, VIRTUAL_ENV=str(venv))
    simd = [] if avx512 else ["--config-settings=setup-args=-Dsimd=disabled"]

    if gpu:
        lock = src / "requirements-lock.txt"
        if not lock.exists():
            raise Fail(f"{lock} is missing from this SSAF-T checkout",
                       "re-run with --no-gpu, or use an SSAF-T revision that carries the lock file")
        run([uv, "pip", "install", "--python", py, "-r", lock, *GPU_INDEXES], log, env=env)
        run([uv, "pip", "install", "--python", py, "--no-deps", *simd, src], log, env=env)
    else:
        # Two tries, narrowing: the whole CPU-able lock, then only the packages that decide whether
        # clustering works. There is deliberately NO unconstrained third try. An earlier version
        # had one, on the reasoning that an environment which runs beats a pinned one that will
        # not build -- that reasoning is wrong here, and it is measurable. Resolving this
        # pyproject with nothing pinned returns pynndescent 0.8.0 (which crashes clustering),
        # s3fs 0.2.0 and six 1.17.0 -> 1.7.3, a 2014 release: the solver backtracks to absurd
        # versions to settle conflicts the lower bounds do not prevent. 78 packages come out
        # different. That is not a degraded install, it is a broken one that reports success, so
        # failing here with the reason is the better outcome.
        head = [uv, "pip", "install", "--python", py, *simd]
        allp = lock_pins(src)
        core = [l for l in allp if l.split("==", 1)[0].strip().lower() in CPU_CORE]
        attempts = [("the full CPU lock", allp), ("the core pins only", core)]
        used = None
        for i, (label, pins) in enumerate(attempts):
            cons = write_constraints(pins, prefix / "cpu-constraints.txt")
            if not cons:
                continue
            if run([*head, "--constraint", str(cons), src], log, env=env, check=False).returncode == 0:
                used = label
                if i:
                    say(f"[3/5] NOT the fully verified versions: {attempts[i - 1][0]} would not "
                        f"resolve on this platform, so only the core packages are pinned. Report "
                        f"this with your OS, architecture and python version.")
                break
        if used is None:
            raise Fail("SSAF-T would not install at the verified package versions on this platform",
                       "the install log has the resolver's reason. Do NOT install it unpinned to "
                       "get past this: with nothing pinned the solver picks versions that crash "
                       "clustering and others from a decade ago, and the run would look fine and "
                       "be wrong. Report the resolver error with your OS, architecture and "
                       "python version.")

    # Only what CeLLMan needs and SSAF-T did not already bring. Never its requirements.txt wholesale:
    # see CELLMAN_IMPORTS.
    rep = probe(py, CELLMAN_IMPORTS)
    missing = sorted({CELLMAN_IMPORTS[m] for m in CELLMAN_IMPORTS
                      if str(rep.get(m, "MISSING")).startswith("MISSING")})
    if missing:
        run([uv, "pip", "install", "--python", py, *missing], log, env=env)
        say(f"[3/5] environment: {venv}  (+ for CeLLMan: {', '.join(missing)})")
    else:
        say(f"[3/5] environment: {venv}")
    return venv


# ------------------------------------------------------------------------------------------ 4 wiring
def _link(target: Path, link: Path, copy: bool) -> None:
    """Point `link` at `target`. A symlink by default, so `git pull` in either checkout updates the
    installed skill; --copy is for hosts or filesystems that will not follow one."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_dir() and not link.is_symlink():
        shutil.rmtree(link)
    elif link.is_symlink() or link.exists():
        link.unlink()
    if not copy:
        link.symlink_to(target, target_is_directory=target.is_dir())
    elif target.is_dir():
        shutil.copytree(target, link)
    else:
        shutil.copy2(target, link)


def wire(host: str, base: Path, src: Path, venv: Path, copy: bool, log: Path) -> dict:
    cm = src / "CeLLMan"
    out: dict = {"host": host, "base": str(base), "skills": [], "agents": [], "mcp": "not registered"}

    if host == "claude":
        sk, ag, suffix = base / "skills", base / "agents", ".md"
    elif os.environ.get("CODEX_HOME"):
        # CODEX_HOME is the config directory itself, so skills and agents sit directly inside it.
        # Verified against Qoka, which registers CODEX_HOME/skills; agents is its sibling.
        sk, ag, suffix = base / "skills", base / "agents", ".toml"
    else:                                   # codex keeps skills and agents in two different trees
        sk, ag, suffix = base / ".agents" / "skills", base / ".codex" / "agents", ".toml"

    _link(HERE / "skills" / SKILL, sk / SKILL, copy)
    out["skills"].append(SKILL)
    # The absolute path to the instructions themselves. A session that just installed the skill
    # CANNOT invoke it -- a host freezes its skill registry at startup, so /run-ssaft is unknown
    # there however recently the file appeared -- but it can always READ this file and follow it.
    out["skill_md"] = str((sk / SKILL / "SKILL.md").resolve())
    for name in CELLMAN_SKILLS:
        _link(cm / "skills" / name, sk / name, copy)
        out["skills"].append(name)
    for name in CELLMAN_AGENTS:
        _link(cm / "agents" / (name + suffix), ag / (name + suffix), copy)
        out["agents"].append(name)
        # The same reason skill_md exists. A session that cannot SPAWN an agent -- because its
        # registry was frozen before the install, or because it is not the session the agents were
        # installed into at all, which is what a hosted app with a separate execution server looks
        # like -- can still READ the agent's instructions and carry them out itself.
        out.setdefault("agent_md", {})[name] = str((ag / (name + suffix)).resolve())

    if host == "codex":
        # The annotation reaches the KG over the network, and a codex workspace-write sandbox denies
        # that unless the project config opts in.
        cfg = base / ".codex" / "config.toml"
        text = cfg.read_text() if cfg.exists() else ""
        if "[sandbox_workspace_write]" not in text:
            cfg.parent.mkdir(parents=True, exist_ok=True)
            with open(cfg, "a") as fh:
                fh.write("\n[sandbox_workspace_write]\nnetwork_access = true\n")
            out["sandbox"] = f"network_access enabled in {cfg}"

    out["mcp"] = register_mcp(host, cm, venv, log)
    say(f"[4/5] wiring: {len(out['skills'])} skills + {len(out['agents'])} agents into {sk.parent}, "
        f"cellman-kg MCP {out['mcp']}")
    return out


def claude_cli() -> str | None:
    """The Claude Code executable, or None. NOT just `shutil.which("claude")`: inside the VS Code
    extension the binary is the extension's own and is never put on PATH -- the session exports its
    path as CLAUDE_CODE_EXECPATH instead. Asking PATH alone answers "no Claude Code here" on a
    machine that is running Claude Code at that moment.

    A host application may also keep its own copy outside PATH entirely. Qoka puts it in
    ~/.qoka/bin/claude beside the config directory it points CLAUDE_CONFIG_DIR at, so that sibling
    is worth looking at before giving up -- derived from the variable rather than hard-coded, so
    the same reasoning holds for the next application that does this."""
    exe = os.environ.get("CLAUDE_CODE_EXECPATH")
    if exe and Path(exe).exists():
        return exe
    found = shutil.which("claude")
    if found:
        return found
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    if cfg:
        for name in ("claude", "claude.exe"):
            cand = Path(cfg).expanduser().parent / "bin" / name
            if cand.exists():
                return str(cand)
    return None


def detect_host() -> tuple[str, str]:
    """(host, what decided it). The host RUNNING this bootstrap announces itself in the environment,
    and that beats a PATH sweep in both directions: `claude` is absent from PATH under the VS Code
    extension, while CODEX_HOME is exported by a shell profile whether or not codex is the caller.
    Guessing from PATH alone wired a Claude Code machine's skills into ~/.agents and ~/.codex."""
    if os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude", "this session is Claude Code (CLAUDECODE)"
    if os.environ.get("CODEX_SANDBOX") or os.environ.get("CODEX_SANDBOX_NETWORK_DISABLED"):
        return "codex", "this session is codex (CODEX_SANDBOX)"
    if claude_cli():
        return "claude", "the claude binary is installed"
    if shutil.which("codex"):
        return "codex", "the codex binary is installed"
    home = Path.home()
    if (home / ".codex").is_dir() and not (home / ".claude").is_dir():
        return "codex", "~/.codex exists and ~/.claude does not"
    return "claude", "nothing identified the host; defaulting to Claude Code"


def register_mcp(host: str, cm: Path, venv: Path, log: Path) -> str:
    """The read-only KG lookup as native tools. Skipping it breaks nothing -- the skill falls back to
    `helper.py resolve-module` -- so a failure here is reported, not fatal."""
    server = cm / "mcp" / "cellman_kg_mcp.py"
    py = venv / "bin" / "python"
    if not server.exists():
        return "unavailable (no mcp/ in this CeLLMan)"

    if host == "claude":
        cli = claude_cli()
        if not cli:
            return "skipped (the claude executable was not found)"
        if run([cli, "mcp", "get", "cellman-kg"]).returncode == 0:
            return "already registered"
        head = [cli, "mcp", "add", "cellman-kg"]
        tail = ["--env", f"CELLMAN_PYTHON={py}", "--", "python3", str(server)]
        for extra in (["--scope", "user"], []):     # --scope is not in every Claude Code version
            if run([*head, *extra, *tail], log, check=False).returncode == 0:
                return "registered" + (" (user scope)" if extra else "")
        return "failed (register it by hand; see CeLLMan/README.md)"

    cfg = Path.home() / ".codex" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    text = cfg.read_text() if cfg.exists() else ""
    if "[mcp_servers.cellman-kg]" in text:
        return "already registered"
    with open(cfg, "a") as fh:
        fh.write(f'\n[mcp_servers.cellman-kg]\ncommand = "python3"\n'
                 f'args = ["{server}"]\nenv = {{ CELLMAN_PYTHON = "{py}" }}\n')
    return f"registered in {cfg}"


# ------------------------------------------------------------------------------------------ 5 verify
def verify(venv: Path, src: Path, gpu: bool) -> dict:
    py = venv / "bin" / "python"
    mods = ["ssaft", "ssaft.utils", "spatialdata", "spatialdata_io", "scanpy", "anndata"]
    if gpu:
        mods += ["torch", "rapids_singlecell", "cupy"]
    rep = probe(py, mods)
    missing = [m for m in mods if str(rep.get(m, "MISSING")).startswith("MISSING")]
    if missing:
        raise Fail(f"the environment is incomplete: {', '.join(missing)} did not import",
                   f"re-run this script; the install log has the reason. Detail: "
                   f"{rep.get(missing[0], '')[:200]}")

    helper = src / "CeLLMan" / "scripts" / "helper.py"
    if run([py, helper, "--help"]).returncode != 0:
        raise Fail("CeLLMan's helper.py does not run in this environment",
                   f"check it by hand: {py} {helper} --help")

    # Imports are not enough. An environment can import everything and still be a combination
    # nobody has run: the failure that prompted this check imported cleanly and died in
    # sc.pp.neighbors, and two separate sessions then blamed the two packages that DID match the
    # lock, because nothing told them which ones did not. So name the drift.
    drift = version_drift(py, src)
    if drift:
        rep["version_drift"] = {k: list(v) for k, v in drift.items()}
        say(f"[5/5] {len(drift)} package(s) differ from the verified lock:")
        for name, (got, want) in sorted(drift.items())[:12]:
            say(f"        {name:22s} installed {got:14s} lock {want}")
        if len(drift) > 12:
            say(f"        ... and {len(drift) - 12} more")

    say(f"[5/5] verified -- ssaft {rep.get('ssaft')}, C extension ok, helper.py ok"
        + (f", torch {rep.get('torch')} + rapids_singlecell {rep.get('rapids_singlecell')}"
           if gpu else ""))
    return rep


def repair_env(py: Path, src: Path, log: Path, prefix: Path) -> dict:
    """Put every drifted package back to the lock's version.

    This is the framework repairing itself, and it exists because the alternative is a user being
    handed `uv pip install` to paste. It installs only the packages that actually drifted, so it is
    seconds rather than a full rebuild, and it never touches the compiled extension."""
    drift = version_drift(py, src)
    if not drift:
        return {}
    uv = find_tool("uv", prefix)
    if not uv:
        raise Fail("uv is needed to repair the environment and was not found",
                   f"it is not on PATH and not in {prefix / 'toolchain' / 'bin'}; re-run this "
                   f"script without --repair, which installs it")
    pins = [f"{n}=={want}" for n, (_got, want) in sorted(drift.items())]
    say(f"repairing {len(pins)} package(s) to the verified lock: "
        + ", ".join(pins[:6]) + (" ..." if len(pins) > 6 else ""))
    run([uv, "pip", "install", "--python", py, *pins], log)
    left = version_drift(py, src)
    if left:
        raise Fail(f"{len(left)} package(s) still differ from the lock after the repair: "
                   + ", ".join(f"{n} {g} != {w}" for n, (g, w) in sorted(left.items())[:6]),
                   "re-run this script without --repair to rebuild the environment")
    say(f"repaired -- {len(pins)} package(s) now match the lock")
    return {n: want for n, (_g, want) in drift.items()}


def version_drift(py: Path, src: Path) -> dict:
    """{package: (installed, locked)} for every CPU-able lock pin that is not what is installed."""
    pins = {l.split("==", 1)[0].strip().lower(): l.split("==", 1)[1].strip() for l in lock_pins(src)}
    if not pins:
        return {}
    code = ("import importlib.metadata as m, json, sys\n"
            "out = {}\n"
            "for n in sys.argv[1:]:\n"
            "    try: out[n] = m.version(n)\n"
            "    except Exception: out[n] = None\n"
            "print(json.dumps(out))")
    r = run([py, "-c", code, *pins])
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:                                             # noqa: BLE001
        return {}
    # A package the lock names but this platform never installed is not drift -- only a different
    # version of one that IS installed is.
    return {n: (v, pins[n]) for n, v in got.items() if v and v != pins[n]}


# -------------------------------------------------------------------------------------------- main
def ready(dataset, venv, src, wiring, host):
    pre = "/" if host == "claude" else "$"
    ds = str(dataset) if dataset else "<dataset path>"
    print(f"""
READY
  environment : {venv / 'bin' / 'python'}
  SSAF-T      : {src}
  CeLLMan     : {src / 'CeLLMan'}   (submodule, pinned by SSAF-T)
  skills      : {', '.join(wiring['skills'])}
  agents      : {', '.join(wiring['agents'])}
  cellman-kg  : {wiring['mcp']}

Next, in THIS session -- read the skill's instructions and follow them:

  {wiring.get('skill_md', '(skill path unavailable)')}

  Read that file now and do what it says. It is the whole procedure: it inspects the dataset, asks
  the user every run decision, then runs the stages. Files it names under references/ sit in the
  same directory -- read them when it tells you to. Do not improvise the run from this summary.

Do not wait for {pre}{SKILL} to appear in this session. It will not: a host freezes its skill list
at startup, and the skill was installed after this session began. The file above is the same
instructions; {pre}{SKILL} is only the shortcut, and it works in the NEXT session:

  {pre}{SKILL} Run SSAF-T on {ds}
""", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, help="the raw dataset directory, for the READY message")
    ap.add_argument("--prefix", type=Path, default=Path.home() / ".ssaf-t",
                    help="where the environment and the SSAF-T checkout go (default: ~/.ssaf-t)")
    ap.add_argument("--host", choices=["auto", "claude", "codex"], default="auto")
    ap.add_argument("--scope", choices=["user", "project"], default="user",
                    help="user (default) installs into the host's home directory, so the skill is "
                         "available whatever directory a run is started from; project installs into "
                         "--workdir, which is for a repo-local test fixture and little else")
    ap.add_argument("--workdir", type=Path, default=Path.cwd(), help="project scope's base directory")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gpu", dest="gpu", action="store_true", default=None)
    g.add_argument("--no-gpu", dest="gpu", action="store_false")
    ap.add_argument("--ssaft-source", default=SSAFT_GIT, help="a local SSAF-T checkout or a git URL")
    ap.add_argument("--copy", action="store_true", help="copy the skills instead of symlinking them")
    ap.add_argument("--check", action="store_true", help="verify an existing install, change nothing")
    ap.add_argument("--repair", action="store_true",
                    help="put any package that drifted from the verified lock back to the lock's "
                         "version, and change nothing else. This is what to run when a stage dies "
                         "inside scanpy, scipy, sklearn or numpy")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    host = a.host
    if host == "auto":
        host, why = detect_host()
        say(f"host: {host} -- {why}; pass --host to override")
    # Home-directory installs by default, for both hosts: ~/.claude/{skills,agents} for Claude Code,
    # ~/.agents/skills + ~/.codex/agents for codex and the other agents-compatible hosts. A
    # repository-local .claude/ or .agents/ only ties the skill to one directory, so project scope
    # has to be asked for.
    # ...and ~/.claude is only the DEFAULT home for them. Claude Code reads CLAUDE_CONFIG_DIR
    # when it is set, and a host application may well set it: Qoka points every Claude it starts
    # at ~/.qoka/claude, so skills written to ~/.claude there are installed into a directory
    # nothing ever reads, and the session never sees them however many times it is restarted.
    # The same holds for CODEX_HOME. Honour them, and say which one was used -- a skill that is
    # on disk but invisible is the hardest kind of failure to recognise.
    if host == "claude":
        cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        if a.scope == "user" and cfg_dir:
            base = Path(cfg_dir).expanduser()
            say(f"host config dir: {base} (CLAUDE_CONFIG_DIR, not ~/.claude)")
        else:
            base = (Path.home() if a.scope == "user" else a.workdir) / ".claude"
    else:
        codex_home = os.environ.get("CODEX_HOME")
        if a.scope == "user" and codex_home:
            base = Path(codex_home).expanduser()
            say(f"host config dir: {base} (CODEX_HOME)")
        else:
            base = Path.home() if a.scope == "user" else a.workdir

    prefix = a.prefix.expanduser().resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    log = prefix / "bootstrap.log"
    gpu = have_gpu() if a.gpu is None else a.gpu
    venv, src = prefix / "env", prefix / "SSAF-T"

    record = prefix / "install.json"
    try:
        if a.repair:
            if not (venv / "bin" / "python").exists():
                raise Fail(f"no environment at {venv}", "run this script without --repair")
            if record.exists():
                src = Path(json.loads(record.read_text())["source"])
            fixed = repair_env(venv / "bin" / "python", src, log, prefix)
            rep = verify(venv / "bin" / "python", src, gpu)
            if a.json:
                print(json.dumps({"ok": True, "repaired": fixed, "report": rep}, indent=1))
            elif not fixed:
                print("\nNOTHING TO REPAIR  every package already matches the verified lock\n",
                      flush=True)
            else:
                print(f"\nREPAIRED  {len(fixed)} package(s) put back to the lock; re-run the stage "
                      f"that failed\n", flush=True)
            return
        if a.check:
            if not (venv / "bin" / "python").exists():
                raise Fail(f"no environment at {venv}", "run this script without --check")
            # --ssaft-source may have pointed at a checkout outside the prefix, so the last
            # successful run is what knows where the source actually is.
            if record.exists():
                src = Path(json.loads(record.read_text())["source"])
            rep = verify(venv, src, gpu)
            # The install can be healthy and still be wired where nothing reads. A host that sets
            # CLAUDE_CONFIG_DIR after the install -- or an install made before the host did --
            # leaves the skills in ~/.claude while every session looks in the other directory, and
            # the only symptom is the annotation dying with "Unknown command" long afterwards.
            # Ask the filesystem, not the record. install.json says where the LAST FULL install
            # wired things, and that goes stale the moment anything re-wires or the host changes
            # its config directory -- on a machine that has just been repaired it would report a
            # problem that is no longer there. What matters is whether the skill is in the
            # directory this host reads, right now.
            sk = (base / "skills") if host == "claude" else (
                base / "skills" if os.environ.get("CODEX_HOME") else base / ".agents" / "skills")
            if not (sk / SKILL).exists():
                wired = (json.loads(record.read_text()).get("wiring") or {}).get("base") \
                    if record.exists() else None
                raise Fail(f"this host reads {base}, and {SKILL} is not wired into it"
                           + (f" (install.json last wired {wired})" if wired else ""),
                           "re-run this script (without --check) to wire the skills where they "
                           "are read. Nothing installed is rebuilt and no run output is touched. "
                           "Do not symlink them by hand.")
            if rep.get("version_drift"):
                raise Fail(f"{len(rep['version_drift'])} package(s) differ from the verified lock "
                           f"(listed above); clustering and mapping are only tested at those versions",
                           f"run: python3 {Path(__file__).resolve()} --repair")
            info = json.loads(record.read_text()) if record.exists() else {}
            live = run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"]).stdout.strip()
            if a.json:
                print(json.dumps({"ok": True, "source": str(src), "report": rep,
                                  "source_commit": live,
                                  "source_commit_at_install": info.get("source_commit", ""),
                                  "skill_md": info.get("skill_md", "")}, indent=1))
            else:
                # The same handle the full run prints. A caller that skipped the install still has
                # to be able to reach the instructions, whichever way its session can load them.
                print(f"\nINSTALLED  nothing to do; this install is healthy\n"
                      f"  skill     : {info.get('skill_md', '(unknown -- re-run without --check)')}\n"
                      f"  SSAF-T    : {src} @ {live or '(not a git checkout)'}\n",
                      flush=True)
            return
        env_info = preflight(gpu, a.dataset, prefix, log)
        src = get_source(prefix, a.ssaft_source, log)
        venv = build_env(prefix, src, gpu, env_info["avx512"], log)
        wiring = wire(host, base, src, venv, a.copy, log)
        rep = verify(venv, src, gpu)
        # The absolute paths back into this checkout. The skill resolves $SCRIPTS from here rather
        # than relative to itself, because an installation made with --copy has no '../../scripts'
        # next to the copied skill -- only a symlinked one does.
        # Which SSAF-T this environment was actually built from. run.json's `ssaft_requires` is
        # the version check, and it cannot tell these apart: SSAF-T has been 0.1.0 throughout, so
        # ">=0.1.0" is satisfied by every commit that ever existed. The commit is the only thing
        # that distinguishes a package built last week from one built today, and a bug report
        # without it cannot be placed.
        head = run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"]).stdout.strip()
        result = {"ok": True, "prefix": str(prefix), "venv": str(venv), "source": str(src),
                  "source_commit": head,
                  "python": str(venv / "bin" / "python"), "scripts": str(HERE / "scripts"),
                  "bootstrap": str(Path(__file__).resolve()), "guide": str(HERE / "GUIDE.md"),
                  "skill_md": wiring.get("skill_md", ""),
                  # The host binary, so a later session can start a headless one without depending
                  # on PATH -- the VS Code extension never puts `claude` there.
                  "claude_cli": claude_cli() or "",
                  "gpu": gpu, "wiring": wiring, "report": rep}
        record.write_text(json.dumps(result, indent=1))
        if a.json:
            print(json.dumps(result, indent=1))
        ready(a.dataset, venv, src, wiring, host)
    except Fail as e:
        msg = {"ok": False, "problem": e.what, "fix": e.fix, "log": str(log)}
        if e.facts:
            msg["facts"] = e.facts
        if a.json:
            out = json.dumps(msg, indent=1)
        else:
            out = f"\nPROBLEM  {e.what}\nFIX      {e.fix or 'see the log'}\nLOG      {log}"
            if e.facts:
                out += "\nFACTS    " + json.dumps(e.facts, indent=1).replace("\n", "\n         ")
        print(out, file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
