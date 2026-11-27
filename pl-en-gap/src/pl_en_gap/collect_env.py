"""
Write results/env/<machine>.json: the software and hardware one machine runs experiments on.

Every team member who runs any experiment runs this once on their own computer
(and again if the computer or the installed packages change):
    uv run python -m pl_en_gap.collect_env --machine piotr

The same label (e.g. "piotr") must be written in the `machine` field of every output
and runtime record produced on that computer, so each number can be traced to its hardware.

The values are read from the machine, never typed in by hand, so the runtime and
memory numbers in the report (criterion 2.7) refer to measured hardware.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "torch", "transformers", "accelerate", "datasets", "sentencepiece", "sacremoses",
    "sacrebleu", "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "psutil",
]


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_info():
    info = {"model": None, "physical_cores": None, "logical_cores": os.cpu_count(),
            "bf16_support": "unknown"}
    system = platform.system()
    if system == "Linux" and Path("/proc/cpuinfo").exists():
        text = Path("/proc/cpuinfo").read_text()
        for line in text.splitlines():
            if line.startswith("model name"):
                info["model"] = line.split(":", 1)[1].strip()
                break
        flags = set()
        for line in text.splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
        bf16 = sorted(f for f in flags if f in {"avx512_bf16", "amx_bf16"})
        info["bf16_support"] = bf16 if bf16 else "none (use float32)"
    elif system == "Darwin":
        info["model"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        info["model"] = platform.processor() or None
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    return info


def memory_info():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / 1024**3, 1), "available_gb": round(vm.available / 1024**3, 1)}
    except ImportError:
        return {"total_gb": None, "available_gb": None, "note": "install psutil"}


def torch_info():
    try:
        import torch
    except ImportError:
        return {"installed": False}
    return {
        "installed": True,
        "num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available(),
    }


def package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_info():
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
    }


def project_root():
    """Folder that contains pyproject.toml, wherever this file lives in the repository."""
    for folder in Path(__file__).resolve().parents:
        if (folder / "pyproject.toml").exists():
            return folder
    return Path.cwd()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--machine", required=True,
                        help="short label of this computer, e.g. your first name in lower case")
    machine = parser.parse_args().machine.strip().lower()

    env = {
        "machine": machine,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version()},
        "python": sys.version.split()[0],
        "uv": run(["uv", "--version"]),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "gpu": "not used (CPU-only experiments)",
        "torch": torch_info(),
        "packages": package_versions(),
        "git": git_info(),
    }
    out = project_root() / "results" / "env" / f"{machine}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(json.dumps({"cpu": env["cpu"], "memory": env["memory"], "python": env["python"]}, indent=2))


if __name__ == "__main__":
    main()
