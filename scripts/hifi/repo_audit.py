"""Read-only repository audit (Duet directive 2.1, Actions 1 and 4).

Runs git / gh / GPU probes and writes one JSON record to docs/hifi/logs/.
Never changes the repository. Works on Windows (PowerShell) and Linux.

    python scripts/hifi/repo_audit.py [--remote mine]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(cmd: list[str], timeout: int = 60) -> dict:
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return {"cmd": " ".join(cmd), "rc": p.returncode, "out": p.stdout[-20000:], "err": p.stderr[-4000:]}
    except FileNotFoundError:
        return {"cmd": " ".join(cmd), "rc": None, "out": "", "err": "not installed"}
    except subprocess.TimeoutExpired:
        return {"cmd": " ".join(cmd), "rc": None, "out": "", "err": f"timeout {timeout}s"}


def gpu_probe() -> dict:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"torch": None, "error": f"{type(exc).__name__}: {exc}"}
    info = {"torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    mem_free_gb=round(free / 2**30, 2), mem_total_gb=round(total / 2**30, 2))
    return info


def weights() -> list[dict]:
    out = []
    for folder in (ROOT / "backend" / "weights", Path.home() / ".cache" / "depthroom"):
        if folder.is_dir():
            for f in folder.rglob("*"):
                if f.is_file() and f.suffix in {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin"}:
                    out.append({"path": str(f), "mb": round(f.stat().st_size / 1e6, 1)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default="mine")
    args = ap.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    untracked = run(["git", "status", "--porcelain=v2", "--untracked-files=all"])
    lines = untracked["out"].splitlines()
    pano = sum(1 for line in lines if "panoramas_8k/" in line)
    untracked["out"] = "\n".join(line for line in lines if "panoramas_8k/" not in line)
    record = {
        "utc": stamp,
        "host": {"platform": platform.platform(), "python": sys.version.split()[0], "cpus": os.cpu_count()},
        "toplevel": run(["git", "rev-parse", "--show-toplevel"]),
        "branch": run(["git", "branch", "--show-current"]),
        "head": run(["git", "rev-parse", "HEAD"]),
        "status": run(["git", "status", "--porcelain=v2", "-b"]),
        "branches": run(["git", "branch", "-vv", "-a"]),
        "graph": run(["git", "log", "--oneline", "--graph", "--all", "--decorate", "-n", "40"]),
        "remotes": run(["git", "remote", "-v"]),
        "ls_remote": run(["git", "ls-remote", args.remote], timeout=120),
        "untracked": untracked, "panoramas_8k_entries": pano,
        "gh_auth": run(["gh", "auth", "status"]),
        "identity": {"name": run(["git", "config", "--show-origin", "--get", "user.name"]),
                     "email": run(["git", "config", "--show-origin", "--get", "user.email"]),
                     "log": run(["git", "log", "-n", "20", "--format=%h %an <%ae>"])},
        "prs": run(["gh", "pr", "list", "--state", "all"]),
        "issues": run(["gh", "issue", "list", "--state", "all"]),
        "worktrees": run(["git", "worktree", "list"]),
        "index_lock": (ROOT / ".git" / "index.lock").exists(),
        "docker": run(["docker", "info", "--format", "{{.ServerVersion}}"]) if shutil.which("docker") else {"err": "not installed"},
        "gpu": gpu_probe(),
        "weights": weights(),
    }
    out = ROOT / "docs" / "hifi" / "logs" / f"repo_audit_{stamp}.json"
    text = json.dumps(record, indent=2)
    # keep GitHub noreply addresses (they are the commit identity); mask personal mailboxes
    text = re.sub(r"[\w.+-]+@(?!users\.noreply\.github\.com)[\w-]+(\.[\w-]+)+", "<email-redacted>", text)
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
