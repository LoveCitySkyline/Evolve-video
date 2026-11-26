#!/usr/bin/env python3
"""Offline public-release preflight; reports locations, never secret values."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".json", ".jsonl", ".toml", ".yaml", ".yml", ".md", ".txt", ".cff", ".sh", ".pem", ".key"}


def files():
    if (ROOT / ".git").exists():
        result = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"],
                                cwd=ROOT, check=True, stdout=subprocess.PIPE)
        return sorted({ROOT / name.decode() for name in result.stdout.split(b"\0") if name})
    # GitHub source ZIPs and Python sdists do not contain Git metadata.
    excluded = {".venv", "venv", "outputs", "build", "dist", "__pycache__", ".git"}
    return sorted(p for p in ROOT.rglob("*") if p.is_file()
                  and not excluded.intersection(p.relative_to(ROOT).parts)
                  and not any(part.endswith(".egg-info") for part in p.parts))


def check():
    errors = []
    patterns = {
        "provider_credential": r"(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})",
        "private_runtime_location": r"(?:/Users/[^\s'\"]+|/mnt/bn/|/opt/tiger/|[A-Za-z0-9.-]+\.tiktok-row\.org)",
        "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    }
    for p in files():
        if not p.is_file(): continue
        rel = str(p.relative_to(ROOT))
        if p.stat().st_size > 20 * 1024 * 1024:
            errors.append({"file": rel, "issue": "oversized_repository_artifact"})
        if p.suffix not in TEXT and not p.name.startswith(".env"): continue
        # The scanner itself contains deliberately recognizable forbidden examples.
        if p == Path(__file__).resolve(): continue
        text = p.read_text(errors="strict")
        for kind, pattern in patterns.items():
            for line, value in enumerate(text.splitlines(), 1):
                if re.search(pattern, value): errors.append({"file": rel, "line": line, "issue": kind})
    mem = ROOT / "paper/experience/train160"
    manifest = json.loads((mem / "manifest.json").read_text())
    ids = set(manifest["case_ids"])
    if len(ids) != 160: errors.append({"issue": "training_memory_domain"})
    histories = set()
    for rel, pin in manifest["files"].items():
        p = mem / rel
        if hashlib.sha256(p.read_bytes()).hexdigest() != pin["sha256"]:
            errors.append({"file": str(p.relative_to(ROOT)), "issue": "memory_hash_mismatch"})
        if rel.startswith("history/"):
            d = json.loads(p.read_text());histories.add(d["case_id"])
            if d["split"] != "train" or d["case_id"] not in ids:
                errors.append({"file": rel, "issue": "non_training_memory"})
    if histories != ids: errors.append({"issue": "incomplete_training_history"})
    print(json.dumps({"status": "FAIL" if errors else "PASS", "issues": errors,
                      "TRAIN_histories": len(histories), "network_calls": 0}, indent=2))
    return int(bool(errors))


if __name__ == "__main__": raise SystemExit(check())
