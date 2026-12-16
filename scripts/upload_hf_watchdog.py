#!/usr/bin/env python3
"""Bulletproof HuggingFace checkpoint uploader with subprocess isolation and outbound-TX stall watchdog.

Uploads any large sharded model directory to HuggingFace in two clean phases:
  1. Untouched shards (hardlinked to stock -> instant Xet dedup) + ALL non-weight support files
     (config, tokenizer, chat template, index, custom python code, README, charts).
  2. Edited shards in isolated small-batch subprocesses (default 2 shards/commit) with default
     Xet concurrency (avoiding HF_XET_HIGH_PERFORMANCE=1 Rust deadlocks), automatic stall
     detection (<200 KB TX for >120s), retry, and automatic LFS fallback.
  3. Final completeness audit against --stock-dir (asserting zero missing files).

Usage:
  python3 upload_hf_watchdog.py \\
    --repo-id org/Model-Obliterated \\
    --model-dir /path/to/models/Model-obliterated \\
    --stock-dir /path/to/models/Model \\
    --batch-size 2
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from huggingface_hub import HfApi

WORKER_CODE = """
import sys, time
from huggingface_hub import HfApi
repo_id, model_dir, msg = sys.argv[1], sys.argv[2], sys.argv[3]
patterns = sys.argv[4:]
api = HfApi()
t0 = time.perf_counter()
info = api.upload_folder(
    folder_path=model_dir,
    repo_id=repo_id,
    repo_type="model",
    allow_patterns=patterns,
    ignore_patterns=[".cache/**", "*.tmp", "__pycache__/**"],
    commit_message=msg,
)
print(f"COMMITTED {len(patterns)} patterns in {time.perf_counter()-t0:.1f}s -> {info.commit_url}", flush=True)
"""


def host_tx_bytes() -> int:
    tx = 0
    with open("/proc/net/dev") as f:
        for line in f:
            if ":" in line and not line.strip().startswith(("lo:", "docker", "br-", "veth")):
                tx += int(line.split(":")[1].split()[8])
    return tx


def local_fingerprint(path: Path) -> tuple[int, str, str]:
    """Stream once: Hub LFS SHA-256 and regular Git blob SHA-1."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
            blob.update(chunk)
    return size, sha256.hexdigest(), blob.hexdigest()


def remote_matches(remote, fingerprint: tuple[int, str, str]) -> bool:
    """Missing hash metadata is not evidence that contents match."""
    if remote is None:
        return False
    size, sha256, blob = fingerprint
    if remote.size != size:
        return False
    lfs = getattr(remote, "lfs", None)
    if lfs is not None:
        return getattr(lfs, "sha256", None) == sha256
    return getattr(remote, "blob_id", None) == blob


def run_batch(
    repo_id: str,
    model_dir: str,
    patterns: list[str],
    commit_msg: str,
    *,
    disable_xet: bool = False,
    stall_s: int = 120,
    hard_timeout_s: int = 1800,
) -> bool:
    env = os.environ.copy()
    env.pop("HF_XET_HIGH_PERFORMANCE", None)
    if disable_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    else:
        env.pop("HF_HUB_DISABLE_XET", None)

    mode = "LFS" if disable_xet else "XET-default"
    print(f"  -> Subprocess ({mode}) for {len(patterns)} item(s): {patterns[0]}..{patterns[-1]}", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-c", WORKER_CODE, repo_id, model_dir, commit_msg, *patterns],
        env=env,
    )
    t_start = time.perf_counter()
    last_tx = host_tx_bytes()
    last_active = t_start
    grace_until = t_start + 90.0

    while True:
        rc = proc.poll()
        if rc is not None:
            return rc == 0
        time.sleep(10)
        now = time.perf_counter()
        cur_tx = host_tx_bytes()
        if (cur_tx - last_tx) > 200_000:
            last_active = now
        last_tx = cur_tx
        if now > grace_until and (now - last_active) > stall_s:
            print(f"  !! STALL ({mode}: <200KB TX for {int(now - last_active)}s) — killing subprocess", flush=True)
            proc.kill()
            proc.wait()
            return False
        if (now - t_start) > hard_timeout_s:
            print(f"  !! HARD TIMEOUT ({hard_timeout_s}s) — killing subprocess", flush=True)
            proc.kill()
            proc.wait()
            return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--stock-dir", default=None, help="Optional stock dir to detect untouched hardlinked shards & audit completeness")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--stall-s", type=int, default=120)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    stock_dir = Path(args.stock_dir) if args.stock_dir else None
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)

    all_local = sorted(
        str(p.relative_to(model_dir))
        for p in model_dir.rglob("*")
        if p.is_file() and not any(part in (".cache", "__pycache__") for part in p.parts) and not p.name.endswith(".tmp")
    )
    shards = [f for f in all_local if f.endswith(".safetensors")]
    non_shards = [f for f in all_local if not f.endswith(".safetensors")]

    untouched_shards: list[str] = []
    edited_shards: list[str] = []
    for s in shards:
        if stock_dir and (stock_dir / s).exists() and os.stat(model_dir / s).st_ino == os.stat(stock_dir / s).st_ino:
            untouched_shards.append(s)
        else:
            edited_shards.append(s)

    # Cache hashes for this run; the source directory must remain unchanged.
    print("Hashing local files for content-aware resume and verification...", flush=True)
    fingerprints = {f: local_fingerprint(model_dir / f) for f in all_local}
    existing = {f.path: f for f in api.list_repo_tree(args.repo_id, recursive=True) if hasattr(f, "size")}
    print(
        f"Repo {args.repo_id}: {len(existing)} files already live | "
        f"local: {len(non_shards)} support, {len(untouched_shards)} untouched shards, {len(edited_shards)} edited shards",
        flush=True,
    )

    # 1. Support files + untouched shards first (fast Xet dedup)
    phase1 = [
        f for f in non_shards + untouched_shards
        if not remote_matches(existing.get(f), fingerprints[f])
    ]
    if phase1:
        print(f"\n[Phase 1] Uploading {len(phase1)} support files + untouched shards...", flush=True)
        for attempt in range(1, 5):
            if run_batch(
                args.repo_id, str(model_dir), phase1,
                f"Upload {len(phase1)} support files and untouched base shards",
                disable_xet=(attempt >= 3), stall_s=args.stall_s,
            ):
                break
            time.sleep(5)
        else:
            sys.exit("Phase 1 failed after 4 attempts")

    # 2. Edited shards in isolated small batches
    existing = {f.path: f for f in api.list_repo_tree(args.repo_id, recursive=True) if hasattr(f, "size")}
    todo = [
        s for s in edited_shards
        if not remote_matches(existing.get(s), fingerprints[s])
    ]
    print(f"\n[Phase 2] Edited shards remaining: {len(todo)}/{len(edited_shards)}", flush=True)

    t_all = time.perf_counter()
    done = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i:i + args.batch_size]
        bnum = i // args.batch_size + 1
        btot = (len(todo) + args.batch_size - 1) // args.batch_size
        print(f"\n[Batch {bnum}/{btot}] {batch[0]} .. {batch[-1]}", flush=True)
        ok = False
        for attempt in range(1, 5):
            if run_batch(
                args.repo_id, str(model_dir), batch,
                f"Upload edited weight shards {batch[0]} to {batch[-1]} ({done + len(batch)}/{len(todo)})",
                disable_xet=(attempt >= 3), stall_s=args.stall_s,
            ):
                ok = True
                break
            print(f"  Attempt {attempt}/4 failed; retrying in 5s...", flush=True)
            time.sleep(5)
        if not ok:
            sys.exit(f"Batch {batch} failed after 4 attempts")

        done += len(batch)
        elapsed = time.perf_counter() - t_all
        eta_m = ((len(todo) - done) / (done / max(elapsed, 1.0))) / 60.0
        print(f"Progress: {done}/{len(todo)} edited shards committed | elapsed={elapsed/60:.1f}m | ETA={eta_m:.1f}m", flush=True)

    # 3. Final completeness audit
    final_files = {f.path: f for f in api.list_repo_tree(args.repo_id, recursive=True) if hasattr(f, "size")}
    missing_local = [f for f in all_local if f not in final_files]
    mismatched = [
        f for f in all_local
        if f in final_files and not remote_matches(final_files[f], fingerprints[f])
    ]
    print(f"\nFINAL AUDIT: {len(final_files)} files on HF | missing vs model_dir: {missing_local}", flush=True)
    print(f"Content mismatches or unavailable hashes: {mismatched}", flush=True)
    missing_stock = []
    if stock_dir:
        stock_files = [
            str(p.relative_to(stock_dir))
            for p in stock_dir.rglob("*")
            if p.is_file() and not any(part in (".cache", "__pycache__") for part in p.parts)
        ]
        missing_stock = [f for f in stock_files if f not in final_files]
        print(f"Missing vs stock_dir: {missing_stock}", flush=True)
    if missing_local or missing_stock or mismatched:
        sys.exit(1)
    print("UPLOAD COMPLETE AND VERIFIED!", flush=True)


if __name__ == "__main__":
    main()
