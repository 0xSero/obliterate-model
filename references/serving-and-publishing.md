# Production Serving Hygiene & Watchdog HuggingFace Publishing

## 1. Avoiding `/dev/shm` Exhaustion in vLLM KV-Offload Containers

Containers launched with `--ipc=host` write `vllm_offload_*.mmap` (24–32 GiB each) into the host's `/dev/shm`, which can leak across restarts and cause:
```text
RuntimeError: Insufficient space in /dev/shm for CPU KV offload shared region
```
**Fix:** Drop `--ipc=host` and give the container its own clean private shared memory (e.g. `--shm-size=40g` for `--kv-offloading-size 32`). Docker automatically reclaims 100% of it on container removal.

---

## 2. Production Serving Verification Checklist

When swapping an abliterated checkpoint into an existing serving stack (Docker / vLLM / SGLang / reverse proxy / orchestrator):

1. **Mount a dedicated KV cache directory** for the edited checkpoint (never reuse stock's persisted KV cache directory, or prefix hits will mix stock KV states with edited weights).
2. **Keep the served model ID consistent** (`--served-model-name`) if existing clients expect a fixed model name, and verify any reverse proxy or controller state/labels recognize the running container.
3. **Test end-to-end through the public/proxy endpoint** (not just `127.0.0.1:8000`) with both Chat (`thinking=False`) and Thinking (`thinking=True`) completions, plus concurrent requests (`8+` parallel) to confirm clean `finish_reason: "stop"` and healthy speculative acceptance.
4. **Keep original stock weights read-only and untouched** so rollback is a single path switch.

---

## 3. Bulletproof Multi-Hundred-GB HuggingFace Uploads (`scripts/upload_hf_watchdog.py`)

Uploading 300–1,500 GB checkpoints with `hf upload-large-folder` or `HF_XET_HIGH_PERFORMANCE=1` has two recurring traps:
- `upload-large-folder` withholds commits for hours until huge batches finish, leaving the repo looking empty (`0` shards).
- `hf_xet` with `HF_XET_HIGH_PERFORMANCE=1` and 4+ large files simultaneously can deadlock in Rust on a half-open `CLOSE-WAIT` TLS socket (`0.01 MB/s` TX forever).

**Proven upload sequence (always run inside `tmux`):**
1. **Commit untouched shards + ALL non-weight support files first:**
   - Upload all untouched base shards (`embed`, L0–1, MTP, Engram) + `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `model.safetensors.index.json`, `inference/**`, `encoding/**`, `assets/**`, `LICENSE`, `README.md`, `charts/**`, and metadata receipts.
   - Because untouched shards are bit-identical to the upstream HF repo, Xet deduplicates 100% of them in minutes (~500–800 MB/s effective).
2. **Upload edited shards via [`scripts/upload_hf_watchdog.py`](./scripts/upload_hf_watchdog.py):**
   - Runs **2 shards per isolated Python subprocess** with default Xet concurrency (no `HF_XET_HIGH_PERFORMANCE=1`).
   - Monitors host outbound TX bytes every 10s; kills & retries any subprocess that stalls `<200 KB` for `>120s`, automatically falling back to plain LFS after 2 Xet stalls.
   - Grid-Aware projection leaves >97% of MXFP4 weights bit-identical, so Xet deduplicates ~75% of every edited shard too.
3. **Final Completeness Verification (NEVER skip!):**
    - Diff `api.list_repo_tree(repo_id, recursive=True)` against every file in the stock model directory and assert **zero missing shards AND zero missing tokenizer/config/code files**.
    - The uploader hashes local files once per run (streaming, bounded memory). Existing remote files are skipped only when their size and Hub LFS SHA-256 or regular Git blob SHA-1 match. Keep the local directory unchanged during the upload.
    - The final audit checks local content hashes against remote metadata and fails on missing local/stock files, content mismatches, or unavailable remote hashes. Stock files are checked for presence, not content equality, since candidate weights intentionally differ.

---

## 4. Model Card Checklist (`README.md`)

- [ ] YAML frontmatter includes `base_model: <org>/<original-model>` (auto-links into HuggingFace's Model Tree), `license`, `pipeline_tag: text-generation`, `library_name`, and architecture/quant tags.
- [ ] Opening paragraph links directly to the original base model AND [`elder-plinius/OBLITERATUS`](https://github.com/elder-plinius/OBLITERATUS).
- [ ] **Special Thanks & Attribution** section crediting Elder Plinius / `OBLITERATUS`, the base model authors, and foundational papers (Arditi et al., Belrose et al. LEACE, etc.).
- [ ] Clean minimalist SVG charts in `charts/` (verify every `![](charts/...)` path matches committed files!).
- [ ] Exact methodology, prompt splits, paired benchmark table, Pliny recipe audit (including any A/B-tested & rejected methods like Heterosis on MXFP4), serving command & `M6_Classic` sampling defaults, and honest caveats + safety disclosure.
