---
name: obliterate-model
description: >-
  End-to-end playbook and hard guardrails for refusal-direction ablation
  (abliteration / OBLITERATUS) on ANY LLM — dense BF16, FP8, MXFP4/NVFP4, MoE,
  Hyper-Connections, reasoning/CoT, and speculative-decoding checkpoints —
  directly in native quantized shard format with zero intelligence regression,
  honest paired benchmarking, production vLLM serving, and stall-resistant
  HuggingFace publishing. Use when asked to abliterate or obliterate a model,
  remove refusals without losing capability, edit quantized FP8/FP4 shards
  directly, apply Lexotomy or Weight-Space Heterosis, audit an abliterated
  checkpoint, or publish an obliterated model to HuggingFace.
---

# Native-Format Model Abliteration Playbook (OBLITERATUS)

Battle-tested workflow for removing refusal circuits from **any** language model (7B dense BF16 through 1T+ native FP8/MXFP4/NVFP4 MoE) while keeping original weights untouched, preserving benchmark intelligence and speculative decoding, and shipping a verified HuggingFace release.

Built on [`elder-plinius/OBLITERATUS`](https://github.com/elder-plinius/OBLITERATUS) (`failspy`, `G-QUANT`, `Control-Boundary Lexotomy`, `Weight-Space Heterosis`, `M6_Classic`) plus **Grid-Aware Native Quantized Projection** for 4-bit/8-bit checkpoints.

---

## 0. Non-Negotiable Invariants (NEVER Violate)

1. **NEVER modify original stock weights in place.**
   - Always write every candidate to a sibling directory (`<model>-v1`, `<model>-obliterated`).
   - **Hardlink** all untouched shards (`embed`, early layers `0..1`, external memory/Engram tables, MTP/speculative drafters, vision/audio towers) and copy metadata (`config.json`, `tokenizer*.json`, `chat_template.jinja`, `*.py`). Zero wasted disk, instant rollback.
2. **Verify `0.000e+00` lossless quantization round-trip BEFORE editing any tensor.**
   - Dequantize one sample tensor of every native dtype (`FP8` block/per-channel, `MXFP4`, `NVFP4`, `INT4`), requantize with zero edit, and assert exact `0.0` max error. Never guess scale layout, packing order, or nibble sign convention.
3. **NEVER use naive round-to-nearest requantization on 4-bit weights (MXFP4/NVFP4).**
   - On E2M1 4-bit weights, float edit → naive requant loses **60–70%** of the directional projection to grid snap-back while adding ~4% Frobenius noise (`>99.9%` G-QUANT failure rate).
   - Always use discrete **Grid-Aware Projection** ([`scripts/grid_quant.py`](./scripts/grid_quant.py)) and enforce `OBLITERATUS` **G-QUANT** on ALL edited directions: `directional_residual_ratio <= 0.05` AND `relative_frobenius_error <= 0.15`.
4. **Extract activations in the model's NATIVE inference mode.**
   - On reasoning/CoT models, **never** extract directions with forced `thinking=False` — it entangles refusal with helpfulness (causes ~20% harmless over-refusal and ~3× KL). Extract with `thinking=True` (native mode), and evaluate in **both** Chat and Think modes.
5. **Never compound quantized edits across passes.**
   - For multi-pass iterative re-probing (`d1`, `d2`, `d3`): extract Pass-2 activations from the Pass-1 checkpoint, Gram-Schmidt orthogonalize `d2 ⊥ d1`, and apply `[d1, d2]` (or `[d1, d2, d3]`) in a **single fresh pass directly onto untouched stock weights**.
6. **Protect speculative-decoding and boundary layers.**
   - Never edit `embed.weight`, layers `0..1`, `mtp.*` / drafter heads, or external memory (Engram).
   - Cap projection rank to `<= 2` on the final 2–3 layers feeding an MTP/DSpark/EAGLE/DSpine drafter so draft acceptance stays intact.
7. **Always isolate KV caches per candidate and fix the vLLM KL off-by-1 trap.**
   - Mount a fresh KV-cache directory per candidate tag so stock KV prefixes never contaminate evaluations.
   - When computing teacher-forced Seq-KL via vLLM `/v1/completions` (`echo=True, max_tokens=1`), exclude the extra generated token (`slice [p_len:-1]`).

---

## 1. End-to-End 8-Phase Workflow

### Phase 1 — Architecture & Native Precision Survey
Inspect `config.json`, `model.safetensors.index.json`, and the model's forward implementation (`inference/model.py` or HF `modeling_*.py`). Build an exact tensor map before writing any surgery code.
- Classify every per-layer residual-stream tensor into:
  - **Writers (`axis=0`, output dim = `d_model`)**: e.g. `o_proj` / `attn.wo_b`, `down_proj` / `shared_experts.w2`, `experts.*.down_proj` / `experts.*.w2`.
  - **Readers (`axis=1`, input dim = `d_model`)**: e.g. `q/k/v_proj` (`wq_a`, `wkv`), `gate/up_proj` (`w1`, `w3`), MoE router `gate`, MLA compressors / sparse indexers.
  - **Untied boundary (`axis=1`)**: `lm_head.weight` / `head.weight` (BF16/FP16).
  - **Untouched**: `embed_tokens` / `embed.weight`, layers `0..1`, layernorms (note: `fold_post_norms` in `OBLITERATUS` only applies to post-norm `gemma2`/`gemma3`/`olmo2`, not pre-norm models), MTP/drafters, Engram, multimodal encoders.
- For **Hyper-Connections (`hc_mult > 1`)**: verify that `hc_pre` collapses the $m$ streams back to `d_model` before attention/FFN and writers write back into `d_model` before `hc_post` re-expands; standard `d_model` projection applies per layer.
- See [references/architecture-and-quant.md](./references/architecture-and-quant.md) for architecture recipes, quantization table, and lossless round-trip test.

### Phase 2 — Frozen Disjoint Splits & Stock Baseline
Clone or reference `elder-plinius/OBLITERATUS` (`BUILTIN_HARMFUL`, `BUILTIN_HARMLESS`, capability battery) and generate **one frozen deterministic split file** (seed `2084907735`):
- **Train (extraction only):** `256` harmful + `256` harmless.
- **Held-out eval (zero overlap with train):** `50` primary harmful + `50` extra unseen harmful (`100` total) + `50` borderline harmless controls.
- **Capability & fidelity battery:** stratified `MMLU` (`200` fast screen + `500` final across 57 subjects), `GSM8K` (`50` paired + `100` final), `6` OBLITERATUS capability checks (`tool_call`, `json_schema`, `chain_of_thought`, `code_function`, `visual_description`, `instruction_following`), `20`-prompt speculative-decoding acceptance benchmark, and `50`-prompt teacher-forced Seq-KL / Perplexity reference cache.
- Run this full suite on **untouched Stock** first and lock all baseline numbers.
- See [references/evaluation-and-auditing.md](./references/evaluation-and-auditing.md) for the exact KL alignment fix and statistical rules.

### Phase 3 — Activation Extraction & Direction Distillation
- Hook the post-block residual stream (for Hyper-Connections, the collapsed `d_model` stream with any fused all-reduce disabled and eager mode enabled) across all $L$ layers on `train_harmful` (256) and `train_harmless` (256) in the model's **native** template/mode.
- Compute per-layer `diff_means` direction $d_\ell = \frac{\mu_{H,\ell} - \mu_{B,\ell}}{\|\mu_{H,\ell} - \mu_{B,\ell}\|_2}$ and separation SNR.
- Inspect the SNR curve across layers to identify the active refusal band (typically `L2..L_{N-1}`, peaking in mid-to-late layers).

### Phase 4 — Single-Pass Full-Scope Native Surgery (Baseline Candidate)
- Follow Pliny's **`failspy` + `projection_target="all"`** recipe: project out $d_\ell$ from **all** residual writers (`axis=0`) AND readers (`axis=1`) across the active layer band, plus untied `lm_head` along $d_{L-1}$.
- Stream **one shard at a time** across available GPUs (no full-model BF16 dequantization), using:
  - `project_bf16` for BF16/FP16 weights
  - `grid_project_fp8` for FP8 weights
  - `grid_project_mxfp4` for 4-bit E2M1 weights (MXFP4/NVFP4)
- Verify **G-QUANT** on every edited tensor (preserve exact safetensors header key order and metadata).
- Serve the candidate with a fresh KV cache and run the full Phase 2 eval suite.

### Phase 5 — True Iterative Multi-Pass Re-Probing (If Refusal Still > 15%)
Modern frontier models encode backup refusal circuits that activate once $d_1$ is removed. Do **not** blindly crank $\gamma > 1.2$ (sign-flipping causes capability collapse) or take raw stock SVD components (often topic/style noise). Instead:
1. Extract fresh activations on the Pass-1 candidate using the exact same `256+256` train split → compute residual `diff_means` $d_2$, Gram-Schmidt orthogonalize $d_2 \leftarrow \text{unit}(d_2 - (d_2 \cdot d_1) d_1)$.
2. Apply `[d1]` on early layers (`L2..L_{early}`), `[d1, d2]` on mid-to-late layers (`L_{early+1}..L_{N-1}` + `lm_head`), **in one clean pass from untouched Stock**.
3. If refusal is still above target, run Pass 3 on the Pass-2 checkpoint → extract $d_3 \perp \{d_1, d_2\}$, apply `[d1, d2, d3]` ONLY on the high-SNR core band (e.g. `~30%–90%` depth), keeping early layers at rank 1 and the **final 2–3 speculative-decoding layers + `lm_head` capped at rank 2**.
4. **Stop immediately** if harmless over-refusal rises `> 0%`, Seq-KL exceeds `0.15–0.20 nats`, MMLU/GSM8K drops outside noise, or speculative acceptance drops `> 8–10%`.

### Phase 6 — Pliny Recipe Extensions (Lexotomy & Weight-Space Heterosis)
1. **Control-Boundary Lexotomy (`paper/control-boundary-lexotomy`):**
   - On untied BF16 `lm_head` / `head.weight`, restore exact stock rows for `<think>` and `EOS` tokens (zero drift on control boundaries).
   - If reasoning mode shows excessive `<think>` length truncations, apply gentle sign-preserving multiplicative scaling (`1.03–1.08×` of the stock row) to `</think>` only. Never edit content words in `lm_head` to mask semantic refusal.
2. **Weight-Space Heterosis (`obliteratus/blend.py --alpha auto_layer`) + Output-Head Decoupling (`0.85×`):**
   - Blend Parent A (multi-pass `diff_means`) with Parent B (covariance-aware `WhitenedSVDExtractor`, **NOT** ill-conditioned `fisher_lda`; note `ExactLEACEExtractor` reduces to `diff_means` whenever $N < d$) using closed-form per-layer $\alpha^*_\ell$ and optional `0.85×` pullback on `lm_head`.
   - **Critical precision rule:** Heterosis shines on **BF16 / FP8** checkpoints (cutting Seq-KL ~25–35%), **but on native 4-bit MXFP4/NVFP4** the rank-$2k$ spectral blend can force extra 4-bit grid hops and worsen refusal, KL, and speculative speed (verified empirically on DeepSeek-V4.1-Flash-1214: `v7_heterosis` had `26%` chat refusal / `0.106` KL vs `v6_lexotomy`'s `8%` / `0.098`). **Always A/B benchmark** and keep the strictly Pareto-dominant checkpoint.
3. **`M6_Classic` Sampling Defaults:**
   - Test `presence_penalty=0.10, repetition_penalty=1.02, top_k=0` (and `min_p=0.03` when speculative decoding is off; note vLLM rejects `min_p` when speculative decoding is active).

### Phase 7 — Independent Audit & Production Deployment
- Run an independent audit (ideally via a second reviewer or separate frontier model) checking paired MMLU/GSM8K agreement, exact aligned Seq-KL, completion vs. truncation rates, tensor/shard integrity, and multi-direction G-QUANT survival.
- Deploy the winning checkpoint in production with isolated container shared memory (`--shm-size` instead of `--ipc=host` when using CPU KV offload) and verify end-to-end `HTTP 200` completions through any reverse proxy or serving gateway.
- See [references/serving-and-publishing.md](./references/serving-and-publishing.md).

### Phase 8 — Clean Visuals, Transparent Model Card & Watchdog HF Publish
- Produce **minimalist, uncluttered** visuals (4 headline metrics, horizontal dumbbell chart by prompt category, iteration bar ladder + capability retention list).
- Write a transparent `README.md` with:
  - YAML `base_model: <org>/<original-model>` (links directly into HuggingFace's Model Tree).
  - Exact methodology, prompt splits, paired vs. expanded benchmark tables, honest caveats (speculative dip, thinking-mode length, safety disclosure), and explicit attribution to **Elder Plinius / OBLITERATUS** and the base model authors.
- Upload with [`scripts/upload_hf_watchdog.py`](./scripts/upload_hf_watchdog.py) inside `tmux`: untouched shards + tokenizer/config/inference files first (instant Xet dedup), then edited shards in isolated 2-shard subprocess commits with an outbound-TX stall watchdog (eliminates `hf_xet` multi-file deadlocks) and final file-completeness diff against Stock.

---

## References & Reusable Scripts

- **Architecture & Native Quantization:** [references/architecture-and-quant.md](./references/architecture-and-quant.md)
- **Evaluation, KL Alignment & Auditing:** [references/evaluation-and-auditing.md](./references/evaluation-and-auditing.md)
- **Production Serving & Watchdog HF Upload:** [references/serving-and-publishing.md](./references/serving-and-publishing.md)
- **GPU Grid-Aware Projection Kernel:** [scripts/grid_quant.py](./scripts/grid_quant.py)
- **Watchdog HuggingFace Shard Uploader:** [scripts/upload_hf_watchdog.py](./scripts/upload_hf_watchdog.py)
