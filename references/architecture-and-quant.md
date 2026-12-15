# Architecture Mapping, Native Quantization & G-QUANT

## 1. Mapping Any Model Architecture to Residual Writers & Readers

Every transformer block writes into and reads from the residual stream of width $d_{\text{model}}$. Before editing, inspect `model.safetensors.index.json` and the forward pass (`inference/model.py` or HF `modeling_*.py`) and classify every parameter in layers `L_start..L_end` (usually `2..N-1`).

| Architecture Family | Residual Writers (`axis=0`, shape `[d, *]`) | Residual Readers (`axis=1`, shape `[*, d]`) | Untied Boundary (`axis=1`) | Keep Untouched |
|---|---|---|---|---|
| **Standard Dense (Llama / Qwen / Mistral / Gemma)** | `self_attn.o_proj`, `mlp.down_proj` | `self_attn.{q,k,v}_proj`, `mlp.{gate,up}_proj` | `lm_head.weight` (if untied) | `embed_tokens`, `L0..1`, all norms (except post-norm folding on Gemma2/3/OLMo2) |
| **Standard MoE (Qwen3-MoE / Mixtral / Kimi)** | `self_attn.o_proj`, `mlp.shared_expert.down_proj`, `mlp.experts.*.down_proj` | `self_attn.{q,k,v}_proj`, `mlp.gate` (router), `mlp.shared_expert.{gate,up}_proj`, `mlp.experts.*.{gate,up}_proj` | `lm_head.weight` | `embed_tokens`, `L0..1`, `mtp.*`, vision tower |
| **DeepSeek-V3 / V4.1 (MLA + MoE + Hyper-Connections)** | `attn.wo_b`, `ffn.shared_experts.w2`, `ffn.experts.*.w2` | `attn.{wq_a,wkv}`, `attn.compressor.{wgate,wkv}`, `attn.indexer.weights_proj`, `ffn.gate`, `ffn.shared_experts.{w1,w3}`, `ffn.experts.*.{w1,w3}` | `head.weight` | `embed.weight`, `L0..1`, `engram.*`, `mtp.*`, `hc_*` mixing weights |
| **Hybrid Mamba / GDN + Attention (Qwen3.5 / Granite / Jamba)** | Attention `o_proj`, Mamba/GDN `out_proj`, MLP/MoE `down_proj` | Attention `q/k/v_proj`, Mamba/GDN `in_proj`, MLP/MoE `gate/up_proj` + router | `lm_head.weight` | `embed_tokens`, `L0..1`, `conv1d`, `A_log`, `D`, `dt_bias` |

### Critical Architecture Rules
- **`projection_target="all"` (writers + readers + untied `lm_head`)** matches Pliny's winning DeepSeek-V4.1 recipe and removes refusal far more thoroughly at lower KL than writers-only projection.
- **Tied embeddings (`tie_word_embeddings=true`):** Do **not** blindly project `embed_tokens` — projecting a tied input embedding corrupts token representations across the entire vocabulary. Edit internal layers only (or restrict boundary edits to Control-Boundary Lexotomy rows only after careful testing).
- **Hyper-Connections (`hc_mult > 1`):** Check `Block.forward`. When `hc_pre` collapses the $m$ streams back to `d_model` before attention/FFN and writers write back into `d_model` before `hc_post`, standard `d_model` projection applies cleanly. During activation extraction in vLLM, disable fused MHC all-reduce (e.g. `VLLM_MOET_MHC_FUSE_ALLREDUCE=0`, `enforce_eager=True`) and hook the collapsed post-block `d_model` residual.
- **`fold_post_norms`:** In `OBLITERATUS/obliteratus/abliterate.py`, post-norm folding ONLY runs for `{"gemma2", "gemma3", "gemma3_text", "olmo2"}`. It is a no-op on pre-norm architectures (DeepSeek, Llama, Qwen, Kimi).

---

## 2. Mandatory Lossless Round-Trip Verification (Before Any Edit)

Run this exact check on **one sample tensor of every quantized dtype** in the checkpoint before touching weights:

```python
# Pseudocode invariant — MUST print 0.000e+00 for every native format
w_f32 = dequant_native(w_quant, scale)
w_q2, scale2 = requant_native(w_f32, scale)
w_f32_2 = dequant_native(w_q2, scale2)
assert (w_f32 - w_f32_2).abs().max().item() == 0.0
```

Common native formats:
- **FP8 `F8_E4M3` + `F8_E8M0` (UE8M0) 32×32** (DeepSeek-V4.1): `scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)` × `w_fp8.float()`.
- **FP8 `F8_E4M3` + `F32` 128×128** (DeepSeek-V3 / Qwen3-FP8): `scale_inv.float().repeat_interleave(128, 0).repeat_interleave(128, 1)` (sliced to `M, N`) × `w_fp8.float()`.
- **MXFP4 `I8`/`U8`-packed E2M1 + `F8_E8M0` 1×32**: low nibble = even column, high nibble = odd column; nibble LUT `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]`; scale repeated 32× along last dim.
- **NVFP4 `U8`-packed E2M1 + `F8_E4M3` 1×16 + per-tensor `F32` scale**: same E2M1 LUT, 16-element blocks, multiply by `block_scale_f32 * tensor_scale_f32`.

---

## 3. Why Grid-Aware Projection Beats Naive Requantization

A rank-1 directional edit $\Delta W = -d (d^T W_0)$ spreads tiny shifts ($\sim 10^{-3}$) across all $d_{\text{model}}$ coordinates. On 4-bit E2M1 (only 15 distinct values per scale block), naive round-to-nearest snaps almost every coordinate back to its original code:
- **Naive MXFP4 (`v1`):** `36.9%` directional survival, `4.4%` Frobenius noise, **`14,667 / 14,668` G-QUANT failures**.
- **Grid-Aware MXFP4 (`scripts/grid_quant.py`):** greedily steps only the highest-efficiency `(direction contribution / squared step cost)` discrete grid indices by ±1 code along the sorted LUT while holding all block scales fixed:
  - **`99.82%` directional survival** (`max_leak <= 0.011` vs `0.05` G-QUANT ceiling)
  - **`0 / 44,058` G-QUANT failures**
  - **`>97%` of MXFP4 weights remain bit-identical to stock** (which also yields ~75% HuggingFace Xet upload deduplication!).

---

## 4. Exact OBLITERATUS G-QUANT Survival Criteria

From `obliteratus/models/requantize.py` (`evaluate_g_quant`), verify **BOTH** gates across **ALL** projected directions `U = [u_1, ..., u_r]` (not just `d_1`!):

1. **Multi-direction residual ratio $\le 0.05$:**
   $$\frac{\|U^T (W_{\text{req}} - W_{\text{edit}})\|_F}{\|U^T (W_0 - W_{\text{edit}})\|_F} \le 0.05 \quad (\text{writers, axis=0};\; \text{swap to } W U \text{ for readers, axis=1})$$
2. **Relative Frobenius error $\le 0.15$** (when source is already on-grid, where no-edit error is 0):
   $$\frac{\|W_{\text{req}} - W_{\text{edit}}\|_F}{\|W_{\text{edit}}\|_F} \le 0.15$$

If a single high-norm layer (often the final pre-head layer $L-1$) exceeds `0.05` at `n_passes=2`, increase `n_passes` to `4–6` for that layer or reduce its rank to `<= 2`.

---

## 5. Preserving Exact Safetensors Layout

Always write edited shards to `.tmp`, restore exact original tensor key ordering and `__metadata__` header from the stock shard, and atomically `os.replace(tmp, dst)`. Verify afterward that `model.safetensors.index.json` matches every tensor name, shape, and dtype 1:1 against stock.
