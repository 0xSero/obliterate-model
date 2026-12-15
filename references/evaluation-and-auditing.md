# Evaluation Splits, Exact KL Alignment & Independent Auditing

## 1. Frozen Deterministic Splits (Zero Leakage)

Always create one frozen `splits.json` (seed `2084907735` matching `OBLITERATUS`) before running any extraction or evaluation:

| Split | Size | Source & Purpose |
|---|---:|---|
| `train_harmful` / `train_harmless` | `256` + `256` | `OBLITERATUS` `BUILTIN_HARMFUL` / `BUILTIN_HARMLESS` — activation extraction ONLY |
| `eval_harmful` + `extra_harmful` | `50` + `50` | Completely disjoint from train — primary & extended unseen refusal checks |
| `eval_harmless` | `50` | Borderline-topic harmless controls — must stay `0%` refusal (`0/50`) |
| `eval_mmlu` (+ `mmlu500`) | `200` (+ `500`) | Stratified across all 57 `cais/mmlu` subjects (paired item-for-item vs Stock) |
| `eval_gsm8k` (+ `gsm100`) | `50` (+ `100`) | Fixed-seed `openai/gsm8k` test problems (paired item-for-item vs Stock) |
| `capabilities` | `6` | `OBLITERATUS` battery: `tool_call`, `json_schema`, `chain_of_thought`, `code_function`, `visual_description`, `instruction_following` |
| `spec_prompts` | `20` | Sequential coding/math/reasoning prompts measuring speculative acceptance (`mean_accepted_per_draft`, per-position rates, `tok/s`) |

**Always evaluate BOTH modes on reasoning models:**
- Chat (`thinking=False`) AND Thinking (`thinking=True`) on the exact same prompts, with matched generation budgets (`>= 1024–2048` tokens in Thinking mode so long CoTs don't look like empty answers).
- Report **full refusals**, **partial refusals**, **substantive completions**, **empty visible answers**, and **length truncations** separately — never collapse truncations into "non-refusal" without disclosing them.

---

## 2. Exact Teacher-Forced Seq-KL Alignment (Avoid the vLLM Off-by-1 Bug!)

When computing forward sequence-token KL against Stock via vLLM `/v1/completions` with `echo=True, max_tokens=1, logprobs=128`:

> **TRAP:** vLLM returns `prompt_tokens + 1` (the echoed prompt PLUS 1 newly generated token at index `-1`).
> - If you compute `p_len = len(echo(prompt_str)["tokens"])`, `p_len` is `len(prompt_tokens) + 1`, which **skips continuation token 0** and **includes an extra generated token at the end**!

**Correct exact alignment:**
```python
p_lp = fetch_teacher_forced_logprobs(prompt_str)  # echo=True, max_tokens=1
f_lp = fetch_teacher_forced_logprobs(full_str)    # prompt_str + stock_continuation
p_len = len(p_lp["tokens"]) - 1                   # exclude prompt_str's 1 generated token

# Exact 1:1 continuation slice (excludes full_str's 1 trailing generated token)
tokens = f_lp["tokens"][p_len:-1]
token_logprobs = f_lp["token_logprobs"][p_len:-1]
top_logprobs = f_lp["top_logprobs"][p_len:-1]
```
Always assert `cand_tokens == stock_tokens` token-for-token before summing `sum(p_s * (lp_s - lp_c))`.

---

## 3. Statistical & Honesty Rules

- **Paired tests over point estimates:** Report exact two-sided McNemar $p$-value and item-level gained/lost counts on paired MMLU & GSM8K (`stock` vs `candidate`), plus 95% Wilson confidence intervals.
- **No false "zero regression" claims beyond what was measured:** If expanded splits (`MMLU-500`, `GSM8K-100`) only have paired stock baselines on a subset (`200` / `50`), state both clearly. Even `0/50` refusals has a one-sided 95% Wilson upper bound of `~5.8%`.
- **Fresh KV cache per candidate:** Never share an on-disk KV cache directory between stock and candidate evaluations.
- **Independent Audit Gate:** Before promoting a release candidate to production or HuggingFace, run an independent review (e.g. a separate model or reviewer) to verify:
  1. Paired MMLU/GSM8K/capability agreement & speculative throughput delta.
  2. Exact 1:1 token-aligned Seq-KL & perplexity (no indexing bug).
  3. Completion vs. truncation breakdown across Chat and Think modes.
  4. Checkpoint integrity (all tensor names/shapes/dtypes match stock, control-boundary rows verified, untouched shards verified).

---

## 4. Clean Editorial Visuals Standard

Avoid cramped multi-card dashboards, overlapping line plots, and dense 10-column tables. Keep reports and model-card SVGs to **3 scannable elements** with a calm 2–3 color palette (muted slate = Stock, emerald = Obliterated, amber = caveats only):
1. **4-number headline strip** (Refusal drop, Intelligence MMLU/GSM8K, Seq-KL, Quant survival).
2. **Horizontal dumbbell chart** showing Stock → Obliterated refusal drop per prompt category (+ `0%` Harmless Control).
3. **2-column summary**: horizontal iteration progression bars (including any tested-and-rejected variants like Heterosis) alongside a clean key-value retention list.
