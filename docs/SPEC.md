# SPEC — jncm (v1.12, 2026-12-16)

Source of truth for all implementation work. Items tagged **[DECISION]** are design choices that are NOT taken from the NCM paper. They belong to the researcher; do not change them, and record any problem you find in docs/QUESTIONS.md.

**v1.1 changes** (from docs/REVIEW_M0-M2.md): learned attention projections made explicit (4.1); vq `codes` are straight-through vectors and the generator conditions from `targets` (4.1); vq arithmetic in fp32 (4.2); bounded-memory data prep and no silent synthetic fallback (3); unknown config keys raise (7).

**v1.2 change:** level-schedule ties round half up, defined with exact integer arithmetic (2).

**v1.3 changes:** diversity metrics `unique_frac` and `pairwise_agree` added to evaluation (6.1); the `regress` head's collapse at level 1 is documented as expected behavior of the ablation (5.3).

**v1.4 changes:** JEPA targets are teacher-forced on the online chain by default (8, step 2) with the old definition kept as `target_chain: ema_clean`; joint-run position accounting defined (6.2).

**v1.5 changes** (from docs/REVIEW_M3-M5.md): the generator's input embedding is trained in staged and joint runs alike (5.1); gradient accumulation and per-arm parameter counts (5.7); denser milestones, optimizer-free milestone files (6.2).

**v1.6 changes** (2026-11-20; drafted by the agent at the researcher's explicit request after the first runs on the cluster, for the researcher to review): the backbone packs complementary levels instead of padding every level to L (5.2); all long runs use the dev size (5.7); the GPT-2 scorer's implementation and the cluster rule against importing `transformers` (6.1); the JEPA warm start is charged to the joint run (6.2, 8; QUESTIONS Q14); cluster runtime requirements (7); the experiment protocol: pilots, the corruption sweep and its selection rule, full runs, gates, ablation order, seeds (10, new).

**v1.7 changes** (2026-11-25; drafted by the agent on 2026-11-21 in docs/PLAN_DIRECTION_2026-11-20.md section 8 and applied at the researcher's request): run outputs live on scratch, small records are copied to the local repository, and the staged tokenizers keep a second copy (7); per-seed eval shards are merged by a CPU job (6.1); when a run counts as trained (10.2, 10.3); a lost eval task is rerun alone (10.3); submission order and queue priority of the full runs (10.4).

**v1.8 changes** (2026-11-26; drafted by the agent at the researcher's request and applied as drafted, with the researcher's choice of the 10.5 trigger): a second training seed for G0 and G1 flow, run before the ablations (10.6, 10.7); the flow head's width becomes a config key, and a size-matched flow control runs if G1 flow has a higher final Gen PPL than G0 (5.3, 10.5).

**v1.9 changes** (2026-12-09; drafted by the agent at the researcher's request, QUESTIONS Q22 option B, and applied as drafted): G0 diagnosis probes (10.8); corruption mode `uniform` (5.4); one probe tokenizer outside the 10.1 retrain rule (10.1). No change to any default, gate, or the main runs.

**v1.10 changes** (2026-12-10; drafted by the agent at the researcher's request, QUESTIONS Q22 item 11, and applied as drafted): a diagnostic scoring variant `split_eos` and an NCM-style data row (6.1); an eval-only G0 probe (10.8). No change to the headline metric, any gate, or the main runs.

**v1.12 changes** (2026-12-16; drafted by the agent at the researcher's request, QUESTIONS Q22 item 2, and applied as drafted; v1.11 is a draft that has not been applied): corruption mode `prior` (5.4, noisy only) and the probe `probe_flow_prior` (10.8), the continuous counterpart of `uniform` and `probe_g0_uniform`. No change to any default, gate, or the main runs.

## 1. Purpose and scope

Compare **discrete** (vector-quantized) and **continuous** multiscale residual hierarchies for coarse-to-fine text generation, then add JEPA-style joint training. All variants share one backbone so comparisons are controlled.

Baseline: NCM, Next-Concept Modeling (Kumbong et al., arXiv 2610.14162). A multiscale residual VQ-VAE turns a length-L token sequence into K levels of discrete codes (level k has l_k codes, l_1 < ... < l_K = L). A transformer generates the levels coarse to fine, all codes of one level in parallel, conditioned on the cumulative reconstruction of the earlier levels. The VQ-VAE decoder maps the final cumulative reconstruction to tokens.

- Dev dataset: TinyStories, L = 128. LM1B / Sudoku / XSum come later (TASKS M6).
- Out of scope: generators above ~100M parameters, distributed training, any UI.

Reference numbers (TinyStories; GPT-2-large generative perplexity / mean unigram entropy H):
- real validation text: 9.67 / 3.96
- NCM, 12 sampling steps: 15.41 / 3.98
- NCM tokenizer exact-token reconstruction: 99.98 %

Use these to validate the evaluation protocol and sanity-check runs. Never tune toward them.

## 2. Notation and defaults

| Symbol | Meaning | Dev default | Smoke default |
|---|---|---|---|
| B | batch size | 512 (tok), 1024 (gen) | 16 |
| L | sequence length | 128 | 32 |
| V | text vocab size | 8192 | 64 |
| d | tokenizer width | 384 | 64 |
| K | number of levels | 12 | 4 |
| l_k | codes at level k | schedule below | schedule below |
| V_k | codebook size (vq) | 4096 | 64 |
| d_code | VQ code width | 64 | 16 |
| d_k | continuous code width | 8 | 8 |
| sigma_k | channel noise std (noisy) | 0.4 | 0.4 |
| H | generator width | 768 | 128 |

Level schedule: `l_k = 1 + (2*(k-1)*(L-1) + (K-1)) // (2*(K-1))` for k = 1..K. This is `round(1 + (k-1)*(L-1)/(K-1))` with exact ties rounded **up** (not Python's banker's rounding), computed in integers.
- L=128, K=12 gives [1, 13, 24, 36, 47, 59, 70, 82, 93, 105, 116, 128] (sum 774).
- L=32, K=4 gives [1, 11, 22, 32] (sum 66).
- Tie examples: L=128, K=11 gives 65 at k=6 (64.5 rounds up); L=4, K=3 gives [1, 3, 4].
- Must satisfy l_1 = 1, l_K = L, strictly increasing (unit test).

Tensor layout: pooling and interpolation operate on [B, C, T]. Our modules use [B, T, C]; transpose explicitly and unit-test with l = 1 and l = L (`down(x, L)` and `up(x, L)` must be the identity).

## 3. Data

- Dataset: HF `roneneldan/TinyStories`, train and validation splits.
- Tokenizer: BPE, vocab 8192, trained with HF `tokenizers` on a subset of the train text; specials `<pad>`, `<eos>`.
- Packing: concatenate stories separated by `<eos>`, cut into non-overlapping windows of exactly L tokens (drop the remainder). Store uint16 memmaps `data/tinystories/{train,val}.bin` plus `meta.json` (counts, V, L) and `tokenizer.json`.
- Download and tokenization happen only in `scripts/prep_tinystories.py` (login node). Training and eval read memmaps only. Prep runs in bounded memory: tokenize and pack in chunks (about 20,000 stories), write windows incrementally, carry the unfinished tail to the next chunk. Never hold the full dataset in Python lists (about 37 bytes per token).
- Unit tests use synthetic random sequences (seeded). They never touch real data or the network.
- No silent fallback to synthetic data. If real `train.bin` / `val.bin` are missing, training raises `FileNotFoundError`; if `meta.json` exists and its `L` or `V` differ from the config, it raises `ValueError`. Synthetic data is allowed only with an explicit `--allow_synthetic` flag (smoke tests) and is recorded as `data_source` in the run's config or metrics.

## 4. Multiscale residual tokenizer (`jncm/tokenizer/`)

### 4.1 Shared trunk

```
z      = Emb(x) + Pos                    # [B,L,d]; Emb = nn.Embedding(V,d); Pos = learned [L,d]
z      = EncBlocks(z)                    # config encoder_blocks, default 0
zhat_0 = 0
for k in 1..K:
    r      = z - zhat_{k-1}                          # [B,L,d]   residual
    u      = down(r, l_k)                            # [B,l_k,d] adaptive_avg_pool1d  (Down_k)
    code_k = Quantizer_k(u)                          # variant-specific (4.2 / 4.3)
    zhat_k = zhat_{k-1} + R_k(code_k)                # [B,L,d]
```

- `R_k` (reconstruction operator): Linear(code width -> d) applied to the code vectors, then linear interpolation from l_k to L positions (`F.interpolate(mode="linear", align_corners=False)`; for l_k = 1 this is a broadcast), then depthwise Conv1d(kernel 3, padding 1). **[DECISION]** (NCM does not specify the parameterization.)
- Decoder: `decoder_blocks` bidirectional pre-LN transformer blocks (default 1; d, 6 heads, learned positions added to the input) followed by Linear(d -> V). Weight tying with Emb is allowed. Each block is a standard pre-LN block: multi-head self-attention with learned q, k, v and output projections (`scaled_dot_product_attention`), a GELU MLP with ratio 4, and two LayerNorms (12d^2 + 13d parameters). Attention without projections is a bug.
- `decode(zhat_k)` returns logits [B,L,V].

API (all variants):

```python
@dataclass
class Encoded:
    targets: list[Tensor]   # per level. vq: LongTensor [B,l_k]. noisy: CLEAN code c_k [B,l_k,d_k]
    codes:   list[Tensor]   # per level, the codes actually used in the residual chain
                            #   vq: straight-through code vectors [B,l_k,d_code] (value = codebook entry).
                            #   noisy: c_k + sigma_k * eps
    zhat:    list[Tensor]   # K+1 tensors [B,L,d]; zhat[0] = 0; zhat[k] = cumulative recon after level k
    quant_loss: Tensor      # scalar (0 for noisy)

class MultiscaleTokenizer(nn.Module):
    def encode(self, x, cutoff: int | None = None) -> Encoded   # cutoff=None: all K levels
    def contrib(self, k: int, code: Tensor) -> Tensor           # R_k applied to a code tensor; [B,L,d]; no grad needed
    def reconstruct(self, codes: list[Tensor]) -> list[Tensor]  # zhat list from a list of codes (levels 1..len)
    def decode(self, zhat_k: Tensor) -> Tensor                  # logits [B,L,V]
```

`encode` followed by `reconstruct(enc.codes)` must reproduce `enc.zhat` exactly (unit test). For vq, `reconstruct(enc.targets)` (indices) must also reproduce `enc.zhat`: the generator builds its conditioning from `targets`, never from `codes`.

### 4.2 Variant `vq` (discrete baseline, NCM-style)

- u' = Linear_k(u): [B,l_k,d_code]. Codebook E_k in R^{V_k x d_code}. idx = argmin_j ||u' - E_k[j]||^2. e = E_k[idx]. Straight-through: e_st = u' + (e - u').detach(). `contrib` uses R_k(e_st) in training and R_k(E_k[idx]) when called from codes.
- Loss: per level `beta * MSE(u', sg(e))` with beta = 0.25, summed over levels up to the cutoff. **[DECISION]** (per-level commitment; NCM's Eq. 9 uses a cumulative form.)
- All vq arithmetic (projection, distances, EMA update, loss) runs in fp32 even under autocast; bf16 breaks the EMA update and degrades the argmin.
- Codebooks update by EMA, decay 0.99, no gradient. Dead-code reinit: every 200 steps replace codes whose EMA usage is below 1e-4 of the mean usage with random current u' vectors.

### 4.3 Variant `noisy` (continuous) **[DECISION]**

Why: a continuous code without a capacity limit can carry unbounded information, so the hierarchy degenerates (everything in level 1) and generating level 1 becomes as hard as the whole task. VQ limits capacity by construction. Here we limit it with a power constraint plus Gaussian channel noise.

- u' = Linear_k(u): [B,l_k,d_k]
- c_k = LayerNorm(u', elementwise_affine=False). This is the **clean code** (unit power per dimension).
- code_k = c_k + sigma_k * eps, eps ~ N(0,I). Applied in training AND eval (it is a channel, not a regularizer). Pass an explicit `torch.Generator` for reproducibility.
- contrib = R_k(code_k), with Linear(d_k -> d).
- Capacity bound per position: `(d_k/2) * log2(1 + 1/sigma_k^2)` bits. Defaults d_k = 8, sigma_k = 0.4 give 11.43 bits, versus log2(4096) = 12 bits for VQ: matched information budget per level. Implement `utils.bits_per_position(cfg)` for both variants and log it.
- No KL term. quant_loss = 0.
- Note: LayerNorm bounds power per position but does not prevent all positions from sharing one vector. The decoder CE prevents that in tokenizer training. In JEPA mode (section 8) VICReg does.

### 4.4 Training and nested dropout

Loss = CE(decode(zhat_cut), x) + quant_loss(levels <= cut).
Nested dropout (NCM): with probability p_drop (default 0.5) pick cut ~ Uniform{1..K-1}, else cut = K. One cut per batch. The decoder input is `zhat[cut]`.

Defaults (dev): AdamW, lr 5e-4 cosine to 5e-5, betas (0.9, 0.95), weight decay 0.01, warmup 1000, clip 1.0, bf16 autocast on CUDA, 40k steps, batch 512.

### 4.5 Diagnostics (logged every `eval_every` steps, on a fixed held-out batch, full hierarchy, no nested dropout)

- `acc_cum[k]` for k = 1..K: exact-token accuracy of `decode(zhat[k])`. Log only; a healthy hierarchy rises gradually (not a step at level 1, not zero until level K).
- `acc_full`: exact-token accuracy at k = K.
- vq: per-level codebook usage fraction and code perplexity.
- noisy: per-level std over the batch of every dimension of c_k (min and mean), effective rank of c_k (exp of entropy of the normalized covariance eigenvalues), nominal bits per position.

## 5. Generator (`jncm/generator/`)

### 5.1 Inputs

Given tokens x and the frozen tokenizer in eval mode (no grad):

1. `enc = tok.encode(x)`. Targets are `enc.targets`; chain codes are `enc.codes`.
2. Corrupt the chain codes (5.4) to get `codes~`. Corruption is applied once to the whole hierarchy; targets stay clean.
3. For each k: `zhat~_{k-1} = sum_{j<k} tok.contrib(j, codes~_j)`; `zhat~_0 = 0`.
4. Level-k input tokens: `s_k = down(zhat~_{k-1}, l_k)` -> [B,l_k,d]; `x_k = Linear(d->H)(s_k) + SinPos(p_i) + LevelEmb(k)`, where p_i = (i+0.5)/l_k in (0,1) and SinPos uses 64 log-spaced frequencies (sin and cos) projected to H. **[DECISION]** (normalized positions instead of RoPE, because levels have different resolutions.)

Level k must depend only on levels < k. This is the most likely place for a bug (off-by-one); it has a dedicated test (TASKS T3.1). The frozen-tokenizer part (encode, corruption, cumulative reconstruction) runs under no_grad; the input embedding (projection of the reconstruction, level embedding, position projection) belongs to the generator and must receive gradients in staged and joint runs alike (test: after one backward pass every backbone parameter has a gradient).

### 5.2 Backbone

Pre-LN transformer: 12 layers, H = 768, 12 heads, MLP 4H with GELU, dropout 0.1, bidirectional attention **within a level only** (block diagonal across levels). Implementation (v1.6, TASKS T4.7): training packs level k with level K+1-k into one sequence of l_k + l_{K+1-k} positions (129 for every pair when L = 128, K = 12) with a two-block attention mask (`scaled_dot_product_attention`), so attention stays within a level and no position is padding; a level without a partner (odd K) runs alone, and sequences shorter than the longest are padded with a key-padding mask. The packed layout computes the same function as padding every level to L (test: equal to 1e-5 in fp32 with dropout off; dropout masks differ between layouts). Until v1.6 every level was padded to L ([B*K, L, H]), which spent about half of the backbone FLOPs on padding (774 of 1536 slots are real at the dev size; docs/PLAN_2026-11-20.md). Training processes all K levels in one forward pass. Sampling processes one level per forward pass. Conditional generation (M6) prepends a prefix of P tokens to every level block (prefix attends to itself only; level tokens attend to prefix and own level).

### 5.3 Heads (config `head`)

- `ce` (for `vq`): per-level Linear(H -> V_k); cross-entropy on code indices.
- `regress` (for `noisy`): per-level Linear(H -> d_k) giving c-hat_k; loss MSE against clean c_k (option `cosine`). At sampling apply LayerNorm(no affine) to c-hat_k (`renorm_pred`, default true) because the regression mean has shrunken norm. A deterministic head at level 1 (one position, no conditioning) can only emit one code, so unconditional samples collapse toward one sequence. This is the expected behavior of this ablation arm, not a bug; it is made visible by the diversity metrics in 6.1. Tests must not require a deterministic head to reproduce several different sequences from an unconditional level 1.
- `flow` (for `noisy`): per-level conditional flow-matching MLP on the clean code. **[DECISION]**
  - Input: x_t [N,d_k], time embedding (sinusoidal, 128 dims), hidden state h [N,H]. Network: Linear(d_k + 128 + H -> 512), SiLU, 3 residual blocks (Linear 512 -> 512, SiLU), Linear(512 -> d_k).
  - Train: for each valid position draw `n_rep` = 4 pairs (t ~ U(0,1), eps ~ N(0,I)); x_t = (1-t)*eps + t*c_k; target velocity v = c_k - eps; loss MSE(net(x_t, t, h), v).
  - Sample: Euler integration from t = 0 to 1 with `flow_steps` = 8 steps, starting from eps ~ N(0,I); output x_1. Positions are independent given h (same factorization as NCM).
  - Width (v1.8): the hidden width W (512 above) is the config key `flow_hidden`, default 512, which gives 15,065,184 head parameters at the dev sizes. The size-matched control of 10.5 uses W = 896: 38,750,304 head parameters against the ce head's 37,797,888. Nothing else in the head changes. The control matches parameters, not compute. It costs roughly 10% more per training step than G0 (*estimate* from per-position multiply-adds; its pilot measures it), while the W = 512 head costs under 3% more. **[DECISION]**
- For `regress` and `flow`: after producing c-hat_k, sampling sets `code_k = c-hat_k + sigma_k * eps'` with fresh noise (`add_channel_noise`, default true), because the decoder was trained on noisy codes.

### 5.4 Conditioning corruption **[DECISION]** (principle from NCM Appendix F.3; schedule values are guesses to sweep)

`corrupt.mode` is one of `none | swap | uniform | prior | noise`.
- `swap`: for level j with rate p_j, replace the code at (b,i) with the code at a uniformly random other (batch, position) of the same level. p_j decreases linearly from `p_first` = 0.8 to `p_last` = 0.2 (mean 0.5; NCM found moderate mean rates best).
- `uniform` (v1.9, vq only; NCM Sec. 3.4 and App. F.3): for level j with rate p_j (the same `p_first` to `p_last` schedule as `swap`), replace the code at (b, i) with the codebook entry E_j[u], u drawn uniformly from 0 to V_k - 1. The draw may return the original code (probability 1/V_k). The input path then treats E_j[u] exactly as it treats a clean code. Targets stay clean. Rejected for the noisy variant, which has no codebook. The default stays `swap`.
- `prior` (v1.12, noisy only; the counterpart of `uniform`): for level j with rate p_j (the same `p_first` to `p_last` schedule as `swap`), replace the chain code at (b, i) with a random valid one, `LayerNorm(g) + sigma_j * eps'`, where g and eps' are fresh draws from N(0, I) in d_j dimensions, the LayerNorm is that of 4.3 (no affine), and sigma_j is the tokenizer's channel noise. The replacement therefore has the power and the noise level of a real chain code and carries no information about the text. Codes that are not replaced keep their own channel noise. The mask is drawn first, then g, then eps', all from the step RNG. Targets stay clean. Rejected for the vq variant, which has `uniform`, and in joint mode (8), where no run uses it. The default stays `swap`.
- `noise`: add N(0, s_j^2) to chain codes (noisy variant only), s_j linearly decreasing from 0.5 to 0.1.

### 5.5 Loss

`L_gen = sum_k w_k * sum_i loss_{k,i}` with `w_k = l_k^(-alpha) / sum_j l_j^(1-alpha)`, alpha = 0 by default (equal weight per position across all levels; NCM Eq. 10).

### 5.6 Sampling

```
zhat = 0
for k in 1..K:
    s_k  = down(zhat, l_k);  h = backbone(level k only)
    code = head.sample(h)            # ce: categorical at temperature 1; regress / flow: see 5.3
    zhat = zhat + tok.contrib(k, code)
tokens = argmax(tok.decode(zhat))
```

Exactly K backbone forward passes per batch (unit test counts them with a forward hook).

### 5.7 Defaults (dev)

AdamW, lr 3e-4 cosine to 3e-5, betas (0.9, 0.95), weight decay 0.1, warmup 500, clip 1.0, bf16, batch 1024, 10k steps (the budget NCM used for its TinyStories ablations, about 1.3B positions), generator about 90M parameters (85M backbone plus the head: ce adds about 38M, flow about 15M, regress under 1M; log and report parameter counts per arm). The optimizer batch `batch_size` may be processed as `generator.train.grad_accum` equal micro-batches (losses averaged, position accounting counts the full batch; VICReg statistics are per micro-batch). This is required when the K-level batch does not fit: batch 1024 is about 0.79M packed positions per step (1.57M with every level padded to L). **Size decision (researcher, 2026-11-20):** every long run (the corruption sweep and all full runs, section 10) uses this dev configuration; `configs/*_lite.yaml` stays available for short checks only.

## 6. Evaluation (`jncm/eval/`, `scripts/`)

### 6.1 Generative perplexity and entropy (protocol follows the diffusion-LM literature that NCM uses)

- Draw `n_samples` = 256 sequences, `n_seeds` = 5 (final results: 1024 samples).
- Decode ids to text with the dataset tokenizer, re-tokenize with the GPT-2 tokenizer, score with GPT-2-large loaded from a local path (`$GPT2_LARGE_PATH`, offline). Gen PPL = exp(mean token NLL over all scored tokens). Score the full re-tokenized sample (no truncation). Report mean and std over seeds.
- H = mean over samples of the entropy (nats) of the empirical unigram distribution of that sample's tokens. Compute it on GPT-2 tokens; also compute it on the dataset's own tokens and record which one matches the real-data reference.
- Diversity, reported with every Gen PPL (perplexity and per-sample entropy cannot reveal that all samples are alike): `unique_frac` = distinct decoded samples / n_samples (catches exact duplicates only; channel noise can keep it near 1 for a collapsed model); `pairwise_agree` = mean fraction of identical token positions over 1,000 random pairs of distinct samples, on dataset tokens (catches near-duplicates; about 1 means collapsed).
- Scorer implementation (v1.6): GPT-2-large (the released weights and BPE tokenizer) runs through `jncm/eval/gpt2_lean.py`, a PyTorch forward pass with the `tokenizers` BPE and its own safetensors reader. It must agree with the Hugging Face implementation (`tests/test_gpt2_lean.py`: logits within 1e-4 on a random model and 5e-3 on gpt2-large, identical token ids) and reproduce the protocol-gate row of our pipeline (10.80 / 4.03, recorded 2026-11-06 and reproduced 2026-11-20 to 4e-8 in perplexity). Code that runs on the cluster must not import `transformers`: its import reads every module file of the package and took 7 to 15 minutes from the cluster filesystem. Model comparisons are reported as ratios to our own data row (10.80 / 4.03), not to the 9.67 / 3.96 above.
- Merging (v1.7): per-seed eval shards are merged by a CPU job chained `afterok` on the eval array (T4.9); no Python runs on a login node.
- Diagnostic scoring variant `split_eos` (v1.10, 10.8 only): split each sample's dataset-token ids at every EOS (id 1), drop pad (id 0), decode each non-empty piece on its own, and score each piece with GPT-2 as a separate text, its first GPT-2 token unscored as for a whole sample. Gen PPL = exp(token-weighted mean NLL over the scored tokens of all pieces), mean and std over seeds as above. H and the diversity metrics stay as defined above. The record also stores the mean EOS count per sample. The 6.1 whole-sample score stays the headline unless the researcher adopts the variant.
- NCM-style data row (v1.10, 10.8 only): validation windows that start right after an EOS, cut at the next EOS (or at L tokens), 256 x 5 seeds, scored as one text each. It is compared with NCM's 9.67, after E11 has confirmed from NCM's released evaluation code how that row is built. Computed locally on CPU like the T1.2 data row.
- **Protocol gate (T1.2):** the same pipeline applied to real validation sequences must give about 9.67 PPL and about 3.96 H (tolerance 15% and 0.15). If not, debug the protocol before any model comparison. Do not adjust the metric to hit the numbers; write the diagnosis in docs/QUESTIONS.md.

### 6.2 Token accounting (for the sample-efficiency claim)

Every metrics record carries `tok_positions` (tokenizer steps x batch x L), `gen_positions` (generator steps x batch x L) and `total_positions` (sum). For comparisons, curves are plotted against `total_positions`, with the tokenizer budget added as an offset for generator curves. Both discrete and continuous runs use identical accounting. Joint (JEPA) runs warm-start E and D from the finished staged noisy tokenizer and then train E, D and G in one loop, so each joint sample is seen once by both objectives: record `joint_positions` = steps x B x L and `tok_offset` = the staged tokenizer's `tok_positions` (655,360,000 for `tok_noisy_10k`), and set `total_positions = tok_offset + joint_positions` and `total_positions_conservative = tok_offset + 2 x joint_positions` (the count comparable to staged runs if both objectives are charged); plot both. Every run saves milestone checkpoints at 10%, 20%, ..., 100% of training (so equal-position comparisons have enough points); milestone files omit optimizer state.

### 6.3 Samples

Each evaluation writes 32 decoded samples to `results/<run_id>/samples/step_<n>.txt`.

## 7. Configs, logging, reproducibility

- YAML configs load into dataclasses (no hydra). CLI override: `--set a.b=value`. Unknown keys (YAML or `--set`) raise `ValueError`: a typo must never run silently. The results root is configurable (default `results`); tests use temporary directories.
- `results/<run_id>/` contains `config.yaml`, `git_sha.txt`, `metrics.jsonl` (one JSON object per eval or log step), `ckpt/`, `samples/`.
- Seed everything (python, numpy, torch, DataLoader generators). Checkpoints are resumable.
- No wandb. Logging is JSONL plus `scripts/plot_curves.py`.
- Cluster runtime (v1.6, learned from the first runs on the cluster): a GPU job stops instead of falling back to the CPU (`JNCM_REQUIRE_CUDA=1` in every GPU template, `jncm.utils.resolve_device`); every Slurm template that starts a torch process declares `--cpus-per-task` and `--mem` (the cluster default is 1 CPU and 256 MB); scripts under `scripts/` run without an editable install of `jncm`; a resumed run restores the data stream and every RNG state, and a checkpoint without that state is refused.
- Storage (v1.7): run outputs live on the cluster's scratch filesystem: `results` resolves there through a symlink, and a submission refuses a results root under `/home` (T4.10). After a run ends, its small records (`config.yaml`, `git_sha.txt`, `metrics.jsonl`, `DONE`, `eval/`, `samples/`) are copied to the local repository (T4.11); checkpoints that later runs depend on (the staged tokenizers) also have a second copy outside scratch (T4.12).
- Slurm scripts never contain an account, partition or GPU type that was guessed. `#SBATCH` lines cannot expand variables, so the account and partition come from the environment (`SBATCH_ACCOUNT`, `SBATCH_PARTITION`) or the `sbatch` command line.

## 8. JEPA joint mode (Phase 2) **[DECISION]**: the researcher will revise this after Phase-1 results

Requires `quantizer: noisy`. E and D are initialized from the staged noisy tokenizer checkpoint; the generator and head are trained from scratch; the tokenizer's training positions are charged to the joint run (6.2). Modules: online encoder E (the tokenizer encode path), EMA encoder E-bar (deep copy; requires_grad False; eval mode; channel noise off), decoder D, generator G.

Per training step on batch x:

1. Online encode: clean codes c_k, chain codes, `zhat`.
2. EMA targets, teacher-forced on the online chain (default, `jepa.target_chain: online`). Under no_grad, with E-bar's embedding `zbar = Ebar-embed(x)` and the online noisy partial reconstructions `zhat_{k-1}` (detached, before corruption): `t_k = LayerNorm(Ebar.proj_k(down(zbar - zhat_{k-1}, l_k)))`, shape [B,l_k,d_k]. Targets then live in the same chain the decoder is trained on, where finer levels correct the channel noise of coarser ones. This is exactly the Phase-1 target definition with E-bar's parameters. Property test: with E-bar equal to the online parameters, these targets equal the staged `enc.targets` for the same noise draw. The ablation `ema_clean` uses E-bar's own noise-free chain (the v1.3 definition): its targets cannot correct channel noise, so expect uncorrected noise in sampled chains. Sampling from a JEPA-trained model uses the Phase-1 sampler and channel-noise rule (5.3).
3. Corrupt the online chain codes (5.4); G predicts level k from `zhat~_{k-1}` (online; gradient reaches E through the conditioning).
4. `L_pred = sum_k w_k * dist(c-hat_k, sg(t_k))`. For `regress`: MSE (or cosine). For `flow`: the flow-matching target is t_k.
5. `L_dec = CE(D(zhat[cut]), x)` with nested dropout. Flag `decoder_through_E` (default true; false feeds `zhat[cut].detach()`).
6. VICReg per level (flag `vicreg`), on online c_k and on c-hat_k, over the B*l_k vectors of that level: `var = mean_d relu(gamma - std_d)` with gamma = 1; `cov = sum_{i != j} Cov_ij^2 / d_k`. `L_vic = sum_k (lambda_var * var + lambda_cov * cov)`, defaults lambda_var = 1.0, lambda_cov = 0.04 (to tune).
7. `L = L_dec + lambda_pred * L_pred + L_vic`, lambda_pred = 1.
8. After the optimizer step: `theta_bar <- m * theta_bar + (1 - m) * theta`, m cosine-scheduled from 0.996 to 1.0.

Ablation flags (all configurable): `ema` (false: targets come from the online encoder under stop-gradient), `vicreg`, `decoder_through_E`, `head` (`regress` | `flow`; the generator's `ce` head is rejected in JEPA mode), `target_chain` (`online` default | `ema_clean`). The planned 2x2 is `decoder_through_E` x `vicreg`.

Diagnostics (log per level): min and mean std of c_k and t_k; effective rank; explained variance `R2_k = 1 - MSE_k / Var(t_k)`; collapse alarm if mean std < 0.1 for 200 consecutive steps.

## 9. Smoke configuration (`configs/smoke.yaml`)

L = 32, V = 64, K = 4 (l = [1, 11, 22, 32]), d = 64, d_code = 16, V_k = 64, d_k = 8, sigma = 0.4, generator H = 128 with 2 layers and 4 heads, batch 16. Every unit test runs on CPU with this config in under 60 seconds.

## 10. Experiment protocol (v1.6) **[DECISION]** (drafted by the agent at the researcher's request, 2026-11-20; the researcher may revise any item)

### 10.1 Runs and sizes

- Tokenizers: `tok_vq_10k` and `tok_noisy_10k` (10,000 steps at batch 512, 655,360,000 positions each; gate G0a passed). They are reused by every run and retrained only if section 4 changes; a retrain first needs the tokenizer trainer's resume state (TASKS E8).
- Probe tokenizer (v1.9, 10.8 only): `tok_vq_40k`, the vq tokenizer of the dev configuration trained for 40,000 steps at batch 512 (2,621,440,000 positions; NCM's TinyStories tokenizer had about 15.7B), otherwise unchanged. It may run as a single job of at most 24 hours without the tokenizer trainer's resume state (TASKS E8); a job that dies restarts from step 0. G0a's accuracy bar applies (`acc_full` >= 0.999). It does not replace `tok_vq_10k` unless the researcher adopts it (option C of Q22).
- Generators and JEPA: dev configuration (5.7), 10,000 steps at batch 1024, milestones every 10% (6.2). One training seed per run (seed 42).
- Long runs are chained chunks of at most the wall the launch kit plans (whole resume intervals). The first resume of every run is checked: the first metrics record after the resume continues the loss of the record before it (no jump back to the initial loss), and the step and position counters continue.

### 10.2 Pilots

Every arm is piloted on the code its long run will use before that long run is submitted: generators 300 steps, JEPA 200 steps, evaluated with 32 samples and one seed. A pilot passes when training ends `COMPLETED` inside its wall, writes `DONE` and a metrics record with `train_sec_per_step`, and its eval writes `eval/step_*.json` with a finite Gen PPL for every milestone. A change to the training step (for example TASKS T4.7) keeps a pilot's correctness result but voids its timing; one vq + ce re-pilot then re-measures the step, and the other arms are scaled by their FLOP ratio (docs/PLAN_2026-11-20.md). A run counts as trained once its final milestone exists at the expected size; `DONE` is needed for chaining, resume bookkeeping and pilots (v1.7).

### 10.3 Corruption sweep (F16) and its selection rule

- Three vq + ce runs of 2,000 steps, `corrupt.mode: swap`, `p_last = 0.2`, `p_first` in {0.8, 0.5, 0.3}; run ids `corr_p080`, `corr_p050`, `corr_p030`.
- Each run's final milestone is evaluated with 64 samples and 3 seeds.
- Selection: among the settings whose H is within 0.15 of the data row (4.03) and whose `pairwise_agree` is below 0.5, take the one with the lowest final Gen PPL; if it does not beat the default (`p_first = 0.8`) by more than twice the larger seed standard deviation of the two, keep 0.8. If no setting qualifies, keep 0.8 and record that in docs/QUESTIONS.md.
- The chosen `p_first` applies to every full run (ce, flow, regress and JEPA). The `noise` mode is not swept.
- A sweep arm whose final resume save failed after its final milestone was written is evaluated as normal, and the failure is recorded (10.2; v1.7).
- An eval task cancelled by the system is rerun alone with the same seed (`--array=<i>`); the other seeds are kept (v1.7).

### 10.4 Full runs

- Phase 1: G0 = vq + ce; G1 = noisy + flow and noisy + regress.
- Phase 2: G2 = JEPA base (`head: flow`, `target_chain: online`, `ema`, `vicreg` and `decoder_through_E` on).
- Evaluation: every milestone with 256 samples x 5 seeds (6.1). The final milestone is evaluated again with 1024 samples x 5 seeds, and Table 1 uses those numbers.
- Gate verdicts come from `scripts/gate_report.py` on the merged eval records.
- Submission order (v1.7): G0, G1 (flow and regress) and G2 base are submitted together once the packed re-pilot (10.2) has passed and 10.3 has fixed `p_first`; if the queue stalls, the order of priority is G0, G1 flow, G2, G1 regress.

### 10.5 Gates

- G0: final Gen PPL <= 20 and H >= 3.8.
- G1: noisy + flow within 15% of the G0 Gen PPL at equal `total_positions` (linear interpolation inside the observed range only, else "not comparable"), and H within 0.15 of the data row. noisy + regress is reported, flagged when `pairwise_agree` > 0.5.
- Size-matched control (v1.8): if noisy + flow has a higher final Gen PPL than G0 at equal `total_positions` (compared as in G1), even when it passes G1, one noisy + flow arm with `flow_hidden: 896` (5.3) is piloted (10.2), trained for 10,000 steps, evaluated like 10.4, and reported next to G1 flow. Otherwise the control is not run, and the paper argues the head-size gap from compute per step.
- G2: JEPA base matches or beats the best Phase-1 arm at equal `total_positions`, judged under both accountings (6.2); each verdict names its accounting. If G2 fails, the paper reports JEPA as a negative result; the schedule does not change.

### 10.6 Ablations (Phase 2), in priority order

Each is a full 10,000-step dev run with the same evaluation as 10.4. They are submitted in this order, after the two training seeds of 10.7, until the budget is spent, and the paper reports what ran.

1. `decoder_through_E: false`
2. `vicreg: false`
3. both off (completes the planned 2x2 of section 8)
4. `ema: false`
5. `target_chain: ema_clean`
6. `head: regress`

A from-scratch JEPA run (no warm start, Q14) comes only after all six.

### 10.7 Seeds and variance

The reported standard deviation is over sampling seeds. Training variance (v1.8): a second training seed (seed 43; the dev configs use 42) is run for G0 and for G1 noisy + flow before the 10.6 ablations, with the same config, steps and evaluation as 10.4. For these two arms, Table 1 reports the mean final Gen PPL over both training seeds and its spread, next to the sampling-seed std. The other arms have one training seed, and the paper says so.

### 10.8 G0 diagnosis probes (v1.9)

Purpose: find why G0's final Gen PPL (41.83, 3.87x the data row) is about twice NCM's at the same generator budget (App. F.2.3: 18.9 to 19.0, 1.96x its data row). Diagnostic runs; they are not Table 1 rows, and the paper may mention them only in an appendix.

- A probe is `gen_vq_ce_dev` with exactly one change, seed 42, run id `probe_g0_<change>`.
- It keeps the 10,000-step schedule (`STEPS` unset, so warmup and the cosine decay are G0's). Its wall stops it after `milestone_020` (step 2000) is written. A `STEPS=2000` run would anneal its learning rate by step 2000 and is not a valid probe.
- Evaluation: `milestone_020` with 256 samples x 5 seeds (6.1). The control is G0's own `milestone_020`: same seed, same schedule, and the same batches (the data stream keeps its own state, apart from the step RNG that the encoding and the corruption draw from).
- First wave, in this order: (a) `corrupt.mode: uniform` (5.4); (b) `tok_vq_40k` as the tokenizer (10.1), no generator change.
- (c) Eval only, no training (v1.10): G0's `milestone_020` and `milestone_100` are sampled again (256 x 5, the 6.1 seeds) and each sample is scored both ways, the 6.1 score and `split_eos`. The data row is scored both ways too (locally). Reading: if G0's `split_eos` ratio to the `split_eos` data row is at least 15% below its 6.1 ratio (3.87 at `milestone_100`), the scoring convention explains part of the gap. If G0's EOS rate is close to the data's 0.600 and the ratio moves less than 5%, it does not. **[PROPOSED thresholds, the researcher's choice]**
- Counterpart probe `probe_flow_prior` (v1.12): `gen_noisy_flow_dev` with exactly one change, `corrupt.mode: prior` (5.4), seed 42. It follows the rules above, with flow's own `milestone_020` as its control (297.32 +/- 6.66, H 4.15): the 10,000-step schedule, a wall that stops it after `milestone_020`, and 256 samples x 5 seeds. It asks whether a better corruption would change the gap between discrete and continuous codes. It is not part of the A or C decision.
  - Does it help? As in the Reading bullet below, with H >= 3.8 and `pairwise_agree` <= 0.5: yes at 252.72 or lower; inconclusive from there to 282.45, where it may be resumed to `milestone_040`; no above 282.45.
  - What it says about the gap: compare its ratio to its control with that of `probe_g0_uniform` (0.800). Above 0.70 and below 0.90, both arms gain about alike, so the corruption does not explain the gap of Table 1. At 0.70 or lower, `swap` held the continuous arm back more, and Table 1 probably overstates the gap. At 0.90 or higher, the discrete arm gains more, and Table 1 probably understates it; at 0.95 or higher, only the discrete arm gains. One seed and an early step support no stronger wording.
  - The paper reports both ratios whatever the result. **[PROPOSED thresholds, the researcher's choice]**
- `probe_flow_prior` trains on to `milestone_030`, and both milestones are evaluated. The control there is flow's 163.31 +/- 3.74, so it helps at 138.81 or lower and does not help above 155.14. If the two milestones fall in different bands, the probe is inconclusive. The gap reading at `milestone_030` also needs `probe_g0_uniform` evaluated there, against G0's 59.47; its full-length run saves that checkpoint.
- Matched pair (v1.12): if `probe_g0_uniform` and `probe_flow_prior` both help at `milestone_020`, `probe_flow_prior` is also resumed to 10,000 steps and evaluated like 10.4. The paper may then report the two full-length runs as a labelled pair ("each arm with its best tested corruption") beside Table 1. Table 1 keeps its four arms, all trained with `swap`, and the gates (10.5) are judged on those only.
- Reading: a probe helps when its `milestone_020` Gen PPL is at least 15% below G0's, with H >= 3.8 and `pairwise_agree` <= 0.5. Between 5% and 15% it is inconclusive and may be resumed to `milestone_040` and read again against G0's, since a 2,000-step effect can understate the 10,000-step one. Below 5% it does not help. The sampling std of a merged eval is about 2% (G0's final: 0.72 on 41.83), so 15% is well clear of sampling noise; it says nothing about training-seed noise. **[PROPOSED thresholds, the researcher's choice]**
- A probe that helps can be resumed to 10,000 steps and become C's G0 run.
- Decision once `probe_g0_tok40k` is read, the researcher's: option A or C of Q22. Under C, a later SPEC version makes the changes that helped the default, and G0, G1, G2 and E9 rerun on it. A vq-only change (such as `uniform`) needs a counterpart for the noisy arms, chosen by the researcher then: for example keep `swap` for them and state the mismatch, or draw their replacements from the noisy codes' prior. Otherwise the VQ against continuous comparison is no longer matched on corruption.
