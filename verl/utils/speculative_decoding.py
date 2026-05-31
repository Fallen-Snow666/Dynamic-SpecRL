import torch
import math
from collections import defaultdict, deque

def _rand_like_compat(t: torch.Tensor, seed: int | None = None):
    if seed is None:
        return torch.rand_like(t)
    g = torch.Generator(device=t.device if t.device.type == "cpu" else "cpu")
    g.manual_seed(seed)
    try:
        return torch.rand(t.shape, device=t.device, dtype=t.dtype, generator=g)
    except TypeError:
        torch.manual_seed(seed)
        return torch.rand_like(t)

@torch.no_grad()
def spec_cut(
    old_logp: torch.Tensor,
    new_logp: torch.Tensor,
    response_mask: torch.Tensor,
    p_abs_thresh: float | None = None,
    seed: int | None = None,
):

    assert old_logp.shape == new_logp.shape == response_mask.shape and old_logp.dim() == 2
    B, R = new_logp.shape
    valid = response_mask.bool()
    resp_len = valid.sum(dim=1).to(torch.long)

    # Δlogp = new - old
    log_ratio = (new_logp - old_logp).masked_fill(~valid, 0.0)

    U = _rand_like_compat(new_logp, seed=seed).clamp_min(1e-12)
    logU = torch.log(U)

    # accept condition: (Δ>=0) or (logU <= Δ)
    accept_mask = (~valid) | (log_ratio >= 0) | (logU <= log_ratio)

    # optional absolute threshold: require new_logp >= log(p_abs_thresh)
    if p_abs_thresh is not None:
        import math
        log_th = math.log(p_abs_thresh)
        accept_mask &= ((new_logp >= log_th) | (~valid))

    bad = valid & (~accept_mask)
    has_bad   = bad.any(dim=1)
    first_bad = torch.argmax(bad.to(torch.int8), dim=1)  # no bad = 0
    cut_idx   = torch.where(has_bad, first_bad, resp_len)

    reuse_mask = (cut_idx == resp_len)
    need_mask  = ~reuse_mask
    idx_reuse  = torch.nonzero(reuse_mask, as_tuple=False).squeeze(-1)
    idx_need   = torch.nonzero(need_mask,  as_tuple=False).squeeze(-1)
    per_request_max_new_tokens = (R - cut_idx).to(torch.long)

    saved_tokens = (resp_len - cut_idx).clamp(min=0)
    metrics = {
        "spec/skip_ratio":       reuse_mask.float().mean().item(),
        "spec/cont_ratio":       need_mask.float().mean().item(),
        "spec/avg_cut_idx":      cut_idx.float().mean().item(),
        "spec/avg_resp_len":     resp_len.float().mean().item(),
        "spec/avg_saved_tokens": saved_tokens.float().mean().item(),
    }
    return {
        "cut_idx": cut_idx,
        "resp_len": resp_len,
        "idx_reuse": idx_reuse, "idx_need": idx_need,
        "per_request_max_new_tokens": per_request_max_new_tokens,
        "metrics": metrics,
    }


@torch.no_grad()
def compute_dynamic_lenience_bias(
    response_mask: torch.Tensor,
    entropy: torch.Tensor | None = None,
    *,
    l_base: float = 0.5,
    pos_decay_gamma: float = 0.01,
    entropy_beta: float = 1.0,
    entropy_spike_beta: float = 2.0,
    min_l: float = 0.0,
    max_l: float | None = None,
    # --- improved knobs (default off => backward compatible) ---
    pos_normalize: bool = False,
    pos_warmup_ratio: float = 0.0,
    pos_abs_decay_gamma: float = 0.0,
    entropy_norm: float | None = None,
    static_mix: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-token dynamic lenience l_t = f(t, H(y_t)) as bias = -l_t.

    l_t = mix * l_base + (1 - mix) * [ l_base * pos_factor(t) * entropy_factor(H_t) ]

    Position factor:
      - pos_normalize=False: pos_factor = exp(-gamma * t)            (absolute index)
      - pos_normalize=True : tau = t / (resp_len - 1) in [0,1],
                             pos_factor = exp(-gamma * tau)           (length-invariant)
      - pos_warmup_ratio>0 : multiply by a linear ramp over the first
                             `warmup` fraction so the very first tokens are NOT
                             the most lenient (mitigates over-reuse on easy tasks).
      - pos_abs_decay_gamma>0 : additionally multiply by exp(-gamma_abs * t)
                             (absolute index). Combined with pos_normalize this
                             keeps length-invariance for short/medium responses
                             but still tightens acceptance at very large absolute
                             positions, protecting long-form reasoning
                             (e.g. minerva_math / math500) from late over-reuse.

    Entropy factor (only when entropy is provided):
      - H normalized by `entropy_norm` (e.g. log(vocab)); if None, by the
        batch mean of valid entropy => `entropy_beta` is scale-stable.
      - spike = relu(H_norm - causal_mean(H_norm)) is a causal, low-noise
        replacement for the single-step difference.
      - entropy_factor = 1 / (1 + beta * H_norm + spike_beta * spike).

    Returns:
        bias: [B, R] tensor, negative values mean more lenient acceptance.
        metrics: scalar diagnostics for logging.
    """
    assert response_mask.dim() == 2
    B, R = response_mask.shape
    device = response_mask.device
    valid = response_mask.bool()
    valid_f = valid.float()
    resp_len = valid_f.sum(dim=1)  # [B]

    # ---- position factor ----
    t = torch.arange(R, device=device, dtype=torch.float32).unsqueeze(0).expand(B, R)
    if pos_normalize:
        denom_len = (resp_len - 1.0).clamp(min=1.0).unsqueeze(1)  # [B,1]
        tau = (t / denom_len).clamp(0.0, 1.0)
        decay = torch.exp(-pos_decay_gamma * tau)
    else:
        decay = torch.exp(-pos_decay_gamma * t)

    if pos_warmup_ratio and pos_warmup_ratio > 0.0:
        if pos_normalize:
            tau_warm = (t / denom_len).clamp(0.0, 1.0)
            ramp = (tau_warm / float(pos_warmup_ratio)).clamp(0.0, 1.0)
        else:
            warm_len = (resp_len * float(pos_warmup_ratio)).clamp(min=1.0).unsqueeze(1)
            ramp = (t / warm_len).clamp(0.0, 1.0)
        pos_factor = ramp * decay
    else:
        pos_factor = decay

    if pos_abs_decay_gamma and pos_abs_decay_gamma > 0.0:
        pos_factor = pos_factor * torch.exp(-pos_abs_decay_gamma * t)

    # ---- entropy factor ----
    if entropy is not None:
        assert entropy.shape == response_mask.shape
        H = entropy.float().masked_fill(~valid, 0.0)
        if entropy_norm is not None and entropy_norm > 0:
            norm = float(entropy_norm)
        else:
            norm = (H.sum() / valid_f.sum().clamp(min=1.0)).item()
            norm = norm if norm > 1e-6 else 1.0
        H_norm = (H / norm).masked_fill(~valid, 0.0)

        # causal baseline: cumulative mean of H_norm up to t
        csum = torch.cumsum(H_norm, dim=1)
        cnt = torch.arange(1, R + 1, device=device, dtype=torch.float32).unsqueeze(0)
        causal_mean = csum / cnt
        spike = (H_norm - causal_mean).clamp(min=0.0).masked_fill(~valid, 0.0)

        entropy_factor = 1.0 / (1.0 + entropy_beta * H_norm + entropy_spike_beta * spike)
    else:
        H = torch.zeros(B, R, device=device)
        H_norm = torch.zeros(B, R, device=device)
        spike = torch.zeros(B, R, device=device)
        entropy_factor = torch.ones(B, R, device=device)

    l_dyn = l_base * pos_factor * entropy_factor
    if static_mix and static_mix > 0.0:
        sm = float(min(max(static_mix, 0.0), 1.0))
        l_t = sm * l_base + (1.0 - sm) * l_dyn
    else:
        l_t = l_dyn
    l_t = l_t.masked_fill(~valid, 0.0)
    if max_l is not None:
        l_t = l_t.clamp(min=min_l, max=float(max_l))
    else:
        l_t = l_t.clamp(min=min_l)

    bias = -l_t
    denom = valid_f.sum().clamp(min=1.0)
    metrics = {
        "spec/dynamic_l_base": float(l_base),
        "spec/avg_dynamic_l": (l_t * valid_f).sum().item() / denom.item(),
        "spec/avg_pos_factor": ((pos_factor * valid_f).sum().item() / denom.item()),
        "spec/avg_entropy_factor": ((entropy_factor * valid_f).sum().item() / denom.item()),
        "spec/avg_entropy": ((H * valid_f).sum().item() / denom.item()),
        "spec/avg_entropy_norm": ((H_norm * valid_f).sum().item() / denom.item()),
        "spec/avg_entropy_spike": ((spike * valid_f).sum().item() / denom.item()),
    }
    return bias, metrics


@torch.no_grad()
def spec_cut_with_knobs(
    old_logp: torch.Tensor,         # [B,R]
    new_logp: torch.Tensor,         # [B,R]
    response_mask: torch.Tensor,    # [B,R] 1=valid response token
    *,
    bias: float | torch.Tensor = 0.0,  # scalar or [B,R]; <0 more lenient
    scale: float = 1.0,             # s:  <1 more lenient; >1 more strict
    p_abs_thresh: float | None = None,  # optional: new >= 0.3
    seed: int | None = None,
    extra_metrics: dict | None = None,
):
    assert old_logp.shape == new_logp.shape == response_mask.shape and old_logp.dim()==2
    B, R   = new_logp.shape
    valid  = response_mask.bool()
    resp_len = valid.sum(dim=1).to(torch.long)

    delta  = (new_logp - old_logp).masked_fill(~valid, 0.0)  # Δ

    if isinstance(bias, torch.Tensor):
        assert bias.shape == new_logp.shape
        bias_t = bias.to(dtype=delta.dtype, device=delta.device)
    else:
        bias_t = float(bias)
    delta2 = scale * (delta - bias_t)

    logU = torch.log(_rand_like_compat(new_logp, seed=seed).clamp_min(1e-12))
    accept = (~valid) | (delta2 >= 0) | (logU <= delta2)

    if p_abs_thresh is not None:
        log_th = math.log(p_abs_thresh)
        accept &= ((new_logp >= log_th) | (~valid))

    bad = valid & (~accept)
    has_bad   = bad.any(dim=1)
    first_bad = torch.argmax(bad.to(torch.int8), dim=1)       # Return 0 when there are no bad tokens -> 0
    cut_idx   = torch.where(has_bad, first_bad, resp_len)     # [B]

    reuse_mask = (cut_idx == resp_len)
    need_mask  = ~reuse_mask
    idx_reuse  = torch.nonzero(reuse_mask, as_tuple=False).squeeze(-1)
    idx_need   = torch.nonzero(need_mask,  as_tuple=False).squeeze(-1)

    # note: saved tokens ≈ accepted prefix = cut_idx
    saved_tokens = cut_idx.to(torch.float32)
    metrics = {
        "spec/skip_ratio":       reuse_mask.float().mean().item(),
        "spec/cont_ratio":       need_mask.float().mean().item(),
        "spec/avg_cut_idx":      cut_idx.float().mean().item(),
        "spec/avg_resp_len":     resp_len.float().mean().item(),
        "spec/avg_saved_tokens": saved_tokens.float().mean().item(),
        "spec/scale": float(scale),
    }
    if isinstance(bias, torch.Tensor):
        valid_f = valid.float()
        denom = valid_f.sum().clamp(min=1.0)
        metrics["spec/bias_mean"] = (bias.to(torch.float32) * valid_f).sum().item() / denom.item()
        metrics["spec/dynamic_lenience"] = 1.0
    else:
        metrics["spec/bias"] = float(bias)
        metrics["spec/dynamic_lenience"] = 0.0
    if extra_metrics:
        metrics.update(extra_metrics)

    return {
        "cut_idx": cut_idx,
        "idx_reuse": idx_reuse, "idx_need": idx_need,
        "resp_len": resp_len,
        "per_request_max_new_tokens": (R - cut_idx).to(torch.long),
        "metrics": metrics
        
    }


@torch.no_grad()
def spec_cut_with_dynamic_lenience(
    old_logp: torch.Tensor,
    new_logp: torch.Tensor,
    response_mask: torch.Tensor,
    entropy: torch.Tensor,
    *,
    l_base: float = 0.5,
    pos_decay_gamma: float = 0.01,
    entropy_beta: float = 1.0,
    entropy_spike_beta: float = 2.0,
    min_l: float = 0.0,
    max_l: float | None = None,
    pos_normalize: bool = False,
    pos_warmup_ratio: float = 0.0,
    pos_abs_decay_gamma: float = 0.0,
    entropy_norm: float | None = None,
    static_mix: float = 0.0,
    scale: float = 1.0,
    p_abs_thresh: float | None = None,
    seed: int | None = None,
):
    """Speculative cut with l_t = f(t, H(y_t)): position decay + entropy modulation."""
    bias, dyn_metrics = compute_dynamic_lenience_bias(
        response_mask=response_mask,
        entropy=entropy,
        l_base=l_base,
        pos_decay_gamma=pos_decay_gamma,
        entropy_beta=entropy_beta,
        entropy_spike_beta=entropy_spike_beta,
        min_l=min_l,
        max_l=max_l,
        pos_normalize=pos_normalize,
        pos_warmup_ratio=pos_warmup_ratio,
        pos_abs_decay_gamma=pos_abs_decay_gamma,
        entropy_norm=entropy_norm,
        static_mix=static_mix,
    )
    return spec_cut_with_knobs(
        old_logp=old_logp,
        new_logp=new_logp,
        response_mask=response_mask,
        bias=bias,
        scale=scale,
        p_abs_thresh=p_abs_thresh,
        seed=seed,
        extra_metrics=dyn_metrics,
    )


@torch.no_grad()
def rand_reuse_cut(
    old_logp: torch.Tensor,          # [B,R] 
    new_logp: torch.Tensor,          # [B,R]
    response_mask: torch.Tensor,     # [B,R]
    *,
    reuse_prob: float,               # ∈[0,1]
    seed: int | None = None,
):
    # ---- basic shape check ----
    assert response_mask.dim() == 2
    B, R = response_mask.shape
    reuse_prob = float(max(0.0, min(1.0, reuse_prob)))  # clamp to [0,1]

    valid    = response_mask.bool()
    resp_len = valid.sum(dim=1).to(torch.long)          # [B]

    # ---- randomly select rows with probability reuse_prob ----
    # only need per-row random number: reuse -> cut_idx=resp_len; otherwise -> cut_idx=0
    # use new_logp's dtype/device to produce random number, ensure device/precision consistency
    row_rand  = _rand_like_compat(new_logp[:, :1], seed=seed).squeeze(-1)  # [B]
    reuse_mask = (row_rand < reuse_prob)                                    # [B] bool
    need_mask  = ~reuse_mask

    # ---- calculate cut_idx / idx_* / per_request_max_new_tokens----
    zero_like = torch.zeros_like(resp_len)
    cut_idx   = torch.where(reuse_mask, resp_len, zero_like)                # [B]

    # ---- additional check: ensure cut_idx is in valid range ----
    cut_idx = cut_idx.clamp(min=torch.tensor([0] * resp_len.shape[0]), max=resp_len)  # ensure cut_idx is in valid range

    idx_reuse = torch.nonzero(reuse_mask, as_tuple=False).squeeze(-1)       # [Nr]
    idx_need  = torch.nonzero(need_mask,  as_tuple=False).squeeze(-1)       # [Nn]
    per_request_max_new_tokens = (R - cut_idx).to(torch.long)               # [B]

    # ---- calculate metrics (keep spec/* names, avoid downstream changes)----
    # "saved tokens" use the same definition as spec_cut_with_knobs: saved ≈ accepted prefix = cut_idx
    saved_tokens = cut_idx.to(torch.float32)
    metrics = {
        "spec/skip_ratio":       reuse_mask.float().mean().item(),
        "spec/cont_ratio":       need_mask.float().mean().item(),
        "spec/avg_cut_idx":      cut_idx.float().mean().item(),
        "spec/avg_resp_len":     resp_len.float().mean().item(),
        "spec/avg_saved_tokens": saved_tokens.float().mean().item(),
        "spec/random_reuse_p":   float(reuse_prob),
    }

    return {
        "cut_idx": cut_idx,                           # [B] long
        "resp_len": resp_len,                         # [B] long
        "idx_reuse": idx_reuse, "idx_need": idx_need, # 1D long
        "per_request_max_new_tokens": per_request_max_new_tokens,  # [B] long
        "metrics": metrics,
    }

@torch.no_grad()
def rand_reuse_all_cut(
    old_logp: torch.Tensor,          # [B,R]
    new_logp: torch.Tensor,          # [B,R]
    response_mask: torch.Tensor,     # [B,R]
    *,
    reuse_prob: float,               # probability to randomly select truncation for all data
    seed: int | None = None,
):
    # ---- basic shape check ----
    assert response_mask.dim() == 2
    B, R = response_mask.shape
    reuse_prob = float(max(0.0, min(1.0, reuse_prob)))  # clamp to [0,1]

    valid    = response_mask.bool()
    resp_len = valid.sum(dim=1).to(torch.long)          # [B]

    # ---- randomly select truncation point with probability reuse_prob ----
    # use new_logp's dtype/device to produce random number, ensure device/precision consistency
    row_rand  = _rand_like_compat(new_logp[:, :1], seed=seed).squeeze(-1)  # [B]
    cut_idx   = torch.floor(row_rand * resp_len.to(torch.float32)).to(torch.long)  # [B]
    
    # ensure cut_idx is in valid range

    cut_idx = cut_idx.clamp(min=torch.tensor([0] * resp_len.shape[0]), max=resp_len)  # ensure cut_idx is in valid range

    # ---- calculate idx_* / per_request_max_new_tokens (align with spec_*)----
    reuse_mask = (cut_idx == resp_len)                       # [B] bool
    need_mask  = ~reuse_mask                                 # [B] bool
    idx_reuse  = torch.nonzero(reuse_mask, as_tuple=False).squeeze(-1)  # [Nr]
    idx_need   = torch.nonzero(need_mask,  as_tuple=False).squeeze(-1)  # [Nn]
    per_request_max_new_tokens = (R - cut_idx).to(torch.long)  # [B]

    # ---- calculate metrics (keep spec/* names, avoid downstream changes)----
    saved_tokens = cut_idx.to(torch.float32)
    metrics = {
        "spec/skip_ratio":       reuse_mask.float().mean().item(),
        "spec/cont_ratio":       need_mask.float().mean().item(),
        "spec/avg_cut_idx":      cut_idx.float().mean().item(),
        "spec/avg_resp_len":     resp_len.float().mean().item(),
        "spec/avg_saved_tokens": saved_tokens.float().mean().item(),
        "spec/random_reuse_all_p":   float(reuse_prob),  # new: random truncation probability
    }

    return {
        "cut_idx": cut_idx,                           # [B] long
        "resp_len": resp_len,                         # [B] long
        "idx_reuse": idx_reuse, "idx_need": idx_need, # 1D long
        "per_request_max_new_tokens": per_request_max_new_tokens,  # [B] long
        "metrics": metrics,
    }



def build_ctx(p_ids, p_msk, p_pos,
                      response_ids,          # [N, R]
                      cut_idx,               # [N]
                      pad_id: int):
    # convention: p_ids/msk/pos shape are [N, P] (sub-batch of idx_need from gen_batch)
    N, P = p_ids.shape
    R    = response_ids.shape[1]
    k_vec = cut_idx.clamp(min=0, max=R)          # [N]
    max_k = int(k_vec.max().item()) if N > 0 else 0
    ctx_len = P + max_k

    # calculate actual length of each prompt (right-aligned non-pad segment)
    Lp = p_msk.sum(dim=1)                         # [N]
    start = ctx_len - (Lp + k_vec)                # [N] length of left pad

    # prepare column index [ctx_len]
    col = torch.arange(ctx_len, device=p_ids.device).unsqueeze(0)   # [1, ctx_len]
    start_ = start.unsqueeze(1)                                     # [N,1]
    Lp_    = Lp.unsqueeze(1)
    k_     = k_vec.unsqueeze(1)

    # 1) boolean mask and source column for prompt segment
    prom_mask = (col >= start_) & (col < start_ + Lp_)              # [N, ctx_len]
    # map columns of ctx back to columns of p_ids: right-aligned with Lp
    src_prom_col = (P - Lp_ ) + (col - start_)                      # [N, ctx_len]
    src_prom_col = src_prom_col.clamp(0, P-1)

    # 2) boolean mask and source column for prefix segment
    pref_mask = (col >= start_ + Lp_) & (col < start_ + Lp_ + k_)   # [N, ctx_len]
    # first cut old responses of each row to max_k, for gather
    resp_cut = response_ids[:, :max_k]                              # [N, max_k]
    src_pref_col = (col - (start_ + Lp_)).clamp(0, max_k-1)         # [N, ctx_len]

    # 3) assemble ctx_ids (default full pad, then fill two segments with where)
    ctx_ids = torch.full((N, ctx_len), pad_id, dtype=p_ids.dtype, device=p_ids.device)
    # prompt segment from the tail of p_ids
    prom_vals = torch.gather(p_ids, 1, src_prom_col)                # [N, ctx_len]
    ctx_ids = torch.where(prom_mask, prom_vals, ctx_ids)
    # prefix segment from response prefix
    pref_vals = torch.gather(resp_cut, 1, src_pref_col)             # [N, ctx_len]
    ctx_ids = torch.where(pref_mask, pref_vals, ctx_ids)

    # 4) attention_mask
    ctx_msk = (prom_mask | pref_mask).to(p_msk.dtype)               # [N, ctx_len]

    # 5) position_ids (prompt segment copy original position, prefix segment increment)
    ctx_pos = torch.zeros((N, ctx_len), dtype=p_pos.dtype, device=p_pos.device)
    prom_pos_vals = torch.gather(p_pos, 1, src_prom_col)            # [N, ctx_len]
    ctx_pos = torch.where(prom_mask, prom_pos_vals, ctx_pos)

    last_pos = p_pos[:, -1].unsqueeze(1)                            # [N,1] original right end position
    ar = torch.arange(1, max_k+1, device=p_pos.device).unsqueeze(0) # [1, max_k]
    pref_pos_table = last_pos + ar                                  # [N, max_k]
    pref_pos_vals = torch.gather(pref_pos_table, 1, src_pref_col.clamp(0, max_k-1))
    ctx_pos = torch.where(pref_mask, pref_pos_vals, ctx_pos)

    return ctx_ids, ctx_msk, ctx_pos, max_k


def align_prev_to_gen(
        *,
        prev_data: dict,
        gen_batch,
        tokenizer,
        n_repeat: int,
        log_prob_key: str = "log_probs",
):
    """
    Align tensors from a *previous rollout file* (`prev_data`) to the row-order
    of the *current* `gen_batch`, where `gen_batch` has already been
    `repeat(interleave=True)` so that **each prompt appears `n_repeat` times
    consecutively.**

    Parameters
    ----------
    prev_data : dict
        Loaded torch object, must contain:
            • prev_data["input"]       – list[str] prompt texts
            • prev_data[log_prob_key]  – Tensor [B, …]   (old log-probs, etc.)
            • prev_data[resp_len_key]  – Tensor [B]
        Row count `B` == len(gen_batch) (after repeat).
    gen_batch : DataProto
        Current batch after `.repeat(interleave=True)`.
    tokenizer : transformers.PreTrainedTokenizer
        Same tokenizer used during rollout.
    n_repeat : int
        Number of consecutive duplicates for every prompt (e.g. 8).
    log_prob_key : str
        Keys of tensors inside `prev_data` you want to align and return.

    Returns
    -------
    aligned : dict
        {
            log_prob_key : Tensor aligned to gen_batch row order,
            "perm"       : LongTensor row-index permutation that did the trick
        }
        If you later need `input_ids`, re-encode on-the-fly from
        `[prev_data["input"][i] for i in perm]`.
    """
    # ---------- reference order (deduped) ----------
    ref_prompts = tokenizer.batch_decode(
        gen_batch.batch["input_ids"][::n_repeat],  # take first row of each block
        skip_special_tokens=True,
    )

    # ---------- build prompt -> deque[row_ids] -----

    bucket = defaultdict(deque)
    for idx, txt in enumerate(prev_data["input"]):
        bucket[txt].append(idx)

    # ---------- pick rows block-by-block -----------
    perm_rows = []
    for txt in ref_prompts:
        if len(bucket[txt]) < n_repeat:
            raise ValueError(
                f"Prompt «{txt[:60]}…» appears fewer than {n_repeat} times "
                "in prev_data – cannot align."
            )
        for _ in range(n_repeat):
            perm_rows.append(bucket[txt].popleft())

    perm = torch.tensor(perm_rows, dtype=torch.long)

    # ---------- index-select tensors ---------------
    aligned = {
        log_prob_key: prev_data[log_prob_key].index_select(0, perm),
        "perm": perm,
    }
    return aligned

