"""Module 4: Bit-exact Numba O(N log N) parallel multi-sample vegaMC segmentation.

Algorithmically aligned line-for-line with SCEVAN v1.0.3:
- `src/vegaMC.c` (float32 greedy variational binary max-heap merging)
- `src/run_vegaMC.c` (chromosome-independent segmentation, aberration matrices,
  quantized bootstrap p-values, and `bps > min_region_bp_size` output filtering)
- `R/vegaMC.R` (`vegaMC_R`, `getBreaksVegaMC`)

Key CPU optimizations (zero mathematical drift):
1. Replaces `node_find()`'s O(N) linear heap scan with an O(1) index array
   `heap_pos[id]`, cutting total heap complexity from O(N^2) to O(N log N) while
   maintaining the exact heap array state and bit-exact merge trajectory.
2. Executes all chromosomes concurrently via `@numba.njit(parallel=True)`
   (`prange`), using probe-major contiguous `float32` buffers for L1 cache
   locality and eliminating disk TSV round-trips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd

from scevanpy._threads import scevan_threads


# ==============================================================================
# 数据结构定义
# ==============================================================================


@dataclass
class VegaMCResult:
    """Output of `run_vegamc`, matching `vegaMC_R` table and `getBreaksVegaMC`."""

    segmentation: pd.DataFrame  # Filtered segmentation table (bps > min_region_bp_size)
    breaks_1based: np.ndarray  # 1-based sorted unique breakpoints [1, ..., n_genes]
    seg_starts_0based: np.ndarray  # 0-based inclusive start indices per segment
    seg_ends_0based: np.ndarray  # 0-based exclusive end indices per segment


# ==============================================================================
# 核心 Numba 算子：1-based 索引最大堆（严格对齐 vegaMC.c 语义与 float32 精度）
# ==============================================================================


@numba.njit(inline="always")
def _compare_priority(p1: np.float32, id1: np.int32, p2: np.float32, id2: np.int32) -> bool:
    """Match `compare_priority` in vegaMC.c:346-359 (higher p first; tie -> smaller id)."""
    if p1 > p2:
        return True
    if p1 < p2:
        return False
    return id1 < id2


@numba.njit(inline="always")
def _heapify(
    heap_p: np.ndarray,
    heap_id: np.ndarray,
    heap_pos: np.ndarray,
    heap_size: np.int32,
    i: np.int32,
) -> None:
    """Iterative sift-down maintaining `heap_pos[node_id] = slot`."""
    while True:
        left = 2 * i
        right = left + 1
        largest = i
        if left <= heap_size and _compare_priority(
            heap_p[left], heap_id[left], heap_p[largest], heap_id[largest]
        ):
            largest = left
        if right <= heap_size and _compare_priority(
            heap_p[right], heap_id[right], heap_p[largest], heap_id[largest]
        ):
            largest = right
        if largest == i:
            break
        tp = heap_p[i]
        tid = heap_id[i]
        heap_p[i] = heap_p[largest]
        heap_id[i] = heap_id[largest]
        heap_p[largest] = tp
        heap_id[largest] = tid
        heap_pos[heap_id[i]] = i
        heap_pos[heap_id[largest]] = largest
        i = largest


@numba.njit(inline="always")
def _heap_insert(
    heap_p: np.ndarray,
    heap_id: np.ndarray,
    heap_pos: np.ndarray,
    heap_size: np.int32,
    key_p: np.float32,
    key_id: np.int32,
) -> np.int32:
    """Insert node into 1-indexed binary max-heap and return new `heap_size`."""
    heap_size = np.int32(heap_size + 1)
    i = heap_size
    while i > 1:
        parent = i >> 1
        if _compare_priority(key_p, key_id, heap_p[parent], heap_id[parent]):
            heap_p[i] = heap_p[parent]
            heap_id[i] = heap_id[parent]
            heap_pos[heap_id[i]] = i
            i = parent
        else:
            break
    heap_p[i] = key_p
    heap_id[i] = key_id
    heap_pos[key_id] = i
    return heap_size


@numba.njit(inline="always")
def _heap_extract_max(
    heap_p: np.ndarray,
    heap_id: np.ndarray,
    heap_pos: np.ndarray,
    heap_size: np.int32,
) -> tuple[np.float32, np.int32, np.int32]:
    """Pop max element from 1-indexed binary max-heap."""
    max_p = heap_p[1]
    max_id = heap_id[1]
    heap_pos[max_id] = np.int32(-1)
    last_p = heap_p[heap_size]
    last_id = heap_id[heap_size]
    heap_size = np.int32(heap_size - 1)
    if heap_size >= 1:
        heap_p[1] = last_p
        heap_id[1] = last_id
        heap_pos[last_id] = np.int32(1)
        _heapify(heap_p, heap_id, heap_pos, heap_size, np.int32(1))
    return max_p, max_id, heap_size


@numba.njit(inline="always")
def _heap_delete(
    heap_p: np.ndarray,
    heap_id: np.ndarray,
    heap_pos: np.ndarray,
    heap_size: np.int32,
    idx: np.int32,
) -> np.int32:
    """Delete element at 1-based slot `idx` (mirrors vegaMC.c:233-255)."""
    del_id = heap_id[idx]
    heap_pos[del_id] = np.int32(-1)
    last_p = heap_p[heap_size]
    last_id = heap_id[heap_size]
    heap_size = np.int32(heap_size - 1)
    if idx <= heap_size:
        heap_p[idx] = last_p
        heap_id[idx] = last_id
        heap_pos[last_id] = idx
        _heapify(heap_p, heap_id, heap_pos, heap_size, idx)
    return heap_size


@numba.njit(inline="always")
def _update_priority(
    brk_sum: np.ndarray,
    brk_size: np.ndarray,
    brk_prev: np.ndarray,
    idx: np.int32,
    n_samples: np.int32,
) -> np.float32:
    """Compute negative merge cost `-lambda` (mirrors `update_priority`, vegaMC.c:553-587)."""
    if idx == 0:
        return np.float32(-1.0)

    prev_id = brk_prev[idx]
    prev_size = brk_size[prev_id]
    curr_size = brk_size[idx]
    inv_prev = np.float32(prev_size)
    inv_curr = np.float32(curr_size)

    second_term = np.float32(0.0)
    for j in range(n_samples):
        prev_mean = np.float32(brk_sum[prev_id, j] / inv_prev)
        curr_mean = np.float32(brk_sum[idx, j] / inv_curr)
        diff = np.float32(prev_mean - curr_mean)
        if diff < np.float32(0.0):
            diff = np.float32(-diff)
        # Matches C: second_term += (float) pow(tmp, 2) * weight[i] (weight=1.0f)
        sq = np.float32(float(diff) * float(diff))
        second_term = np.float32(second_term + sq)

    first_term = np.float32(
        np.float32(float(prev_size) * float(curr_size))
        / np.float32(prev_size + curr_size)
    )
    lam = np.float32(first_term * second_term)
    return np.float32(-lam)


@numba.njit(cache=True)
def _segment_single_chromosome(
    lrr: np.ndarray,
    start_chr: np.int32,
    end_chr: np.int32,
    beta_scaled: np.float32,
    out_start: np.ndarray,
    out_end: np.ndarray,
    out_size: np.ndarray,
    out_mean: np.ndarray,
) -> np.int32:
    """Run exact vegaMC segmentation on one chromosome slice `[start_chr, end_chr]`."""
    np_chr = np.int32(end_chr - start_chr + 1)
    n_samples = np.int32(lrr.shape[1])

    if np_chr <= 1:
        out_start[0] = start_chr
        out_end[0] = end_chr
        out_size[0] = np_chr
        s_val = np.float32(0.0)
        for j in range(n_samples):
            s_val = np.float32(s_val + lrr[start_chr, j])
        out_mean[0] = np.float32(s_val / np.float32(n_samples))
        return np.int32(1)

    # 1. Per-sample float32 unbiased std across probes in this chromosome (run_vegaMC.c:666-686)
    tmp_sd = np.float32(0.0)
    f_np = np.float32(np_chr)
    denom_std = float(np_chr - 1)
    for j in range(n_samples):
        s_mean = np.float32(0.0)
        for k in range(np_chr):
            s_mean = np.float32(s_mean + lrr[start_chr + k, j])
        m = np.float32(s_mean / f_np)
        s_var = np.float32(0.0)
        for k in range(np_chr):
            d = np.float32(lrr[start_chr + k, j] - m)
            s_var = np.float32(float(s_var) + float(d) * float(d))
        sd_j = np.float32(math.sqrt(float(s_var) / denom_std))
        tmp_sd = np.float32(tmp_sd + sd_j)

    stop_lambda_gradient = np.float32(
        np.float32(tmp_sd / np.float32(n_samples)) * beta_scaled
    )

    # 2. Initialize doubly-linked breakpoints and indexed binary max-heap
    brk_p = np.empty(np_chr + 1, dtype=np.float32)
    brk_size = np.empty(np_chr + 1, dtype=np.int32)
    brk_prev = np.empty(np_chr + 1, dtype=np.int32)
    brk_next = np.empty(np_chr + 1, dtype=np.int32)
    brk_sum = np.empty((np_chr + 1, n_samples), dtype=np.float32)

    heap_p = np.empty(np_chr, dtype=np.float32)
    heap_id = np.empty(np_chr, dtype=np.int32)
    heap_pos = np.full(np_chr + 1, np.int32(-1), dtype=np.int32)
    heap_size = np.int32(0)

    # Breakpoint 0: matches vegaMC.c:602-607 (floor(val * 1000) / 1000 quirk!)
    brk_p[0] = np.float32(-1.0)
    brk_size[0] = np.int32(1)
    brk_prev[0] = np.int32(-1)
    brk_next[0] = np.int32(1)
    for j in range(n_samples):
        brk_sum[0, j] = np.float32(math.floor(float(lrr[start_chr, j]) * 1000.0) / 1000.0)

    # Closure breakpoint np_chr (vegaMC.c:609-616)
    brk_p[np_chr] = np.float32(-1.0)
    brk_size[np_chr] = np.int32(-1)
    brk_prev[np_chr] = np.int32(-1)
    brk_next[np_chr] = np.int32(-1)
    for j in range(n_samples):
        brk_sum[np_chr, j] = np.float32(-1.0)

    # Trivial segmentation for probes 1 .. np_chr - 1 (vegaMC.c:621-646)
    for i in range(1, np_chr):
        tmp_lambda = np.float32(0.0)
        for j in range(n_samples):
            d_prev = lrr[start_chr + i - 1, j]
            d_curr = lrr[start_chr + i, j]
            brk_sum[i, j] = d_curr
            a = np.float32(d_prev - d_curr)
            if a < np.float32(0.0):
                a = np.float32(-a)
            c_sq = np.float32(float(a) * float(a))
            tmp_lambda = np.float32(tmp_lambda + c_sq)
        tmp_lambda = np.float32(0.5 * float(tmp_lambda))
        neg_lam = np.float32(-tmp_lambda)
        brk_p[i] = neg_lam
        brk_size[i] = np.int32(1)
        brk_prev[i] = np.int32(i - 1)
        brk_next[i] = np.int32(i + 1)
        heap_size = _heap_insert(heap_p, heap_id, heap_pos, heap_size, neg_lam, np.int32(i))

    # 3. Variational greedy merging loop (vegaMC.c:457-523)
    # Note EPSILON = 0.01 (double literal in C) -> cast result back to float32
    lam = np.float32(float(heap_p[1]) - 0.01)
    lam_grad = np.float32(abs(float(lam)))

    while heap_size > 0 and lam_grad <= stop_lambda_gradient:
        while heap_size > 0 and heap_p[1] > lam:
            max_p, max_id, heap_size = _heap_extract_max(heap_p, heap_id, heap_pos, heap_size)

            if max_p > brk_p[max_id] and brk_p[max_id] < lam:
                heap_size = _heap_insert(heap_p, heap_id, heap_pos, heap_size, brk_p[max_id], max_id)
            else:
                prev_id = brk_prev[max_id]
                next_id = brk_next[max_id]
                brk_next[prev_id] = next_id
                brk_prev[next_id] = prev_id

                for j in range(n_samples):
                    brk_sum[prev_id, j] = np.float32(brk_sum[prev_id, j] + brk_sum[max_id, j])
                brk_size[prev_id] = np.int32(brk_size[prev_id] + brk_size[max_id])

                tmp_lambda = _update_priority(brk_sum, brk_size, brk_prev, prev_id, n_samples)
                if prev_id > 0:
                    node_idx = heap_pos[prev_id]
                    heap_size = _heap_delete(heap_p, heap_id, heap_pos, heap_size, node_idx)
                    heap_size = _heap_insert(heap_p, heap_id, heap_pos, heap_size, tmp_lambda, prev_id)
                brk_p[prev_id] = tmp_lambda

                if next_id < np_chr:
                    tmp_lambda = _update_priority(brk_sum, brk_size, brk_prev, next_id, n_samples)
                    node_idx = heap_pos[next_id]
                    heap_size = _heap_delete(heap_p, heap_id, heap_pos, heap_size, node_idx)
                    heap_size = _heap_insert(heap_p, heap_id, heap_pos, heap_size, tmp_lambda, next_id)
                brk_p[next_id] = tmp_lambda

        if heap_size > 0:
            lam_grad = np.float32(lam - heap_p[1])
            lam = np.float32(float(heap_p[1]) - 0.01)

    # 4. Walk linked list to emit segmented regions (vegaMC.c:526-544)
    i = np.int32(0)
    reg = np.int32(0)
    f_ns = np.float32(n_samples)
    while i < np_chr:
        nxt = brk_next[i]
        sz = brk_size[i]
        out_start[reg] = np.int32(start_chr + i)
        out_end[reg] = np.int32(start_chr + nxt - 1)
        out_size[reg] = sz
        f_sz = np.float32(sz)
        mean_acc = np.float32(0.0)
        for j in range(n_samples):
            mean_acc = np.float32(mean_acc + np.float32(brk_sum[i, j] / f_sz))
        out_mean[reg] = np.float32(mean_acc / f_ns)
        reg = np.int32(reg + 1)
        i = nxt

    return reg


@numba.njit(parallel=True, cache=True)
def _segment_all_chromosomes(
    lrr: np.ndarray,
    chr_starts: np.ndarray,
    chr_ends: np.ndarray,
    beta_scaled: np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run `_segment_single_chromosome` concurrently across all chromosomes."""
    n_chr = chr_starts.shape[0]
    n_probes = lrr.shape[0]

    # Preallocate flat per-probe output slots (worst case n_reg == np_chr per chr)
    all_start = np.empty(n_probes, dtype=np.int32)
    all_end = np.empty(n_probes, dtype=np.int32)
    all_size = np.empty(n_probes, dtype=np.int32)
    all_mean = np.empty(n_probes, dtype=np.float32)
    n_regs = np.empty(n_chr, dtype=np.int32)

    for c in numba.prange(n_chr):
        sc = chr_starts[c]
        ec = chr_ends[c]
        n_regs[c] = _segment_single_chromosome(
            lrr,
            sc,
            ec,
            beta_scaled,
            all_start[sc : ec + 1],
            all_end[sc : ec + 1],
            all_size[sc : ec + 1],
            all_mean[sc : ec + 1],
        )

    # Compact into dense segment arrays preserving chromosome order
    total_regs = np.int32(0)
    for c in range(n_chr):
        total_regs = np.int32(total_regs + n_regs[c])

    seg_chr_idx = np.empty(total_regs, dtype=np.int32)
    seg_start = np.empty(total_regs, dtype=np.int32)
    seg_end = np.empty(total_regs, dtype=np.int32)
    seg_size = np.empty(total_regs, dtype=np.int32)
    seg_mean = np.empty(total_regs, dtype=np.float32)

    pos = np.int32(0)
    for c in range(n_chr):
        sc = chr_starts[c]
        nr = n_regs[c]
        for k in range(nr):
            seg_chr_idx[pos] = np.int32(c)
            seg_start[pos] = all_start[sc + k]
            seg_end[pos] = all_end[sc + k]
            seg_size[pos] = all_size[sc + k]
            seg_mean[pos] = all_mean[sc + k]
            pos = np.int32(pos + 1)

    return seg_chr_idx, seg_start, seg_end, seg_size, seg_mean


@numba.njit(parallel=True, cache=True)
def _compute_aberration_stats(
    lrr: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
    seg_size: np.ndarray,
    loss_threshold: np.float32,
    gain_threshold: np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-segment loss/gain counts & means and per-sample counts (run_vegaMC.c:293-376)."""
    n_seg = seg_start.shape[0]
    n_samples = lrr.shape[1]

    seg_loss_cnt = np.zeros(n_seg, dtype=np.int32)
    seg_gain_cnt = np.zeros(n_seg, dtype=np.int32)
    mean_loss = np.zeros(n_seg, dtype=np.float32)
    mean_gain = np.zeros(n_seg, dtype=np.float32)

    # Compact flags array (-1 loss, +1 gain, 0 neutral) avoids atomic contention
    flags = np.zeros((n_seg, n_samples), dtype=np.int8)

    for s in numba.prange(n_seg):
        st = seg_start[s]
        en = seg_end[s]
        sz = np.float32(seg_size[s])
        nl = np.int32(0)
        ng = np.int32(0)
        ml = np.float32(0.0)
        mg = np.float32(0.0)
        for j in range(n_samples):
            acc = np.float32(0.0)
            for i in range(st, en + 1):
                acc = np.float32(acc + lrr[i, j])
            m = np.float32(acc / sz)
            if m < loss_threshold:
                nl = np.int32(nl + 1)
                ml = np.float32(ml + m)
                flags[s, j] = np.int8(-1)
            elif m > gain_threshold:
                ng = np.int32(ng + 1)
                mg = np.float32(mg + m)
                flags[s, j] = np.int8(1)
        seg_loss_cnt[s] = nl
        seg_gain_cnt[s] = ng
        if nl > 0:
            mean_loss[s] = np.float32(ml / np.float32(nl))
        if ng > 0:
            mean_gain[s] = np.float32(mg / np.float32(ng))

    num_loss_sample = np.zeros(n_samples, dtype=np.int32)
    num_gain_sample = np.zeros(n_samples, dtype=np.int32)
    for j in numba.prange(n_samples):
        cl = np.int32(0)
        cg = np.int32(0)
        for s in range(n_seg):
            f = flags[s, j]
            if f == -1:
                cl = np.int32(cl + 1)
            elif f == 1:
                cg = np.int32(cg + 1)
        num_loss_sample[j] = cl
        num_gain_sample[j] = cg

    return seg_loss_cnt, seg_gain_cnt, mean_loss, mean_gain, num_loss_sample, num_gain_sample


@numba.njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    z = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    return np.uint64(z ^ (z >> np.uint64(31)))


@numba.njit(parallel=True, cache=True)
def _bootstrap_pvalues(
    num_loss_sample: np.ndarray,
    num_gain_sample: np.ndarray,
    seg_loss_cnt: np.ndarray,
    seg_gain_cnt: np.ndarray,
    n_seg: np.int32,
    bs: np.int32,
    seed: np.uint64,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel thread-invariant quantized bootstrap p-values (run_vegaMC.c:234-291)."""
    n_samples = num_loss_sample.shape[0]
    theta_loss = np.empty(n_samples, dtype=np.float32)
    theta_gain = np.empty(n_samples, dtype=np.float32)
    f_nseg = np.float32(n_seg)
    for j in range(n_samples):
        theta_loss[j] = np.float32(np.float32(num_loss_sample[j]) / f_nseg)
        theta_gain[j] = np.float32(np.float32(num_gain_sample[j]) / f_nseg)

    boot_loss = np.empty(bs, dtype=np.int32)
    boot_gain = np.empty(bs, dtype=np.int32)
    inv_2p53 = 1.0 / 9007199254740992.0  # 2^-53

    for k in numba.prange(bs):
        state = _splitmix64(np.uint64(seed + np.uint64(k) * np.uint64(0xD1B54A32D192ED03)))
        cl = np.int32(0)
        cg = np.int32(0)
        for j in range(n_samples):
            # Loss Bernoulli draw with 1/1000 quantization matching generate_binomial()
            state = _splitmix64(state)
            u1 = float(state >> np.uint64(11)) * inv_2p53
            r1 = np.float32(math.floor(u1 * 1000.0) / 1000.0)
            if r1 <= theta_loss[j]:
                cl = np.int32(cl + 1)

            # Gain Bernoulli draw
            state = _splitmix64(state)
            u2 = float(state >> np.uint64(11)) * inv_2p53
            r2 = np.float32(math.floor(u2 * 1000.0) / 1000.0)
            if r2 <= theta_gain[j]:
                cg = np.int32(cg + 1)

        boot_loss[k] = cl
        boot_gain[k] = cg

    null_loss = np.zeros(n_samples + 1, dtype=np.float64)
    null_gain = np.zeros(n_samples + 1, dtype=np.float64)
    for k in range(bs):
        null_loss[boot_loss[k]] += 1.0
        null_gain[boot_gain[k]] += 1.0

    # Right-tail cumulative distribution P(count >= c)
    for j in range(n_samples - 1, -1, -1):
        null_loss[j] += null_loss[j + 1]
        null_gain[j] += null_gain[j + 1]

    f_bs = float(bs)
    for j in range(n_samples + 1):
        null_loss[j] /= f_bs
        null_gain[j] /= f_bs

    seg_loss_pval = np.empty(n_seg, dtype=np.float64)
    seg_gain_pval = np.empty(n_seg, dtype=np.float64)
    for s in range(n_seg):
        seg_loss_pval[s] = null_loss[seg_loss_cnt[s]]
        seg_gain_pval[s] = null_gain[seg_gain_cnt[s]]

    return seg_loss_pval, seg_gain_pval


# ==============================================================================
# 公开接口 (`run_vegamc` / `get_breaks_vegamc`)
# ==============================================================================


def run_vegamc(
    expr_mtx: np.ndarray,
    chromosomes: np.ndarray,
    positions: np.ndarray,
    beta: float = 0.5,
    min_region_bp_size: int = 1000,
    loss_threshold: float = -0.2,
    gain_threshold: float = 0.2,
    bs: int = 1000,
    n_jobs: int | None = 16,
    random_state: int | None = 1,
) -> VegaMCResult:
    """Run bit-exact multi-sample vegaMC segmentation and breakpoint mapping.

    Parameters
    ----------
    expr_mtx
        Expression matrix of shape `(n_genes, n_cells)` sorted by `(Chr, Position)`.
    chromosomes
        Integer chromosome vector of length `n_genes` (e.g., `annot["seqnames"]`).
    positions
        Integer genomic coordinate vector of length `n_genes` (SCEVAN passes `annot["end"]`).
    beta
        Variational penalty scale (`0.5` for classification/subclones, `3.0` for clonal CN).
    min_region_bp_size
        Minimum segment span `End - Start + 1` retained in output (default `1000`).
    """
    lrr = np.ascontiguousarray(expr_mtx, dtype=np.float32)
    chr_arr = np.asarray(chromosomes, dtype=np.int32)
    pos_arr = np.asarray(positions, dtype=np.int64)
    n_probes, n_samples = lrr.shape

    if len(chr_arr) != n_probes or len(pos_arr) != n_probes:
        raise ValueError("chromosomes and positions must match expr_mtx.shape[0].")

    # Find contiguous chromosome blocks matching run_vegaMC.c:509-602
    change_idx = np.flatnonzero(chr_arr[1:] != chr_arr[:-1]) + 1
    chr_starts = np.concatenate(([0], change_idx)).astype(np.int32)
    chr_ends = np.concatenate((change_idx - 1, [n_probes - 1])).astype(np.int32)
    chr_labels = chr_arr[chr_starts]

    beta_scaled = np.float32(np.float32(beta) * np.float32(n_samples))
    seed_u64 = np.uint64(1 if random_state is None else (int(random_state) & 0xFFFFFFFFFFFFFFFF))

    with scevan_threads(n_jobs):
        seg_chr_idx, seg_start, seg_end, seg_size, seg_mean = _segment_all_chromosomes(
            lrr, chr_starts, chr_ends, beta_scaled
        )
        (
            seg_loss_cnt,
            seg_gain_cnt,
            mean_loss,
            mean_gain,
            num_loss_sample,
            num_gain_sample,
        ) = _compute_aberration_stats(
            lrr,
            seg_start,
            seg_end,
            seg_size,
            np.float32(loss_threshold),
            np.float32(gain_threshold),
        )
        seg_loss_pval, seg_gain_pval = _bootstrap_pvalues(
            num_loss_sample,
            num_gain_sample,
            seg_loss_cnt,
            seg_gain_cnt,
            np.int32(seg_start.shape[0]),
            np.int32(bs),
            seed_u64,
        )

    # Filter rows strictly AFTER computing aberration matrices & bootstrap p-values
    bp_start = pos_arr[seg_start]
    bp_end = pos_arr[seg_end]
    bp_size = bp_end - bp_start + 1
    keep = bp_size > int(min_region_bp_size)

    # Note run_vegaMC.c:477 uses (tmp->chromosome) + 1 (1..n_chromosomes); using actual
    # chr_labels[seg_chr_idx] matches 1..22 / 1..19 identically and stays safe if a chr is absent.
    k_chr = chr_labels[seg_chr_idx[keep]]
    k_start = bp_start[keep]
    k_end = bp_end[keep]
    k_bps = bp_size[keep]
    k_mean = seg_mean[keep].astype(np.float64)
    k_lpv = np.round(seg_loss_pval[keep], 5)
    k_gpv = np.round(seg_gain_pval[keep], 5)
    k_lohpv = np.ones_like(k_lpv)
    k_lfrac = seg_loss_cnt[keep].astype(np.float64) / float(n_samples)
    k_gfrac = seg_gain_cnt[keep].astype(np.float64) / float(n_samples)
    k_lohfrac = np.zeros_like(k_lfrac)
    k_ps = seg_size[keep]
    k_ml = mean_loss[keep].astype(np.float64)
    k_mg = mean_gain[keep].astype(np.float64)
    k_mloh = np.zeros_like(k_ml)

    with np.errstate(divide="ignore", invalid="ignore"):
        f_l = np.nan_to_num(k_lfrac * np.abs(k_ml) / k_ps, nan=0.0, posinf=0.0, neginf=0.0)
        f_g = np.nan_to_num(k_gfrac * np.abs(k_mg) / k_ps, nan=0.0, posinf=0.0, neginf=0.0)
        f_loh = np.zeros_like(f_l)

    seg_df = pd.DataFrame(
        {
            "Chr": k_chr,
            "Start": k_start,
            "End": k_end,
            "Size": k_bps,
            "Mean": k_mean,
            "L.pv": k_lpv,
            "G.pv": k_gpv,
            "LOH.pv": k_lohpv,
            "X..L": k_lfrac * 100.0,
            "X.G": k_gfrac * 100.0,
            "X.LOH": k_lohfrac * 100.0,
            "Probe Size": k_ps,
            "Loss Mean": k_ml,
            "Gain Mean": k_mg,
            "LOH Mean": k_mloh,
            "Focal-score Loss": f_l,
            "Focal-score Gain": f_g,
            "Focal-score LOH": f_loh,
        }
    )

    # Map (Chr, Start) back to first matching 1-based gene index (exact match
    # with R getBreaksVegaMC on overlapping 3'-end gene clusters like PCDHA, while
    # scoping per chromosome so identical coordinates across different chrs never collide)
    first_chr_pos: dict[tuple[int, int], int] = {}
    for idx_0, (ch_v, p_v) in enumerate(zip(chr_arr.tolist(), pos_arr.tolist())):
        key = (int(ch_v), int(p_v))
        if key not in first_chr_pos:
            first_chr_pos[key] = idx_0 + 1  # 1-based index
    br_raw = np.fromiter(
        (first_chr_pos[(int(ch), int(st))] for ch, st in zip(k_chr.tolist(), k_start.tolist())),
        dtype=np.int64,
        count=len(k_start),
    )
    breaks_1based = np.unique(np.concatenate(([1], br_raw, [n_probes])))

    # Convert R's startBreaks = breaks[:-1], endBreaks = [startBreaks[1:]-1, n] into 0-based slices
    starts_0 = breaks_1based[:-1] - 1
    ends_0 = np.concatenate((breaks_1based[1:-1] - 1, [n_probes]))

    return VegaMCResult(
        segmentation=seg_df,
        breaks_1based=breaks_1based,
        seg_starts_0based=starts_0,
        seg_ends_0based=ends_0,
    )
