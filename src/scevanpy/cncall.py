"""Module 6: 5-state truncated Gaussian Mixture EM copy number caller (`getCNcall`).

Algorithmically aligned line-for-line with SCEVAN v1.0.3 `R/CNcall.R`:
- Prefix-sum O(G * C) segment mean extraction in cell-major order (eliminating
  R's O(N^2) `Reduce(rbind, seg.test)` bottleneck)
- 5-state (CN = 0, 1, 2, 3, 4) truncated Gaussian EM (`getInitParameters`,
  `EStep`, `MStep`, `EM`)
- Non-truncated Gaussian posterior `argmax` and cross-cell segment mode voting
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from scevanpy.data_loader import total_autosomes


# ==============================================================================
# 数据结构与高斯密度辅助函数
# ==============================================================================


_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


@dataclass
class EMResult:
    """Fitted parameters of the 5-state truncated Gaussian EM model."""

    mean_vect: np.ndarray
    sd_vect: np.ndarray
    prior: np.ndarray
    n_iter: int
    bounds_left: np.ndarray
    bounds_right: np.ndarray


def _norm_pdf(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    if sd <= 0.0:
        return np.zeros_like(x, dtype=np.float64)
    z = (x - mu) / sd
    return (_INV_SQRT_2PI / sd) * np.exp(-0.5 * z * z)


def _norm_cdf(val: float, mu: float, sd: float) -> float:
    if sd <= 0.0:
        return 1.0 if val >= mu else 0.0
    return float(ndtr((val - mu) / sd))


# ==============================================================================
# 5 状态截断高斯混合模型 EM (`CNcall.R:2-155`)
# ==============================================================================


def get_init_parameters(
    segm_vect: np.ndarray,
    mean_vect: np.ndarray,
    sd_vect: np.ndarray,
    trunc_bound_right: float,
    trunc_bound_left: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize 5-state means, stds, and truncation intervals (`CNcall.R:2-28`)."""
    mu = np.asarray(mean_vect, dtype=np.float64).copy()
    sd = np.asarray(sd_vect, dtype=np.float64).copy()
    L = float(trunc_bound_left)
    R = float(trunc_bound_right)

    left = np.array(
        [mu[1] * 3.0, mu[1] - 3.0 * sd[1], -L, R, mu[3] + 3.0 * sd[3]],
        dtype=np.float64,
    )
    right = np.array(
        [mu[1] - 3.0 * sd[1], -L, R, mu[3] + 3.0 * sd[3], mu[3] * 3.0],
        dtype=np.float64,
    )

    for i in range(len(mu)):
        mask = (segm_vect <= right[i]) & (segm_vect >= left[i])
        cnt = int(np.sum(mask))
        if cnt == 1:
            mu[i] = float(segm_vect[mask][0])
        elif cnt > 1:
            vals = segm_vect[mask]
            mu[i] = float(np.mean(vals))
            sd[i] = float(np.std(vals, ddof=1))

    left = np.array(
        [mu[1] * 3.0, mu[1] - 3.0 * sd[1], -L, R, mu[3] + 3.0 * sd[3]],
        dtype=np.float64,
    )
    right = np.array(
        [mu[1] - 3.0 * sd[1], -L, R, mu[3] + 3.0 * sd[3], mu[3] * 3.0],
        dtype=np.float64,
    )
    return mu, sd, left, right


def get_posterior_probability(
    segm_vect: np.ndarray,
    mean_vect: np.ndarray,
    sd_vect: np.ndarray,
    prior: np.ndarray,
) -> np.ndarray:
    """Compute non-truncated Gaussian posterior probability matrix `(M, 5)` (`CNcall.R:80-88`)."""
    M = segm_vect.shape[0]
    K = mean_vect.shape[0]
    tau = np.empty((M, K), dtype=np.float64)
    for k in range(K):
        tau[:, k] = prior[k] * _norm_pdf(segm_vect, float(mean_vect[k]), float(sd_vect[k]))

    denom = tau.sum(axis=1)
    # Guard numerical 0/0 if extreme outlier underflows all 5 densities
    zero_rows = denom == 0.0
    if np.any(zero_rows):
        idx_zero = np.flatnonzero(zero_rows)
        nearest = np.argmin(np.abs(segm_vect[idx_zero, None] - mean_vect[None, :]), axis=1)
        tau[idx_zero, :] = 0.0
        tau[idx_zero, nearest] = 1.0
        denom[idx_zero] = 1.0

    return tau / denom[:, None]


def e_step(
    segm_vect: np.ndarray,
    mean_vect: np.ndarray,
    sd_vect: np.ndarray,
    prior: np.ndarray,
    bounds_left: np.ndarray,
    bounds_right: np.ndarray,
) -> np.ndarray:
    """Truncated Gaussian E-step (`CNcall.R:91-128`)."""
    M = segm_vect.shape[0]
    K = mean_vect.shape[0]
    tau = np.zeros((M, K), dtype=np.float64)

    for k in range(K):
        l_k = float(bounds_left[k])
        u_k = float(bounds_right[k])
        in_bounds = (segm_vect <= u_k) & (segm_vect >= l_k)
        if np.any(in_bounds):
            mu_k = float(mean_vect[k])
            sd_k = float(sd_vect[k])
            cdf_diff = _norm_cdf(u_k, mu_k, sd_k) - _norm_cdf(l_k, mu_k, sd_k)
            pdf_vals = _norm_pdf(segm_vect, mu_k, sd_k) * in_bounds.astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                dens = pdf_vals / cdf_diff
            dens = np.where(np.isinf(dens), 100.0, dens)
            dens = np.where(np.isnan(dens), 0.0, dens)
            tau[:, k] = prior[k] * dens

    denom = tau.sum(axis=1)
    zero_rows = denom == 0.0
    if np.any(zero_rows):
        idx_zero = np.flatnonzero(zero_rows)
        nearest = np.argmin(np.abs(segm_vect[idx_zero, None] - mean_vect[None, :]), axis=1)
        tau[idx_zero, :] = 0.0
        tau[idx_zero, nearest] = 1.0
        denom[idx_zero] = 1.0

    return tau / denom[:, None]


def m_step(
    segm_vect: np.ndarray,
    taux: np.ndarray,
    mean_vect: np.ndarray,
    sd_vect: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted Gaussian M-step (`CNcall.R:131-154`)."""
    M = float(segm_vect.shape[0])
    K = mean_vect.shape[0]
    mu_new = mean_vect.copy()
    sd_new = sd_vect.copy()
    prior_temp = taux.sum(axis=0)
    prior_new = np.full(K, 1e-6, dtype=np.float64)

    for j in range(K):
        if prior_temp[j] != 0.0:
            w = taux[:, j]
            mu_j = float(np.dot(w, segm_vect) / prior_temp[j])
            mu_new[j] = mu_j
            var_j = float(np.dot(w, (segm_vect - mu_j) ** 2) / prior_temp[j])
            s_j = float(np.sqrt(max(var_j, 0.0)))
            if s_j > 0.0:
                sd_new[j] = s_j
            prior_new[j] = prior_temp[j] / M

    prior_new /= float(np.sum(prior_new))
    return mu_new, sd_new, prior_new


def _r_likeli_objective(posterior: np.ndarray, prior: np.ndarray) -> float:
    """Match R `sum(getPosteriorProbability(...) * prior)` column-major recycling."""
    flat_f = posterior.ravel(order="F")
    prior_recycled = np.resize(prior, flat_f.size)
    return float(np.dot(flat_f, prior_recycled))


def fit_truncated_em(
    segm_vect: np.ndarray,
    mean_vect: np.ndarray,
    sd_vect: np.ndarray,
    trunc_bound_right: float,
    trunc_bound_left: float,
    prior: np.ndarray,
    max_iter: int = 100,
    threshold: float = 1e-3,
) -> EMResult:
    """Run 5-state truncated Gaussian EM matching `CNcall.R:31-64`."""
    sv = np.asarray(segm_vect, dtype=np.float64)
    mu, sd, left, right = get_init_parameters(
        sv, mean_vect, sd_vect, trunc_bound_right, trunc_bound_left
    )
    pr = np.asarray(prior, dtype=np.float64).copy()

    likeli_new = _r_likeli_objective(get_posterior_probability(sv, mu, sd, pr), pr)
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        likeli_old = likeli_new
        taux = e_step(sv, mu, sd, pr, left, right)
        mu, sd, pr = m_step(sv, taux, mu, sd)
        likeli_new = _r_likeli_objective(get_posterior_probability(sv, mu, sd, pr), pr)
        if abs(likeli_new - likeli_old) < threshold:
            break

    return EMResult(
        mean_vect=mu,
        sd_vect=sd,
        prior=pr,
        n_iter=n_iter,
        bounds_left=left,
        bounds_right=right,
    )


# ==============================================================================
# 快速前缀和片段提取与拷贝数主投票 (`getExtractSegm` + `getCallingCN` + `getCNcall`)
# ==============================================================================


def extract_segment_means(
    matrix_seg: np.ndarray,
    breaks_1based: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(n_segs, n_cells)` segment means in O(G*C) via prefix sums.

    Returns `(seg_means, starts_0based, ends_0based_exclusive)`.
    Flattening `seg_means.ravel(order='F')` produces the exact cell-major vector
    of R's `Reduce(rbind, seg.test)` without O(N^2) allocations.
    """
    X = np.asarray(matrix_seg, dtype=np.float64)
    n_genes, n_cells = X.shape
    br = np.asarray(breaks_1based, dtype=np.int64)
    starts_0 = br[:-1] - 1
    ends_0 = np.concatenate((br[1:-1] - 1, [n_genes]))

    cs = np.empty((n_genes + 1, n_cells), dtype=np.float64)
    cs[0, :] = 0.0
    np.cumsum(X, axis=0, out=cs[1:, :])

    lengths = (ends_0 - starts_0).astype(np.float64)
    seg_means = (cs[ends_0, :] - cs[starts_0, :]) / lengths[:, None]
    return seg_means, starts_0, ends_0


def get_cn_call(
    matrix_seg: np.ndarray,
    count_mtx_annot: pd.DataFrame,
    breaks_1based: np.ndarray,
    clonal: bool = False,
    organism: str = "human",
    segm_mean_vega: np.ndarray | None = None,
) -> pd.DataFrame:
    """Call integer copy-number states (0..4) per segment (mirrors `getCNcall`).

    Returns DataFrame with columns `["Chr", "Pos", "End", "CN", "segm.mean"]`.
    """
    if clonal:
        trunc_l = trunc_r = 0.05
        mean_init = np.array([-0.20, -0.10, 0.0, 0.10, 0.20], dtype=np.float64)
    else:
        trunc_l = trunc_r = 0.10
        mean_init = np.array([-0.20, -0.15, 0.0, 0.15, 0.20], dtype=np.float64)

    sd_init = np.full(5, 0.01, dtype=np.float64)
    prior_init = np.array([0.05, 0.10, 0.70, 0.10, 0.05], dtype=np.float64)

    seg_means, starts_0, ends_0 = extract_segment_means(matrix_seg, breaks_1based)
    n_segs, n_cells = seg_means.shape
    segm_vect = seg_means.ravel(order="F")  # Exact cell-major order matching R

    em_res = fit_truncated_em(
        segm_vect=segm_vect,
        mean_vect=mean_init,
        sd_vect=sd_init,
        trunc_bound_right=trunc_r,
        trunc_bound_left=trunc_l,
        prior=prior_init,
    )

    posterior = get_posterior_probability(
        segm_vect, em_res.mean_vect, em_res.sd_vect, em_res.prior
    )
    # 0..4 per (seg, cell), reshaped back to (n_segs, n_cells) in Fortran order
    cell_cn = np.argmax(posterior, axis=1).reshape((n_segs, n_cells), order="F")

    # Cross-cell mode vote per segment (ties broken toward smallest CN, matching R which.max(table))
    cn_calls = np.empty(n_segs, dtype=np.int32)
    for s in range(n_segs):
        counts = np.bincount(cell_cn[s, :], minlength=5)
        cn_calls[s] = int(np.argmax(counts))

    chrs = count_mtx_annot["seqnames"].to_numpy(dtype=np.int32)[starts_0]
    pos_start = count_mtx_annot["start"].to_numpy(dtype=np.int64)[starts_0]
    pos_end = count_mtx_annot["end"].to_numpy(dtype=np.int64)[ends_0 - 1]

    if segm_mean_vega is not None and len(segm_mean_vega) == n_segs:
        seg_mean_col = np.asarray(segm_mean_vega, dtype=np.float64)
    elif segm_mean_vega is not None and len(segm_mean_vega) + 1 == n_segs:
        # Leading filtered 1-probe segment case
        seg_mean_col = np.concatenate(([float(seg_means[0].mean())], np.asarray(segm_mean_vega, dtype=np.float64)))
    else:
        seg_mean_col = seg_means.mean(axis=1)

    return pd.DataFrame(
        {
            "Chr": chrs,
            "Pos": pos_start,
            "End": pos_end,
            "CN": cn_calls,
            "segm.mean": seg_mean_col,
        }
    )
