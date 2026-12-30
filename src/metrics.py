from __future__ import annotations
import torch

def sequence_match_rate(s1: torch.Tensor, s2: torch.Tensor) -> float:
    assert s1.shape == s2.shape, 'sequences must have equal length'
    return float((s1 == s2).float().mean())

def set_iou(s1: torch.Tensor, s2: torch.Tensor) -> float:
    a = set(s1.tolist())
    b = set(s2.tolist())
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 1.0

def recall(reference: torch.Tensor, prediction: torch.Tensor) -> float:
    ref = set(reference.tolist())
    pred = set(prediction.tolist())
    return len(ref & pred) / len(ref) if len(ref) > 0 else 1.0

def precision(reference: torch.Tensor, prediction: torch.Tensor) -> float:
    ref = set(reference.tolist())
    pred = set(prediction.tolist())
    return len(ref & pred) / len(pred) if len(pred) > 0 else 1.0

def f1_score(reference: torch.Tensor, prediction: torch.Tensor) -> float:
    p = precision(reference, prediction)
    r = recall(reference, prediction)
    return 2.0 * p * r / (p + r) if p + r > 0.0 else 0.0

def _nn_distances(pts: torch.Tensor, sample_idx: torch.Tensor) -> torch.Tensor:
    samples = pts[sample_idx]
    diff = pts.unsqueeze(1) - samples.unsqueeze(0)
    sq = (diff * diff).sum(dim=2)
    return sq.min(dim=1).values

def coverage_distances(pts: torch.Tensor, sample_idx: torch.Tensor) -> torch.Tensor:
    return _nn_distances(pts, sample_idx).sqrt()

def sample_kdistances(pts: torch.Tensor, sample_idx: torch.Tensor, k: int=2) -> torch.Tensor:
    k = int(k)
    samples = pts[sample_idx]
    n_samples = int(samples.shape[0])
    if n_samples < 2:
        return torch.zeros((n_samples,), dtype=pts.dtype, device=pts.device)
    if not 1 <= k < n_samples:
        raise ValueError(f'k must be in [1, {n_samples}), got {k}')
    sq = torch.cdist(samples.float(), samples.float(), p=2).pow(2)
    sq.fill_diagonal_(float('inf'))
    return sq.kthvalue(k, dim=1).values.sqrt()

def coverage_mean(pts: torch.Tensor, sample_idx: torch.Tensor) -> float:
    return float(coverage_distances(pts, sample_idx).mean())

def coverage_rmse(pts: torch.Tensor, sample_idx: torch.Tensor) -> float:
    d = coverage_distances(pts, sample_idx)
    return float((d * d).mean().sqrt())

def coverage_quantile(pts: torch.Tensor, sample_idx: torch.Tensor, q: float=0.95) -> float:
    if not 0.0 <= float(q) <= 1.0:
        raise ValueError(f'coverage quantile q must be in [0, 1], got {q}')
    return float(torch.quantile(coverage_distances(pts, sample_idx), float(q)))

def coverage_max(pts: torch.Tensor, sample_idx: torch.Tensor) -> float:
    return float(coverage_distances(pts, sample_idx).max())

def chamfer_distance(pts: torch.Tensor, idx1: torch.Tensor, idx2: torch.Tensor) -> float:
    A = pts[idx1]
    B = pts[idx2]
    diff_ab = A.unsqueeze(1) - B.unsqueeze(0)
    sq_ab = (diff_ab * diff_ab).sum(2)
    cd_a2b = sq_ab.min(1).values.sqrt().mean()
    cd_b2a = sq_ab.min(0).values.sqrt().mean()
    return float(cd_a2b + cd_b2a)

def compute_all(pts: torch.Tensor, reference: torch.Tensor, prediction: torch.Tensor) -> dict:
    ref_cov_mean = coverage_mean(pts, reference)
    pred_cov_mean = coverage_mean(pts, prediction)
    ref_cov_max = coverage_max(pts, reference)
    pred_cov_max = coverage_max(pts, prediction)
    return {'seq_match': sequence_match_rate(reference, prediction), 'set_iou': set_iou(reference, prediction), 'recall': recall(reference, prediction), 'precision': precision(reference, prediction), 'f1': f1_score(reference, prediction), 'coverage_mean': pred_cov_mean, 'coverage_rmse': coverage_rmse(pts, prediction), 'coverage_p95': coverage_quantile(pts, prediction, 0.95), 'coverage_max': pred_cov_max, 'reference_coverage_mean': ref_cov_mean, 'reference_coverage_max': ref_cov_max, 'coverage_mean_ratio': pred_cov_mean / ref_cov_mean if ref_cov_mean > 0.0 else 1.0, 'coverage_max_ratio': pred_cov_max / ref_cov_max if ref_cov_max > 0.0 else 1.0, 'chamfer': chamfer_distance(pts, reference, prediction)}
