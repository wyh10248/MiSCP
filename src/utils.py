"""Data, graph-view and experiment utilities for MBiGT-SCL.

Every association-derived view is built from the training matrix supplied by a
fold.  This prevents held-out associations leaking through GIP, PPR, SVD, or
meta-path features during cross validation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import eigsh, svds
from sklearn.model_selection import KFold


EPS = 1e-8


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _clean_square_matrix(matrix: np.ndarray, size: int, name: str) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (size, size):
        raise ValueError(f"{name} must have shape {(size, size)}, got {matrix.shape}")
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix[matrix < 0] = 0.0
    return matrix


def load_dataset(
    dataset_root: str | Path,
    dataset: str,
    microbe_similarity_files: Sequence[str],
    disease_similarity_files: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray], Path]:
    """Load and shape-check one dataset using the repository naming scheme."""
    folder = Path(dataset_root).expanduser().resolve() / dataset
    association_path = folder / "mircobe_disease_association_matrix.csv"
    if not association_path.exists():
        raise FileNotFoundError(f"Association matrix not found: {association_path}")
    association = np.loadtxt(association_path, delimiter=",", dtype=np.float32)
    association = (np.nan_to_num(association) > 0).astype(np.float32)
    if association.ndim != 2:
        raise ValueError(f"Association matrix must be 2-D, got {association.shape}")
    n_microbes, n_diseases = association.shape

    microbe_matrices: Dict[str, np.ndarray] = {}
    for filename in microbe_similarity_files:
        path = folder / filename
        if not path.exists():
            raise FileNotFoundError(f"Microbe similarity matrix not found: {path}")
        name = Path(filename).stem
        microbe_matrices[name] = _clean_square_matrix(
            np.loadtxt(path, delimiter=",", dtype=np.float32), n_microbes, name
        )

    disease_matrices: Dict[str, np.ndarray] = {}
    for filename in disease_similarity_files:
        path = folder / filename
        if not path.exists():
            raise FileNotFoundError(f"Disease similarity matrix not found: {path}")
        name = Path(filename).stem
        disease_matrices[name] = _clean_square_matrix(
            np.loadtxt(path, delimiter=",", dtype=np.float32), n_diseases, name
        )
    return association, microbe_matrices, disease_matrices, folder


def gaussian_interaction_profile(association: np.ndarray, entity: str) -> np.ndarray:
    """Leakage-free Gaussian interaction profile similarity."""
    profiles = association if entity == "microbe" else association.T
    profiles = np.asarray(profiles, dtype=np.float32)
    squared_norm = np.sum(profiles * profiles, axis=1)
    gamma = 1.0 / max(float(np.mean(squared_norm)), EPS)
    squared_distance = (
        squared_norm[:, None] + squared_norm[None, :] - 2.0 * (profiles @ profiles.T)
    )
    return np.exp(-gamma * np.maximum(squared_distance, 0.0)).astype(np.float32)


def _scale01(matrix: np.ndarray) -> np.ndarray:
    matrix = np.nan_to_num(np.asarray(matrix, dtype=np.float32))
    matrix[matrix < 0] = 0.0
    maximum = float(matrix.max(initial=0.0))
    if maximum > EPS:
        matrix = matrix / maximum
    return matrix


def _cosine_similarity(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.maximum(norm, EPS)
    return np.clip(embedding @ embedding.T, 0.0, 1.0).astype(np.float32)


def _svd_cosine_views(association: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    matrix = sparse.csr_matrix(association, dtype=np.float32)
    max_rank = min(matrix.shape) - 1
    rank = max(1, min(int(rank), max_rank))
    try:
        u, singular, vt = svds(matrix, k=rank, which="LM", random_state=0)
        order = np.argsort(singular)[::-1]
        u, singular, vt = u[:, order], singular[order], vt[order]
    except (ValueError, RuntimeError):
        u, singular, vt = np.linalg.svd(association, full_matrices=False)
        u, singular, vt = u[:, :rank], singular[:rank], vt[:rank]
    root_s = np.sqrt(np.maximum(singular, 0.0)).astype(np.float32)
    return _cosine_similarity(u * root_s), _cosine_similarity(vt.T * root_s)


def _ppr_same_type_views(
    association: np.ndarray, restart: float = 0.15, steps: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """Truncated PPR on the bipartite graph using sparse-by-dense products."""
    n_microbes, n_diseases = association.shape
    a = sparse.csr_matrix(association, dtype=np.float32)
    zero_m = sparse.csr_matrix((n_microbes, n_microbes), dtype=np.float32)
    zero_d = sparse.csr_matrix((n_diseases, n_diseases), dtype=np.float32)
    bipartite = sparse.bmat([[zero_m, a], [a.T, zero_d]], format="csr")
    degree = np.asarray(bipartite.sum(axis=1)).ravel()
    transition = sparse.diags(1.0 / np.maximum(degree, 1.0)) @ bipartite
    total_nodes = n_microbes + n_diseases
    identity = np.eye(total_nodes, dtype=np.float32)
    power = identity
    ppr = restart * identity
    continuation = 1.0 - float(restart)
    coefficient = 1.0
    for _ in range(max(1, int(steps))):
        power = transition @ power
        coefficient *= continuation
        ppr += restart * coefficient * power
    return (
        _scale01(ppr[:n_microbes, :n_microbes]),
        _scale01(ppr[n_microbes:, n_microbes:]),
    )


def _meta_path_views(association: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """AAT/ATA co-occurrence plus second/third homogeneous meta-path powers."""
    a = sparse.csr_matrix(association, dtype=np.float32)
    microbe_co = (a @ a.T).tocsr()
    disease_co = (a.T @ a).tocsr()
    microbe_second = (microbe_co @ microbe_co).tocsr()
    disease_second = (disease_co @ disease_co).tocsr()
    microbe_third = (microbe_second @ microbe_co).tocsr()
    disease_third = (disease_second @ disease_co).tocsr()
    microbe_views = [
        _scale01(microbe_co.toarray()),
        _scale01(microbe_second.toarray()),
        _scale01(microbe_third.toarray()),
    ]
    disease_views = [
        _scale01(disease_co.toarray()),
        _scale01(disease_second.toarray()),
        _scale01(disease_third.toarray()),
    ]
    return microbe_views, disease_views


def build_multiview_collections(
    train_association: np.ndarray,
    microbe_similarities: Mapping[str, np.ndarray],
    disease_similarities: Mapping[str, np.ndarray],
    svd_rank: int = 64,
    ppr_restart: float = 0.15,
    ppr_steps: int = 6,
    recompute_gip: bool = True,
) -> Tuple[List[Tuple[str, np.ndarray]], List[Tuple[str, np.ndarray]]]:
    """Build external, co-occurrence, meta-path, PPR and SVD-cosine views."""
    a = np.asarray(train_association, dtype=np.float32)
    microbe_views: List[Tuple[str, np.ndarray]] = []
    disease_views: List[Tuple[str, np.ndarray]] = []

    for name, matrix in microbe_similarities.items():
        value = gaussian_interaction_profile(a, "microbe") if recompute_gip and "gip" in name.lower() else matrix
        microbe_views.append((name, np.asarray(value, dtype=np.float32)))
    for name, matrix in disease_similarities.items():
        value = gaussian_interaction_profile(a, "disease") if recompute_gip and "gip" in name.lower() else matrix
        disease_views.append((name, np.asarray(value, dtype=np.float32)))

    microbe_meta, disease_meta = _meta_path_views(a)
    for name, matrix in zip(("AAT_cooccurrence", "meta_path_order2", "meta_path_order3"), microbe_meta):
        microbe_views.append((name, matrix))
    for name, matrix in zip(("ATA_comorbidity", "meta_path_order2", "meta_path_order3"), disease_meta):
        disease_views.append((name, matrix))

    microbe_ppr, disease_ppr = _ppr_same_type_views(a, ppr_restart, ppr_steps)
    microbe_views.append(("bipartite_PPR", microbe_ppr))
    disease_views.append(("bipartite_PPR", disease_ppr))

    microbe_svd, disease_svd = _svd_cosine_views(a, svd_rank)
    microbe_views.append(("SVD_cosine", microbe_svd))
    disease_views.append(("SVD_cosine", disease_svd))
    return microbe_views, disease_views


def randomly_drop_views(
    views: Sequence[Tuple[str, np.ndarray]], missing_rate: float, rng: np.random.Generator
) -> List[Tuple[str, np.ndarray]]:
    if missing_rate <= 0:
        return list(views)
    keep = rng.random(len(views)) >= float(missing_rate)
    if not np.any(keep):
        keep[int(rng.integers(0, len(views)))] = True
    return [view for flag, view in zip(keep, views) if flag]


def _row_normalize_csr(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    return (sparse.diags(1.0 / np.maximum(row_sum, EPS)) @ matrix).tocsr()


def _topk_sparse(matrix: np.ndarray, top_k: int) -> sparse.csr_matrix:
    """Symmetrize, row-wise Top-k, restore symmetric support and normalize."""
    matrix = np.asarray(matrix, dtype=np.float32)
    matrix = np.nan_to_num((matrix + matrix.T) * 0.5)
    matrix[matrix < 0] = 0.0
    np.fill_diagonal(matrix, 0.0)
    n = matrix.shape[0]
    k = max(0, min(int(top_k), max(n - 1, 0)))
    if k > 0 and k < n:
        indices = np.argpartition(matrix, -k, axis=1)[:, -k:]
        rows = np.repeat(np.arange(n), k)
        cols = indices.reshape(-1)
        values = matrix[rows, cols]
        keep = values > 0
        result = sparse.csr_matrix((values[keep], (rows[keep], cols[keep])), shape=(n, n))
    else:
        result = sparse.csr_matrix(matrix)
    # Row-wise Top-k breaks the support symmetry even when the input matrix is
    # symmetric.  Use the union KNN graph so every retained edge has its
    # reverse counterpart before adding self-loops and normalizing rows.
    result = result.maximum(result.T).tocsr()
    result = result + sparse.eye(n, dtype=np.float32, format="csr")
    result.eliminate_zeros()
    return _row_normalize_csr(result)


def pack_multiview_graph(
    named_views: Sequence[Tuple[str, np.ndarray]], top_k: int
) -> Dict[str, object]:
    """Pack sparse views on their candidate-edge union for neural fusion."""
    if not named_views:
        raise ValueError("At least one graph view is required")
    size = named_views[0][1].shape[0]
    processed = [_topk_sparse(matrix, top_k) for _, matrix in named_views]
    union = processed[0].astype(bool).astype(np.float32)
    for matrix in processed[1:]:
        union = union.maximum(matrix.astype(bool).astype(np.float32))
    union = union.tocoo()
    order = np.lexsort((union.col, union.row))
    rows = union.row[order].astype(np.int64)
    cols = union.col[order].astype(np.int64)
    edge_values = np.column_stack(
        [np.asarray(matrix[rows, cols]).reshape(-1) for matrix in processed]
    ).astype(np.float32)
    edge_keys = rows * size + cols
    reverse_keys = cols * size + rows
    reverse_index = np.searchsorted(edge_keys, reverse_keys)
    if np.any(reverse_index >= len(edge_keys)) or not np.array_equal(
        edge_keys[reverse_index], reverse_keys
    ):
        raise RuntimeError("Packed multi-view graph must have symmetric edge support")

    return {
        "edge_index": torch.from_numpy(np.stack([rows, cols], axis=0)),
        "edge_values": torch.from_numpy(edge_values),
        "reverse_index": torch.from_numpy(reverse_index.astype(np.int64)),
        "num_nodes": size,
        "view_names": [name for name, _ in named_views],
    }


def move_graph_to_device(graph: Mapping[str, object], device: torch.device) -> Dict[str, object]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in graph.items()
    }


def _spectral_embedding(matrix: sparse.csr_matrix, dimension: int) -> np.ndarray:
    """Spectral embedding for one view, padded to a fixed feature width."""
    n = matrix.shape[0]
    matrix = ((matrix + matrix.T) * 0.5).tocsr()
    target = max(1, int(dimension))
    rank = min(target, max(1, n - 1))
    try:
        eigenvalues, eigenvectors = eigsh(matrix, k=rank, which="LA")
        order = np.argsort(eigenvalues)[::-1]
        embedding = eigenvectors[:, order] * np.sqrt(np.abs(eigenvalues[order]) + EPS)
    except (ValueError, RuntimeError):
        eigenvalues, eigenvectors = np.linalg.eigh(matrix.toarray())
        order = np.argsort(eigenvalues)[::-1][:rank]
        embedding = eigenvectors[:, order] * np.sqrt(np.abs(eigenvalues[order]) + EPS)
    if embedding.shape[1] < target:
        embedding = np.pad(embedding, ((0, 0), (0, target - embedding.shape[1])))
    return embedding[:, :target].astype(np.float32)


def spectral_embedding_from_graph(graph: Mapping[str, object], dimension: int) -> torch.Tensor:
    """Return one spectral embedding per view instead of averaging views first."""
    edge_index = graph["edge_index"].cpu().numpy()
    edge_values = graph["edge_values"].cpu().numpy()
    n = int(graph["num_nodes"])
    embeddings = []
    for view_index in range(edge_values.shape[1]):
        matrix = sparse.csr_matrix(
            (edge_values[:, view_index], (edge_index[0], edge_index[1])),
            shape=(n, n),
        )
        embeddings.append(_spectral_embedding(matrix, dimension))
    return torch.from_numpy(np.stack(embeddings, axis=1))


def build_bipartite_edge_data(association: np.ndarray) -> Dict[str, torch.Tensor]:
    """Positive training edges for unified relation-aware attention."""
    a = sparse.csr_matrix(association, dtype=np.float32)
    rows, cols = a.nonzero()
    if len(rows) == 0:
        return {"edge_index": torch.empty((2, 0), dtype=torch.long)}
    return {"edge_index": torch.from_numpy(np.stack([rows, cols]).astype(np.int64))}


def normalized_three_step_paths(association: np.ndarray) -> torch.Tensor:
    a = sparse.csr_matrix(association, dtype=np.float32)
    paths = (a @ (a.T @ a)).toarray().astype(np.float32)
    paths /= max(float(paths.max(initial=0.0)), EPS)
    return torch.from_numpy(paths)


def build_similarity_path_prior(
    association: np.ndarray, similarity: np.ndarray, top_k: int
) -> torch.Tensor:
    """Leakage-free similar-microbe -> disease path prior.

    The diagonal is removed before propagation, so a training association cannot
    copy itself directly through the prior.  HMDAD diagnostics show that a
    functional-similarity Top-k graph is substantially stronger than averaging
    unrelated path families.
    """
    similarity = np.asarray(similarity, dtype=np.float32)
    similarity = np.nan_to_num((similarity + similarity.T) * 0.5)
    similarity[similarity < 0] = 0.0
    np.fill_diagonal(similarity, 0.0)
    n = similarity.shape[0]
    k = max(1, min(int(top_k), n - 1))
    indices = np.argpartition(similarity, -k, axis=1)[:, -k:]
    rows = np.repeat(np.arange(n), k)
    cols = indices.reshape(-1)
    values = similarity[rows, cols]
    keep = values > 0
    graph = sparse.csr_matrix(
        (values[keep], (rows[keep], cols[keep])), shape=(n, n), dtype=np.float32
    )
    graph = _row_normalize_csr(graph)
    prior = (graph @ np.asarray(association, dtype=np.float32)).astype(np.float32)
    prior /= max(float(prior.max(initial=0.0)), EPS)
    return torch.from_numpy(prior)


def build_learned_path_features(association, microbe_similarities, disease_similarities, top_k):
    a = np.asarray(association, dtype=np.float32)
    paths = [build_similarity_path_prior(a, value, top_k).numpy() for value in microbe_similarities.values()]
    paths += [build_similarity_path_prior(a.T, value, top_k).numpy().T for value in disease_similarities.values()]
    graph = sparse.csr_matrix(a)
    dm = np.maximum(a.sum(axis=1), 1)
    dd = np.maximum(a.sum(axis=0), 1)
    ra = (graph @ sparse.diags(1/dd) @ graph.T @ sparse.diags(1/dm) @ graph).toarray()
    backtrack = ((a / dd).sum(axis=1) / dm)[:, None] + ((a / dm[:, None]).sum(axis=0) / dd)[None, :] - 1 / (dm[:, None] * dd[None, :])
    paths.append(np.maximum(ra - a * backtrack, 0))
    features = np.stack(paths, axis=-1)
    scales = np.maximum(np.quantile(features.reshape(-1, features.shape[-1]), .95, axis=0), 1e-6)
    return torch.from_numpy(np.log1p(features / scales).astype(np.float32))


def sample_negative_edges(
    association: torch.Tensor,
    count: int,
    generator: torch.Generator | None = None,
    forbidden_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    candidates = association <= 0
    if forbidden_mask is not None:
        if forbidden_mask.shape != association.shape:
            raise ValueError(
                f"forbidden_mask must have shape {tuple(association.shape)}, "
                f"got {tuple(forbidden_mask.shape)}"
            )
        candidates = candidates & ~forbidden_mask.to(
            device=association.device, dtype=torch.bool
        )
    zeros = torch.nonzero(candidates, as_tuple=False)
    if zeros.numel() == 0:
        return torch.empty((0, 2), dtype=torch.long, device=association.device)
    count = min(int(count), zeros.size(0))
    permutation = torch.randperm(zeros.size(0), device=zeros.device, generator=generator)[:count]
    return zeros[permutation]


def sample_supervised_edges(
    association: torch.Tensor,
    negative_ratio: float = 1.0,
    forbidden_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    positive = torch.nonzero(association > 0, as_tuple=False)
    negative = sample_negative_edges(
        association,
        round(positive.size(0) * float(negative_ratio)),
        forbidden_mask=forbidden_mask,
    )
    pairs = torch.cat([positive, negative], dim=0)
    labels = torch.cat(
        [
            torch.ones(positive.size(0), device=association.device),
            torch.zeros(negative.size(0), device=association.device),
        ]
    )
    order = torch.randperm(pairs.size(0), device=association.device)
    return pairs[order], labels[order]


def mask_training_edges(
    association: torch.Tensor,
    mask_rate: float,
    forbidden_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positive = torch.nonzero(association > 0, as_tuple=False)
    mask_count = max(1, round(positive.size(0) * float(mask_rate))) if positive.size(0) else 0
    chosen = positive[torch.randperm(positive.size(0), device=association.device)[:mask_count]]
    context = association.clone()
    if chosen.numel():
        context[chosen[:, 0], chosen[:, 1]] = 0.0
    negative = sample_negative_edges(
        association, mask_count, forbidden_mask=forbidden_mask
    )
    pairs = torch.cat([chosen, negative], dim=0)
    labels = torch.cat(
        [torch.ones(chosen.size(0), device=association.device), torch.zeros(negative.size(0), device=association.device)]
    )
    return context, pairs, labels


def make_experiment_splits(
    association: np.ndarray,
    experiment: str,
    k_fold: int,
    seed: int,
    cold_start_limit: int = 0,
) -> List[Dict[str, object]]:
    """Standard edge CV, leave-one-disease, or leave-one-microbe splits."""
    rng = np.random.default_rng(seed)
    positives = np.argwhere(association > 0)
    negatives = np.argwhere(association <= 0)
    splits: List[Dict[str, object]] = []
    if experiment in {"standard", "missing_view"}:
        pos_parts = list(KFold(k_fold, shuffle=True, random_state=seed).split(positives))
        neg_parts = list(KFold(k_fold, shuffle=True, random_state=seed + 1).split(negatives))
        for fold, ((_, pos_test), (_, neg_test)) in enumerate(zip(pos_parts, neg_parts)):
            neg_ids = neg_test
            if len(neg_ids) > len(pos_test):
                neg_ids = rng.choice(neg_ids, size=len(pos_test), replace=False)
            eval_pairs = np.vstack([positives[pos_test], negatives[neg_ids]])
            splits.append(
                {"name": f"fold_{fold + 1}", "heldout_positive": positives[pos_test], "eval_pairs": eval_pairs}
            )
        return splits

    if experiment == "lodo":
        candidates = [index for index in range(association.shape[1]) if np.any(association[:, index] > 0)]
    elif experiment == "lomo":
        candidates = [index for index in range(association.shape[0]) if np.any(association[index, :] > 0)]
    else:
        raise ValueError(f"Unknown experiment: {experiment}")
    if cold_start_limit > 0:
        candidates = candidates[: int(cold_start_limit)]
    for index in candidates:
        if experiment == "lodo":
            eval_pairs = np.column_stack(
                [np.arange(association.shape[0]), np.full(association.shape[0], index)]
            )
            heldout = eval_pairs[association[:, index] > 0]
            name = f"leave_disease_{index}"
        else:
            eval_pairs = np.column_stack(
                [np.full(association.shape[1], index), np.arange(association.shape[1])]
            )
            heldout = eval_pairs[association[index, :] > 0]
            name = f"leave_microbe_{index}"
        splits.append({"name": name, "heldout_positive": heldout, "eval_pairs": eval_pairs.astype(np.int64)})
    return splits


def constructNet(association: np.ndarray) -> np.ndarray:
    """Compatibility helper retained for older scripts."""
    n_microbes, n_diseases = association.shape
    return np.block(
        [[np.zeros((n_microbes, n_microbes)), association], [association.T, np.zeros((n_diseases, n_diseases))]]
    )


def constructHNet(association: np.ndarray, microbe_matrix: np.ndarray, disease_matrix: np.ndarray) -> np.ndarray:
    return np.block([[microbe_matrix, association], [association.T, disease_matrix]])


def adjacency_matrix_to_edge_index(adjacency_matrix: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    matrix = torch.as_tensor(adjacency_matrix)
    edge_index = torch.nonzero(matrix, as_tuple=False).T.contiguous()
    return edge_index, matrix[edge_index[0], edge_index[1]].float().unsqueeze(-1)


def save_json(data: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def plot_auc_curves(
    fprs: Sequence[np.ndarray], tprs: Sequence[np.ndarray], aucs: Sequence[float], output: str | Path
) -> None:
    if not fprs:
        return
    mean_fpr = np.linspace(0, 1, 1000)
    curves = [np.interp(mean_fpr, fpr, tpr) for fpr, tpr in zip(fprs, tprs)]
    figure, axis = plt.subplots(figsize=(6, 5))
    for index, (fpr, tpr, score) in enumerate(zip(fprs, tprs, aucs), 1):
        axis.plot(fpr, tpr, alpha=0.45, label=f"fold {index} ({score:.4f})")
    axis.plot(mean_fpr, np.mean(curves, axis=0), linewidth=2, label=f"mean ({np.mean(aucs):.4f})")
    axis.plot([0, 1], [0, 1], "--", color="gray")
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output, dpi=300)
    plt.close(figure)


def plot_prc_curves(
    precisions: Sequence[np.ndarray], recalls: Sequence[np.ndarray], auprs: Sequence[float], output: str | Path
) -> None:
    if not precisions:
        return
    figure, axis = plt.subplots(figsize=(6, 5))
    for index, (precision, recall, score) in enumerate(zip(precisions, recalls, auprs), 1):
        axis.plot(recall, precision, alpha=0.45, label=f"fold {index} ({score:.4f})")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"PR curves (mean AUPR={np.mean(auprs):.4f})")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output, dpi=300)
    plt.close(figure)
