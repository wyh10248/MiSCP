"""Training and evaluation entry point for MBiGT-SCL.

Examples (run from any directory):
    python main.py --dataset HMDAD
    python main.py --dataset Disbiome --experiment missing_view --view_missing_rate 0.3
    python main.py --dataset HMDAD --experiment lodo
"""

from __future__ import annotations

import argparse
import configparser
import gc
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from clac_metric import METRIC_NAMES, curve_data, get_metrics, ranking_metrics
from model import MBiGTSCL
from utils import (
    build_bipartite_edge_data,
    build_multiview_collections,
    build_similarity_path_prior,
    build_learned_path_features,
    load_dataset,
    make_experiment_splits,
    move_graph_to_device,
    pack_multiview_graph,
    plot_auc_curves,
    plot_prc_curves,
    randomly_drop_views,
    sample_supervised_edges,
    save_json,
    set_seed,
    spectral_embedding_from_graph,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _infer_value(value: str):
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def parse_args(argv: Optional[Sequence[str]] = None):
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--dataset", choices=["HMDAD", "Disbiome"], default="HMDAD")
    bootstrap.add_argument("--config_dir", default=str(REPOSITORY_ROOT / "config"))
    known, _ = bootstrap.parse_known_args(argv)
    config_path = Path(known.config_dir) / f"{known.dataset}.ini"
    config = configparser.ConfigParser()
    config.optionxform = str
    if not config.read(config_path, encoding="utf-8"):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    defaults = {key: _infer_value(value) for key, value in config[known.dataset].items()}

    parser = argparse.ArgumentParser(description="MBiGT-SCL association prediction")
    parser.add_argument("--dataset", choices=["HMDAD", "Disbiome"], default=known.dataset)
    parser.add_argument("--config_dir", default=known.config_dir)
    parser.add_argument("--data_dir", default=str(REPOSITORY_ROOT / "dataset"))
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--experiment", choices=["standard", "lodo", "lomo", "missing_view"], default="standard"
    )
    for key, default in defaults.items():
        argument_type = _as_bool if isinstance(default, bool) else type(default)
        parser.add_argument(f"--{key}", type=argument_type, default=default)
    return parser.parse_args(argv)


def _csv_names(value: str | Sequence[str]) -> List[str]:
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return list(value)


def _select_views_by_name(views, selected_names: Optional[set[str]]):
    if selected_names is None:
        return list(views)
    return [(name, matrix) for name, matrix in views if name in selected_names]


def prepare_graph_resources(
    association: np.ndarray,
    microbe_similarities: Mapping[str, np.ndarray],
    disease_similarities: Mapping[str, np.ndarray],
    args,
    selected_microbe_views: Optional[set[str]] = None,
    selected_disease_views: Optional[set[str]] = None,
) -> Dict[str, object]:
    microbe_views, disease_views = build_multiview_collections(
        association,
        microbe_similarities,
        disease_similarities,
        svd_rank=int(args.svd_rank),
        ppr_restart=float(args.ppr_restart),
        ppr_steps=int(args.ppr_steps),
        recompute_gip=_as_bool(args.recompute_gip),
    )
    microbe_views = _select_views_by_name(microbe_views, selected_microbe_views)
    disease_views = _select_views_by_name(disease_views, selected_disease_views)
    microbe_graph = pack_multiview_graph(microbe_views, int(args.view_top_k))
    disease_graph = pack_multiview_graph(disease_views, int(args.view_top_k))
    path_view_name = str(args.path_prior_view)
    if path_view_name not in microbe_similarities:
        raise KeyError(
            f"path_prior_view={path_view_name!r} is not one of {list(microbe_similarities)}"
        )
    return {
        "microbe_graph": microbe_graph,
        "disease_graph": disease_graph,
        "microbe_features": spectral_embedding_from_graph(microbe_graph, int(args.spectral_dim)),
        "disease_features": spectral_embedding_from_graph(disease_graph, int(args.spectral_dim)),
        "bipartite": build_bipartite_edge_data(association),
        "path_prior": build_learned_path_features(association, microbe_similarities, disease_similarities, int(args.path_prior_top_k)) if getattr(args, "path_feature_mode", "single") == "learned" else build_similarity_path_prior(
            association,
            microbe_similarities[path_view_name],
            int(args.path_prior_top_k),
        ),
        "microbe_view_names": list(microbe_graph["view_names"]),
        "disease_view_names": list(disease_graph["view_names"]),
    }


def move_resources_to_device(resources: Mapping[str, object], device: torch.device) -> Dict[str, object]:
    return {
        "microbe_graph": move_graph_to_device(resources["microbe_graph"], device),
        "disease_graph": move_graph_to_device(resources["disease_graph"], device),
        "microbe_features": resources["microbe_features"].to(device),
        "disease_features": resources["disease_features"].to(device),
        "bipartite": {key: value.to(device) for key, value in resources["bipartite"].items()},
        "path_prior": resources["path_prior"].to(device),
        "microbe_view_names": resources["microbe_view_names"],
        "disease_view_names": resources["disease_view_names"],
    }


def _backward_step(loss, optimizer, scaler, model, max_grad_norm: float) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss detected: {float(loss.detach())}")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()


def pretrain_model(
    model: MBiGTSCL,
    optimizer,
    resources: Mapping[str, object],
    association: torch.Tensor,
    masked_pairs: torch.Tensor,
    masked_labels: torch.Tensor,
    args,
    scaler,
    amp_enabled: bool,
) -> None:
    epochs = int(args.pretrain_epochs)
    if epochs <= 0:
        return
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            encoded = model.encode(
                resources["microbe_features"],
                resources["disease_features"],
                association,
                resources["microbe_graph"],
                resources["disease_graph"],
                resources["bipartite"],
            )
            reconstruction = model.bilinear_logits(
                encoded["microbe_embedding"], encoded["disease_embedding"], masked_pairs
            )
            reconstruction_loss = F.binary_cross_entropy_with_logits(reconstruction, masked_labels)
            view_loss = model.view_contrastive_loss(
                resources["microbe_features"],
                resources["disease_features"],
                resources["microbe_graph"],
                resources["disease_graph"],
                association,
                resources["bipartite"],
            )
            loss = reconstruction_loss + float(args.view_cl_weight) * view_loss
        _backward_step(loss, optimizer, scaler, model, float(args.max_grad_norm))
        if epoch == 1 or epoch == epochs or epoch % int(args.log_interval) == 0:
            print(
                f"  pretrain {epoch:04d}/{epochs} loss={loss.item():.4f} "
                f"recon={reconstruction_loss.item():.4f} viewCL={view_loss.item():.4f}"
            )


def finetune_model(
    model: MBiGTSCL,
    optimizer,
    resources: Mapping[str, object],
    association: torch.Tensor,
    forbidden_negative_mask: torch.Tensor,
    args,
    scaler,
    amp_enabled: bool,
) -> None:
    epochs = int(args.epoch)
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pairs, labels = sample_supervised_edges(
            association,
            float(args.negative_ratio),
            forbidden_mask=forbidden_negative_mask,
        )
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            encoded = model.encode(
                resources["microbe_features"],
                resources["disease_features"],
                association,
                resources["microbe_graph"],
                resources["disease_graph"],
                resources["bipartite"],
            )
            logits, _ = model.decode(encoded, resources["path_prior"], pairs)
            supervised_loss = F.binary_cross_entropy_with_logits(logits, labels)

            loss = supervised_loss
        _backward_step(loss, optimizer, scaler, model, float(args.max_grad_norm))
        if epoch == 1 or epoch == epochs or epoch % int(args.log_interval) == 0:
            print(
                f"  finetune {epoch:04d}/{epochs} BCE={supervised_loss.item():.4f}"
            )


@torch.no_grad()
def evaluate_model(
    model: MBiGTSCL,
    resources: Mapping[str, object],
    train_association: torch.Tensor,
    full_association: np.ndarray,
    eval_pairs: np.ndarray,
    args,
) -> Tuple[np.ndarray, Dict[str, object], Dict[str, np.ndarray | float], np.ndarray]:
    model.eval()
    encoded = model.encode(
        resources["microbe_features"],
        resources["disease_features"],
        train_association,
        resources["microbe_graph"],
        resources["disease_graph"],
        resources["bipartite"],
    )
    logits, decoder = model.decode(encoded, resources["path_prior"])
    score_matrix = torch.sigmoid(logits).float().cpu().numpy()
    labels = full_association[eval_pairs[:, 0], eval_pairs[:, 1]]
    scores = score_matrix[eval_pairs[:, 0], eval_pairs[:, 1]]
    metrics = get_metrics(labels, scores, threshold=float(args.classification_threshold))
    if args.experiment in {"standard", "missing_view"}:
        # Ranking must cover every edge that was unobserved during training;
        # ranking only the small balanced classification subset makes Recall@K
        # and MRR nearly trivial.
        evaluation_mask = train_association.detach().cpu().numpy() <= 0
    else:
        # LODO/LOMO eval_pairs already enumerate the complete held-out entity.
        evaluation_mask = np.zeros_like(full_association, dtype=bool)
        evaluation_mask[eval_pairs[:, 0], eval_pairs[:, 1]] = True
    rank_values = ranking_metrics(
        full_association,
        score_matrix,
        evaluation_mask,
        k_values=_csv_names(str(args.recall_k)),
        query_axis="microbe" if args.experiment == "lomo" else "disease",
    )
    explanation = model.explain(
        encoded,
        resources["microbe_view_names"],
        resources["disease_view_names"],
        int(args.explain_top_n),
    )
    explanation["ranking_metrics"] = rank_values
    explanation["top_path_candidates"] = top_path_candidates(
        decoder["path_prior"], train_association, int(args.explain_top_n)
    )
    return score_matrix, explanation, curve_data(labels, scores), metrics


def top_path_candidates(
    path_prior: torch.Tensor, train_association: torch.Tensor, top_n: int
) -> List[Dict[str, float | int]]:
    unknown = train_association <= 0
    values = path_prior.detach().clone()
    values[~unknown] = -torch.inf
    count = min(int(top_n), int(unknown.sum()))
    flat_indices = torch.topk(values.flatten(), count).indices
    diseases = values.size(1)
    return [
        {
            "microbe_index": int(index // diseases),
            "disease_index": int(index % diseases),
            "score": float(values.flatten()[index]),
        }
        for index in flat_indices
    ]


def _choose_missing_view_names(microbe_views, disease_views, args, seed: int):
    if args.experiment != "missing_view":
        return None, None
    rng = np.random.default_rng(seed)
    microbe_kept = randomly_drop_views(microbe_views, float(args.view_missing_rate), rng)
    disease_kept = randomly_drop_views(disease_views, float(args.view_missing_rate), rng)
    return {name for name, _ in microbe_kept}, {name for name, _ in disease_kept}


def _make_fixed_pretrain_mask(
    train_association: np.ndarray,
    mask_rate: float,
    seed: int,
    forbidden_negative_mask: np.ndarray,
):
    rng = np.random.default_rng(seed)
    positives = np.argwhere(train_association > 0)
    mask_count = max(1, round(len(positives) * mask_rate)) if len(positives) else 0
    selected = positives[rng.choice(len(positives), size=mask_count, replace=False)] if mask_count else positives
    context = train_association.copy()
    if len(selected):
        context[selected[:, 0], selected[:, 1]] = 0.0
    if forbidden_negative_mask.shape != train_association.shape:
        raise ValueError(
            f"forbidden_negative_mask must have shape {train_association.shape}, "
            f"got {forbidden_negative_mask.shape}"
        )
    negative_candidates = np.argwhere(
        (train_association <= 0) & ~forbidden_negative_mask.astype(bool)
    )
    negatives = negative_candidates[
        rng.choice(len(negative_candidates), size=min(mask_count, len(negative_candidates)), replace=False)
    ]
    pairs = np.vstack([selected, negatives]).astype(np.int64)
    labels = np.concatenate([np.ones(len(selected)), np.zeros(len(negatives))]).astype(np.float32)
    return context, torch.from_numpy(pairs), torch.from_numpy(labels)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return _json_safe(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def cross_validation_experiment(
    association: np.ndarray,
    microbe_similarities: Mapping[str, np.ndarray],
    disease_similarities: Mapping[str, np.ndarray],
    args,
) -> Dict[str, object]:
    set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and _as_bool(args.amp)
    print(f"Using device: {device}; experiment={args.experiment}; dataset={args.dataset}")
    splits = make_experiment_splits(
        association,
        args.experiment,
        int(args.k_fold),
        int(args.seed),
        int(args.cold_start_limit),
    )
    output_dir = Path(args.output_dir) if args.output_dir else REPOSITORY_ROOT / "results" / args.dataset / args.experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_rows: List[Dict[str, object]] = []
    prediction_sum = np.zeros_like(association, dtype=np.float64)
    fprs, tprs, aucs, precisions, recalls, auprs = [], [], [], [], [], []
    for fold_index, split in enumerate(splits, 1):
        fold_seed = int(args.seed) + fold_index
        set_seed(fold_seed)
        print(f"\n[{fold_index}/{len(splits)}] {split['name']}")
        train_association = association.copy()
        heldout = np.asarray(split["heldout_positive"], dtype=np.int64)
        if heldout.size:
            train_association[heldout[:, 0], heldout[:, 1]] = 0.0
        eval_pairs = np.asarray(split["eval_pairs"], dtype=np.int64)
        forbidden_negative_mask = np.zeros_like(train_association, dtype=bool)
        forbidden_negative_mask[eval_pairs[:, 0], eval_pairs[:, 1]] = True

        # Build full-view names once; missing-view experiments reuse the exact
        # same subset in pretraining and fine-tuning.
        full_microbe_views, full_disease_views = build_multiview_collections(
            train_association,
            microbe_similarities,
            disease_similarities,
            int(args.svd_rank),
            float(args.ppr_restart),
            int(args.ppr_steps),
            _as_bool(args.recompute_gip),
        )
        selected_microbe, selected_disease = _choose_missing_view_names(
            full_microbe_views, full_disease_views, args, fold_seed
        )
        full_microbe_views = _select_views_by_name(full_microbe_views, selected_microbe)
        full_disease_views = _select_views_by_name(full_disease_views, selected_disease)
        full_microbe_graph = pack_multiview_graph(full_microbe_views, int(args.view_top_k))
        full_disease_graph = pack_multiview_graph(full_disease_views, int(args.view_top_k))
        path_view_name = str(args.path_prior_view)
        if path_view_name not in microbe_similarities:
            raise KeyError(
                f"path_prior_view={path_view_name!r} is not one of {list(microbe_similarities)}"
            )
        full_resources_cpu = {
            "microbe_graph": full_microbe_graph,
            "disease_graph": full_disease_graph,
            "microbe_features": spectral_embedding_from_graph(full_microbe_graph, int(args.spectral_dim)),
            "disease_features": spectral_embedding_from_graph(full_disease_graph, int(args.spectral_dim)),
            "bipartite": build_bipartite_edge_data(train_association),
            "path_prior": build_learned_path_features(train_association, microbe_similarities, disease_similarities, int(args.path_prior_top_k)) if getattr(args, "path_feature_mode", "single") == "learned" else build_similarity_path_prior(
                train_association,
                microbe_similarities[path_view_name],
                int(args.path_prior_top_k),
            ),
            "microbe_view_names": list(full_microbe_graph["view_names"]),
            "disease_view_names": list(full_disease_graph["view_names"]),
        }

        model = MBiGTSCL(
            args,
            len(full_resources_cpu["microbe_view_names"]),
            len(full_resources_cpu["disease_view_names"]),
        ).to(device)
        calibration_names = {
            "bilinear_scale_raw",
            "path_coefficient_raw",
            "decoder_bias",
        }
        calibration_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if name in calibration_names
        ]
        calibration_ids = {id(parameter) for parameter in calibration_parameters}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if id(parameter) not in calibration_ids
        ]
        base_lr = float(args.lr)
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_parameters},
                {
                    "params": calibration_parameters,
                    "lr": base_lr * float(args.decoder_lr_multiplier),
                    "weight_decay": 0.0,
                },
            ],
            lr=base_lr,
            weight_decay=float(args.weight_decay),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        if int(args.pretrain_epochs) > 0:
            pretrain_association, pretrain_pairs, pretrain_labels = _make_fixed_pretrain_mask(
                train_association,
                float(args.mask_rate),
                fold_seed,
                forbidden_negative_mask,
            )
            pretrain_resources_cpu = prepare_graph_resources(
                pretrain_association,
                microbe_similarities,
                disease_similarities,
                args,
                selected_microbe,
                selected_disease,
            )
            pretrain_resources = move_resources_to_device(pretrain_resources_cpu, device)
            pretrain_model(
                model,
                optimizer,
                pretrain_resources,
                torch.from_numpy(pretrain_association).to(device),
                pretrain_pairs.to(device),
                pretrain_labels.to(device),
                args,
                scaler,
                amp_enabled,
            )
            del pretrain_resources, pretrain_resources_cpu
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        resources = move_resources_to_device(full_resources_cpu, device)
        train_tensor = torch.from_numpy(train_association).to(device)
        forbidden_negative_mask_tensor = torch.from_numpy(forbidden_negative_mask).to(device)
        finetune_model(
            model,
            optimizer,
            resources,
            train_tensor,
            forbidden_negative_mask_tensor,
            args,
            scaler,
            amp_enabled,
        )
        score_matrix, explanation, curves, metrics = evaluate_model(
            model,
            resources,
            train_tensor,
            association,
            eval_pairs,
            args,
        )
        prediction_sum += score_matrix
        row = {"split": split["name"]}
        row.update({name: float(value) for name, value in zip(METRIC_NAMES, metrics)})
        row.update(explanation["ranking_metrics"])
        fold_rows.append(row)
        save_json(_json_safe(explanation), output_dir / f"explanation_{split['name']}.json")
        print("  " + " | ".join(f"{key}={value:.4f}" for key, value in row.items() if key != "split"))

        if np.asarray(curves["fpr"]).size:
            fprs.append(curves["fpr"])
            tprs.append(curves["tpr"])
            aucs.append(float(curves["auc"]))
        precisions.append(curves["precision"])
        recalls.append(curves["recall"])
        auprs.append(float(curves["aupr"]))
        del model, optimizer, resources, full_resources_cpu, train_tensor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    frame = pd.DataFrame(fold_rows)
    frame.to_csv(output_dir / "fold_metrics.csv", index=False)
    numeric = frame.select_dtypes(include=[np.number])
    summary = {
        "dataset": args.dataset,
        "experiment": args.experiment,
        "folds": len(splits),
        "mean": _json_safe(numeric.mean(skipna=True).to_dict()),
        "std": _json_safe(numeric.std(skipna=True, ddof=0).to_dict()),
        "config": _json_safe(vars(args)),
    }
    save_json(summary, output_dir / "summary.json")
    if _as_bool(args.save_predictions) and splits:
        np.savetxt(output_dir / "prediction_score.csv", prediction_sum / len(splits), delimiter=",")
    if _as_bool(args.make_plots):
        plot_auc_curves(fprs, tprs, aucs, output_dir / "auc.png")
        plot_prc_curves(precisions, recalls, auprs, output_dir / "aupr.png")
    print("\nMean metrics:")
    print(numeric.mean(skipna=True).to_string())
    return {"metrics": frame, "summary": summary, "output_dir": output_dir}


def main(args=None):
    args = parse_args() if args is None else args
    microbe_files = _csv_names(args.microbe_similarity_files)
    disease_files = _csv_names(args.disease_similarity_files)
    association, microbe_similarities, disease_similarities, _ = load_dataset(
        args.data_dir, args.dataset, microbe_files, disease_files
    )
    print(
        f"Loaded {args.dataset}: association={association.shape}, "
        f"microbe_views={list(microbe_similarities)}, disease_views={list(disease_similarities)}"
    )
    return cross_validation_experiment(
        association, microbe_similarities, disease_similarities, args
    )


if __name__ == "__main__":
    main()
