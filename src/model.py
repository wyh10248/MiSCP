"""Compact MBiGT-SCL model.

The implementation has three learnable components only:
1) edge-aware multi-view fusion plus Gumbel graph selection;
2) a relation-aware Transformer over homogeneous and bipartite edges;
3) masked-edge/cross-view self-supervision followed by bilinear decoding with
   one aggregated path prior.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-8


def weighted_propagate(
    features: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor
) -> torch.Tensor:
    """Compute H' = S H for row-oriented sparse edges (target, source)."""
    target, source = edge_index
    output = torch.zeros_like(features)
    output.index_add_(0, target, features[source] * edge_weight.unsqueeze(-1))
    return output


def normalize_edge_rows(
    edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    target = edge_index[0]
    denominator = torch.zeros(num_nodes, device=edge_weight.device, dtype=edge_weight.dtype)
    denominator.index_add_(0, target, edge_weight)
    return edge_weight / denominator[target].clamp_min(EPS)


def segment_softmax(scores: torch.Tensor, segment: torch.Tensor, size: int) -> torch.Tensor:
    """Softmax over all incoming edges of the same target node."""
    if scores.numel() == 0:
        return scores
    heads = scores.size(1)
    expanded_segment = segment[:, None].expand(-1, heads)
    maximum = torch.full((size, heads), -torch.inf, dtype=scores.dtype, device=scores.device)
    maximum.scatter_reduce_(0, expanded_segment, scores, reduce="amax", include_self=True)
    exponential = torch.exp(scores - maximum[segment])
    denominator = torch.zeros((size, heads), dtype=scores.dtype, device=scores.device)
    denominator.index_add_(0, segment, exponential)
    return exponential / denominator[segment].clamp_min(EPS)


class EdgeAwareViewGraphLearner(nn.Module):
    """Jointly learn view weights and a non-collapsing row-wise sparse graph."""

    def __init__(
        self,
        num_views: int,
        temperature: float,
        keep_ratio: float,
    ) -> None:
        super().__init__()
        self.num_views = int(num_views)
        self.temperature = float(temperature)
        self.keep_ratio = float(keep_ratio)
        if self.temperature <= 0:
            raise ValueError("Gumbel temperature must be positive")
        if not 0 < self.keep_ratio <= 1:
            raise ValueError("edge_keep_ratio must be in (0, 1]")
        attention_dim = max(8, 2 * num_views)
        self.edge_encoder = nn.Sequential(
            nn.Linear(num_views, attention_dim), nn.GELU(), nn.Linear(attention_dim, attention_dim)
        )
        self.view_tokens = nn.Parameter(torch.empty(num_views, attention_dim))
        self.value_scale = nn.Parameter(torch.ones(num_views))
        self.mask_network = nn.Sequential(
            nn.Linear(num_views + 1, attention_dim), nn.GELU(), nn.Linear(attention_dim, 1)
        )
        nn.init.xavier_uniform_(self.view_tokens)
        initial_probability = min(max(self.keep_ratio, 1e-4), 1.0 - 1e-4)
        nn.init.constant_(
            self.mask_network[-1].bias,
            math.log(initial_probability / (1.0 - initial_probability)),
        )

    def _rowwise_top_ratio_mask(
        self,
        scores: torch.Tensor,
        target: torch.Tensor,
        candidate: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        """Select a fixed fraction per target row, with at least one neighbor."""
        if not candidate.any():
            return torch.zeros_like(scores)

        row_degree = torch.bincount(target, minlength=num_nodes)
        row_start = torch.cumsum(row_degree, dim=0) - row_degree
        row_position = torch.arange(target.numel(), device=target.device) - row_start[target]
        max_row_degree = int(row_degree.max().item())

        candidate_degree = torch.zeros(num_nodes, dtype=torch.long, device=target.device)
        candidate_degree.index_add_(0, target, candidate.to(torch.long))
        # Reverse-pair union below increases the final kept fraction.  Convert
        # the requested final ratio to its directed pre-union counterpart so
        # edge_keep_ratio remains an interpretable approximate final budget.
        selection_ratio = 1.0 - math.sqrt(max(0.0, 1.0 - self.keep_ratio))
        keep_count = torch.ceil(candidate_degree.float() * selection_ratio).to(torch.long)
        keep_count = torch.where(
            candidate_degree > 0,
            keep_count.clamp_min(1),
            torch.zeros_like(keep_count),
        )
        keep_count = torch.minimum(keep_count, candidate_degree)
        max_keep = int(keep_count.max().item())
        if max_keep == 0:
            return torch.zeros_like(scores)

        padded_scores = scores.new_full((num_nodes, max_row_degree), -torch.inf)
        padded_scores[target[candidate], row_position[candidate]] = scores[candidate]
        chosen_position = torch.topk(padded_scores, k=max_keep, dim=1).indices
        rank = torch.arange(max_keep, device=target.device).unsqueeze(0)
        valid = rank < keep_count.unsqueeze(1)
        selected = torch.zeros(
            (num_nodes, max_row_degree), dtype=torch.bool, device=target.device
        )
        selected[
            torch.arange(num_nodes, device=target.device).unsqueeze(1).expand_as(chosen_position)[valid],
            chosen_position[valid],
        ] = True
        return selected[target, row_position].to(scores.dtype)

    def forward(
        self, graph: Mapping[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        edge_index = graph["edge_index"]
        edge_values = graph["edge_values"].float()
        num_nodes = int(graph["num_nodes"])
        target, source = edge_index
        present = edge_values > 0

        edge_context = self.edge_encoder(edge_values)
        attention_logits = torch.einsum("ed,vd->ev", edge_context, self.view_tokens)
        attention_logits = attention_logits / math.sqrt(edge_context.size(-1))
        attention_logits = attention_logits + edge_values * self.value_scale
        attention_logits = attention_logits.masked_fill(~present, -1e4)
        view_attention = F.softmax(attention_logits, dim=-1)
        fused_weight = torch.sum(view_attention * edge_values, dim=-1)

        node_view_attention = edge_values.new_zeros((num_nodes, self.num_views))
        node_view_attention.index_add_(0, target, view_attention)
        node_degree = torch.bincount(target, minlength=num_nodes).clamp_min(1)
        node_view_attention = node_view_attention / node_degree.unsqueeze(-1)
        node_view_attention = node_view_attention / node_view_attention.sum(
            dim=-1, keepdim=True
        ).clamp_min(EPS)

        mask_logit = self.mask_network(
            torch.cat([edge_values, fused_weight.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)
        mask_probability = torch.sigmoid(mask_logit)
        self_loop = target == source
        if self.training:
            uniform = torch.rand_like(mask_logit).clamp_(1e-6, 1.0 - 1e-6)
            logistic_noise = torch.log(uniform) - torch.log1p(-uniform)
            soft_mask = torch.sigmoid((mask_logit + logistic_noise) / self.temperature)
            hard_mask = self._rowwise_top_ratio_mask(
                soft_mask, target, ~self_loop, num_nodes
            )
            edge_mask = hard_mask.detach() - soft_mask.detach() + soft_mask
        else:
            edge_mask = self._rowwise_top_ratio_mask(
                mask_probability, target, ~self_loop, num_nodes
            )
        edge_mask = torch.where(self_loop, torch.ones_like(edge_mask), edge_mask)
        masked_weight = fused_weight * edge_mask
        reverse_index = graph.get("reverse_index")
        if reverse_index is not None:
            # Row-wise selection is directed.  Average reverse pairs before
            # normalization so the learned graph retains symmetric support.
            masked_weight = 0.5 * (masked_weight + masked_weight[reverse_index])
        learned_weight = normalize_edge_rows(
            edge_index, masked_weight, num_nodes
        )
        effective_mask = masked_weight > 0
        details = {
            "view_attention": view_attention,
            "node_view_attention": node_view_attention,
            "mask_probability": mask_probability,
            "edge_mask": effective_mask.to(edge_mask.dtype),
            "kept_edge_ratio": effective_mask[~self_loop].float().mean()
            if (~self_loop).any()
            else edge_mask.new_tensor(1.0),
        }
        return edge_index, learned_weight, details


class RelationAwareTransformerLayer(nn.Module):
    """A single attention operator for M-M, D-D, M-D and D-M relations."""

    RELATION_NAMES = ("microbe_microbe", "disease_disease", "microbe_disease", "disease_microbe")

    def __init__(self, hidden_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by heads={heads}")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.relation_key = nn.Parameter(torch.empty(4, heads, self.head_dim))
        self.relation_value = nn.Parameter(torch.empty(4, heads, self.head_dim))
        self.relation_bias = nn.Parameter(torch.zeros(4, heads))
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        nn.init.xavier_uniform_(self.relation_key)
        nn.init.xavier_uniform_(self.relation_value)

    def _reshape(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view(tensor.size(0), self.heads, self.head_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        target, source = edge_index
        query = self._reshape(self.query(nodes))[target]
        key = self._reshape(self.key(nodes))[source] + self.relation_key[edge_type]
        value = self._reshape(self.value(nodes))[source] + self.relation_value[edge_type]
        scores = (query * key).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores + self.relation_bias[edge_type]
        scores = scores + edge_weight.clamp_min(EPS).log().unsqueeze(-1)
        attention = segment_softmax(scores, target, nodes.size(0))
        dropped_attention = self.attention_dropout(attention)
        messages = (dropped_attention.unsqueeze(-1) * value).reshape(-1, self.hidden_dim)
        aggregate = torch.zeros_like(nodes)
        aggregate.index_add_(0, target, messages)
        nodes = self.norm1(nodes + self.output_dropout(self.output(aggregate)))
        nodes = self.norm2(nodes + self.output_dropout(self.ffn(nodes)))
        return nodes, attention


class MBiGTSCL(nn.Module):
    """Compact multi-view bipartite graph Transformer."""

    def __init__(self, args, num_microbe_views: int, num_disease_views: int) -> None:
        super().__init__()
        self.hidden_dim = int(args.hidden_dim)
        self.spectral_dim = int(args.spectral_dim)
        self.temperature = float(args.cl_temp)
        self.contrast_batch = int(args.contrast_batch)
        dropout = float(args.dropout)
        heads = int(args.heads)
        layer_count = int(args.transformer_layers)
        if layer_count < 1:
            raise ValueError("transformer_layers must be at least 1")

        learner_args = {
            "temperature": float(args.gumbel_temperature),
            "keep_ratio": float(args.edge_keep_ratio),
        }
        self.microbe_graph_learner = EdgeAwareViewGraphLearner(num_microbe_views, **learner_args)
        self.disease_graph_learner = EdgeAwareViewGraphLearner(num_disease_views, **learner_args)
        self.microbe_input = nn.ModuleList(
            [nn.Linear(self.spectral_dim, self.hidden_dim) for _ in range(num_microbe_views)]
        )
        self.disease_input = nn.ModuleList(
            [nn.Linear(self.spectral_dim, self.hidden_dim) for _ in range(num_disease_views)]
        )
        self.type_embedding = nn.Embedding(2, self.hidden_dim)
        self.input_norm = nn.LayerNorm(self.hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [RelationAwareTransformerLayer(self.hidden_dim, heads, dropout) for _ in range(layer_count)]
        )
        self.layer_attention = nn.Sequential(
            nn.Linear(self.hidden_dim, max(16, self.hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, self.hidden_dim // 2), 1),
        )

        self.path_feature_mode = getattr(args, "path_feature_mode", "single")
        if self.path_feature_mode == "learned":
            self.path_decoder = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 1))
        self.bilinear = nn.Parameter(torch.empty(self.hidden_dim, self.hidden_dim))
        nn.init.xavier_uniform_(self.bilinear)
        initial_bilinear_scale = max(float(getattr(args, "bilinear_scale", 3.0)), 1e-3)
        self.bilinear_scale_raw = nn.Parameter(
            torch.tensor(math.log(math.expm1(initial_bilinear_scale)), dtype=torch.float32)
        )
        self.decoder_bias = nn.Parameter(
            torch.tensor(float(getattr(args, "decoder_bias", 0.0)), dtype=torch.float32)
        )
        self.path_max_weight = float(getattr(args, "path_prior_max_weight", 1.0))
        if self.path_max_weight <= 0:
            raise ValueError("path_prior_max_weight must be positive")
        initial_path_weight = min(
            max(float(args.path_prior_weight), 1e-4), self.path_max_weight - 1e-4
        )
        initial_path_ratio = initial_path_weight / self.path_max_weight
        self.path_coefficient_raw = nn.Parameter(
            torch.tensor(
                math.log(initial_path_ratio / (1.0 - initial_path_ratio)),
                dtype=torch.float32,
            )
        )
        projection_dim = max(32, self.hidden_dim // 2)
        self.ssl_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, projection_dim),
        )

    @property
    def path_coefficient(self) -> torch.Tensor:
        return self.path_max_weight * torch.sigmoid(self.path_coefficient_raw)

    @property
    def bilinear_scale(self) -> torch.Tensor:
        return F.softplus(self.bilinear_scale_raw)

    def _initial_features(
        self,
        microbe_features: torch.Tensor,
        disease_features: torch.Tensor,
        microbe_view_attention: torch.Tensor,
        disease_view_attention: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        def dynamic_project(features, projectors, attention, entity):
            if features.dim() != 3 or features.size(1) != len(projectors):
                raise ValueError(
                    f"{entity} features must have shape [nodes, views, spectral_dim], "
                    f"got {tuple(features.shape)}"
                )
            projected = torch.stack(
                [projector(features[:, index]) for index, projector in enumerate(projectors)],
                dim=1,
            )
            return torch.sum(attention.unsqueeze(-1) * projected, dim=1)

        microbe = dynamic_project(
            microbe_features,
            self.microbe_input,
            microbe_view_attention,
            "microbe",
        ) + self.type_embedding.weight[0]
        disease = dynamic_project(
            disease_features,
            self.disease_input,
            disease_view_attention,
            "disease",
        ) + self.type_embedding.weight[1]
        return (
            self.input_dropout(self.input_norm(microbe)),
            self.input_dropout(self.input_norm(disease)),
        )

    @staticmethod
    def _filter_bipartite_edges(
        association: torch.Tensor, bipartite_data: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        edge_index = bipartite_data["edge_index"]
        if edge_index.size(1) == 0:
            return edge_index
        keep = association[edge_index[0], edge_index[1]] > 0
        return edge_index[:, keep]

    @staticmethod
    def _unified_edges(
        microbe_graph: Tuple[torch.Tensor, torch.Tensor],
        disease_graph: Tuple[torch.Tensor, torch.Tensor],
        bipartite_edge: torch.Tensor,
        num_microbes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        microbe_edge, microbe_weight = microbe_graph
        disease_edge, disease_weight = disease_graph
        disease_edge = disease_edge + num_microbes
        microbe_index, disease_index = bipartite_edge
        forward = torch.stack([microbe_index, disease_index + num_microbes], dim=0)
        reverse = torch.stack([disease_index + num_microbes, microbe_index], dim=0)
        edge_index = torch.cat([microbe_edge, disease_edge, forward, reverse], dim=1)
        edge_type = torch.cat(
            [
                torch.zeros(microbe_edge.size(1), dtype=torch.long, device=edge_index.device),
                torch.ones(disease_edge.size(1), dtype=torch.long, device=edge_index.device),
                torch.full((forward.size(1),), 2, dtype=torch.long, device=edge_index.device),
                torch.full((reverse.size(1),), 3, dtype=torch.long, device=edge_index.device),
            ]
        )
        bipartite_weight = torch.ones(forward.size(1), device=microbe_weight.device)
        edge_weight = torch.cat(
            [microbe_weight, disease_weight, bipartite_weight, bipartite_weight], dim=0
        )
        return edge_index, edge_type, edge_weight

    def _hierarchical_fusion(self, layers: list[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        # Only Transformer layers participate; the raw input is not another level.
        stacked = torch.stack(layers, dim=1)
        weights = F.softmax(self.layer_attention(stacked), dim=1)
        return torch.sum(weights * stacked, dim=1), weights.squeeze(-1)

    def encode(
        self,
        microbe_features: torch.Tensor,
        disease_features: torch.Tensor,
        association: torch.Tensor,
        microbe_views: Mapping[str, object],
        disease_views: Mapping[str, object],
        bipartite_data: Mapping[str, torch.Tensor],
    ) -> Dict[str, object]:
        microbe_edge, microbe_weight, microbe_details = self.microbe_graph_learner(microbe_views)
        disease_edge, disease_weight, disease_details = self.disease_graph_learner(disease_views)
        bipartite_edge = self._filter_bipartite_edges(association, bipartite_data)
        unified_edge, relation_type, unified_weight = self._unified_edges(
            (microbe_edge, microbe_weight),
            (disease_edge, disease_weight),
            bipartite_edge,
            association.size(0),
        )
        microbe, disease = self._initial_features(
            microbe_features,
            disease_features,
            microbe_details["node_view_attention"],
            disease_details["node_view_attention"],
        )
        nodes = torch.cat([microbe, disease], dim=0)
        layer_outputs = []
        relation_attention = []
        for layer in self.layers:
            nodes, attention = layer(nodes, unified_edge, relation_type, unified_weight)
            layer_outputs.append(nodes)
            relation_attention.append(attention)
        nodes, layer_weight = self._hierarchical_fusion(layer_outputs)
        num_microbes = association.size(0)
        return {
            "microbe_embedding": nodes[:num_microbes],
            "disease_embedding": nodes[num_microbes:],
            "microbe_graph": (microbe_edge, microbe_weight),
            "disease_graph": (disease_edge, disease_weight),
            "microbe_graph_details": microbe_details,
            "disease_graph_details": disease_details,
            "microbe_layer_weight": layer_weight[:num_microbes],
            "disease_layer_weight": layer_weight[num_microbes:],
            "relation_attention": relation_attention,
            "unified_edge_index": unified_edge,
            "relation_type": relation_type,
        }

    def bilinear_logits(
        self, microbe: torch.Tensor, disease: torch.Tensor, pairs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        projected = microbe @ self.bilinear
        projected = F.normalize(projected, dim=-1)
        disease = F.normalize(disease, dim=-1)
        if pairs is None:
            similarity = projected @ disease.T
        else:
            similarity = (projected[pairs[:, 0]] * disease[pairs[:, 1]]).sum(dim=-1)
        return self.bilinear_scale * similarity + self.decoder_bias

    def decode(
        self,
        encoded: Mapping[str, object],
        path_prior_matrix: torch.Tensor,
        pairs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bilinear = self.bilinear_logits(
            encoded["microbe_embedding"], encoded["disease_embedding"], pairs
        )
        path_prior = (
            path_prior_matrix
            if pairs is None
            else path_prior_matrix[pairs[:, 0], pairs[:, 1]]
        )
        if self.path_feature_mode == "learned":
            path_prior = torch.tanh(self.path_decoder(path_prior).squeeze(-1))
        logits = bilinear + self.path_coefficient * path_prior
        return logits, {
            "bilinear": bilinear,
            "path_prior": path_prior,
            "path_coefficient": self.path_coefficient,
        }

    def _contrastive(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        count = min(first.size(0), self.contrast_batch)
        if count <= 1:
            return first.new_zeros(())
        index = torch.randperm(first.size(0), device=first.device)[:count]
        first = F.normalize(self.ssl_projection(first[index]), dim=-1)
        second = F.normalize(self.ssl_projection(second[index]), dim=-1)
        logits = first @ second.T / self.temperature
        labels = torch.arange(count, device=first.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        )

    @staticmethod
    def _view_subset_graph(
        graph: Mapping[str, object], selected_views: torch.Tensor
    ) -> Dict[str, object]:
        edge_values = graph["edge_values"]
        view_mask = torch.zeros(
            edge_values.size(1), dtype=torch.bool, device=edge_values.device
        )
        view_mask[selected_views] = True
        kept_edge = (edge_values[:, view_mask] > 0).any(dim=1)
        kept_indices = torch.nonzero(kept_edge, as_tuple=False).flatten()
        subset_values = edge_values[kept_edge].clone()
        subset_values[:, ~view_mask] = 0.0
        subset = dict(graph)
        subset["edge_index"] = graph["edge_index"][:, kept_edge]
        subset["edge_values"] = subset_values
        if "reverse_index" in graph:
            old_to_new = torch.full(
                (edge_values.size(0),), -1, dtype=torch.long, device=edge_values.device
            )
            old_to_new[kept_indices] = torch.arange(
                kept_indices.numel(), device=edge_values.device
            )
            subset_reverse = old_to_new[graph["reverse_index"][kept_edge]]
            if (subset_reverse < 0).any():
                raise RuntimeError("View subset lost symmetric reverse edges")
            subset["reverse_index"] = subset_reverse
        return subset

    @staticmethod
    def _two_view_subsets(graph: Mapping[str, object]) -> Tuple[torch.Tensor, torch.Tensor]:
        count = graph["edge_values"].size(1)
        if count <= 1:
            only = torch.zeros(1, dtype=torch.long, device=graph["edge_values"].device)
            return only, only
        order = torch.randperm(count, device=graph["edge_values"].device)
        keep = max(1, math.ceil(count / 2))
        return order[:keep], order[-keep:]

    def view_contrastive_loss(
        self,
        microbe_features: torch.Tensor,
        disease_features: torch.Tensor,
        microbe_views: Mapping[str, object],
        disease_views: Mapping[str, object],
        association: torch.Tensor,
        bipartite_data: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        microbe_first, microbe_second = self._two_view_subsets(microbe_views)
        disease_first, disease_second = self._two_view_subsets(disease_views)
        first = self.encode(
            microbe_features,
            disease_features,
            association,
            self._view_subset_graph(microbe_views, microbe_first),
            self._view_subset_graph(disease_views, disease_first),
            bipartite_data,
        )
        second = self.encode(
            microbe_features,
            disease_features,
            association,
            self._view_subset_graph(microbe_views, microbe_second),
            self._view_subset_graph(disease_views, disease_second),
            bipartite_data,
        )
        microbe_loss = self._contrastive(
            first["microbe_embedding"], second["microbe_embedding"]
        )
        disease_loss = self._contrastive(
            first["disease_embedding"], second["disease_embedding"]
        )
        return 0.5 * (microbe_loss + disease_loss)

    def explain(
        self,
        encoded: Mapping[str, object],
        microbe_view_names: list[str],
        disease_view_names: list[str],
        top_n: int = 20,
    ) -> Dict[str, object]:
        def view_contribution(details, names):
            weights = details["node_view_attention"].mean(dim=0).detach().cpu().tolist()
            return {name: float(weight) for name, weight in zip(names, weights)}

        result: Dict[str, object] = {
            "microbe_view_contribution": view_contribution(
                encoded["microbe_graph_details"], microbe_view_names
            ),
            "disease_view_contribution": view_contribution(
                encoded["disease_graph_details"], disease_view_names
            ),
            "microbe_kept_edge_ratio": float(
                encoded["microbe_graph_details"]["kept_edge_ratio"]
            ),
            "disease_kept_edge_ratio": float(
                encoded["disease_graph_details"]["kept_edge_ratio"]
            ),
            "path_coefficient": float(self.path_coefficient.detach()),
            "bilinear_scale": float(self.bilinear_scale.detach()),
            "decoder_bias": float(self.decoder_bias.detach()),
            "mean_microbe_layer_weights": encoded["microbe_layer_weight"]
            .mean(dim=0)
            .detach()
            .cpu()
            .tolist(),
            "mean_disease_layer_weights": encoded["disease_layer_weight"]
            .mean(dim=0)
            .detach()
            .cpu()
            .tolist(),
        }
        relation_type = encoded["relation_type"]
        cross_mask = relation_type >= 2
        if encoded["relation_attention"] and cross_mask.any():
            attention = torch.stack(
                [layer.mean(dim=-1) for layer in encoded["relation_attention"]]
            ).mean(dim=0)
            cross_indices = torch.nonzero(cross_mask, as_tuple=False).flatten()
            count = min(int(top_n), cross_indices.numel())
            top_local = torch.topk(attention[cross_indices], count).indices
            top_indices = cross_indices[top_local]
            edge_index = encoded["unified_edge_index"]
            result["top_cross_relation_edges"] = [
                {
                    "target_node": int(edge_index[0, index]),
                    "source_node": int(edge_index[1, index]),
                    "relation": RelationAwareTransformerLayer.RELATION_NAMES[
                        int(relation_type[index])
                    ],
                    "attention": float(attention[index]),
                }
                for index in top_indices
            ]
        else:
            result["top_cross_relation_edges"] = []
        return result


# Compatibility name retained for scripts that imported the original class.
hu = MBiGTSCL
