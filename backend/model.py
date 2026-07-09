from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence

import torch
from torch import nn


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "trained_model_bv_dual" / "phys_hgt_bv_package.pt"
FEATURE_NAMES = ["Lgate", "Tox", "Ndrift", "Lfox", "Tfox"]
TARGET_LABEL = "击穿电压退化率"


@dataclass(frozen=True)
class Prediction:
    bv_pre: float
    bv_post: float
    ratio: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "BV_Pre": round(self.bv_pre, 6),
            "BV_Post": round(self.bv_post, 6),
            TARGET_LABEL: round(self.ratio, 6),
        }


class MLP(nn.Module):
    def __init__(self, dims: Sequence[int], dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DynamicRelationBias(nn.Module):
    def __init__(self, num_edge_types: int, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.edge_type_embedding = nn.Embedding(num_edge_types, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_heads),
        )

    def forward(self, src_node: torch.Tensor, dst_node: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        edge_embed = self.edge_type_embedding(edge_type)
        return self.mlp(torch.cat([src_node, dst_node, edge_embed], dim=-1))


class HGTLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_node_types: int, num_edge_types: int, dropout: float):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.relation_prior = nn.Parameter(torch.ones(num_edge_types, num_heads))
        self.q_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.k_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.v_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.out_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.dynamic_bias = DynamicRelationBias(num_edge_types, hidden_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        node_types: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_nodes, _ = x.shape
        messages = x.new_zeros(batch_size, num_nodes, self.hidden_dim)

        for dst in range(num_nodes):
            incoming_edges = (edge_index[1] == dst).nonzero(as_tuple=False).flatten()
            if incoming_edges.numel() == 0:
                continue

            dst_type = int(node_types[dst].item())
            dst_state = x[:, dst, :]
            query = self.q_linears[dst_type](dst_state).view(batch_size, self.num_heads, self.head_dim)

            scores = []
            values = []
            for edge_pos in incoming_edges.tolist():
                src = int(edge_index[0, edge_pos].item())
                src_type = int(node_types[src].item())
                edge_type = edge_types[edge_pos].view(1).expand(batch_size)

                src_state = x[:, src, :]
                key = self.k_linears[src_type](src_state).view(batch_size, self.num_heads, self.head_dim)
                value = self.v_linears[src_type](src_state).view(batch_size, self.num_heads, self.head_dim)
                bias = self.dynamic_bias(src_state, dst_state, edge_type)
                relation = self.relation_prior[int(edge_types[edge_pos].item())].view(1, self.num_heads)
                attention = (query * key).sum(dim=-1) / (self.head_dim ** 0.5)
                scores.append(attention * relation + bias)
                values.append(value)

            score_tensor = torch.stack(scores, dim=1)
            value_tensor = torch.stack(values, dim=1)
            weights = torch.softmax(score_tensor, dim=1).unsqueeze(-1)
            aggregated = (weights * value_tensor).sum(dim=1).reshape(batch_size, self.hidden_dim)
            messages[:, dst, :] = self.out_linears[dst_type](aggregated)

        x = self.norm1(x + self.dropout(messages))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class PhysHGTBVModel(nn.Module):
    def __init__(self, config: Dict[str, object]):
        super().__init__()
        hidden_dim = int(config["hidden_dim"])
        num_heads = int(config["num_heads"])
        layer_count = int(config["hgt_layers"])
        dropout = float(config.get("dropout", 0.0))
        feature_count = len(config["feature_columns"])
        num_nodes = feature_count + 1
        num_edge_types = 3

        self.center_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.register_buffer("node_types", torch.arange(num_nodes, dtype=torch.long))
        self.register_buffer("edge_index", self._build_edge_index(feature_count))
        self.register_buffer("edge_types", self._build_edge_types(feature_count))

        self.feature_mlp = MLP([feature_count, 64, 128, hidden_dim], dropout)
        self.scalar_node_proj = nn.Linear(1, hidden_dim)
        self.context_proj = nn.Linear(hidden_dim, hidden_dim)
        self.node_type_embedding = nn.Embedding(num_nodes, hidden_dim)
        self.hgt_layers = nn.ModuleList(
            [
                HGTLayer(hidden_dim, num_heads, num_nodes, num_edge_types, dropout)
                for _ in range(layer_count)
            ]
        )
        self.bv_pre_head = self._build_output_head(hidden_dim, dropout)
        self.bv_post_head = self._build_output_head(hidden_dim, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch_size = features.shape[0]
        context = self.context_proj(self.feature_mlp(features))
        scalar_nodes = self.scalar_node_proj(features.unsqueeze(-1))
        center_node = self.center_token.expand(batch_size, -1, -1) + context.unsqueeze(1)
        x = torch.cat([scalar_nodes, center_node], dim=1)
        x = x + self.node_type_embedding(self.node_types).unsqueeze(0)

        for layer in self.hgt_layers:
            x = layer(x, self.node_types, self.edge_index, self.edge_types)

        center_state = x[:, -1, :]
        return torch.cat([self.bv_pre_head(center_state), self.bv_post_head(center_state)], dim=1)

    @staticmethod
    def _build_output_head(hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _build_edge_index(feature_count: int) -> torch.Tensor:
        center = feature_count
        edges: list[tuple[int, int]] = []
        for index in range(feature_count):
            edges.append((index, center))
            edges.append((center, index))
        for src in range(feature_count):
            for dst in range(feature_count):
                if src != dst:
                    edges.append((src, dst))
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    @staticmethod
    def _build_edge_types(feature_count: int) -> torch.Tensor:
        return torch.tensor(
            [0, 1] * feature_count + [2] * (feature_count * (feature_count - 1)),
            dtype=torch.long,
        )


class LdmosPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model package not found: {model_path}")

        self.model_path = model_path
        self.device = torch.device("cpu")
        package = torch.load(model_path, map_location=self.device)
        self.config = package["config"]
        self.feature_names = list(self.config["feature_columns"])
        self.feature_mean = torch.tensor(package["feature_scaler"]["mean"], dtype=torch.float32, device=self.device)
        self.feature_scale = torch.tensor(package["feature_scaler"]["scale"], dtype=torch.float32, device=self.device)
        self.target_min = torch.tensor(package["target_scaler"]["min"], dtype=torch.float32, device=self.device)
        self.target_max = torch.tensor(package["target_scaler"]["max"], dtype=torch.float32, device=self.device)

        self.model = PhysHGTBVModel(self.config).to(self.device)
        self.model.load_state_dict(package["model_state"], strict=True)
        self.model.eval()

    def predict(self, params: Sequence[float]) -> Prediction:
        if len(params) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} parameters: {self.feature_names}")

        features = torch.tensor([[float(value) for value in params]], dtype=torch.float32, device=self.device)
        scaled_features = (features - self.feature_mean) / self.feature_scale

        with torch.no_grad():
            scaled_output = self.model(scaled_features).squeeze(0)
            output = scaled_output * (self.target_max - self.target_min) + self.target_min

        bv_pre = float(output[0].item())
        bv_post = float(output[1].item())
        ratio = 0.0 if abs(bv_pre) < 1e-12 else (bv_pre - bv_post) / bv_pre

        return Prediction(
            bv_pre=max(0.0, bv_pre),
            bv_post=max(0.0, bv_post),
            ratio=max(0.0, min(1.0, ratio)),
        )
