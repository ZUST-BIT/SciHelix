"""Frozen SciHelix routing core for ordered plan features.

Extracted from the research implementation. Row zero is the incumbent.
The three output positions are Sufficiency, Compatibility and Necessity.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PORTS = {
    "tabular data": r"\b(dataframes?|data frames?|series of rows|tabular|tables?)\b",
    "time series": r"\b(time[- ]series|timedelta|datetime|timestamp|date[- ]time|dates?)\b",
    "matrix": r"\b(matri(?:x|ces)|2[- ]?d array|two[- ]dimensional array)\b",
    "vector": r"\b(ndarray|array[- ]like|arrays?|vectors?|list\b of (?:float|int|number)|(?:float|int)\s*\[\])\b",
    "scalar": r"\b(scalars?|floats?|integers?|int|numbers?|complex|reals?)\b",
    "symbolic expression": r"\b(expressions?|expr|symbols?|sympy object|equations?|polynomials?|polys?)\b",
    "graph": r"\b(digraph|multigraph|graph object|networkx graph|graph)\b",
    "estimator": r"\b(estimator|classifier|regressor|predictor|model|transformer)\b",
    "visual display": r"\b(figure|axes|artist|patch|colormap|image|canvas|plot)\b",
    "identifier": r"\b(node label|nodes|edges|keys?|labels?|index(?:es)?)\b",
    "text": r"\b(str|strings?|text|pathlike|filename|buffer)\b",
    "boolean": r"\b(bool|boolean|true|false)\b",
    "collection": r"\b(dict|dictionary|mapping|set|tuple|iterable|iterators?|sequence|lists?)\b",
}


class Adapter(nn.Module):
    """Shared text and interface encoder. No benchmark/source IDs enter the model."""

    def __init__(self, dim=512, layers=4):
        super().__init__()
        self.text = nn.Linear(384, dim)
        self.ports = nn.Linear(len(PORTS), dim, bias=False)
        self.roles = nn.Parameter(torch.randn(3, dim) / dim**0.5)
        layer = nn.TransformerEncoderLayer(
            dim, 8, 2 * dim, 0.08, activation="gelu", batch_first=True, norm_first=True
        )
        self.relations = nn.TransformerEncoder(
            layer, layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.meaning = nn.Linear(dim, 384)
        self.needs = nn.Linear(dim, len(PORTS))
        self.supplies = nn.Linear(dim, len(PORTS))
        self.consume = nn.Linear(dim, 96)
        self.produce = nn.Linear(dim, 96)

    def forward(self, text, needs, supplies):
        shape = text.shape[:-1]
        semantic = self.text(text)
        roles = (
            torch.stack((semantic, self.ports(needs), self.ports(supplies)), dim=-2)
            + self.roles
        )
        z = self.norm(
            self.relations(roles.reshape(-1, 3, self.roles.shape[-1]))
        ).reshape(*shape, 3, -1)
        return z.unbind(-2)

    def embeddings(self, text, needs, supplies):
        semantic, incoming, outgoing = self(text, needs, supplies)
        return (
            F.normalize(self.meaning(semantic), dim=-1),
            F.normalize(self.consume(incoming), dim=-1),
            F.normalize(self.produce(outgoing), dim=-1),
        )


def vect(sets):
    return torch.tensor([[p in r for p in PORTS] for r in sets], dtype=torch.float32)


PLAN_SIZE = 1

CROSSING = slice(17, 20)  # source, domain and type indicators in the frozen encoder

HEADS = ("sufficiency", "compatibility", "strict_need")


class ThreeReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width, 16), nn.GELU())
        self.heads = nn.Linear(16, len(HEADS))

    def forward(self, values):
        return self.heads(self.shared(values))


def paired_features(plans):
    array = np.asarray(plans, dtype=np.float32)
    if array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all():
        raise ValueError("Expected one or more finite, ordered plan features")
    anchor = np.broadcast_to(array[0], array.shape)
    return np.concatenate((anchor, array - anchor), axis=1)


def select_index(scores, margin, eligible=None):
    values = np.asarray(scores, dtype=float)
    valid = (
        np.ones(len(values), dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool).copy()
    )
    if (
        values.ndim != 1
        or not len(values)
        or valid.shape != values.shape
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "The candidate mask and finite scores must share the plan order"
        )
    valid[0] = False
    best = (
        np.flatnonzero(valid & (values > margin))
        if margin is not None
        else np.empty(0, int)
    )
    if not len(best):
        return 0
    winners = best[values[best] == values[best].max()]
    return int(winners[0]) if len(winners) == 1 else 0


@dataclass(frozen=True)
class RoutingThresholds:
    sufficient: float = 0.5
    necessary: float = 0.5

    def __post_init__(self):
        if not all(0.0 <= x <= 1.0 for x in (self.sufficient, self.necessary)):
            raise ValueError("Decision thresholds must be probabilities")


@dataclass(frozen=True)
class RouteChoice:
    index: int
    reason: str
    sufficiency: tuple[float, ...]
    compatibility: tuple[float, ...]
    necessity: tuple[float, ...]
    viable: tuple[bool, ...]


def route(
    adapter,
    features,
    *,
    mode="append",
    observed="unknown",
    eligible=None,
    thresholds=RoutingThresholds(),
):
    """Use factual role observations for eligibility and the joint head for decisions and ranking.

    Row zero is the original evidence plan. The other rows are budget-legal
    plans from a public candidate source. An observed role status is supported
    by the task and current derivation, never by an outcome or a task ID.
    """
    plans = np.asarray(features, dtype=np.float32)
    if mode not in ("append", "replace") or observed not in (
        "unknown",
        "missing",
        "supplied",
    ):
        raise ValueError("Unknown independent routing mode or role status")
    paired = adapter.probabilities(paired_features(plans))
    sufficient = adapter.sufficiency(plans)
    if paired.shape != (len(plans), 3) or sufficient.shape != (len(plans),):
        raise ValueError("Independent routing expects the three shared decisions")
    if not np.isfinite(paired).all() or not np.isfinite(sufficient).all():
        raise ValueError("The decision head returned a non-finite probability")
    compatibility, necessity = paired[:, 1], paired[:, 2]
    mask = (
        np.ones(len(plans), dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool).copy()
    )
    if mask.shape != (len(plans),):
        raise ValueError("Candidate eligibility must match the ordered plans")
    mask[0] = False

    def result(index, reason, viable=mask):
        return RouteChoice(
            int(index),
            reason,
            tuple(map(float, sufficient)),
            tuple(map(float, compatibility)),
            tuple(map(float, necessity)),
            tuple(map(bool, viable)),
        )

    if observed == "supplied":
        return result(0, "public_requirement_already_met")
    if observed == "unknown" and sufficient[0] >= thresholds.sufficient:
        return result(0, "reference_evidence_sufficient")
    multi = plans[:, PLAN_SIZE] >= 2
    if observed == "unknown":
        direct = (
            mask
            & ~multi
            & (sufficient >= thresholds.sufficient)
            & (sufficient > sufficient[0])
        )
        if direct.any():
            winner = select_index(sufficient, thresholds.sufficient, direct)
            if winner:
                return result(winner, "sufficient_direct_plan", direct)
    heterogeneous = multi & (plans[:, CROSSING] > 0).any(axis=1)
    composition = mask & multi & (~heterogeneous | (necessity >= thresholds.necessary))
    # Necessity closes the route before compatibility orders the remaining
    # candidates. A weak absolute compatibility on an unfamiliar menu cannot
    # bury the best documented provider below an unrelated abstention margin.
    winner = select_index(compatibility, 0.0, composition)
    if winner:
        return result(winner, "compatible_partner_for_open_requirement", composition)
    direct = mask & ~multi & (sufficient > sufficient[0])
    if observed == "unknown":
        direct &= sufficient >= thresholds.sufficient
    winner = select_index(sufficient, 0.0, direct)
    return result(
        winner, "better_direct_plan" if winner else "no_supported_extension", direct
    )


class Router:
    """Load only model parameters and normalization statistics from a JSON export."""

    def __init__(self, path):
        obj = json.loads(Path(path).read_text())
        if tuple(obj["heads"]) != HEADS or obj["readout"] != "shared":
            raise ValueError("Unexpected routing checkpoint schema")
        self.center = np.asarray(obj["center"], dtype=np.float32)
        self.scale = np.asarray(obj["scale"], dtype=np.float32)
        self.prior_shift = np.asarray(obj["prior_shift"], dtype=np.float32)
        if (
            self.center.shape != (76,)
            or self.scale.shape != (76,)
            or (self.scale <= 0).any()
        ):
            raise ValueError("The model requires 38 features per plan")
        self.model = ThreeReadout(76).eval()
        self.model.load_state_dict(
            {k: torch.as_tensor(v) for k, v in obj["weights"].items()}
        )

    @torch.inference_mode()
    def probabilities(self, features):
        values = torch.from_numpy((features - self.center) / self.scale)
        logits = self.model(values)
        return torch.sigmoid(logits - logits.new_tensor(self.prior_shift)).numpy()

    def sufficiency(self, features):
        plans = np.asarray(features, dtype=np.float32)
        return self.probabilities(
            np.concatenate((plans, np.zeros_like(plans)), axis=1)
        )[:, 0]


def load_encoder():
    """Load the frozen semantic and role encoder on CPU."""
    from safetensors.torch import load_file

    encoder = Adapter()
    path = Path(__file__).with_name("weights") / "encoder.safetensors"
    encoder.load_state_dict(load_file(path), strict=True)
    return encoder.eval()
