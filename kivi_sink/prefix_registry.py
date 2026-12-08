# coding=utf-8
"""Model-level prefix registry and automatic prefix detection (M4.5).

The pivot (``docs/project_pivot.md``) makes the always-protected prefix ``fp`` a
model-level constant that is detected once per
``(model_id, template_hash, calibration_hash)`` and then reused.  This module
provides:

- :func:`detect_prefix` — the ``c_l(k)`` curve and the threshold rule
  ``k* = min k such that #{l : c_l(k) >= tau} >= theta * L``;
- :class:`PrefixEntry` / :class:`PrefixRegistry` — the on-disk registry with
  token-id validation and a schema version;
- :func:`matches_prefix` / :func:`resolve_prefix` — runtime validation: if the
  current sequence does not start with the registered prefix, fall back to
  ``fp = 0``.

The detection rule is deliberately conservative: over-estimating ``fp`` wastes
a slot in every layer, while under-estimating only costs a few protected slots
that the online selector can rediscover.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Union

import torch

from kivi_sink.sink_score import prefix_mass_share

__all__ = [
    "DEFAULT_PREFIX_K_MAX",
    "DEFAULT_PREFIX_THETA",
    "DEFAULT_PREFIX_TAU",
    "DEFAULT_REGISTRY_PATH",
    "PREFIX_SCHEMA_VERSION",
    "PrefixEntry",
    "PrefixRegistry",
    "compute_calibration_hash",
    "detect_prefix",
    "detect_prefix_bootstrap",
    "hash_file",
    "hash_text",
    "hash_token_ids",
    "matches_prefix",
    "registry_key",
    "resolve_prefix",
]

PREFIX_SCHEMA_VERSION = 1
DEFAULT_REGISTRY_PATH = "results/sink/prefix_registry.json"
DEFAULT_PREFIX_K_MAX = 8
DEFAULT_PREFIX_TAU = 0.5
DEFAULT_PREFIX_THETA = 0.5

ScoreSource = Union[Sequence[float], torch.Tensor]


# ---------------------------------------------------------------------------
# hashing helpers
# ---------------------------------------------------------------------------


def hash_text(text: str) -> str:
    """Stable 16-hex digest of a template / marker string."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Stable digest of a token-id sequence (comma separated, no separators)."""
    payload = ",".join(str(int(value)) for value in token_ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def hash_file(path: Union[str, Path]) -> str:
    """Digest of a calibration file (used for ``calibration_hash``)."""
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def compute_calibration_hash(
    sample_ids: Iterable[str],
    *,
    extra: Optional[str] = None,
) -> str:
    """Digest of the calibration sample set (order-insensitive enough)."""
    marker = "|".join(sorted(str(value) for value in sample_ids))
    if extra:
        marker = f"{marker}::{extra}"
    return hash_text(marker)


def registry_key(model_id: str, template_hash: str, calibration_hash: str) -> str:
    """Lookup key for one ``(model, template, calibration)`` tuple."""
    if not model_id:
        raise ValueError("model_id must be non-empty")
    if not template_hash:
        raise ValueError("template_hash must be non-empty")
    if not calibration_hash:
        raise ValueError("calibration_hash must be non-empty")
    return hash_text(f"{model_id}|{template_hash}|{calibration_hash}")


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------


def _rows(per_sample_scores) -> List[List[torch.Tensor]]:
    """Normalise ``per_sample_scores`` to ``[sample][layer] -> 1D tensor``."""
    rows: List[List[torch.Tensor]] = []
    for sample in per_sample_scores:
        if isinstance(sample, Mapping):
            ordered = [sample[key] for key in sorted(sample)]
        else:
            ordered = list(sample)
        if not ordered:
            raise ValueError("every sample needs at least one layer")
        converted = []
        for values in ordered:
            tensor = values if torch.is_tensor(values) else torch.as_tensor(values)
            tensor = tensor.detach().float().reshape(-1)
            if tensor.numel() == 0:
                raise ValueError("score rows must not be empty")
            if not torch.isfinite(tensor).all():
                raise ValueError("score rows must be finite")
            if (tensor < 0).any():
                raise ValueError("score rows must be non-negative")
            converted.append(tensor)
        rows.append(converted)
    if not rows:
        raise ValueError("per_sample_scores must not be empty")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"all samples must share the layer count, got {widths}")
    return rows


def _aggregate(values: Sequence[float], how: str) -> float:
    if how == "mean":
        return float(sum(values) / len(values))
    if how == "median":
        return float(statistics.median(values))
    raise ValueError(f"aggregate must be 'mean' or 'median', got {how!r}")


def detect_prefix(
    per_sample_scores,
    *,
    k_max: int = DEFAULT_PREFIX_K_MAX,
    tau: float = DEFAULT_PREFIX_TAU,
    theta: float = DEFAULT_PREFIX_THETA,
    aggregate: str = "mean",
) -> Dict[str, object]:
    """Detect the model-level prefix length from per-position scores.

    Args:
        per_sample_scores: one entry per calibration sample.  Each entry is
            either a mapping ``layer -> 1D score tensor`` or a sequence of
            layer score tensors (sorted layer order).  Position ``i`` carries
            the attention mass received by key token ``i``.
        k_max: largest prefix length to test.
        tau: per-layer mass threshold for one ``k`` to count as supporting it.
        theta: fraction of layers that must support ``k``.
        aggregate: how per-layer ``c_l(k)`` is aggregated across samples.

    Returns:
        JSON-ready dict with ``fp`` (0 when no ``k`` passes), the per-layer
        curve, the support count per ``k`` and the evidence needed to audit
        the decision.
    """
    if not isinstance(k_max, int) or isinstance(k_max, bool) or k_max < 1:
        raise ValueError(f"k_max must be a positive int, got {k_max}")
    if not (0.0 < tau <= 1.0):
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    if not (0.0 < theta <= 1.0):
        raise ValueError(f"theta must be in (0, 1], got {theta}")
    if aggregate not in ("mean", "median"):
        raise ValueError(f"aggregate must be 'mean' or 'median', got {aggregate!r}")

    rows = _rows(per_sample_scores)
    num_samples = len(rows)
    num_layers = len(rows[0])
    shortest = min(int(row[0].numel()) for row in rows)
    if k_max > shortest:
        raise ValueError(
            f"k_max={k_max} exceeds the shortest score row ({shortest})"
        )

    # curve[layer][k-1] = aggregated c_l(k)
    curve: List[List[float]] = []
    for layer in range(num_layers):
        per_k: List[float] = []
        for k in range(1, k_max + 1):
            values = [
                float(prefix_mass_share(row[layer], k)) for row in rows
            ]
            per_k.append(_aggregate(values, aggregate))
        curve.append(per_k)

    support = [
        sum(1 for layer in range(num_layers) if curve[layer][k] >= tau)
        for k in range(k_max)
    ]
    required = max(1, int(math.ceil(theta * num_layers)))
    fp = 0
    for k in range(1, k_max + 1):
        if support[k - 1] >= required:
            fp = k
            break

    return {
        "fp": fp,
        "k_max": k_max,
        "tau": tau,
        "theta": theta,
        "aggregate": aggregate,
        "num_samples": num_samples,
        "num_layers": num_layers,
        "required_layers": required,
        "support": support,
        "curve": curve,
        "note": (
            "conservative rule: the detected fp is the smallest k supported "
            "by at least required_layers layers"
        ),
    }


def detect_prefix_bootstrap(
    per_sample_scores,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    k_max: int = DEFAULT_PREFIX_K_MAX,
    tau: float = DEFAULT_PREFIX_TAU,
    theta: float = DEFAULT_PREFIX_THETA,
    aggregate: str = "mean",
    ci: float = 0.95,
) -> Dict[str, object]:
    """Bootstrap stability of the detected prefix length (E1).

    Resamples calibration samples with replacement ``n_boot`` times and reruns
    :func:`detect_prefix` on every draw.  ``stability`` is the share of draws
    that reproduce the most common ``fp``; ``matches_full`` is the share that
    reproduce the full-sample decision.  Sampling uses a local
    ``random.Random(seed)``; the global RNG is never touched.
    """
    samples = list(per_sample_scores)
    _rows(samples)  # validate shapes / layer counts
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive int, got {n_boot}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    base = detect_prefix(
        samples,
        k_max=k_max,
        tau=tau,
        theta=theta,
        aggregate=aggregate,
    )
    rng = random.Random(int(seed))
    draws: List[int] = []
    for _ in range(n_boot):
        resampled = [
            samples[rng.randrange(len(samples))] for _ in range(len(samples))
        ]
        draws.append(
            int(
                detect_prefix(
                    resampled,
                    k_max=k_max,
                    tau=tau,
                    theta=theta,
                    aggregate=aggregate,
                )["fp"]
            )
        )

    counts: Dict[int, int] = {}
    for fp in draws:
        counts[fp] = counts.get(fp, 0) + 1
    stable_fp = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    ordered = sorted(draws)
    alpha = (1.0 - ci) / 2.0
    low = ordered[min(len(ordered) - 1, int(alpha * (len(ordered) - 1)))]
    high = ordered[
        min(len(ordered) - 1, int(math.ceil((1.0 - alpha) * (len(ordered) - 1))))
    ]
    return {
        "n_boot": n_boot,
        "seed": int(seed),
        "ci": ci,
        "base_fp": int(base["fp"]),
        "stable_fp": int(stable_fp),
        "stability": counts[stable_fp] / float(n_boot),
        "matches_full": sum(1 for fp in draws if fp == base["fp"]) / float(n_boot),
        "distribution": {str(fp): count for fp, count in sorted(counts.items())},
        "ci_low": int(low),
        "ci_high": int(high),
    }


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


@dataclass
class PrefixEntry:
    """One registered prefix decision."""

    model_id: str
    template_hash: str
    calibration_hash: str
    fp: int
    prefix_token_ids: List[int] = field(default_factory=list)
    evidence: Dict[str, object] = field(default_factory=dict)
    schema_version: int = PREFIX_SCHEMA_VERSION
    created_at: str = ""
    notes: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fp = int(self.fp)
        self.prefix_token_ids = [int(value) for value in self.prefix_token_ids]
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )

    @property
    def key(self) -> str:
        return registry_key(self.model_id, self.template_hash, self.calibration_hash)

    def validate(self) -> "PrefixEntry":
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if not self.template_hash:
            raise ValueError("template_hash must be non-empty")
        if not self.calibration_hash:
            raise ValueError("calibration_hash must be non-empty")
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported prefix schema_version={self.schema_version}"
            )
        if self.fp < 0:
            raise ValueError(f"fp must be >= 0, got {self.fp}")
        if len(self.prefix_token_ids) != self.fp:
            raise ValueError(
                f"fp={self.fp} must equal len(prefix_token_ids)="
                f"{len(self.prefix_token_ids)}"
            )
        if any(value < 0 for value in self.prefix_token_ids):
            raise ValueError("prefix_token_ids must be non-negative")
        return self

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["schema_version"] = PREFIX_SCHEMA_VERSION
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PrefixEntry":
        if not isinstance(payload, Mapping):
            raise TypeError("prefix entry must be a JSON object")
        known = {
            "model_id",
            "template_hash",
            "calibration_hash",
            "fp",
            "prefix_token_ids",
            "evidence",
            "schema_version",
            "created_at",
            "notes",
        }
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"unknown prefix-entry fields: {sorted(unknown)}")
        for key in ("model_id", "template_hash", "calibration_hash", "fp"):
            if key not in payload:
                raise ValueError(f"prefix entry is missing {key!r}")
        entry = cls(
            model_id=str(payload["model_id"]),
            template_hash=str(payload["template_hash"]),
            calibration_hash=str(payload["calibration_hash"]),
            fp=int(payload["fp"]),
            prefix_token_ids=list(payload.get("prefix_token_ids", [])),
            evidence=dict(payload.get("evidence", {})),
            schema_version=int(
                payload.get("schema_version", PREFIX_SCHEMA_VERSION)
            ),
            created_at=str(payload.get("created_at", "")),
            notes=dict(payload.get("notes", {})),
        )
        return entry.validate()


class PrefixRegistry:
    """JSON-backed registry keyed by ``(model, template, calibration)``."""

    def __init__(self, path: Union[str, Path] = DEFAULT_REGISTRY_PATH) -> None:
        self.path = Path(path)
        self.entries: Dict[str, PrefixEntry] = {}

    # -- construction ---------------------------------------------------
    @classmethod
    def load(cls, path: Union[str, Path] = DEFAULT_REGISTRY_PATH) -> "PrefixRegistry":
        registry = cls(path)
        source = Path(path).expanduser()
        if not source.exists():
            return registry
        payload = json.loads(source.read_text(encoding="utf-8"))
        registry._load_payload(payload)
        return registry

    def _load_payload(self, payload: Mapping[str, object]) -> None:
        if not isinstance(payload, Mapping):
            raise TypeError("prefix registry must be a JSON object")
        version = int(payload.get("schema_version", PREFIX_SCHEMA_VERSION))
        if version != PREFIX_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported prefix-registry schema_version={version}"
            )
        entries = payload.get("entries", {})
        if not isinstance(entries, Mapping):
            raise ValueError("prefix registry 'entries' must be an object")
        self.entries = {}
        for key, value in entries.items():
            entry = PrefixEntry.from_dict(value)
            if entry.key != key:
                raise ValueError(
                    f"registry key {key!r} does not match entry key {entry.key!r}"
                )
            self.entries[key] = entry

    # -- lookup ---------------------------------------------------------
    def get(
        self,
        model_id: str,
        template_hash: str,
        calibration_hash: str,
    ) -> Optional[PrefixEntry]:
        return self.entries.get(
            registry_key(model_id, template_hash, calibration_hash)
        )

    def put(self, entry: PrefixEntry) -> PrefixEntry:
        entry.validate()
        self.entries[entry.key] = entry
        return entry

    # -- persistence ----------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": PREFIX_SCHEMA_VERSION,
            "entries": {
                key: entry.to_dict() for key, entry in sorted(self.entries.items())
            },
        }

    def save(self, path: Optional[Union[str, Path]] = None) -> Path:
        destination = Path(path) if path is not None else self.path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
        return destination


# ---------------------------------------------------------------------------
# runtime validation
# ---------------------------------------------------------------------------


def _first_ids(input_ids: Union[torch.Tensor, Sequence[int]], count: int) -> List[int]:
    if torch.is_tensor(input_ids):
        flat = input_ids.reshape(-1)
        return [int(value) for value in flat[:count].tolist()]
    return [int(value) for value in list(input_ids)[:count]]


def matches_prefix(
    entry: PrefixEntry,
    input_ids: Union[torch.Tensor, Sequence[int]],
) -> bool:
    """Whether the sequence starts with the registered prefix.

    ``fp == 0`` always matches (there is nothing to validate).
    """
    if entry.fp == 0:
        return True
    if entry.fp > len(entry.prefix_token_ids):
        return False
    observed = _first_ids(input_ids, entry.fp)
    return observed == entry.prefix_token_ids


def resolve_prefix(
    entry: Optional[PrefixEntry],
    input_ids: Union[torch.Tensor, Sequence[int]],
) -> int:
    """Return the prefix length to use for this sequence (0 on mismatch)."""
    if entry is None:
        return 0
    return entry.fp if matches_prefix(entry, input_ids) else 0
