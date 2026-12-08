#!/usr/bin/env python3
# coding=utf-8
"""E1: prefix-detection regression summarizer (CPU, M4.5).

Reads the calibration JSONs produced by the four E1 cases and checks the
roadmap acceptance criteria:

- ``default`` (Llama-3.1-Instruct chat template) detects ``fp=2``;
- ``no_template`` / ``no_bos`` detect ``fp=0`` or ``1``;
- the ``system`` template produces a different registry key, and the old key
  no longer resolves;
- the calibration bootstrap reproduces the same ``fp`` at least
  ``--stability_threshold`` of the time.

The script does not load a model.  Run the calibrations first (see the E1
commands in ``README.md``), then::

    python scripts/e1_prefix_regression.py \
        --case default=results/sink/m45/e1/default.json \
        --case no_template=results/sink/m45/e1/no_template.json \
        --case no_bos=results/sink/m45/e1/no_bos.json \
        --case system=results/sink/m45/e1/system.json \
        --expect default=2 --expect no_template=0,1 --expect no_bos=0,1 \
        --expect system=any \
        --registry results/sink/m45/e1/registry.json \
        --json_out results/sink/m45/e1/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.prefix_registry import PrefixRegistry  # noqa: E402

__all__ = [
    "build_parser",
    "check_cases",
    "load_case",
    "main",
    "parse_case",
    "parse_expect",
    "render_markdown",
]

DEFAULT_JSON_OUT = "results/sink/m45/e1/summary.json"
DEFAULT_MD_OUT = "results/sink/m45/e1/summary.md"


def parse_case(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"--case must be LABEL=PATH, got {value!r}")
    label, path = value.split("=", 1)
    label, path = label.strip(), path.strip()
    if not label or not path:
        raise ValueError(f"--case must be LABEL=PATH, got {value!r}")
    return label, Path(path).expanduser()


def parse_expect(value: str) -> Tuple[str, Optional[set]]:
    if "=" not in value:
        raise ValueError(f"--expect must be LABEL=VALUE[,VALUE], got {value!r}")
    label, raw = value.split("=", 1)
    label = label.strip()
    raw = raw.strip()
    if not label or not raw:
        raise ValueError(f"--expect must be LABEL=VALUE[,VALUE], got {value!r}")
    if raw == "any":
        return label, None
    values = {int(piece.strip()) for piece in raw.split(",") if piece.strip()}
    if not values:
        raise ValueError(f"--expect has no values: {value!r}")
    return label, values


def load_case(label: str, path: Path) -> Dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"case {label!r}: missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    detection = payload.get("prefix_detection")
    if not isinstance(detection, dict):
        raise ValueError(
            f"case {label!r} ({path}) has no prefix_detection; rerun with "
            "--detect-prefix"
        )
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    identity = detection.get("registry_identity")
    if not isinstance(identity, dict):
        identity = {
            "model_id": metadata.get("model", "unknown"),
            "template_hash": metadata.get("template_hash"),
            "calibration_hash": None,
            "key": None,
        }
    return {
        "label": label,
        "path": str(path),
        "fp": int(detection.get("fp", -1)),
        "support": detection.get("support"),
        "k_max": detection.get("k_max"),
        "tau": detection.get("tau"),
        "theta": detection.get("theta"),
        "prefix_token_ids": detection.get("prefix_token_ids", []),
        "bootstrap": detection.get("bootstrap"),
        "identity": identity,
        "template_hash": identity.get("template_hash")
        or metadata.get("template_hash"),
        "system_prompt": metadata.get("system_prompt"),
        "no_special_tokens": metadata.get("no_special_tokens"),
    }


def _check(name: str, ok: bool, detail: object) -> Dict[str, object]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def check_cases(
    cases: Sequence[Dict[str, object]],
    expectations: Dict[str, Optional[set]],
    registry: Optional[PrefixRegistry],
    stability_threshold: float,
) -> List[Dict[str, object]]:
    checks: List[Dict[str, object]] = []
    by_label = {str(case["label"]): case for case in cases}

    for label, expected in expectations.items():
        case = by_label.get(label)
        if case is None:
            checks.append(_check(f"{label}:case-present", False, "missing --case"))
            continue
        fp = int(case["fp"])
        if expected is None:
            checks.append(_check(f"{label}:fp", True, f"fp={fp} (any)"))
        else:
            checks.append(
                _check(f"{label}:fp", fp in expected, f"fp={fp}, expected {sorted(expected)}")
            )

    for case in cases:
        label = str(case["label"])
        fp = int(case["fp"])
        ids = list(case.get("prefix_token_ids") or [])
        checks.append(
            _check(
                f"{label}:token-ids",
                len(ids) == fp,
                f"{len(ids)} ids for fp={fp}",
            )
        )
        bootstrap = case.get("bootstrap")
        if isinstance(bootstrap, dict):
            stability = float(bootstrap.get("stability", 0.0))
            checks.append(
                _check(
                    f"{label}:bootstrap-stability",
                    stability >= stability_threshold,
                    f"stability={stability:.3f} >= {stability_threshold:.2f}; "
                    f"distribution={bootstrap.get('distribution')}",
                )
            )
            checks.append(
                _check(
                    f"{label}:bootstrap-matches-full",
                    int(bootstrap.get("base_fp", -1)) == fp,
                    f"base_fp={bootstrap.get('base_fp')} vs fp={fp}",
                )
            )

    if registry is not None:
        keys: List[str] = []
        for case in cases:
            label = str(case["label"])
            identity = case.get("identity") or {}
            key = identity.get("key")
            if not key:
                checks.append(_check(f"{label}:registry-key", False, "no registry identity"))
                continue
            keys.append(str(key))
            entry = registry.entries.get(str(key))
            checks.append(
                _check(
                    f"{label}:registry-entry",
                    entry is not None,
                    f"key={key}",
                )
            )
            if entry is not None:
                checks.append(
                    _check(
                        f"{label}:registry-fp",
                        entry.fp == int(case["fp"]),
                        f"entry fp={entry.fp} vs detected {case['fp']}",
                    )
                )
        checks.append(
            _check(
                "registry:distinct-keys",
                len(set(keys)) == len(keys),
                f"{len(set(keys))} distinct / {len(keys)} cases",
            )
        )
        # Distinct keys plus per-case lookup is the invalidation test: a new
        # template produces a new key, so the old entry cannot be reused.
        template_hashes = [
            str((case.get("identity") or {}).get("template_hash"))
            for case in cases
        ]
        checks.append(
            _check(
                "registry:distinct-template-hashes",
                len(set(template_hashes)) == len(template_hashes),
                template_hashes,
            )
        )

    return checks


def render_markdown(payload: Dict[str, object]) -> str:
    lines = [
        "# E1: prefix-detection regression",
        "",
        f"- generated: {payload['created_at']}",
        f"- stability threshold: {payload['config']['stability_threshold']:.2f}",
        f"- passed: {'yes' if payload['passed'] else 'NO'}",
        "",
        "| case | fp | expected | support | stability | registry key |",
        "| --- | ---: | --- | --- | ---: | --- |",
    ]
    for case in payload["cases"]:
        expected = payload["config"]["expectations"].get(case["label"], "any")
        stability = case.get("bootstrap") or {}
        stability_text = (
            f"{float(stability['stability']):.3f}" if stability else "-"
        )
        key = (case.get("identity") or {}).get("key") or "-"
        lines.append(
            f"| {case['label']} | {case['fp']} | {expected} | "
            f"{case.get('support')} | {stability_text} | {key} |"
        )
    lines += ["", "## Checks", ""]
    for check in payload["checks"]:
        mark = "PASS" if check["ok"] else "FAIL"
        lines.append(f"- [{mark}] `{check['name']}`: {check['detail']}")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E1 prefix-detection regression checks (CPU).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Calibration JSON for one case (repeat for each case).",
    )
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        metavar="LABEL=VALUE[,VALUE]",
        help="Expected fp per case; use 'any' to skip the value check.",
    )
    parser.add_argument(
        "--registry",
        action="append",
        default=[],
        help="Prefix registry JSON (repeatable; entries are merged).",
    )
    parser.add_argument(
        "--stability_threshold",
        type=float,
        default=0.9,
        help="Minimum bootstrap stability (share of resamples reproducing fp).",
    )
    parser.add_argument("--json_out", default=DEFAULT_JSON_OUT)
    parser.add_argument("--md_out", default=DEFAULT_MD_OUT)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not (0.0 < args.stability_threshold <= 1.0):
        raise SystemExit("--stability_threshold must be in (0, 1]")

    cases = [load_case(*parse_case(value)) for value in args.case]
    labels = [case["label"] for case in cases]
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate --case labels")
    expectations = dict(parse_expect(value) for value in args.expect)
    registry = None
    if args.registry:
        registry = PrefixRegistry("merged-registry")
        for path in args.registry:
            loaded = PrefixRegistry.load(path)
            for key, entry in loaded.entries.items():
                existing = registry.entries.get(key)
                if existing is not None and existing.fp != entry.fp:
                    raise SystemExit(
                        f"conflicting registry entries for key {key}: "
                        f"fp={existing.fp} vs {entry.fp} ({path})"
                    )
                registry.entries[key] = entry

    checks = check_cases(
        cases, expectations, registry, float(args.stability_threshold)
    )
    passed = all(check["ok"] for check in checks)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {
        "schema_version": 1,
        "created_at": created_at,
        "config": {
            "expectations": {
                label: ("any" if values is None else sorted(values))
                for label, values in expectations.items()
            },
            "stability_threshold": float(args.stability_threshold),
            "registry": args.registry,
        },
        "cases": cases,
        "checks": checks,
        "passed": passed,
    }

    json_path = Path(args.json_out).expanduser()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.md_out:
        md_path = Path(args.md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(payload), encoding="utf-8")

    print(render_markdown(payload), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
