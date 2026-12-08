# coding=utf-8
"""CPU tests for the E1 prefix-detection regression summarizer."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from kivi_sink.prefix_registry import PrefixEntry, PrefixRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "e1_prefix_regression.py"
_spec = importlib.util.spec_from_file_location("e1_prefix_regression", SCRIPT)
e1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = e1
_spec.loader.exec_module(e1)


def _case_payload(
    fp=2,
    template_hash="tpl_default",
    calibration_hash="cal_default",
    stability=0.98,
    model_id="model",
):
    from kivi_sink.prefix_registry import registry_key

    identity = {
        "model_id": model_id,
        "template_hash": template_hash,
        "calibration_hash": calibration_hash,
        "key": registry_key(model_id, template_hash, calibration_hash),
    }
    return {
        "metadata": {"template_hash": template_hash, "model": model_id},
        "prefix_detection": {
            "fp": fp,
            "support": [0, 10],
            "k_max": 4,
            "tau": 0.5,
            "theta": 0.5,
            "prefix_token_ids": list(range(fp)),
            "registry_identity": identity,
            "bootstrap": {
                "n_boot": 100,
                "base_fp": fp,
                "stable_fp": fp,
                "stability": stability,
                "distribution": {str(fp): 100},
            },
        },
    }


class ParseTest(unittest.TestCase):
    def test_parse_case_and_expect(self):
        label, path = e1.parse_case("default=a/b.json")
        self.assertEqual(label, "default")
        self.assertEqual(path, Path("a/b.json"))
        label, values = e1.parse_expect("no_bos=0,1")
        self.assertEqual(label, "no_bos")
        self.assertEqual(values, {0, 1})
        _, any_values = e1.parse_expect("system=any")
        self.assertIsNone(any_values)
        with self.assertRaises(ValueError):
            e1.parse_case("bad")
        with self.assertRaises(ValueError):
            e1.parse_expect("bad")


class CheckTest(unittest.TestCase):
    def _registry(self, cases):
        registry = PrefixRegistry("unused.json")
        for case in cases:
            identity = case["prefix_detection"]["registry_identity"]
            registry.put(
                PrefixEntry(
                    model_id=identity["model_id"],
                    template_hash=identity["template_hash"],
                    calibration_hash=identity["calibration_hash"],
                    fp=case["prefix_detection"]["fp"],
                    prefix_token_ids=case["prefix_detection"]["prefix_token_ids"],
                )
            )
        return registry

    def test_all_checks_pass(self):
        default = _case_payload()
        no_bos = _case_payload(fp=0, template_hash="tpl_nobos", calibration_hash="cal_nobos")
        cases = [
            e1.load_case("default", self._write(default)),
            e1.load_case("no_bos", self._write(no_bos)),
        ]
        checks = e1.check_cases(
            cases,
            {"default": {2}, "no_bos": {0, 1}},
            self._registry([default, no_bos]),
            stability_threshold=0.9,
        )
        self.assertTrue(all(check["ok"] for check in checks), checks)

    def test_wrong_fp_and_low_stability_fail(self):
        default = _case_payload(stability=0.5)
        case = e1.load_case("default", self._write(default))
        checks = e1.check_cases([case], {"default": {0}}, None, 0.9)
        failed = {check["name"] for check in checks if not check["ok"]}
        self.assertIn("default:fp", failed)
        self.assertIn("default:bootstrap-stability", failed)

    def test_missing_registry_entry_fails(self):
        default = _case_payload()
        case = e1.load_case("default", self._write(default))
        checks = e1.check_cases([case], {"default": {2}}, PrefixRegistry("none"), 0.9)
        failed = {check["name"] for check in checks if not check["ok"]}
        self.assertIn("default:registry-entry", failed)

    def test_duplicate_template_hash_fails(self):
        first = _case_payload()
        second = _case_payload(template_hash="tpl_default", calibration_hash="cal2")
        cases = [
            e1.load_case("default", self._write(first)),
            e1.load_case("system", self._write(second)),
        ]
        checks = e1.check_cases(
            cases, {}, self._registry([first, second]), 0.9
        )
        failed = {check["name"] for check in checks if not check["ok"]}
        self.assertIn("registry:distinct-template-hashes", failed)

    def _write(self, payload):
        directory = Path(tempfile.mkdtemp())
        path = directory / "case.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path


class MainTest(unittest.TestCase):
    def test_main_writes_and_returns_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default = _case_payload()
            case_path = root / "default.json"
            case_path.write_text(json.dumps(default), encoding="utf-8")
            registry = PrefixRegistry(root / "registry.json")
            identity = default["prefix_detection"]["registry_identity"]
            registry.put(
                PrefixEntry(
                    model_id=identity["model_id"],
                    template_hash=identity["template_hash"],
                    calibration_hash=identity["calibration_hash"],
                    fp=2,
                    prefix_token_ids=[0, 1],
                )
            )
            registry.save()
            out = root / "summary.json"
            code = e1.main(
                [
                    "--case",
                    f"default={case_path}",
                    "--expect",
                    "default=2",
                    "--registry",
                    str(root / "registry.json"),
                    "--json_out",
                    str(out),
                    "--md_out",
                    str(root / "summary.md"),
                    "--stability_threshold",
                    "0.9",
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(payload["passed"])

            code = e1.main(
                [
                    "--case",
                    f"default={case_path}",
                    "--expect",
                    "default=0",
                    "--json_out",
                    str(out),
                    "--md_out",
                    str(root / "summary.md"),
                ]
            )
            self.assertEqual(code, 1)

    def test_multiple_registries_are_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = []
            registry_args = []
            for label, template, calibration, fp in (
                ("default", "tpl_a", "cal_a", 2),
                ("system", "tpl_b", "cal_b", 2),
            ):
                payload = _case_payload(
                    fp=fp, template_hash=template, calibration_hash=calibration
                )
                case_path = root / f"{label}.json"
                case_path.write_text(json.dumps(payload), encoding="utf-8")
                cases += ["--case", f"{label}={case_path}"]
                registry = PrefixRegistry(root / f"registry_{label}.json")
                identity = payload["prefix_detection"]["registry_identity"]
                registry.put(
                    PrefixEntry(
                        model_id=identity["model_id"],
                        template_hash=identity["template_hash"],
                        calibration_hash=identity["calibration_hash"],
                        fp=fp,
                        prefix_token_ids=[0, 1],
                    )
                )
                registry.save()
                registry_args += ["--registry", str(root / f"registry_{label}.json")]
            code = e1.main(
                cases
                + registry_args
                + [
                    "--expect",
                    "default=2",
                    "--expect",
                    "system=2",
                    "--json_out",
                    str(root / "summary.json"),
                    "--md_out",
                    str(root / "summary.md"),
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(payload["cases"]), 2)
            self.assertTrue(payload["passed"])


if __name__ == "__main__":
    unittest.main()
