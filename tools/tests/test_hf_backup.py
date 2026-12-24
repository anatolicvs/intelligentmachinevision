"""Tests of tools/hf_backup.py without network: license gate, file selection, ledger, leak gate, card, stage."""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import hf_backup as hb  # noqa: E402

FAKE_HOME = "/" + "home" + "/someone/"   # built at run time: the leak check of the public copy must not see it


def write(path: pathlib.Path, data: bytes | str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


class LicenseGate(unittest.TestCase):
    def test_open_licenses_pass(self):
        item = {"kind": "model", "inputs": [{"name": "a", "license": "own"}, {"name": "b", "license": "MIT"}]}
        self.assertEqual(hb.license_gate(item).state, "public_ok")

    def test_attribution_is_collected(self):
        item = {"kind": "dataset", "inputs": [{"name": "objs", "license": "cc-by-4.0"}]}
        gate = hb.license_gate(item)
        self.assertEqual((gate.state, gate.attribution), ("public_ok", ["objs"]))

    def test_gemma_needs_notice(self):
        item = {"kind": "model", "inputs": [{"name": "w", "license": "gemma"}, {"name": "c", "license": "apache-2.0"}]}
        gate = hb.license_gate(item)
        self.assertEqual((gate.state, gate.notices), ("public_with_notice", ["gemma"]))

    def test_blocks(self):
        for lic in ("cc-by-nc-4.0", "unknown", "", "nvidia-noncommercial"):
            item = {"kind": "model", "inputs": [{"name": "x", "license": lic}]}
            self.assertEqual(hb.license_gate(item).state, "blocked", lic)
        self.assertEqual(hb.license_gate({"kind": "model", "inputs": []}).state, "blocked")
        item = {"kind": "model", "gate": "blocked", "reason": "r", "inputs": [{"name": "x", "license": "mit"}]}
        self.assertEqual(hb.license_gate(item).state, "blocked")

    def test_terms_need_license_text_and_card_license(self):
        lic = "nvidia-oneway-noncommercial"
        item = {"kind": "model", "repo": "a/b", "inputs": [{"name": "w", "license": lic}]}
        self.assertEqual(len(hb.license_gate(item).reasons), 3)
        full = {**item, "license": "other", "license_name": "x", "extra_files": [{"src": "s", "dst": "licenses/x", "terms": lic}]}
        gate = hb.license_gate(full)
        self.assertEqual((gate.state, gate.notices), ("public_with_notice", [lic]))
        text = hb.card(full, gate, [("m", 1)])
        self.assertIn("license_name: x", text)
        self.assertIn("research or evaluation only", text)
        self.assertEqual(hb.license_gate({**full, "license": "apache-2.0"}).state, "blocked")
        self.assertEqual(hb.license_gate({**full, "license_name": ""}).state, "blocked")

    def test_non_commercial_terms_keep_their_license(self):
        for lic in ("cc-by-nc-4.0", "cc-by-nc-sa-4.0"):
            item = {"kind": "model", "license": lic, "inputs": [{"name": "w", "license": lic}],
                    "extra_files": [{"src": "s", "dst": "licenses/x", "terms": lic}]}
            self.assertEqual(hb.license_gate(item).attribution, ["w"])
            self.assertEqual(hb.license_gate({**item, "license": "cc-by-4.0"}).state, "blocked")
            self.assertEqual(hb.license_gate({**item, "extra_files": []}).state, "blocked")

    def test_share_alike_needs_same_license(self):
        item = {"kind": "dataset", "inputs": [{"name": "x", "license": "cc-by-sa-4.0"}]}
        self.assertEqual(hb.license_gate(item).state, "blocked")
        self.assertEqual(hb.license_gate({**item, "license": "cc-by-sa-4.0"}).state, "public_ok")


class Selection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        os.environ["IMV_DATA"] = str(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_runs_keep_last_finished_step(self):
        ck = self.root / "ck"
        for step in ("100", "200", "300"):
            write(ck / "seed0" / step / "params" / "w.bin", step)
        write(ck / "seed0" / "100" / "_CHECKPOINT_METADATA", "{}")
        write(ck / "seed0" / "200" / "_CHECKPOINT_METADATA", "{}")   # 300 has no metadata: cut short
        write(ck / "seed0" / "200.orbax-checkpoint-tmp-7" / "x", "tmp")
        files = hb.select_files({"path": "ck", "runs": "seed*"})
        self.assertEqual(sorted(rel for _, rel in files), ["seed0/200/_CHECKPOINT_METADATA", "seed0/200/params/w.bin"])

    def test_include_exclude_and_extra(self):
        d = self.root / "ds"
        write(d / "a.pt", "a")
        write(d / "b.log", "b")
        write(d / "sub" / "c.pt", "c")
        write(self.root / "extra.json", "{}")
        item = {"path": "ds", "include": ["*.pt", "sub/*"], "exclude": ["sub/c.pt"],
                "extra_files": [{"src": "extra.json", "dst": "results/extra.json"}]}
        self.assertEqual(sorted(rel for _, rel in hb.select_files(item)), ["a.pt", "results/extra.json"])

    def test_linked_folder_outside_is_saved_and_a_shortcut_is_not(self):
        write(self.root / "bags" / "seed1" / "a.bin", "1")
        write(self.root / "elsewhere" / "a.bin", "0")
        (self.root / "bags" / "seed0").symlink_to(self.root / "elsewhere")
        (self.root / "bags" / "last").symlink_to("seed1")
        (self.root / "bags" / "loop").symlink_to(self.root)
        files = hb.select_files({"path": "bags"})
        self.assertEqual([rel for _, rel in files], ["seed0/a.bin", "seed1/a.bin"])

    def test_missing_folder_gives_nothing(self):
        self.assertEqual(hb.select_files({"path": "nope"}), [])


class LedgerAndStage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        os.environ["IMV_DATA"] = str(self.root)
        write(self.root / "m" / "w.bin", b"\x00\x01" * 100)
        write(self.root / "m" / "cfg.json", json.dumps({"out": FAKE_HOME + "run"}))
        self.item = {"id": "m", "kind": "model", "repo": "u/m", "path": "m", "title": "T",
                     "inputs": [{"name": "own", "license": "own"}]}
        self.rules = hb.LeakRules([re.compile(p) for p in hb.GENERIC_PATTERNS], [(FAKE_HOME, "~/")])

    def tearDown(self):
        self.tmp.cleanup()

    def test_sha256_and_new_files(self):
        ledger = hb.Ledger(self.root / "ledger.json")
        plan = hb.make_plan(self.item, ledger, self.rules)
        import hashlib  # independent hash
        self.assertEqual(plan.prints["w.bin"]["sha256"], hashlib.sha256(b"\x00\x01" * 100).hexdigest())
        self.assertEqual(sorted(plan.new), ["cfg.json", "w.bin"])
        ledger.entry("m")["files"] = plan.prints
        self.assertEqual(hb.make_plan(self.item, ledger, self.rules).new, [])

    def test_leak_is_scrubbed_in_stage(self):
        ledger = hb.Ledger(self.root / "ledger.json")
        plan = hb.make_plan(self.item, ledger, self.rules)
        self.assertEqual(plan.leaks, [])
        self.assertIn("cfg.json", plan.scrubbed)
        out = hb.stage(plan, self.root / "stage", self.rules)
        self.assertNotIn(FAKE_HOME, (out / "cfg.json").read_text())
        self.assertTrue(os.path.samefile(out / "w.bin", self.root / "m" / "w.bin"))
        manifest = json.loads((out / "backup.json").read_text())
        self.assertEqual(manifest["source"], "$IMV_DATA/m")
        self.assertEqual(manifest["files"]["w.bin"]["size"], 200)
        self.assertIn("# T", (out / "README.md").read_text())
        self.assertEqual(hb.verify_folder(out), (2, []))   # the manifest holds the hash of the scrubbed copy

    def test_gemma_stage_writes_notice(self):
        if not hb.GEMMA_LICENSE_FILE.exists():
            self.skipTest("third_party/openpi not checked out")
        item = {**self.item, "inputs": [{"name": "w", "license": "gemma"}], "notice_text": "We trained it."}
        plan = hb.make_plan(item, hb.Ledger(self.root / "l.json"), self.rules)
        out = hb.stage(plan, self.root / "stage", self.rules)
        self.assertTrue((out / "LICENSE_GEMMA.txt").exists())
        self.assertIn("Gemma Terms of Use", (out / "NOTICE").read_text())
        self.assertIn("license: gemma", (out / "README.md").read_text())

    def test_card_refuses_leak(self):
        item = {**self.item, "summary": "from " + FAKE_HOME + "data"}
        plan = hb.make_plan(item, hb.Ledger(self.root / "l.json"), self.rules)
        with self.assertRaises(SystemExit):
            hb.stage(plan, self.root / "stage", self.rules)


class UploadDispatch(unittest.TestCase):
    def test_new_hub_uses_upload_folder(self):
        calls = []

        class NewApi:
            def upload_folder(self, **kw):
                calls.append(("folder", kw["repo_id"], kw["repo_type"]))

        class OldApi(NewApi):
            def upload_large_folder(self, **kw):
                calls.append(("large", kw["repo_id"], kw["repo_type"]))

        hb.upload_folder(NewApi(), "u/a", pathlib.Path("."), "model", 4, "m")
        hb.upload_folder(OldApi(), "u/b", pathlib.Path("."), "dataset", 4, "m")
        self.assertEqual(calls, [("folder", "u/a", "model"), ("large", "u/b", "dataset")])


class VerifyDownload(unittest.TestCase):
    def test_verify_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            os.environ["IMV_DATA"] = str(root)
            write(root / "m" / "a.bin", b"abc")
            write(root / "m" / "sub" / "b.txt", "hello")
            item = {"id": "m", "kind": "model", "repo": "u/m", "path": "m", "inputs": [{"name": "o", "license": "own"}]}
            rules = hb.LeakRules([re.compile(p) for p in hb.GENERIC_PATTERNS], [])
            out = hb.stage(hb.make_plan(item, hb.Ledger(root / "l.json"), rules), root / "stage", rules)
            self.assertEqual(hb.verify_folder(out), (2, []))
            (out / "sub" / "b.txt").unlink()
            self.assertEqual(hb.verify_folder(out), (1, ["missing: sub/b.txt"]))
            self.assertEqual(hb.verify_folder(out, partial=True), (1, []))
            (out / "a.bin").unlink()
            write(out / "a.bin", b"abd")   # same size, other bytes
            self.assertEqual(hb.verify_folder(out, partial=True), (1, ["differs: a.bin"]))
            self.assertEqual(hb.main(["verify", str(out), "--partial"]), 1)


class TokenizerVocabulary(unittest.TestCase):
    """The id of a vocabulary line is a counter; every other place of a tokenizer file is still checked."""

    def test_only_the_id_is_ignored(self):
        rules = hb.LeakRules([re.compile(r"\b12345\b"), re.compile("secretuser")], [])
        self.assertEqual(rules.findings("m/tokenizer.json", '      "contradictory": 12345,'), [])
        self.assertEqual(len(rules.findings("m/tokenizer.json", '      "secretuser": 5,')), 1)
        self.assertEqual(len(rules.findings("m/tokenizer.json", '      "a 12345 b": 5,')), 1)
        self.assertEqual(len(rules.findings("m/tokenizer.json", '  "path": "/run/12345/x",')), 1)
        self.assertEqual(len(rules.findings("m/config.json", '      "uid": 12345,')), 1)


if __name__ == "__main__":
    unittest.main()
