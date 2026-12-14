import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from school_lab.cli import main
from tests.helpers import line

ASSIGNMENTS = {
    "assignments": [
        {
            "assignment_id": "lab-1",
            "requirements": [{"id": "R1", "description": "def", "keywords": ["def "]}],
            "allowed_template": ["def solve(data):"],
        }
    ]
}


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.sub = self.dir / "s.jsonl"
        self.sub.write_text(
            "\n".join([line(submission_id="a"), line(submission_id="a"), "{broken", line(submission_id="a", code="z")]),
            encoding="utf-8",
        )
        self.asg = self.dir / "a.json"
        self.asg.write_text(json.dumps(ASSIGNMENTS), encoding="utf-8")

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_import_prints_accepted_duplicate_errors(self) -> None:
        code, out, _ = self.run_cli("import", str(self.sub))
        data = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual((data["accepted"], data["duplicate"]), (["a"], ["a"]))
        self.assertEqual([(e["line"], e["kind"]) for e in data["errors"]], [(3, "format"), (4, "conflict")])

    def test_import_fails_on_record_errors(self) -> None:
        self.assertEqual(self.run_cli("import", str(self.sub))[0], 1)

    def test_missing_file_gives_exit_code_2(self) -> None:
        code, _, err = self.run_cli("import", str(self.dir / "nope.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("ошибка", err)

    def test_analyze_runs_all_analyzers(self) -> None:
        code, out, _ = self.run_cli("analyze", str(self.sub), "--assignments", str(self.asg))
        data = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual({r["analyzer_id"] for r in data["reports"]}, {"length", "template", "requirements-baseline", "model-stub"})
        self.assertEqual(data["failures"], [])

    def test_analyze_with_mode_changes_config_hash(self) -> None:
        def hashes(mode: str) -> set[str]:
            _, out, _ = self.run_cli("analyze", str(self.sub), "--assignments", str(self.asg), "--analyzer", "model-stub", "--mode", mode)
            return {r["config_hash"] for r in json.loads(out)["reports"]}

        self.assertNotEqual(hashes("ml"), hashes("llm"))

    def test_bad_config_fails_fast(self) -> None:
        code, _, err = self.run_cli("analyze", str(self.sub), "--assignments", str(self.asg), "--feature-schema", "v0")
        self.assertEqual(code, 2)
        self.assertIn("не поддерживается", err)

    def test_corpus_command_writes_verifiable_corpus(self) -> None:
        out_dir = self.dir / "corpus"
        code, out, _ = self.run_cli("corpus", str(self.sub), "--out", str(out_dir))
        self.assertEqual((code, json.loads(out)["records"]), (1, 1))
        self.assertTrue((out_dir / "manifest.json").exists())

    def test_corpus_rejects_blank_processing_version(self) -> None:
        out_dir = self.dir / "corpus"
        for version in ("", "   "):
            with self.subTest(version=version):
                code, out, err = self.run_cli(
                    "corpus", str(self.sub), "--out", str(out_dir), "--processing-version", version,
                )
                self.assertEqual((code, out), (2, ""))
                self.assertIn("--processing-version", err)
                self.assertFalse(out_dir.exists())

    def test_corpus_rejects_input_alias_before_writing_either_file(self) -> None:
        for name in ("raw.jsonl", "manifest.json"):
            target = self.dir / name
            target.hardlink_to(self.sub)
            before = self.sub.read_bytes()
            with self.subTest(name=name):
                code, out, err = self.run_cli("corpus", str(self.sub), "--out", str(self.dir))
                self.assertEqual((code, out), (2, ""))
                self.assertIn("совпадает", err)
                self.assertEqual(self.sub.read_bytes(), before)
            target.unlink()

    def test_import_continues_after_corrupt_bytes_and_decoder_limits(self) -> None:
        self.sub.write_bytes(b'{"text":"\xff"}\n' + b"[" * 15000 + b"\n" + b"1" * 5000
                             + b"\n" + line(submission_id="last").encode())
        code, out, err = self.run_cli("import", str(self.sub))
        self.assertEqual((code, err), (1, ""))
        result = json.loads(out)
        self.assertEqual(result["accepted"], ["last"])
        self.assertEqual([e["line"] for e in result["errors"]], [1, 2, 3])
        self.assertTrue(all(e["kind"] == "format" for e in result["errors"]))


if __name__ == "__main__":
    unittest.main()
