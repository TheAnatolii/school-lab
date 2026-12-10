import json
import tempfile
import unittest
from pathlib import Path

from school_lab.corpus import MANIFEST_FILE, RAW_FILE, verify_corpus, write_corpus
from tests.helpers import submission

SUBS = [
    submission(submission_id="b", code="y = 2", ai_declaration={"used": True, "tool": "Copilot", "purpose": "помогал", "verified_by_student": True}),
    submission(submission_id="a", text="Привет", code="x = 1"),
]


class CorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_manifest_has_ids_hashes_and_processing_version(self) -> None:
        manifest = write_corpus(SUBS, self.dir / "c", "proc-v7")
        self.assertEqual(manifest.processing_version, "proc-v7")
        self.assertEqual([e.submission_id for e in manifest.entries], ["a", "b"])  # детерминированный порядок
        for entry in manifest.entries:
            self.assertEqual(len(entry.content_hash), 64)
            self.assertEqual(len(entry.text_sha256), 64)
        self.assertIsNone(manifest.features_file)  # признаки отделены и пока не построены

    def test_output_is_reproducible_byte_for_byte(self) -> None:
        write_corpus(SUBS, self.dir / "one")
        write_corpus(list(reversed(SUBS)), self.dir / "two")
        for name in (RAW_FILE, MANIFEST_FILE):
            self.assertEqual((self.dir / "one" / name).read_bytes(), (self.dir / "two" / name).read_bytes())

    def test_raw_contains_only_text_and_code(self) -> None:
        write_corpus(SUBS, self.dir / "c")
        for raw in (self.dir / "c" / RAW_FILE).read_text(encoding="utf-8").splitlines():
            self.assertEqual(set(json.loads(raw)), {"submission_id", "text", "code"})

    def test_ai_declaration_never_leaks_into_corpus(self) -> None:
        write_corpus(SUBS, self.dir / "c")
        for name in (RAW_FILE, MANIFEST_FILE):
            content = (self.dir / "c" / name).read_text(encoding="utf-8")
            self.assertNotIn("ai_declaration", content)
            self.assertNotIn("Copilot", content)

    def test_verify_passes_on_clean_corpus(self) -> None:
        write_corpus(SUBS, self.dir / "c")
        self.assertEqual(verify_corpus(self.dir / "c"), [])

    def test_verify_keeps_unicode_separators_inside_json_strings(self) -> None:
        original = submission(text="строка\u2028продолжение\u2029конец", code="s = 'a\u0085b'")
        write_corpus([original, SUBS[0]], self.dir / "c")
        self.assertEqual(verify_corpus(self.dir / "c"), [])

    def test_verify_detects_tampering(self) -> None:
        write_corpus(SUBS, self.dir / "c")
        raw = self.dir / "c" / RAW_FILE
        raw.write_text(raw.read_text(encoding="utf-8").replace("x = 1", "x = 999"), encoding="utf-8")
        problems = verify_corpus(self.dir / "c")
        self.assertTrue(any("raw_sha256" in p for p in problems))
        self.assertTrue(any("a: хеш code" in p for p in problems))

    def test_empty_processing_version_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            write_corpus(SUBS, self.dir / "c", " ")

    def test_empty_corpus(self) -> None:
        manifest = write_corpus([], self.dir / "c")
        self.assertEqual(manifest.entries, ())
        self.assertEqual(verify_corpus(self.dir / "c"), [])

    def test_processing_version_changes_corpus_hash_but_not_raw(self):
        first = write_corpus(SUBS, self.dir / "one", "v1")
        second = write_corpus(SUBS, self.dir / "two", "v2")
        self.assertNotEqual(first.corpus_hash, second.corpus_hash)
        self.assertEqual(first.raw_sha256, second.raw_sha256)

    def test_manifest_tampering_is_detected(self):
        write_corpus(SUBS, self.dir / "c")
        path = self.dir / "c" / MANIFEST_FILE
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["entries"][0]["content_hash"] = "0" * 64
        path.write_text(json.dumps(raw), encoding="utf-8")
        self.assertTrue(any("corpus_hash" in p for p in verify_corpus(self.dir / "c")))

    def test_duplicates_are_refused_before_writing(self):
        with self.assertRaises(ValueError):
            write_corpus([SUBS[0], SUBS[0]], self.dir / "duplicate")
        self.assertFalse((self.dir / "duplicate").exists())

    def test_malformed_raw_is_reported_as_verification_failure(self):
        write_corpus(SUBS, self.dir / "c")
        (self.dir / "c" / RAW_FILE).write_text("{broken", encoding="utf-8")
        self.assertTrue(verify_corpus(self.dir / "c"))


if __name__ == "__main__":
    unittest.main()
