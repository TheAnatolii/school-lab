"""Публичный корпус лекции проходит полный путь источники → приём → анализ → manifest."""

import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

from school_lab.analysis import AnalysisService
from school_lab.assignments import load_assignments
from school_lab.corpus import write_corpus, verify_corpus
from school_lab.importer import import_source
from school_lab.intake import IntakeService
from school_lab.registry import default_registry
from school_lab.repository import InMemorySubmissionRepository
from school_lab.sources import InMemorySource, JsonlSource

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


class EndToEndTests(unittest.TestCase):
    def test_lecture_corpus_duplicate_import_reports_and_manifest_replay(self):
        repo = InMemorySubmissionRepository()
        intake = IntakeService(repo)
        first = import_source(JsonlSource(EXAMPLES / 'submissions.jsonl'), intake)
        values = [json.loads(line) for line in (EXAMPLES/'submissions.jsonl').read_text(encoding='utf-8').splitlines()]
        second = import_source(InMemorySource(values), intake)
        self.assertEqual(len(first.accepted), 12)
        self.assertEqual(first.errors, [])
        self.assertEqual(second.accepted, [])
        self.assertEqual(second.errors, [])
        self.assertEqual(second.duplicate, first.accepted)
        self.assertEqual(len(repo), 12)
        before = tuple(repo.all())
        names = default_registry().ids()
        service = AnalysisService(default_registry(), load_assignments(EXAMPLES/'assignments.json'), names)
        result = service.analyze_many(repo.all(), names)
        self.assertEqual(result.failures, [])
        self.assertEqual(len(result.reports), 48)
        self.assertEqual(tuple(repo.all()), before)
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp)/'one', Path(tmp)/'two'
            write_corpus(repo.all(), one)
            replay = InMemorySubmissionRepository()
            import_source(InMemorySource(reversed(values)), IntakeService(replay))
            write_corpus(replay.all(), two)
            for name in ('raw.jsonl','manifest.json'):
                self.assertEqual((one/name).read_bytes(), (two/name).read_bytes())
            self.assertEqual(verify_corpus(one), [])

    def test_invalid_example_continues_and_conflict_does_not_overwrite(self):
        repo = InMemorySubmissionRepository()
        intake = IntakeService(repo)
        bad = import_source(JsonlSource(EXAMPLES/'invalid_submissions.jsonl'), intake)
        self.assertTrue(bad.errors)
        self.assertEqual(bad.accepted, ['sub-002'])
        import_source(JsonlSource(EXAMPLES/'submissions.jsonl'), intake)
        original = repo.get('sub-001')
        conflict = import_source(JsonlSource(EXAMPLES/'conflict.jsonl'), intake)
        self.assertEqual(conflict.errors[0].issue.kind.value, 'conflict')
        self.assertIs(repo.get('sub-001'), original)
