"""Один набор контрактных сценариев применяется к источникам всех трёх типов."""

import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from school_lab.sources import InMemorySource, JsonlSource, StringIOSource
from tests.helpers import payload

VALUES = [payload(submission_id='a'), payload(submission_id='b')]


class SourceContract:
    def test_records_are_numbered_and_equal(self):
        with self.make_source().open() as records:
            result = list(records)
        self.assertEqual([r.line_no for r in result], [1,2])
        self.assertEqual([r.raw for r in result], VALUES)
        self.assertTrue(all(r.error is None for r in result))

    def test_cleanup_normal_error_and_break(self):
        for action in ('normal', 'error', 'break'):
            source = self.make_source()
            with self.subTest(action=action):
                try:
                    with source.open() as records:
                        for record in records:
                            if action == 'error':
                                raise ValueError('consumer error')
                            if action == 'break':
                                break
                except ValueError:
                    if action != 'error':
                        raise
                self.assertEqual(list(records), [])
                self.check_cleanup(source)

    def test_exception_is_not_swallowed(self):
        with self.assertRaisesRegex(ValueError, 'consumer error'):
            with self.make_source().open():
                raise ValueError('consumer error')

    def test_cannot_open_twice(self):
        source = self.make_source()
        with source.open():
            with self.assertRaises(RuntimeError):
                with source.open():
                    pass

    def check_cleanup(self, source):
        pass


class InMemorySourceTests(SourceContract, unittest.TestCase):
    def make_source(self):
        return InMemorySource(VALUES)

    def test_copies_on_construction_and_each_open(self):
        values = copy.deepcopy(VALUES)
        source = InMemorySource(values)
        values[0]['ai_declaration']['used'] = True
        with source.open() as records:
            next(records).raw['ai_declaration']['used'] = True
        with source.open() as records:
            self.assertEqual([r.raw for r in records], VALUES)


class JsonlSourceTests(SourceContract, unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'data.jsonl'
        self.path.write_text(''.join(json.dumps(x)+'\n' for x in VALUES), encoding='utf-8')

    def make_source(self):
        return JsonlSource(self.path)

    def check_cleanup(self, source):
        self.assertIs(source.last_closed, True)

    def test_underlying_file_closed_even_with_iterator_retained(self):
        from unittest.mock import patch
        for error in (False, True):
            handle = self.path.open(encoding='utf-8')
            with patch.object(Path, 'open', return_value=handle):
                try:
                    with JsonlSource(self.path).open() as retained:
                        next(retained)
                        if error:
                            raise ValueError('stop')
                except ValueError:
                    pass
            self.assertTrue(handle.closed)
            self.assertEqual(list(retained), [])

    def test_bad_json_is_record_error_and_reading_continues(self):
        self.path.write_text('{broken\n\n'+json.dumps(VALUES[0])+'\n', encoding='utf-8')
        with self.make_source().open() as records:
            result = list(records)
        self.assertIsNotNone(result[0].error)
        self.assertIsNotNone(result[1].error)
        self.assertEqual(result[2].raw, VALUES[0])

    def test_open_failure_is_source_error(self):
        with self.assertRaises(FileNotFoundError):
            with JsonlSource(self.path.with_name('missing')).open():
                pass


class StringIOSourceTests(SourceContract, unittest.TestCase):
    def make_source(self):
        stream = io.StringIO(''.join(json.dumps(x)+'\n' for x in VALUES))
        self.addCleanup(stream.close)
        return StringIOSource(stream)

    def check_cleanup(self, source):
        self.assertFalse(source.stream.closed)

    def test_stream_is_closed_only_by_owner_and_replay_needs_seek(self):
        source = self.make_source()
        with source.open() as records:
            self.assertEqual(len(list(records)), 2)
        with source.open() as records:
            self.assertEqual(list(records), [])
        source.stream.seek(0)
        with source.open() as records:
            self.assertEqual(len(list(records)), 2)
        source.stream.close()
        with self.assertRaises(ValueError):
            with source.open():
                pass
