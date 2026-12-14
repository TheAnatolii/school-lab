import copy
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from school_lab.errors import ErrorCode, ErrorKind, FormatError, SchemaError
from school_lab.parsing import decode_json, parse_submission, parse_submission_line
from tests.helpers import line, payload, submission


def codes(exc):
    return {(i.code.value, i.field) for i in exc.issues}


class ParsingTests(unittest.TestCase):
    def test_valid_record_roundtrips_without_normalization(self):
        raw = payload(text='  пояснение\r\n\n', code='  x = 1\r\n')
        self.assertEqual(dataclasses.asdict(parse_submission(raw)), raw)
        self.assertEqual(parse_submission_line(line()).schema_version, 1)

    def test_timestamp_is_original_string(self):
        for value in ('2026-09-10T10:00:00+03:00', '2026-09-10T07:00:00Z'):
            self.assertEqual(submission(submitted_at=value).submitted_at, value)

    def test_invalid_fields_are_explainable_and_do_not_mutate_input(self):
        cases = [
            ('student_id', '', 'empty_value'), ('student_id', ' ', 'empty_value'),
            ('submission_id', 5, 'invalid_type'), ('text', [], 'invalid_type'),
            ('code', None, 'invalid_type'), ('submitted_at', 1, 'invalid_type'),
            ('submitted_at', 'вчера', 'invalid_timestamp'),
            ('submitted_at', '2026-09-10T10:00:00+00:60', 'invalid_timestamp'),
            ('submitted_at', '2026-09-10T10:00:00-0361', 'invalid_timestamp'),
            ('submitted_at', '2026-09-10T10:00:00', 'missing_timezone'),
            ('schema_version', True, 'invalid_type'), ('schema_version', 1.0, 'invalid_type'),
            ('schema_version', 2, 'unsupported_version'), ('grade', 5, 'unknown_field'),
            ('template_id', ' ', 'empty_value'), ('template_id', 1, 'invalid_type'),
        ]
        for field, value, code in cases:
            raw = payload(**{field: value})
            before = copy.deepcopy(raw)
            with self.subTest(field=field, value=value), self.assertRaises(SchemaError) as caught:
                parse_submission(raw)
            self.assertIn((code, field), codes(caught.exception))
            self.assertEqual(before, raw)

    def test_every_required_field_is_required(self):
        for field in payload():
            raw = payload()
            del raw[field]
            with self.subTest(field=field), self.assertRaises(SchemaError) as caught:
                parse_submission(raw)
            self.assertIn(('missing_field', field), codes(caught.exception))

    def test_declaration_strict_fields_and_types(self):
        base = payload()['ai_declaration']
        for name, value, code in [('used', 'false', 'invalid_type'), ('used', 0, 'invalid_type'),
                                  ('verified_by_student', 1, 'invalid_type'), ('tool', 1, 'invalid_type'),
                                  ('purpose', ' ', 'empty_value'), ('extra', 1, 'unknown_field')]:
            with self.subTest(name=name), self.assertRaises(SchemaError) as caught:
                parse_submission(payload(ai_declaration={**base, name: value}))
            self.assertIn((code, 'ai_declaration.' + name), codes(caught.exception))
        for name in base:
            raw = dict(base)
            del raw[name]
            with self.subTest(missing=name), self.assertRaises(SchemaError) as caught:
                parse_submission(payload(ai_declaration=raw))
            self.assertIn(('missing_field', 'ai_declaration.' + name), codes(caught.exception))

    def test_used_true_requires_tool_and_purpose(self):
        for field in ('tool', 'purpose'):
            raw = {'used': True, 'tool': 'assistant', 'purpose': 'обсуждение', 'verified_by_student': False}
            raw[field] = None
            with self.subTest(field=field), self.assertRaises(SchemaError):
                parse_submission(payload(ai_declaration=raw))
        valid = {'used': True, 'tool': 'assistant', 'purpose': 'обсуждение', 'verified_by_student': False}
        before = copy.deepcopy(valid)
        self.assertFalse(submission(ai_declaration=valid).ai_declaration.verified_by_student)
        self.assertEqual(valid, before)

    def test_text_or_code_must_be_nonempty(self):
        with self.assertRaises(SchemaError) as caught:
            submission(text=' \n', code='\t')
        self.assertIn(('empty_value', 'text/code'), codes(caught.exception))
        self.assertEqual(submission(text='', code='x').text, '')
        self.assertEqual(submission(text='x', code='').code, '')

    def test_json_errors_and_nonstandard_values(self):
        for raw in ('{broken', '{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', ''):
            with self.subTest(raw=raw), self.assertRaises(FormatError) as caught:
                decode_json(raw)
            self.assertEqual(caught.exception.issues[0].kind, ErrorKind.FORMAT)

    def test_nonobject_is_format_error(self):
        for raw in ([], 'text', 42, None):
            with self.subTest(raw=raw), self.assertRaises(FormatError):
                parse_submission(raw)

    def test_error_has_code_field_message(self):
        with self.assertRaises(SchemaError) as caught:
            submission(student_id='')
        self.assertTrue(all(caught.exception.issues[0].to_dict()[x] for x in ('code','field','message')))

    def test_hash_includes_every_field_and_original_timestamp(self):
        base = submission()
        for change in ({'submission_id':'another'}, {'student_id':'other'}, {'code':base.code+'\n'},
                       {'template_id':'template'}, {'submitted_at':'2026-09-10T07:00:00Z'},
                       {'ai_declaration':dataclasses.replace(base.ai_declaration, verified_by_student=False)}):
            with self.subTest(change=change):
                self.assertNotEqual(base.content_hash, dataclasses.replace(base, **change).content_hash)
        self.assertEqual(base.content_hash, parse_submission(dict(reversed(list(payload().items())))).content_hash)

    def test_hash_is_stable_between_processes(self):
        env = {**os.environ, 'PYTHONHASHSEED':'123'}
        code = 'from school_lab.parsing import parse_submission_line; import sys; print(parse_submission_line(sys.stdin.read()).content_hash)'
        result = subprocess.run([sys.executable, '-c', code], input=line(), text=True, capture_output=True, check=True, env=env)
        self.assertEqual(submission().content_hash, result.stdout.strip())

    def test_unicode_survives(self):
        self.assertEqual(parse_submission_line(json.dumps(payload(text='Привет ✓'))).text, 'Привет ✓')
