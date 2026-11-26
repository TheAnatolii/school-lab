"""Общие проверки всех анализаторов, в том числе baseline/model-stub."""

import copy
import dataclasses
import unittest

from school_lab.ai.analyzers import create_baseline_analyzer, create_model_stub_analyzer
from school_lab.analyzers import AIDeclarationAnalyzer, LengthAnalyzer, MissingExplanationAnalyzer, TemplateAnalyzer
from school_lab.analyzers.template import template_ranges
from school_lab.contracts import Analyzer
from school_lab.errors import ConfigError
from school_lab.validation import report_problems
from tests.helpers import context, submission

FACTORIES = [LengthAnalyzer, TemplateAnalyzer, AIDeclarationAnalyzer, MissingExplanationAnalyzer,
             create_baseline_analyzer, create_model_stub_analyzer]
SUBMISSIONS = [submission(), submission(text='', code='x'), submission(text='x', code=''),
               submission(code='def solve(data):\r\n    raise NotImplementedError\r\n'),
               submission(code='\n\ndef solve(data):\n    raise NotImplementedError\n\n'),
               submission(code='# комментарий\nclass Класс: pass')]


class AnalyzerContractTests(unittest.TestCase):
    def test_common_contract_and_immutable_original(self):
        for factory in FACTORIES:
            analyzer = factory()
            self.assertIsInstance(analyzer, Analyzer)
            for sub in SUBMISSIONS:
                before = copy.deepcopy(sub)
                with self.subTest(analyzer=analyzer.analyzer_id, code=sub.code):
                    report = analyzer.analyze(sub, context())
                    self.assertEqual(report_problems(report, sub, context(), analyzer.analyzer_id, analyzer.analyzer_version), [])
                    self.assertEqual(report.submission_hash, sub.content_hash)
                    self.assertEqual(sub, before)
                    for finding in report.findings:
                        for ev in finding.evidence:
                            self.assertEqual(ev.submission_id, sub.submission_id)
                            self.assertTrue(1 <= ev.start_line <= ev.end_line <= len(getattr(sub, ev.field).splitlines()))

    def test_deterministic_findings_and_unique_analysis_attempts(self):
        for factory in FACTORIES:
            with self.subTest(factory=factory):
                first = factory().analyze(submission(), context())
                second = factory().analyze(submission(), context())
                self.assertEqual(first.findings, second.findings)
                self.assertEqual(first.config_hash, second.config_hash)
                self.assertEqual(first.submission_hash, second.submission_hash)
                self.assertNotEqual(first.report_id, second.report_id)

    def test_hash_changes_with_config_version_or_assignment_template(self):
        ctx = context()
        changed = dataclasses.replace(ctx, assignment=dataclasses.replace(ctx.assignment, allowed_template=('x',)))
        for factory in (LengthAnalyzer, TemplateAnalyzer):
            base = factory().analyze(submission(), ctx).config_hash
            self.assertNotEqual(base, factory().analyze(submission(), changed).config_hash)
            self.assertNotEqual(base, factory().analyze(submission(), dataclasses.replace(ctx, config_version='2')).config_hash)


class LengthTests(unittest.TestCase):
    def test_counts_separate_fields_and_original_line_numbers(self):
        report = LengthAnalyzer().analyze(submission(text='\na\n \nb\n', code='x\n\ny\nz'), context())
        finding = report.findings[0]
        self.assertIn('text=2, code=3', finding.explanation)
        self.assertIn('не оценивает', finding.explanation)
        self.assertIsNone(finding.score)
        self.assertEqual([(e.field, e.start_line) for e in finding.evidence],
                         [('text',2), ('text',4), ('code',1), ('code',3), ('code',4)])


class TemplateTests(unittest.TestCase):
    def analyze(self, code):
        return TemplateAnalyzer().analyze(submission(code=code), context()).findings[0]

    def test_two_line_block_twice_and_original_numbers(self):
        finding = self.analyze('\ndef solve(data):\n    raise NotImplementedError\nx\ndef solve(data):\n    raise NotImplementedError\n')
        self.assertEqual([(e.start_line,e.end_line) for e in finding.evidence], [(2,3),(5,6)])
        self.assertAlmostEqual(finding.score, 4/5)
        self.assertIn('допустимое', finding.explanation)

    def test_changed_space_and_broken_block_do_not_match(self):
        for code in ('def solve(data):\n  raise NotImplementedError',
                     'def solve(data):\n\n    raise NotImplementedError', 'x'):
            with self.subTest(code=code):
                self.assertEqual(self.analyze(code).evidence, ())
                self.assertEqual(self.analyze(code).score, 0)

    def test_template_applies_only_to_code(self):
        report = TemplateAnalyzer().analyze(submission(text='def solve(data):\n    raise NotImplementedError', code='x'), context())
        self.assertEqual(report.findings[0].evidence, ())

    def test_blank_template_overlaps_and_trailing_newline(self):
        self.assertEqual(template_ranges('a\nb\na\nb\n', 'a\nb\n'), ((1,2),(3,4)))
        self.assertEqual(template_ranges('a\na\na', 'a\na'), ((1,2),(2,3)))
        self.assertEqual(template_ranges('a\n', ' \n'), ())
        self.assertEqual(template_ranges('a\r\nb\r\n', 'a\nb\n'), ((1,2),))

    def test_foreign_context_is_rejected(self):
        with self.assertRaises(ConfigError):
            TemplateAnalyzer().analyze(submission(assignment_id='another'), context())


class DeclarationTests(unittest.TestCase):
    def test_valid_used_and_unused(self):
        report = AIDeclarationAnalyzer().analyze(submission(), context())
        self.assertIn('не заявлено', report.findings[0].explanation)
        used = submission(ai_declaration={'used':True,'tool':'assistant','purpose':'обсуждение','verified_by_student':False})
        self.assertTrue(AIDeclarationAnalyzer().analyze(used, context()).review_required)

    def test_defence_check_on_incomplete_internal_model(self):
        # Parser такую внешнюю запись отклоняет. Плагин защищает и от ошибочно собранной внутренней модели.
        sub = submission()
        invalid = dataclasses.replace(sub, ai_declaration=dataclasses.replace(sub.ai_declaration, used=True))
        report = AIDeclarationAnalyzer().analyze(invalid, context())
        self.assertIn('неполная', report.findings[0].explanation)
        self.assertTrue(report.review_required)


class MissingExplanationTests(unittest.TestCase):
    def test_missing_text_is_observation_without_grade(self):
        report = MissingExplanationAnalyzer().analyze(submission(text='', code='x'), context())
        self.assertIsNone(report.findings[0].score)
        self.assertTrue(report.review_required)
        self.assertEqual(report.findings[0].evidence[0].start_line, 1)
