import dataclasses
import unittest

from school_lab.analysis import AnalysisService
from school_lab.analyzers import LengthAnalyzer, create_ai_declaration_analyzer, create_missing_explanation_analyzer
from school_lab.contracts import Evidence
from school_lab.errors import AnalyzerError, AssignmentNotFoundError, ConfigError, InvalidReportError, UnknownAnalyzerError
from school_lab.registry import AnalyzerRegistry, default_registry
from tests.helpers import provider, submission


class Exploding:
    analyzer_id, analyzer_version = 'exploding', '1'

    def analyze(self, submission, context):
        raise RuntimeError('внутренний сбой')


class Mutating:
    analyzer_id, analyzer_version = 'mutating', '1'

    def analyze(self, submission, context):
        submission.code = 'hacked'


class Tampered:
    analyzer_id, analyzer_version = 'tampered', '1'

    def __init__(self, change):
        self.change = change

    def analyze(self, submission, context):
        report = LengthAnalyzer().analyze(submission, context)
        report = dataclasses.replace(report, analyzer_id=self.analyzer_id, analyzer_version=self.analyzer_version)
        return self.change(report)


def service_for(name, factory):
    registry = AnalyzerRegistry()
    registry.register(name, lambda config: factory())
    return AnalysisService(registry, provider(), [name])


class AnalysisServiceTests(unittest.TestCase):
    def test_selects_analyzer_by_registry(self):
        service = AnalysisService(default_registry(), provider(), ['length','template'])
        for name in ('length','template'):
            self.assertEqual(service.analyze(name, submission()).analyzer_id, name)

    def test_unknown_analyzer_and_assignment(self):
        with self.assertRaises(UnknownAnalyzerError):
            AnalysisService(default_registry(), provider(), ['unknown'])
        service = AnalysisService(default_registry(), provider(), ['length'])
        with self.assertRaises(UnknownAnalyzerError):
            service.analyze('template', submission())
        with self.assertRaises(AssignmentNotFoundError):
            service.analyze('length', submission(assignment_id='unknown'))

    def test_failure_keeps_cause(self):
        service = service_for('exploding', Exploding)
        with self.assertRaises(AnalyzerError) as caught:
            service.analyze('exploding', submission())
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)

    def test_mutation_is_stopped_and_original_is_retained(self):
        sub = submission()
        with self.assertRaises(AnalyzerError) as caught:
            service_for('mutating', Mutating).analyze('mutating', sub)
        self.assertIsInstance(caught.exception.__cause__, dataclasses.FrozenInstanceError)
        self.assertEqual(sub, submission())

    def test_bad_plugin_outputs_are_rejected_without_breaking_batch(self):
        def finding(report, **changes):
            return dataclasses.replace(report, findings=(dataclasses.replace(report.findings[0], **changes),))
        changes = [lambda r: None, lambda r: {},
                   lambda r: dataclasses.replace(r, submission_id='foreign'),
                   lambda r: dataclasses.replace(r, submission_hash='0'*64),
                   lambda r: dataclasses.replace(r, config_hash='0'*64),
                   lambda r: dataclasses.replace(r, analyzer_id='foreign'),
                   lambda r: dataclasses.replace(r, analyzer_version='wrong'),
                   lambda r: dataclasses.replace(r, report_id=' '),
                   lambda r: dataclasses.replace(r, created_at='2026-09-01'),
                   lambda r: dataclasses.replace(r, review_required=1),
                   lambda r: dataclasses.replace(r, findings=[]),
                   lambda r: dataclasses.replace(r, findings=(None,)),
                   lambda r: finding(r, explanation=' '), lambda r: finding(r, kind='verdict'),
                   lambda r: finding(r, evidence=(None,))]
        changes.extend(lambda r, score=s: finding(r, score=score) for s in (True, float('nan'),float('inf'),1.5,-0.1,'1',10**1000))
        for ev in (Evidence('s-1','code',0,1), Evidence('s-1','code',1,999),
                   Evidence('s-1','unknown',1,1), Evidence('foreign','code',1,1),
                   Evidence('s-1','code',True,1), Evidence('s-1','code',2,1)):
            changes.append(lambda r, ev=ev: finding(r, evidence=(ev,)))
        sub = submission()
        for index, change in enumerate(changes):
            with self.subTest(case=index):
                service = service_for('tampered', lambda: Tampered(change))
                with self.assertRaises(InvalidReportError):
                    service.analyze('tampered', sub)
                self.assertEqual(len(service.analyze_many([sub], ['tampered']).failures), 1)
                self.assertEqual(sub, submission())

    def test_batch_continues_after_failure(self):
        registry = default_registry()
        registry.register('exploding', lambda config: Exploding())
        service = AnalysisService(registry, provider(), ['exploding','length'])
        result = service.analyze_many([submission(submission_id='a'), submission(submission_id='b')], ['exploding','length'])
        self.assertEqual(len(result.reports), 2)
        self.assertEqual(len(result.failures), 2)

    def test_invalid_config_and_incompatible_factory_fail_early(self):
        for config in ({'mode':'gpt'}, {'feature_schema_version':'v99'}, {'prompt_template_version':1}):
            with self.subTest(config=config), self.assertRaises(ConfigError):
                AnalysisService(default_registry(), provider(), ['model-stub'], {'model-stub':config})
        with self.assertRaises(ConfigError):
            AnalysisService(default_registry(), provider(), ['length'], {'length':{'x':1}})
        for factory in (lambda config: None, lambda config: LengthAnalyzer()):
            reg = AnalyzerRegistry()
            reg.register('other', factory)
            with self.assertRaises(ConfigError):
                reg.create('other')

    def test_third_analyzers_need_only_registration(self):
        registry = default_registry()
        registry.register('ai-declaration', create_ai_declaration_analyzer)
        registry.register('missing-explanation', create_missing_explanation_analyzer)
        service = AnalysisService(registry, provider(), ['ai-declaration','missing-explanation'])
        self.assertEqual(service.analyze('ai-declaration', submission()).analyzer_id, 'ai-declaration')
        self.assertTrue(service.analyze('missing-explanation', submission(text='',code='x')).review_required)

    def test_registry_independence_duplicate_and_empty_name(self):
        first, second = default_registry(), default_registry()
        first.register('ai-declaration', create_ai_declaration_analyzer)
        self.assertNotIn('ai-declaration', second.ids())
        with self.assertRaises(ValueError):
            first.register('length', lambda config: LengthAnalyzer())
        with self.assertRaises(ValueError):
            first.register(' ', lambda config: LengthAnalyzer())
