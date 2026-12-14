import contextlib
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from school_lab.assignments import InMemoryAssignmentProvider
from school_lab.cli import main
from school_lab.errors import ConfigError
from school_lab.models import Assignment
from school_lab.similarity import FeatureConfig, SimilarityService, extract_features, stream_features
from school_lab.similarity.methods import TfidfMethod, jaccard, pair_features, validate_probability
from school_lab.sources import InMemorySource, JsonlSource
from tests.helpers import payload, submission

HAS_ML = importlib.util.find_spec('sklearn') is not None
HAS_TRACKING = importlib.util.find_spec('mlflow') is not None
ASSIGNMENT = Assignment('lab-1', allowed_template=('COURSE = "school"',))


def features(sid='s1', student=None, code='def solve(values):\n    return sum(values)\n', **kwargs):
    return extract_features(submission(submission_id=sid, student_id=student or sid, code=code, **kwargs), ASSIGNMENT)


class StreamingFeatureTests(unittest.TestCase):
    def test_pipeline_is_lazy_and_closes_source_on_early_close(self):
        source = InMemorySource([payload(), {'broken': True}])
        pipeline = stream_features(source, InMemoryAssignmentProvider([ASSIGNMENT]))
        self.assertFalse(source._active)
        self.assertEqual(next(pipeline).submission_id, 's-1')
        self.assertTrue(source._active)
        pipeline.close()
        self.assertFalse(source._active)

    def test_errors_are_numbered_and_later_valid_record_is_processed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            path.write_text('{broken\n{}\n' + json.dumps(payload()) + '\n', encoding='utf-8')
            errors = []
            rows = list(stream_features(JsonlSource(path), InMemoryAssignmentProvider([ASSIGNMENT]),
                                        on_error=lambda n, message: errors.append((n, message))))
            self.assertEqual(len(rows), 1)
            self.assertEqual([e[0] for e in errors], [1, 2])

    def test_exact_and_reformatted_copy_maximal_comments_ignored(self):
        original = features()
        formatted = features('s2', code='def solve ( values ) :  # comment\n\n    return sum (values)\n')
        self.assertEqual(jaccard(original, formatted), 1)
        self.assertEqual(original.tokens, formatted.tokens)

    def test_rename_and_independent_code_are_handled(self):
        original = features()
        renamed = features('s2', code='def process(items):\n    return sum(items)\n')
        independent = features('s3', code='answer = {42: "other"}\n')
        self.assertLess(jaccard(original, renamed), 1)
        self.assertEqual(jaccard(original, independent), 0)

    def test_empty_union_null_and_one_empty_union_zero(self):
        a = features(code='')
        b = features('s2', code='# comment')
        self.assertIsNone(jaccard(a, b))
        self.assertEqual(jaccard(a, features('s3')), 0)
        result = SimilarityService([a, b]).compare('s1', 's2')
        self.assertIsNone(result.score)
        self.assertTrue(result.review_required)

    def test_syntax_error_fallback_and_lexical_error_abstention(self):
        a = features(code='def broken(:\n')
        self.assertFalse(a.tokens)
        self.assertTrue(any('tokenize' in message for message in a.warnings))
        b = features(code='return 1 +\n')
        self.assertTrue(b.tokens)
        self.assertTrue(any('SyntaxError' in message for message in b.warnings))
        self.assertEqual(jaccard(b, features('s2', code='return 1 +\n')), 1)

    def test_template_is_separate_and_configuration_changes(self):
        a = features(code='COURSE = "school"\n')
        b = features('s2', code='COURSE = "school"\n')
        report = SimilarityService([a, b]).compare('s1', 's2')
        self.assertIsNone(report.score)
        self.assertEqual(len(report.template_evidence), 2)
        sub = submission(code='COURSE = "school"\nx = 1\n')
        before = extract_features(sub, ASSIGNMENT)
        after = extract_features(sub, replace(ASSIGNMENT, allowed_template=('x = 1',)))
        self.assertNotEqual(before.config_hash, after.config_hash)
        self.assertNotEqual(before.tokens, after.tokens)
        with self.assertRaises(ConfigError):
            SimilarityService([before, replace(after, submission_id='other', student_id='other')]).compare(sub.submission_id, 'other')

    def test_ai_declaration_is_not_feature_or_target(self):
        a = features()
        b = features(ai_declaration={'used': True, 'tool': 'secret tool', 'purpose': 'assist', 'verified_by_student': False})
        self.assertEqual(a.tokens, b.tokens)
        self.assertEqual(a.shingles, b.shingles)
        self.assertNotEqual(a.submission_hash, b.submission_hash)

    def test_no_trigram_across_removed_template_block(self):
        a = features(code='first\nCOURSE = "school"\nlast\n')
        self.assertFalse(a.shingles)

    def test_python_line_endings_preserve_tokens_and_original_coordinates(self):
        source = 'label = """first\nsecond"""\nCOURSE = "school"\nb = 2\n'
        original = features(code=source)
        for separator in ('\r', '\r\n'):
            with self.subTest(separator=separator):
                variant = features('other', code=source.replace('\n', separator))
                self.assertEqual(variant.tokens, original.tokens)
                self.assertEqual(variant.token_lines, original.token_lines)
                self.assertNotEqual(variant.submission_hash, original.submission_hash)
                report = SimilarityService([original, variant]).compare('s1', 'other')
                self.assertEqual(report.score, 1)
                self.assertEqual(report.warnings, ())
                self.assertEqual([ev.start_line for ev in report.template_evidence], [3, 3])
                self.assertTrue(any(ev.submission_id == 'other' and ev.start_line == 4 for ev in report.evidence))


class PairServiceTests(unittest.TestCase):
    def test_topk_excludes_self_other_assignment_same_student(self):
        a, b = features(), features('s2')
        version = features('s3', student='s1')
        other = replace(features('s4'), assignment_id='other')
        service = SimilarityService([a, b, version, other])
        self.assertEqual([r.right_id for r in service.top_k('s1')], ['s2'])
        self.assertEqual(service.same_student_versions('s1'), ('s3',))
        self.assertEqual(len(list(service.pairs(assignment_id='lab-1'))), 2)
        for pair in [('s1', 's1'), ('s1', 's3'), ('s1', 's4')]:
            with self.assertRaises(ConfigError):
                service.compare(*pair)

    def test_evidence_references_existing_original_lines(self):
        codes = {'s1': '\n# comment\ndef solve(values):\n    return sum(values)\n',
                 's2': 'def solve(values):\n    # comment\n    return sum(values)\n'}
        service = SimilarityService([features(sid, code=code) for sid, code in codes.items()])
        report = service.compare('s1', 's2')
        self.assertEqual(report.score, 1)
        self.assertEqual({e.submission_id for e in report.evidence}, set(codes))
        for ev in report.evidence:
            self.assertTrue(1 <= ev.start_line <= ev.end_line <= len(codes[ev.submission_id].splitlines()))

    def test_symmetry_bounds_and_deterministic_reports(self):
        rows = [features(str(i), code=code) for i, code in enumerate(['x = 1', 'x = 2', '# only comment', 'def f():\n    return 3'])]
        service = SimilarityService(rows)
        for a in rows:
            for b in rows:
                if a == b:
                    continue
                x, y = service.compare(a.submission_id, b.submission_id), service.compare(b.submission_id, a.submission_id)
                self.assertEqual(x.score, y.score)
                self.assertTrue(x.score is None or 0 <= x.score <= 1)
                self.assertEqual(x, service.compare(a.submission_id, b.submission_id))

    def test_duplicate_and_conflicting_ids(self):
        a = features()
        self.assertEqual(len(SimilarityService([a, a]).records), 1)
        with self.assertRaises(ConfigError):
            SimilarityService([a, features(code='other = 3')])

    def test_invalid_configuration(self):
        for threshold in (True, -1, 2, float('nan'), float('inf')):
            with self.subTest(threshold=threshold), self.assertRaises(ConfigError):
                SimilarityService([], threshold=threshold)
        with self.assertRaises(ConfigError):
            FeatureConfig(ngram_size=2)
        service = SimilarityService([features(), features('s2')])
        for k in (0, -1, True):
            with self.assertRaises(ConfigError):
                service.top_k('s1', k)
        with self.assertRaises(ConfigError):
            service.top_k('missing')
        with self.assertRaises(ConfigError):
            service.compare('s1', 's2', 'missing')


@unittest.skipUnless(HAS_ML, 'install .[ml]')
class TfidfTests(unittest.TestCase):
    def test_fit_only_tune_transform_never_learns_eval_vocabulary(self):
        model = TfidfMethod().fit([features(code='known = 1')])
        vocabulary = dict(model.vectorizer.vocabulary_)
        vectors = model.transform([features('s2', code='unseen_name = "never seen"')])
        self.assertEqual(vocabulary, model.vectorizer.vocabulary_)
        self.assertNotIn('NAME:unseen_name', vocabulary)
        self.assertEqual(model.fit_ids, ('s1',))
        with self.assertRaises(ConfigError):
            model.fit([features('s2')])

    def test_cosine_copy_maximal_and_oov_null(self):
        a, b = features(), features('s2')
        model = TfidfMethod().fit([a])
        report = SimilarityService([a, b], tfidf=model).compare('s1', 's2', 'tfidf')
        self.assertEqual(report.score, 1)
        self.assertTrue(report.evidence)
        oov = model.transform([features(code='unseen')])[0]
        known = model.transform([a])[0]
        self.assertIsNone(model.cosine(oov, known))
        with self.assertRaises(ConfigError):
            TfidfMethod().fit([features(code='# empty')])

    def test_tfidf_evidence_points_to_the_same_token_on_both_sides(self):
        left = features('left', code='alpha\nbeta\n')
        right = features('right', code='beta\nalpha\n')
        model = TfidfMethod().fit([features('tune', code='alpha\nbeta\n')])
        service = SimilarityService([left, right], tfidf=model)
        report = service.compare('left', 'right', 'tfidf')
        self.assertEqual(report.score, 1)
        self.assertEqual([(ev.submission_id, ev.start_line) for ev in report.evidence],
                         [('left', 1), ('right', 2)])
        self.assertEqual(service.compare('right', 'left', 'tfidf').evidence, report.evidence[::-1])

    def test_new_template_refuses_stale_tfidf_and_changes_report_version_hash(self):
        a = features()
        model = TfidfMethod().fit([a])
        changed = replace(a, config_hash='new-template-config')
        with self.assertRaisesRegex(ConfigError, 'шаблон/схема'):
            model.transform([changed])
        old_report = SimilarityService([a, features('s2')]).compare('s1', 's2')
        new_report = SimilarityService([changed, replace(features('s2'), config_hash=changed.config_hash)]).compare('s1', 's2')
        self.assertNotEqual(old_report.config_hash, new_report.config_hash)
        self.assertEqual(new_report.analyzer_version, '2.0.0')

    def test_pair_features_are_symmetric_and_have_no_identity(self):
        a, b = features(), features('s2', code='x = 1')
        self.assertEqual(pair_features(a, b, .2, .4), pair_features(b, a, .2, .4))
        self.assertEqual(len(pair_features(a, b, None, None)), 6)

    def test_invalid_model_results_are_rejected(self):
        from school_lab.similarity.experiment import PairClassifier
        class Fake:
            def __init__(self, value):
                self.value = value
            def predict_proba(self, rows):
                return self.value
        for raw in ([], [[0, float('nan')]], [[-.1, 1.1]], [[.1, .2]], [[.2]], [[True, False]], 'text'):
            with self.subTest(raw=raw), self.assertRaises(ConfigError):
                PairClassifier(Fake(raw)).probabilities([[0] * 6])
        for raw in (True, float('nan'), '0.5', -1):
            with self.assertRaises(ConfigError):
                validate_probability(raw)


class SimilarityCliTests(unittest.TestCase):
    def test_cli_streams_pairs_and_reports_bad_records(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['similarity', 'examples/submissions.jsonl', '--assignments', 'examples/assignments.json'])
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertTrue(rows)
        self.assertTrue(all(r['left_id'] != r['right_id'] for r in rows))
        self.assertEqual(json.loads(err.getvalue())['errors'], [])

    def test_tfidf_requires_explicit_fit_path(self):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['similarity', 'examples/submissions.jsonl', '--assignments',
                                   'examples/assignments.json', '--method', 'tfidf']), 2)

    def test_output_must_not_alias_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'submissions.jsonl'
            fit = root / 'tune.jsonl'
            assignments = root / 'assignments.json'
            source.write_text(json.dumps(payload(assignment_id='assignment-01')) + '\n', encoding='utf-8')
            fit.write_text(json.dumps(payload(assignment_id='assignment-01', submission_id='tune')) + '\n',
                           encoding='utf-8')
            shutil.copyfile('examples/assignments.json', assignments)
            symbolic = root / 'same.jsonl'
            symbolic.symlink_to(source)
            hard = root / 'same-tune.jsonl'
            hard.hardlink_to(fit)
            originals = {path: path.read_bytes() for path in (source, fit, assignments)}
            args = ['similarity', str(source), '--assignments', str(assignments),
                    '--method', 'tfidf', '--fit-path', str(fit)]
            for output in (source, assignments, symbolic, hard):
                with self.subTest(output=output), contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main([*args, '--out', str(output)]), 2)
                    self.assertIn('--out совпадает с входным файлом', err.getvalue())
                    self.assertEqual({path: path.read_bytes() for path in originals}, originals)

    def test_tfidf_checks_ids_across_separate_files_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'comparison.jsonl'
            fit = Path(directory) / 'tune.jsonl'
            comparison = [payload(assignment_id='assignment-01'),
                          payload(assignment_id='assignment-01', submission_id='s-2', student_id='st-2')]
            source.write_text(''.join(json.dumps(row) + '\n' for row in comparison), encoding='utf-8')
            fit.write_text(json.dumps({**comparison[0], 'code': 'different_content = 42'}) + '\n',
                           encoding='utf-8')
            args = ['similarity', str(source), '--assignments', 'examples/assignments.json',
                    '--method', 'tfidf', '--fit-path', str(fit)]
            with patch.object(TfidfMethod, 'fit') as train, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(args), 2)
                self.assertIn('пересекаются по submission_id', err.getvalue())
                train.assert_not_called()
            if HAS_ML:
                fit.write_text(json.dumps({**comparison[0], 'submission_id': 'tune', 'student_id': 'another'}) + '\n',
                               encoding='utf-8')
                with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(args), 0)
                self.assertEqual(json.loads(out.getvalue())['score'], 1)


@unittest.skipUnless(HAS_ML and HAS_TRACKING, 'install .[ml]')
class ExperimentTests(unittest.TestCase):
    def test_invalid_split_shapes_use_cli_config_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / 'corpus'
            shutil.copytree('examples/corpus', corpus)
            args = ['experiment', '--corpus', str(corpus), '--out', str(root / 'out'),
                    '--results', str(root / 'results')]
            invalid_splits = ({}, {'families': None}, {'families': {'tune': ['f00']}},
                              {'families': {'tune': 'f00', 'eval': []}},
                              {'families': {'tune': [{}], 'eval': []}})
            for split in invalid_splits:
                with self.subTest(split=split), contextlib.redirect_stderr(io.StringIO()) as err:
                    (corpus / 'split.json').write_text(json.dumps(split), encoding='utf-8')
                    self.assertEqual(main(args), 2)
                    self.assertIn('split.json', err.getvalue())

    def test_corpus_and_family_split_and_deliberate_leak_rejected(self):
        from school_lab.similarity.experiment import validate_split
        from school_lab.assignments import load_assignments
        directory = Path('examples/corpus')
        provenance = json.loads((directory / 'provenance.json').read_text())
        pairs = json.loads((directory / 'pairs.json').read_text())
        split = json.loads((directory / 'split.json').read_text())
        records = {r.submission_id: r for r in stream_features(JsonlSource(directory / 'submissions.jsonl'),
                                                              load_assignments(directory / 'assignments.json'))}
        self.assertGreaterEqual(len(records), 30)
        self.assertGreaterEqual(len(pairs), 40)
        self.assertGreaterEqual(sum(p['template_only'] for p in pairs), 5)
        validate_split(records, provenance, pairs, split)
        for bad_provenance, bad_pairs in (([{}], pairs), (provenance, [None]),
                                          (provenance, [{**pairs[0], 'left_id': []}]),
                                          ([{**provenance[0], 'template_only_source': 1}], pairs)):
            with self.assertRaises(ConfigError):
                validate_split(records, bad_provenance, bad_pairs, split)
        split['families']['eval'].append(split['families']['tune'][0])
        with self.assertRaisesRegex(ConfigError, 'утечка'):
            validate_split(records, provenance, pairs, split)

    def test_metrics_and_threshold_do_not_count_abstentions_as_tn(self):
        from school_lab.similarity.experiment import metrics, choose_threshold
        result = metrics([True, False, True, False], [True, True, None, False])
        self.assertEqual(result['confusion_matrix'], {'tp': 1, 'fp': 1, 'tn': 1, 'fn': 0})
        self.assertEqual(result['undefined_fraction'], .25)
        self.assertEqual(result['positive_detection_rate_all'], .5)
        self.assertEqual(choose_threshold([True, False], [.8, .2]), .8)

    def test_saved_experiment_repeats_and_is_present_in_mlflow(self):
        import joblib
        from mlflow import MlflowClient
        from school_lab.similarity.experiment import run_experiment
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'first', Path(directory) / 'second'
            a = run_experiment('examples/corpus', first)
            b = run_experiment('examples/corpus', second)
            self.assertEqual(a['semantic_hash'], b['semantic_hash'])
            saved = joblib.load(first / 'model.joblib')
            rows = json.loads((first / 'predictions.json').read_text())
            predicted = saved['classifier'].probabilities([r['features'] for r in rows])
            for row, probability in zip(rows, predicted):
                if row['classifier'] is not None:
                    self.assertAlmostEqual(row['classifier'], probability)
            provenance = json.loads((first / 'corpus/provenance.json').read_text())
            tuning_ids = {p['submission_id'] for p in provenance if p['split'] == 'tune'}
            self.assertEqual(set(saved['tfidf'].fit_ids), tuning_ids)
            tracking = json.loads((first / 'tracking.json').read_text())
            client = MlflowClient(tracking_uri=tracking['tracking_uri'])
            run = client.get_run(tracking['run_id'])
            self.assertEqual(run.info.status, 'FINISHED')
            self.assertIn('classifier.f1', run.data.metrics)
            self.assertTrue({'corpus', 'summary.json', 'model.joblib'} <=
                            {item.path for item in client.list_artifacts(tracking['run_id'])})
            from school_lab.similarity.experiment import verify_experiment
            self.assertEqual(verify_experiment(first)['verified_pairs'], a['counts']['tune_pairs'] + a['counts']['eval_pairs'])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(['verify-experiment', str(first)]), 0)
            self.assertFalse(json.loads(output.getvalue())['refit'])
            artifact = first / 'model.joblib'
            original = artifact.read_bytes()
            artifact.write_bytes(original + b'stale')
            with self.assertRaisesRegex(ConfigError, 'артефакт'):
                verify_experiment(first)
            artifact.write_bytes(original)
            (first / 'corpus/submissions.jsonl').write_text('tampered\n')
            with self.assertRaisesRegex(ConfigError, 'корпус'):
                verify_experiment(first)
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['verify-experiment', str(first)]), 2)
