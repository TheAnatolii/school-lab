"""Фиксированная оценка: fit/выбор порога на tune, единственная оценка на eval."""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from ..assignments import load_assignments
from ..errors import ConfigError
from ..hashing import hash_config, sha256_hex
from ..parsing import decode_json
from ..sources import JsonlSource
from .features import FEATURE_VERSION, CodeFeatures, FeatureConfig, stream_features
from .methods import PAIR_FEATURE_NAMES, TfidfMethod, pair_features, validate_probability
from .service import SimilarityService


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='utf-8')


def metrics(labels: list[bool], predictions: list[bool | None]) -> dict:
    if len(labels) != len(predictions) or not labels:
        raise ConfigError('метрики: нужны непустые равные списки')
    tp = fp = tn = fn = abstained = 0
    for label, prediction in zip(labels, predictions):
        if prediction is None:
            abstained += 1
        elif label and prediction:
            tp += 1
        elif prediction:
            fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'confusion_matrix': {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn},
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'undefined_fraction': abstained / len(labels), 'undefined_count': abstained,
            'evaluated': len(labels) - abstained, 'total': len(labels),
            'abstained_positive': sum(y and p is None for y, p in zip(labels, predictions)),
            'positive_detection_rate_all': tp / sum(labels) if any(labels) else 0.0}


def predict(scores: list[float | None], threshold: float) -> list[bool | None]:
    return [None if s is None else s >= threshold for s in scores]


def choose_threshold(labels: list[bool], scores: list[float | None]) -> float:
    # Верхний порог 1 допустим; равенство с порогом означает review.
    candidates = sorted({0.0, 1.0, *(s for s in scores if s is not None)})
    return max(candidates, key=lambda threshold: (metrics(labels, predict(scores, threshold))['f1'], threshold))


def _rows(name: str, data: object, fields: tuple[str, ...]) -> list[dict]:
    if not isinstance(data, list) or not all(
        isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip() for k in fields)
        for row in data
    ):
        raise ConfigError(f'{name}.json: нужны записи с непустыми полями {", ".join(fields)}')
    return data


def validate_split(records: Mapping[str, CodeFeatures], provenance: object, pairs: object, split: object) -> None:
    """Защита от случайного изменения семейства, метки и происхождения пары."""
    families = split.get('families') if isinstance(split, dict) else None
    if not isinstance(families, dict):
        raise ConfigError('split.json: ожидается объект families с наборами tune и eval')
    family_sets = {}
    for name in ('tune', 'eval'):
        values = families.get(name)
        if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
            raise ConfigError(f'split.json: families.{name} должен быть списком непустых строк')
        family_sets[name] = set(values)
    tune, evaluation = family_sets['tune'], family_sets['eval']

    provenance = _rows('provenance', provenance, ('submission_id', 'assignment_id', 'family_id', 'split'))
    pairs = _rows('pairs', pairs, ('left_id', 'right_id', 'split'))
    if any('parent_id' not in p or (p['parent_id'] is not None and not isinstance(p['parent_id'], str))
           or type(p.get('template_only_source')) is not bool for p in provenance):
        raise ConfigError('provenance.json: неверный parent_id или template_only_source')
    by_id = {p['submission_id']: p for p in provenance}
    if len(by_id) != len(provenance) or set(by_id) != set(records):
        raise ConfigError('provenance должен однозначно покрывать все сдачи')
    if tune & evaluation:
        raise ConfigError('утечка семейства между tune и eval')
    if tune | evaluation != {p['family_id'] for p in provenance}:
        raise ConfigError('разбиение не покрывает семейства корпуса')
    for p in provenance:
        if p['split'] not in family_sets or p['family_id'] not in family_sets[p['split']]:
            raise ConfigError('семейство не соответствует split')
        if p['assignment_id'] != records[p['submission_id']].assignment_id:
            raise ConfigError('assignment_id provenance не соответствует сдаче')
        if p['parent_id'] is not None:
            parent = by_id.get(p['parent_id'])
            if parent is None or parent['family_id'] != p['family_id'] or parent['split'] != p['split']:
                raise ConfigError('производная пересекает семейство или split')
    seen = set()
    for pair in pairs:
        if pair['left_id'] not in by_id or pair['right_id'] not in by_id:
            raise ConfigError('пара ссылается на отсутствующую сдачу')
        a, b = by_id[pair['left_id']], by_id[pair['right_id']]
        key = tuple(sorted((pair['left_id'], pair['right_id'])))
        if key in seen or key[0] == key[1]:
            raise ConfigError('повтор или self-match в разметке пар')
        seen.add(key)
        if a['split'] != b['split'] or a['split'] != pair['split']:
            raise ConfigError('пара пересекает tune и eval')
        if type(pair.get('derivation_relation')) is not bool or type(pair.get('template_only')) is not bool:
            raise ConfigError('метки пары должны быть bool')
        if pair['derivation_relation'] != (a['family_id'] == b['family_id']):
            raise ConfigError('derivation_relation расходится с происхождением')
        if pair['template_only'] != (a['template_only_source'] and b['template_only_source']):
            raise ConfigError('template_only расходится с происхождением')


@dataclass
class PairClassifier:
    estimator: object

    @classmethod
    def fit(cls, features: Sequence[Sequence[float]], labels: Sequence[bool], seed: int) -> PairClassifier:
        from sklearn.linear_model import LogisticRegression
        if len(set(labels)) != 2:
            raise ConfigError('для обучения нужны оба класса')
        estimator = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=seed)
        estimator.fit(features, labels)
        return cls(estimator)

    def probabilities(self, rows: Sequence[Sequence[float]]) -> list[float]:
        import numpy as np
        try:
            result = np.asarray(self.estimator.predict_proba(rows))
            if result.shape != (len(rows), 2) or result.dtype.kind not in 'fiu' or not np.isfinite(result).all():
                raise ValueError('размер или нечисловое значение')
            if not np.all((0 <= result) & (result <= 1)) or not np.allclose(result.sum(axis=1), 1):
                raise ValueError('вероятности не нормированы')
            return [validate_probability(float(v)) for v in result[:, 1]]
        except (ValueError, TypeError, AttributeError) as exc:
            raise ConfigError(f'невалидный результат классификатора: {exc}') from exc


def run_experiment(corpus: str | Path, out: str | Path, *, tracking_uri: str | None = None,
                   seed: int = 42, results_dir: str | Path | None = None) -> dict:
    import joblib
    from mlflow import MlflowClient

    corpus, out = Path(corpus), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    assignments = load_assignments(corpus / 'assignments.json')
    extracted = list(stream_features(JsonlSource(corpus / 'submissions.jsonl'), assignments))
    records = {r.submission_id: r for r in extracted}
    if len(records) != len(extracted):
        raise ConfigError('повтор submission_id в экспериментальном корпусе')
    provenance = decode_json((corpus / 'provenance.json').read_text(encoding='utf-8'))
    pairs = decode_json((corpus / 'pairs.json').read_text(encoding='utf-8'))
    split = decode_json((corpus / 'split.json').read_text(encoding='utf-8'))
    validate_split(records, provenance, pairs, split)
    tuning_ids = {p['submission_id'] for p in provenance if p['split'] == 'tune'}
    tfidf = TfidfMethod().fit(records[sid] for sid in sorted(tuning_ids))
    service = SimilarityService(records.values(), tfidf=tfidf)
    rows = []
    for pair in pairs:
        a, b = pair['left_id'], pair['right_id']
        token = service.compare(a, b, 'token')
        cosine = service.compare(a, b, 'tfidf')
        rows.append({**pair, 'token': token.score, 'tfidf': cosine.score,
                     'analyzer_version': token.analyzer_version,
                     'left_hash': token.left_hash, 'right_hash': token.right_hash,
                     'token_config_hash': token.config_hash, 'tfidf_config_hash': cosine.config_hash,
                     'features': pair_features(records[a], records[b], token.score, cosine.score),
                     'evidence': token.to_dict()['evidence'],
                     'template_evidence': token.to_dict()['template_evidence']})
    tune = [r for r in rows if r['split'] == 'tune']
    evaluation = [r for r in rows if r['split'] == 'eval']
    if not tune or not evaluation:
        raise ConfigError('нужны пары tune и eval')
    classifier = PairClassifier.fit([r['features'] for r in tune], [r['derivation_relation'] for r in tune], seed)
    for subset in (tune, evaluation):
        probabilities = classifier.probabilities([r['features'] for r in subset])
        for row, probability in zip(subset, probabilities):
            row['classifier'] = probability if row['token'] is not None or row['tfidf'] is not None else None
    thresholds, results = {}, {}
    for method in ('token', 'tfidf', 'classifier'):
        threshold = choose_threshold([r['derivation_relation'] for r in tune], [r[method] for r in tune])
        thresholds[method] = threshold
        for subset in (tune, evaluation):
            for row, prediction in zip(subset, predict([r[method] for r in subset], threshold)):
                row[f'{method}_prediction'] = prediction
                row[f'{method}_review_required'] = prediction is not False
        results[method] = metrics([r['derivation_relation'] for r in evaluation],
                                  [r[f'{method}_prediction'] for r in evaluation])
        results[method]['review_required_metrics'] = metrics(
            [r['derivation_relation'] for r in evaluation], [r[f'{method}_review_required'] for r in evaluation])
    params = {'seed': seed, 'feature_version': FEATURE_VERSION, 'ngram_size': 3,
              'classifier': 'LogisticRegression', 'C': 1.0, 'class_weight': 'balanced', 'max_iter': 1000,
              'pair_features': list(PAIR_FEATURE_NAMES), 'threshold_policy': 'max tune F1; highest on ties',
              'tfidf': {'analyzer': 'token unigram identity', 'norm': 'l2', 'use_idf': True,
                        'smooth_idf': True, 'sublinear_tf': False, 'min_df': 1, 'max_df': 1.0},
              'template_policy': 'exclude exact line blocks; report original line ranges',
              'tfidf_fit_ids': list(tfidf.fit_ids), 'thresholds': thresholds}
    # Хеши охватывают все файлы входа, а не только доверенное поле dataset_hash.
    inputs = {p.name: sha256_hex(p.read_bytes()) for p in sorted(corpus.iterdir())
              if p.suffix in ('.json', '.jsonl')}
    semantic = {'params': params, 'input_hashes': inputs, 'metrics': results, 'rows': rows}
    semantic_hash = hash_config(semantic)
    versions = {name: version(name) for name in ('scikit-learn', 'numpy', 'scipy', 'mlflow-skinny', 'joblib',
                                                'sqlalchemy', 'alembic')}
    summary = {'experiment_version': 'similarity-ml-v1', 'semantic_hash': semantic_hash,
               'params': params, 'metrics': results, 'input_hashes': inputs,
               'counts': {'submissions': len(records), 'tune_pairs': len(tune), 'eval_pairs': len(evaluation),
                          'template_only_pairs': sum(r['template_only'] for r in rows)},
               'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions},
               'source_hashes': {p.name: sha256_hex(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))},
               'metric_policy': 'confusion/precision/recall/F1 on defined pairs; abstentions reported separately',
               'limitations': 'Synthetic small corpus. Tune fitting and threshold selection share data; tune F1 is optimistic. '
                              'Pair observations are dependent. No claim about real students or readiness for sanctions.'}
    summary['error_analysis'] = []
    for category, explanation, matches in (
        ('renaming', 'Переименование разрушает совпадения токенов; производная пропущена.',
         lambda r: r['derivation_relation'] and r['token_prediction'] is False),
        ('independent', 'Общие имена и синтаксис независимых решений дали ложный сигнал.',
         lambda r: not r['derivation_relation'] and not r['template_only'] and r['token_prediction'] is True),
        ('template', 'Переформатированный разрешённый шаблон не исключён точным поиском строк.',
         lambda r: r['template_only'] and r['token_prediction'] is True),
    ):
        case = next((r for r in evaluation if matches(r)), None)
        if case is not None:
            summary['error_analysis'].append({**case, 'category': category, 'analysis': explanation})
    save_json(out / 'predictions.json', rows)
    joblib.dump({'tfidf': tfidf, 'classifier': classifier, 'thresholds': thresholds,
                 'semantic_hash': semantic_hash}, out / 'model.joblib')
    summary['model_sha256'] = sha256_hex((out / 'model.joblib').read_bytes())
    save_json(out / 'summary.json', summary)
    # Копия исходников корпуса и provenance нужна для воспроизведения отдельно от checkout.
    for path in corpus.iterdir():
        if path.suffix in ('.json', '.jsonl'):
            target = out / 'corpus' / path.name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(path.read_bytes())
    uri = tracking_uri or f'sqlite:///{(out / "mlflow.db").resolve().as_posix()}'
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name('school-lab-similarity')
    eid = experiment.experiment_id if experiment else client.create_experiment(
        'school-lab-similarity', artifact_location=(out / 'mlartifacts').resolve().as_uri())
    run = client.create_run(eid, tags={'mlflow.runName': f'similarity-seed-{seed}', 'semantic_hash': semantic_hash})
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)
        for method, values in results.items():
            for key, value in values.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    client.log_metric(run_id, f'{method}.{key}', value)
            for key, value in values['confusion_matrix'].items():
                client.log_metric(run_id, f'{method}.{key}', value)
        for name in ('summary.json', 'predictions.json', 'model.joblib'):
            client.log_artifact(run_id, str(out / name))
        client.log_artifacts(run_id, str(out / 'corpus'), 'corpus')
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status='FAILED')
        raise
    save_json(out / 'tracking.json', {'tracking_uri': uri, 'run_id': run_id, 'experiment_id': eid})
    if results_dir is not None:
        save_json(Path(results_dir) / 'quality.json', summary)
    return summary


def verify_experiment(directory: str | Path = "out/experiment") -> dict:
    directory = Path(directory)
    import joblib
    from mlflow import MlflowClient

    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    rows = json.loads((directory / 'predictions.json').read_text(encoding='utf-8'))
    inputs = {name: sha256_hex((directory / 'corpus' / name).read_bytes()) for name in summary['input_hashes']}
    if inputs != summary['input_hashes']:
        raise ConfigError('изменён сохранённый корпус')
    semantic = {'params': summary['params'], 'input_hashes': inputs, 'metrics': summary['metrics'], 'rows': rows}
    if hash_config(semantic) != summary['semantic_hash']:
        raise ConfigError('результаты не соответствуют semantic_hash')
    config = FeatureConfig(version=summary['params']['feature_version'])
    if summary['params']['pair_features'] != list(PAIR_FEATURE_NAMES):
        raise ConfigError('несовместимая схема признаков пары')
    if 'model_sha256' in summary and summary['model_sha256'] != sha256_hex((directory / 'model.joblib').read_bytes()):
        raise ConfigError('устаревший или повреждённый артефакт модели')
    # Загружаем только собственный локальный артефакт этого эксперимента.
    model = joblib.load(directory / 'model.joblib')
    if model['semantic_hash'] != summary['semantic_hash'] or model['thresholds'] != summary['params']['thresholds']:
        raise ConfigError('модель относится к другому эксперименту')
    records = list(stream_features(JsonlSource(directory / 'corpus/submissions.jsonl'),
                                   load_assignments(directory / 'corpus/assignments.json'), config))
    service = SimilarityService(records, tfidf=model['tfidf'])
    replay_features = []
    for row in rows:
        a, b = row['left_id'], row['right_id']
        token = service.compare(a, b).score
        cosine = service.compare(a, b, 'tfidf').score
        for expected, actual in ((row['token'], token), (row['tfidf'], cosine)):
            if expected != actual and (expected is None or actual is None or
                                       not math.isclose(expected, actual, abs_tol=1e-12)):
                raise ConfigError(f'не совпал replay пары {a}/{b}')
        features = pair_features(service.records[a], service.records[b], token, cosine)
        if len(features) != len(row['features']) or not all(
                math.isclose(x, y, abs_tol=1e-12) for x, y in zip(features, row['features'])):
            raise ConfigError('не совпали признаки пары')
        replay_features.append(features)
    probabilities = model['classifier'].probabilities(replay_features)
    for row, probability in zip(rows, probabilities):
        expected = row['classifier']
        if expected is not None and not math.isclose(probability, expected, abs_tol=1e-12):
            raise ConfigError('не совпал replay классификатора')
    tracking = json.loads((directory / 'tracking.json').read_text(encoding='utf-8'))
    client = MlflowClient(tracking_uri=tracking['tracking_uri'])
    run = client.get_run(tracking['run_id'])
    if run.info.status != 'FINISHED' or run.data.tags['semantic_hash'] != summary['semantic_hash']:
        raise ConfigError('MLflow run не завершён или относится к другой версии')
    return {'verified_pairs': len(rows), 'semantic_hash': summary['semantic_hash'],
            'mlflow_status': run.info.status, 'refit': False}

