# school-lab

Приём учебных работ, расширяемые анализаторы и сравнение сходства кода.
Трек **ML и MLOps**, Python **3.12+**. Это одно приложение: импорт, проверка,
анализ, поиск похожих сдач и оценка модели используют общие модели и контракты.
Результаты экспериментов и ограничения описаны в [REPORT.md](REPORT.md).

## Установка

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ml]"
```

Все зависимости находятся в локальном `.venv`. Базовые импорт и анализ работают
на стандартной библиотеке; extra `ml` добавляет scikit-learn и локальный MLflow,
`dev` — pytest. В Windows окружение активируется командой `.venv\Scripts\activate`.
Для точного повторения среды: `python -m pip install -r requirements.lock`, затем
`python -m pip install --no-build-isolation --no-deps -e .`.

## Команды

```bash
# Приём и анализ одиночных сдач:
school-lab import examples/submissions.jsonl
school-lab analyze examples/submissions.jsonl --assignments examples/assignments.json
school-lab analyze examples/submissions.jsonl --assignments examples/assignments.json \
  --analyzer requirements-baseline --mode ml --feature-schema features-v1

# Экспорт оригинальных text/code с manifest и контрольными суммами:
school-lab corpus examples/submissions.jsonl --out out/corpus

# Сравнение пар или top-k кандидатов:
school-lab similarity examples/corpus/submissions.jsonl \
  --assignments examples/corpus/assignments.json --out out/pairs.jsonl
school-lab similarity examples/corpus/submissions.jsonl \
  --assignments examples/corpus/assignments.json --submission-id f06-base --top-k 5

# Обучение, выбор порогов только на tune, оценка на eval и сохранение MLflow:
school-lab experiment
school-lab verify-experiment

# Воспроизведение учебных данных и последовательные измерения:
python scripts/generate_corpus.py
python scripts/measure.py
# Отдельный режим измеряет стоимость односдачных анализаторов:
python scripts/measure.py --analyzers --submissions 1000
```

`python -m school_lab` эквивалентен `school-lab`. Команды `import`, `analyze`,
`corpus`, `experiment` и `verify-experiment` выводят один JSON. `similarity` выдаёт
поток JSONL пар, а сводку и ошибки — в stderr. Коды завершения: **0** — успех,
**1** — ошибки записей/анализа с частичным результатом, **2** — ошибка источника,
конфигурации или аргументов. Каждый запуск приёма создаёт репозиторий в памяти.

Для `similarity --method tfidf` укажите в `--fit-path tuning.jsonl` отдельный
набор настройки. CLI отклоняет общие `submission_id` до обучения, а `experiment`
проверяет разделение семейств по provenance и split. Для `--out` укажите путь,
отличный от всех входных файлов. Порог 0.5 служит для демонстрации. Пороги,
выбранные на tune, сохраняются в результатах эксперимента.

## Структура

| Путь | Назначение |
|---|---|
| `src/school_lab/` | общие модели, приём, источники, реестр, CLI |
| `src/school_lab/analyzers/` | длина и разрешённый шаблон |
| `src/school_lab/ai/` | подготовка входа, baseline требований, проверяемый model-stub |
| `src/school_lab/similarity/` | признаки кода, сравнение пар, обучение и проверка модели |
| `tests/` | проверки контрактов, сервисов, CLI и воспроизводимости |
| `examples/` | маленькие примеры импорта, ошибок и конфликтов |
| `examples/corpus/` | 56 учебных сдач, происхождение, 756 размеченных пар и семейное разбиение |
| `scripts/` | генерация корпуса и измерения |
| `results/` | два итоговых файла: качество и производительность |
| `out/` | генерируемые модели, MLflow, полные ответы и нагрузочные данные; исключён из Git |

`experiment --corpus ... --out ... --results ...` позволяет изменить пути.
По умолчанию полные артефакты лежат в `out/experiment`, итоговые метрики с тремя
разобранными ошибками — в `results/quality.json`. `verify-experiment` проверяет
хеши корпуса, сохранённый MLflow run и воспроизводит все 756 пар без повторного fit.

`measure.py` делает по три последовательных процесса на 100/1000/5000 записей:
чтение, валидация, полный индекс и один top-5-запрос каждым методом. Медианы,
все прогоны и профиль сохраняются в `results/performance.json`, большие
промежуточные файлы — в `out/performance`. Это время одного поиска после
построения индекса, а не всех 12 497 500 пар при N=5000. Индекс растёт с корпусом;
потоковое чтение не делает память константной.

## Контракты

Submission v1 содержит schema_version, submission_id, student_id, assignment_id,
submitted_at, text, code, template_id и ai_declaration. Все поля обязательны.
Версия строго int=1; идентификаторы непустые, дата с часовым поясом, хотя бы одно
из text/code непустое. template_id — непустая строка или null. Декларация содержит
ровно used, tool, purpose, verified_by_student; при used=true инструмент и цель
обязательны. Неизвестные/повторные JSON-ключи, bool вместо int и NaN/Infinity
отклоняются. Примеры полной схемы находятся в `examples/submissions.jsonl`.

Сдача и декларация неизменяемы. Исходные text/code и строка времени сохраняются.
SHA-256 охватывает всю версию сдачи, включая ID/декларацию. Повтор той же версии —
duplicate; другое содержимое занятого ID — conflict без перезаписи. Новая версия
получает новый ID. Manifest экспорта хранит хеши и версию обработки; `verify_corpus`
пересчитывает целостность. Признаки модели хранятся отдельно от исходного текста.

Analyzer.analyze возвращает AnalysisReport одной сдачи. Сервис проверяет типы,
ID, версию, хеши, конечный score 0–1, объяснение и evidence. Пары используют
PairReport 2.0.0 с хешами обеих сдач. Evidence указывает включительные номера
исходных строк от 1. Один неудачный односдачный анализ не останавливает пакет.

Доступны length, template, requirements-baseline и model-stub. Baseline требований
ищет ключевые слова, а stub проверяет контракт ответа без сети. Схемы features-v1
и features-v2 явные; версия конфигурации, задание и активная схема/промпт входят
в config_hash. Неполный ответ модели и несовместимая версия отклоняются.

Сравнение пар использует token 3-граммы/Jaccard и TF-IDF/cosine. Комментарии и
служебные токены исключаются, точные блоки разрешённого шаблона учитываются отдельно.
Self-match, другое задание и версии того же студента исключены; такие версии
перечисляются отдельно. При пустых признаках score=null. SyntaxError получает
явное предупреждение; при успешной токенизации доступен token baseline.

Версия признаков `code-tokens-v2` приводит LF, CRLF и CR к общему виду при
токенизации. Хеш сдачи по-прежнему учитывает исходный код. Версия входит в
`config_hash`. При смене шаблона или версии признаков заново выполните fit и
выбор порогов на tune. `verify-experiment` воспроизводит сохранённые эксперименты
с их исходной версией признаков, включая `code-tokens-v1`.
Наборы tune/eval не пересекаются по family_id, производные не расходятся между ними.
Декларация AI не используется как признак или метка производности.

Сигнал review_required означает ручной разбор. При null также нужен разбор.
Точное исключение шаблона не распознаёт его переформатированные варианты;
это измеренное ограничение. На маленьком синтетическом корпусе классификатор
имеет F1 0.566 по определённым результатам. Сходство не доказывает нарушение,
готовность к решениям о реальных студентах не заявляется.

## Проверка

```bash
python -m unittest discover -s tests -t .
python -m pytest -q
school-lab experiment
school-lab verify-experiment
```

127 тестов, включая прежние проверки приёма и анализа. Без ML-пакетов 10 проверок
пропускаются. `requirements.lock` фиксирует среду; MLflow работает с локальными
SQLite и артефактами без внешнего сервера. При переносе проекта на другую машину
эксперимент нужно повторить: его локальные URI содержат абсолютные пути.
