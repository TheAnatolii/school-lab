# school-lab

Приём учебных работ, фоновые задания, расширяемые анализаторы и сравнение сходства кода.
Трек **ML и MLOps**, Python **3.12+**. Это одно приложение: импорт, проверка,
HTTP API, анализ, поиск похожих сдач и оценка модели используют общие модели и контракты.
Результаты экспериментов и ограничения описаны в [REPORT.md](REPORT.md).

## Быстрый запуск release-1.0

В чистой копии проекта с Python 3.12 выполните команды из корня каталога.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python scripts/demo.py
python -m pytest -q
```

Демо создаёт временную SQLite и одноразовые профили, поднимает API на
`127.0.0.1`, отправляет учебную работу с AI-декларацией, запускает baseline
и stub. Затем клиент преподавателя читает исходник и основания, вводит два
заранее заданных решения. После перезапуска студент видит два отчёта и
историю обратной связи. В конце ожидаются `succeeded: 2` и `retries: 0`.
После выхода временные данные удаляются. Для сохранения работ используйте
[постоянный запуск](#http-api).

Релиз работает локально в отдельных процессах. Uvicorn владеет файлом
`out/school-lab.sqlite3`, каждый вызов анализатора идёт в дочернем процессе.
В другом терминале с тем же окружением запустите эксперимент с локальным
MLflow. Его SQLite и артефакты сохраняются отдельно в `out/experiment/`.
Оба режима после установки работают без внешней сети.

```bash
school-lab experiment --seed 42 --results out/results
school-lab verify-experiment
python scripts/compare_quality.py
```

Ожидаются 756 воспроизведённых пар, `FINISHED` и `refit: false`.
Для установки без доступа к индексу заранее выполните на той же платформе
`python -m pip download -r requirements.lock -d wheels`. В чистом окружении
добавьте к команде установки зависимостей `--no-index --find-links wheels`.
Для разработки доступна установка `python -m pip install -e ".[api,dev,ml]"`.
В Windows окружение активируется командой `.venv\Scripts\activate`.

Для независимой проверки передайте чистую копию студенту или преподавателю.
Попросите записать дату, ОС, версию Python, команды, результаты демо,
тестов и проверки MLflow, а при сбое — первый текст ошибки без секретов.
[Протокол локальной проверки](REPORT.md#проверка-релиза) содержит ожидаемые результаты.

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
python scripts/measure_execution.py
```

`python -m school_lab` эквивалентен `school-lab`. Команды `import`, `analyze`,
`corpus`, `experiment` и `verify-experiment` выводят один JSON. `similarity` выдаёт
поток JSONL пар, а сводку и ошибки — в stderr. Коды завершения: **0** — успех,
**1** — ошибки записей/анализа с частичным результатом, **2** — ошибка источника,
конфигурации или аргументов. Пакетные команды CLI принимают переданный JSONL
в память. Команда `serve` использует постоянное хранилище SQLite.

Для `similarity --method tfidf` укажите в `--fit-path tuning.jsonl` отдельный
набор настройки. CLI отклоняет общие `submission_id` до обучения, а `experiment`
проверяет разделение семейств по provenance и split. Для `--out` укажите путь,
отличный от всех входных файлов. Порог 0.5 служит для демонстрации. Пороги,
выбранные на tune, сохраняются в результатах эксперимента.

## HTTP API

Создайте локальный файл доступа с новыми учебными токенами. Профиль студента
содержит его `id`, профиль преподавателя также перечисляет разрешённые `assignments`.

```bash
mkdir -p out
python - <<'PY'
import json
import secrets
from pathlib import Path

profiles = [
    {"role": "student", "id": "student-001"},
    {"role": "teacher", "id": "teacher-001", "assignments": ["assignment-01"]},
]
with Path("out/auth.json").open("x", encoding="utf-8") as file:
    json.dump({secrets.token_urlsafe(24): profile for profile in profiles}, file)
PY
school-lab serve --assignments examples/assignments.json --auth out/auth.json \
  --db out/school-lab.sqlite3 --concurrency-limit 3 --queue-limit 32 --timeout 10 \
  --max-attempts 3 --backoff 0.2
```

Во втором терминале примите синтетическую сдачу, запустите анализ и опросите его.

```bash
ROOT=http://127.0.0.1:8000
TOKEN=$(python3 -c 'import json; d=json.load(open("out/auth.json")); print(next(t for t, p in d.items() if p["id"]=="student-001"))')
head -n 1 examples/submissions.jsonl > out/submission.json
curl -fsS -X POST "$ROOT/submissions" -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' --data-binary @out/submission.json
curl -fsS -X POST "$ROOT/submissions/sub-001/analysis" -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -H 'Idempotency-Key: demo-analysis-1' \
  -d '{"analyzer_id":"model-stub"}' > out/job.json
JOB=$(python3 -c 'import json; print(json.load(open("out/job.json"))["job_id"])')
curl -fsS "$ROOT/jobs/$JOB" -H "Authorization: Bearer $TOKEN"
curl -fsS "$ROOT/submissions/sub-001/reports" -H "Authorization: Bearer $TOKEN"
```

После `succeeded` отчёт виден владельцу сдачи и преподавателю этого задания.
Перезапустите `serve` с той же БД и повторите запросы `GET`. Интерфейс OpenAPI
доступен по `http://127.0.0.1:8000/docs`.

| Маршрут | Результат |
|---|---|
| `POST /submissions` | `201` принятая сдача, `200` точный повтор, `409` занятый ID с другим содержимым |
| `POST /submissions/{id}/analysis` | `202` задание, `409` конфликт ключа, `429` заполненная очередь |
| `GET /jobs/{id}` | Состояние, версия конфигурации и история вызовов в `attempts` |
| `GET /submissions/{id}/reports` | Сохранённые отчёты с ID соответствующих заданий |
| `GET /submissions/{id}/source` | Исходник и AI-декларация |
| `POST /reports/{id}/decisions` | Новое решение преподавателя, `201` |
| `GET /reports/{id}/decisions` | Решения в порядке добавления, без ID преподавателя для студента |
| `POST /jobs/{id}/cancel` | Итоговое состояние после отмены или состояние уже завершённой попытки |

Студент отправляет только свою сдачу. Студент имеет доступ к своим сдачам,
преподаватель — к сдачам по разрешённым заданиям. Для чужого ресурса
API отвечает `404`. Ключ запуска действует в пределах профиля. При повторе
ключа и той же нагрузки возвращается сохранённое задание, включая
завершённое или неудачное. Для новой попытки отправьте новый ключ.

Доступны `requirements-baseline`, `model-stub`, `length` и `template`.
Один вызов модели обрабатывает одну сдачу. Параметр `--timeout` задаёт общее
время выполнения задания, включая все попытки и паузы между ними.
Ожидание в очереди в него не входит. Очередь обслуживается в порядке поступления.
Проверяемую отмену выполняемого вызова показывает тест
`python -m pytest -q tests/test_api.py -k running_cancellation`.

Исполнитель рассчитан на один процесс API на файл SQLite. При штатном выходе
он завершает отмену оставшихся работ, при старте помечает сохранённые
`queued` и `running` как `failed` с кодом `interrupted`. История остаётся в БД.
Учебные токены хранятся в локальном файле, интерфейс по умолчанию слушает loopback.

### Ручной разбор

После завершения задания выполните в терминале с переменными `ROOT`, `JOB` и `TOKEN` следующие команды.

```bash
TEACHER=$(python3 -c 'import json; d=json.load(open("out/auth.json")); print(next(t for t,p in d.items() if p["id"]=="teacher-001"))')
curl -fsS "$ROOT/submissions/sub-001/source" -H "Authorization: Bearer $TEACHER"
curl -fsS "$ROOT/submissions/sub-001/reports" -H "Authorization: Bearer $TEACHER" > out/reports.json
python3 -m json.tool out/reports.json
REPORT=$(python3 -c 'import json,sys; print(next(r["report_id"] for r in json.load(open("out/reports.json")) if r["job_id"]==sys.argv[1]))' "$JOB")
curl -fsS -X POST "$ROOT/reports/$REPORT/decisions" -H "Authorization: Bearer $TEACHER" \
  -H 'Content-Type: application/json' -d '{"outcome":"needs_clarification","rationale":"Поясните условие отбора элементов."}'
curl -fsS "$ROOT/reports/$REPORT/decisions" -H "Authorization: Bearer $TOKEN"
school-lab diagnostics --db out/school-lab.sqlite3
```

Варианты решения — `no_issue`, `needs_clarification` и `policy_violation`.
Для последнего обязательно содержательное обоснование. Каждый POST добавляет
запись. Идентификатор преподавателя берётся из профиля. Обоснование полностью
видно студенту, поэтому в нём нельзя оставлять внутренние заметки.
У преподавателя доступ ко всем решениям по разрешённым заданиям.

### Отказы и диагностика

`--max-attempts` включает первый вызов. При временной недоступности модели
исполнитель повторяет его с растущей задержкой и случайным разбросом.
Тайм-аут, некорректный ответ и превышение лимита входа завершают вызовы.
При таких ошибках смотрите `error_code` задания и отчёт с `processing_error`,
`score=null`, `review_required=true`. При отмене, прерывании до записи и отказе
хранилища отчёта нет. Журнал в stderr содержит JSON-события с `job_id`.
Команда `diagnostics` читает SQLite без изменения данных.

### Внешняя модель

По умолчанию внешние запросы отключены. Для подключения совместимого
Chat Completions API задайте перед запуском `serve` переменные окружения
`SCHOOL_MODEL_URL` (полный HTTPS URL без параметров), `SCHOOL_MODEL_NAME`
(фиксированная версия модели) и, если нужна авторизация, `SCHOOL_MODEL_TOKEN`.
Только запрос анализа с `analyzer_id=model-http` отправит рубрику, текст и код
провайдеру. Используйте синтетические данные. Токен передаётся в заголовке.

Если для анализатора есть запуск MLflow, укажите его URI вида
`runs:/<run_id>[/artifact]` в `SCHOOL_MODEL_RUN_URI` для `model-http` или
`SCHOOL_STUB_RUN_URI` для `model-stub`. Ссылка сохраняется в
`provenance.mlflow_run_uri` и входит в хеш конфигурации. Без неё поле равно
`null`. Команда `experiment` обучает отдельный классификатор пар, поэтому
сервис не подставляет его run автоматически.

Промпт `citations-v1` запрашивает JSON в `choices[0].message.content`.
Пример допустимого ответа для первой работы приведён ниже.

```json
{"evidence":[{"requirement_id":"R1","field":"code","line":3,"quote":"def solve(values: Iterable[int]) -> int:"}]}
```

Для каждого критерия допустима одна точная непустая строка из `text` или
`code`. Нумерация начинается с единицы. В отчёте `evidence_index` указывает
на элемент массива оснований с нуля. Без основания критерий получает
`insufficient_evidence`. Модель не задаёт балл или решение. Ограничения
для входа модели и тела ответа составляют 32 и 64 КиБ соответственно.

## Структура

| Путь | Назначение |
|---|---|
| `src/school_lab/` | общие модели, приём, источники, реестр, CLI |
| `src/school_lab/api.py`, `auth.py` | HTTP-маршруты и учебный контроль доступа |
| `src/school_lab/execution.py`, `job.py`, `state.py` | ограниченный исполнитель, состояния и постоянное хранилище |
| `src/school_lab/analyzers/` | длина и разрешённый шаблон |
| `src/school_lab/ai/` | подготовка входа, baseline требований, проверяемый model-stub |
| `src/school_lab/similarity/` | признаки кода, сравнение пар, обучение и проверка модели |
| `tests/` | проверки контрактов, сервисов, CLI и воспроизводимости |
| `examples/` | маленькие примеры импорта, ошибок и конфликтов |
| `examples/corpus/` | 56 учебных сдач, происхождение, 756 размеченных пар и семейное разбиение |
| `scripts/` | генерация корпуса и измерения |
| `results/` | качество, производительность сравнения и измерения исполнителя |
| `out/` | генерируемые модели, MLflow, полные ответы и нагрузочные данные; исключён из Git |

`experiment --corpus ... --out ... --results ...` позволяет изменить пути.
По умолчанию полные артефакты лежат в `out/experiment`, итоговые метрики с тремя
разобранными ошибками — в `results/quality.json`. `verify-experiment` проверяет
хеши корпуса и новой модели, сохранённый MLflow run и воспроизводит все 756 пар без повторного fit.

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
исходных строк от 1. Переводы строк LF, CRLF и CR учитываются одинаково.
Один неудачный односдачный анализ не останавливает пакет.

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

Проверки включают приём, анализ, сходство, исполнение, SQLite и доступ к HTTP API.
Проверки дополнительных модулей требуют соответствующих зависимостей. `requirements.lock` фиксирует среду; MLflow работает с локальными
SQLite и артефактами без внешнего сервера. При переносе проекта на другую машину
эксперимент нужно повторить: его локальные URI содержат абсолютные пути.
