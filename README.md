# school-lab — ЛР №1: приём работ и расширяемые анализаторы

Трек **ML** (вариант «AI и MLOps» задания), основной уровень и углубление AI:
общие контрактные тесты baseline/model-stub, проверка результата и отказ при несовместимой схеме.
Python **3.12+**. Рабочий пакет использует только стандартную библиотеку; pytest — дополнительный инструмент разработки.

Подробное объяснение каждого файла, общий путь данных, эксперименты и вопросы для защиты: [DEFENSE_GUIDE.md](DEFENSE_GUIDE.md).

## Установка и проверка

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -t .
# Альтернативный запуск того же набора:
python -m pytest -q
```

В Windows окружение активируется командой `.venv\Scripts\activate`.
Для обычной установки без инструментов разработки достаточно `python -m pip install .`.
Команда `python -m school_lab` эквивалентна `school-lab`.

## Воспроизводимая демонстрация

`examples/submissions.jsonl` содержит 12 публичных синтетических сдач из лекции.
Синтаксически неверный Python и инструкции внутри текста остаются данными: принятый код **не исполняется**.
`assignments.json` содержит разрешённый шаблон из лекции и простую конфигурацию поиска функции `solve`.

```bash
school-lab import examples/submissions.jsonl
# accepted: 12, duplicate: 0, errors: 0; код завершения 0

school-lab import examples/invalid_submissions.jsonl
# Повреждённый JSON и ошибки полей с номерами строк; последняя корректная запись принимается.
# Код завершения 1 ожидаем.

school-lab analyze examples/submissions.jsonl --assignments examples/assignments.json
# 48 отчётов: 12 сдач × 4 анализатора; failures: []

school-lab analyze examples/submissions.jsonl --assignments examples/assignments.json \
  --analyzer requirements-baseline --mode ml --feature-schema features-v1

school-lab analyze examples/submissions.jsonl --assignments examples/assignments.json \
  --analyzer model-stub --mode llm --prompt-version prompt-v1

school-lab corpus examples/submissions.jsonl --out out/corpus --processing-version corpus-proc-v1
python -c "from school_lab.corpus import verify_corpus; print(verify_corpus('out/corpus'))"
# [] — несовпадений хешей нет

python scripts/measure.py --out out/measurements.json
```

Каждый вызов CLI создаёт отдельный репозиторий в памяти. Для демонстрации дубликата и конфликта в одном импорте:

```bash
python -c "from pathlib import Path; p=Path('out'); p.mkdir(exist_ok=True); s=Path('examples/submissions.jsonl').read_text(encoding='utf-8'); c=Path('examples/conflict.jsonl').read_text(encoding='utf-8'); (p/'mixed.jsonl').write_text(s+s+c, encoding='utf-8')"
school-lab import out/mixed.jsonl
# accepted: 12, duplicate: 12, conflict на строке 25; код завершения 1.
```

Коды CLI: **0** — успех, **1** — ошибки записей/анализа с частичным результатом,
**2** — ошибка источника, конфигурации или аргументов. Диагностика источника идёт в stderr;
машинный результат — один JSON в stdout. Команда `corpus` также сообщает ошибки импорта.

## Контракты и решения

Схема соответствует `Лекция.ipynb`. Обязательны все поля:

```json
{
  "schema_version": 1,
  "submission_id": "sub-001",
  "student_id": "student-001",
  "assignment_id": "assignment-01",
  "submitted_at": "2026-09-01T10:01:00+03:00",
  "text": "Пояснение решения",
  "code": "def solve(values):\n    return 0\n",
  "template_id": null,
  "ai_declaration": {
    "used": false,
    "tool": null,
    "purpose": null,
    "verified_by_student": false
  }
}
```

Версия — строго `int` со значением 1; `bool` не принимается. Идентификаторы непустые,
дата имеет часовой пояс, хотя бы одно из `text`/`code` непустое. `template_id` — непустая строка либо `null`.
Декларация имеет ровно четыре поля: булевы `used`/`verified_by_student` и строки либо `null` в `tool`/`purpose`.
При `used=true` инструмент и цель обязательны. Самостоятельная проверка студентом не утверждается автоматически.
Неизвестные и отсутствующие поля, повторяющиеся JSON-ключи, NaN/Infinity отвергаются.
Пустая физическая строка JSONL — `invalid_json`, после неё чтение продолжается.

`Submission` и вложенная декларация — frozen dataclass с неизменяемыми полями.
Валидатор не меняет вход. Исходные `text`, `code` и строка `submitted_at` сохраняются точно.
SHA-256 вычисляется по **всей сдаче**, включая ID и декларацию: `asdict`, сортировка ключей,
компактный JSON, `ensure_ascii=False`, `allow_nan=False`, UTF-8.
Разные строковые представления одного момента времени дают разные хеши — так определено в лекции.
`accepted` сохраняет новую сдачу, `duplicate` возвращает уже сохранённую,
`conflict` сообщает о занятом ID без перезаписи. Для новой версии нужен новый ID.

Контракт `Analyzer.analyze(submission, context) -> AnalysisReport` синхронный.
Отчёт содержит `report_id`, `submission_id`, `submission_hash`, `analyzer_id`, `analyzer_version`,
`config_hash`, `findings`, `created_at`, `review_required`. Каждое наблюдение содержит
`kind`, `score`, `evidence`, `explanation`. `rubric_feedback` и `similarity` — значения `findings[].kind`.
Это единый формат лекции; численная доля совпадений, запрошенная PDF, находится в `score` наблюдения `similarity`.
Evidence содержит ID сдачи, поле `text`/`code` и включительные номера строк `start_line`/`end_line` от 1.
Строки определяются `str.splitlines()`; завершающий перевод строки не добавляет пустую строку.

`LengthAnalyzer` отдельно считает непустые строки текста/кода, даёт evidence и `score=null`.
`TemplateAnalyzer` ищет **целые блоки** разрешённого шаблона в коде без нормализации пробелов,
находит все вхождения, в том числе пересекающиеся. Пустой шаблон не совпадает.
Similarity — доля непустых строк кода, покрытых совпавшими блоками, с однократным учётом пересечений.
Совпадение явно обозначается разрешённым и не является решением о нарушении.

`config_hash` включает полное задание (шаблон и требования), режим, версию конфигурации
и версию схемы признаков ML либо промпта LLM. Поэтому изменение задания меняет хеш.
Отдельный запуск анализа получает новый UUID и время; наблюдения и смысловые хеши детерминированы.
Сервис проверяет тип отчёта, хеши сдачи/конфигурации, ID/версию анализатора,
время с часовым поясом, конечный score 0–1 без bool, объяснения и диапазоны evidence.
Ошибочный отчёт не передаётся потребителю; сбой одной пары не останавливает пакетный анализ.

## ML и воспроизводимость

Корпус содержит `raw.jsonl` с оригинальными `text`/`code` и `submission_id`, а также `manifest.json`
с ID студента/задания, хешем полной сдачи, хешами текста/кода и версией обработки.
Сортировка по ID обеспечивает одинаковые байты при другом порядке импорта.
`corpus_hash` учитывает записи manifest, версию обработки и хеш raw.
`verify_corpus` проверяет целостность этих данных; это не криптографическое подтверждение авторства.
`features_file=null`: сериализованной матрицы признаков и обучения модели в ЛР №1 нет.

Подготовка входа отделена от evaluator, model-adapter и feedback-builder.
`features-v1` сохраняет исходные строки; явная `features-v2` дополнительно содержит два счётчика
непустых строк. Смена версии меняет `config_hash`; неизвестная версия отклоняется.
Baseline находит ключевые слова требований. Его score — доля найденных требований среди проверяемых;
требования без ключевых слов оставлены преподавателю. Наличие строки не доказывает корректность алгоритма.
`ai_declaration` не попадает ни в признаки, ни в payload модели и не используется как обучающая метка.
При этом хеш **полной версии сдачи** учитывает декларацию для проверки неизменности.

Model-stub работает локально без сети и возвращает тот же тип результата, что baseline.
Его ответ строго проверяется: `schema_version=1`, непустое `explanation`, булево `review_required`,
без лишних полей. Второй `IncompleteModelStub` позволяет проверить отказ до создания отчёта.
Версия 2 ответа модели отвергается явно. Это проверка программной связки, без оценки качества настоящей модели.

## Расширение на защите

Новый анализатор подключается регистрацией; `AnalysisService` не меняется:

```python
from school_lab.analysis import AnalysisService
from school_lab.analyzers import create_ai_declaration_analyzer, create_missing_explanation_analyzer
from school_lab.assignments import load_assignments
from school_lab.parsing import parse_submission_line
from school_lab.registry import default_registry
from pathlib import Path

registry = default_registry()
registry.register("ai-declaration", create_ai_declaration_analyzer)
registry.register("missing-explanation", create_missing_explanation_analyzer)
service = AnalysisService(registry, load_assignments("examples/assignments.json"),
                          ["ai-declaration", "missing-explanation"])
submission = parse_submission_line(Path("examples/submissions.jsonl").read_text(encoding="utf-8").splitlines()[0])
print(service.analyze("ai-declaration", submission).to_dict())
```

Внешнюю пустую декларацию при `used=true` отклоняет parser по лекции.
`AIDeclarationAnalyzer` дополнительно проверяет полноту внутренней модели и отмечает непроверенную декларацию.
`MissingExplanationAnalyzer` из упражнения лекции сообщает о коде без пояснения с `score=null`.

## Структура и ответы для защиты

- `models.py`, `parsing.py`, `hashing.py`, `intake.py`, `repository.py` — модель, проверка, версии и приём.
- `sources.py`, `importer.py` — общий `open()` у in-memory/JSONL/StringIO и импорт с частичным успехом.
- `contracts.py`, `validation.py`, `registry.py`, `analysis.py` — контракты, проверка результатов и явная композиция.
- `analyzers/`, `ai/` — анализаторы и ML-конвейер; `corpus.py` — manifest и проверка целостности.
- `tests/` — unit, общие контрактные и сквозные тесты проектного кода; `scripts/measure.py` — измерения.

Type hints описывают ожидаемые типы для анализаторов кода; parser проверяет реальные внешние значения.
Shallow copy копирует только внешний контейнер, deepcopy — вложенные; frozen запрещает присваивание полям,
но само по себе не замораживает вложенные списки. Поэтому доменные коллекции представлены tuple.
`hash()` строк нестабилен между процессами, SHA-256 согласованных байтов устойчив.
Protocol задаёт структурную совместимость без обязательного наследования и не заменяет тесты поведения.

Файлом владеет `JsonlSource.open()`: закрывает его при полном чтении, исключении и выходе после `break`,
даже если потребитель сохранил итератор. `break` сам по себе генератор не закрывает.
`InMemorySource` копирует значения при создании и выдаче. `StringIOSource` заимствует поток:
его закрывает вызывающий код, а для повторного чтения явно делает `seek(0)`.
Выход из контекста всех источников завершает доступ через выданный итератор.

Ошибки формата и схемы содержат `Issue(code, field, message)`; конфликт — отдельный исход приёма.
Ошибка открытия файла относится ко всему источнику. На границе плагина сбой оборачивается в `AnalyzerError`
с исходной причиной, нарушение результата — в `InvalidReportError`; ошибки конфигурации выявляются при сборке.
Хранение в памяти рассчитано на синхронную ЛР №1: для production потребуются транзакции, постоянное хранение,
лимиты ресурсов и изоляция доверенных расширений. Отчёт даёт наблюдения, решение принимает преподаватель.

## Git и сдача

`.gitignore` исключает окружения, кэши, сборки, результаты `out/`, локальные данные/модели,
секреты и настройки редакторов. `tasks/` и `Лекция.ipynb` оставлены локальными учебными материалами;
`examples/` с публичными синтетическими данными включается в GitHub.
Перед добавлением своих данных размещайте их в `data/`, а секретов — в `.env`/`secrets/`.
Игнорирование не удаляет файлы, которые уже отслеживаются Git.

В начале проверки `.git` отсутствовал. К завершению работы репозиторий уже инициализирован:
ветка `main`, настроен `origin`, коммитов пока нет. Ассистент не создавал коммиты и теги.
После личной проверки итог можно оформить так:

```bash
# Только если каталог ещё не является Git-репозиторием:
git init
# Просмотреть список и содержимое перед коммитом:
git status --short --untracked-files=all
git add .gitignore pyproject.toml src tests examples scripts README.md REPORT.md AI_USAGE.md
git diff --cached --stat
git diff --cached
git commit -m "lab-1: intake and extensible analyzers for ML"
git tag lab-1
```

Промежуточный коммит этапа А отмечается `stage-a` в момент его выполнения;
ретроспективная история этапов здесь не выдумывается. Итоговые исходники, тесты, README,
AI_USAGE и отчёт готовы; создание тега и отправка на GitHub остаются отдельными Git-действиями.
