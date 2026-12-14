"""school-lab: приём учебных работ, анализ и сравнение сходства."""

from .analysis import AnalysisService
from .contracts import AnalysisContext, AnalysisReport, Analyzer, Evidence, Finding, TeacherDecision
from .errors import FormatError, SchemaError
from .importer import import_records, import_source
from .intake import IntakeService, IntakeStatus
from .models import AIDeclaration, Assignment, Requirement, Submission
from .parsing import parse_submission, parse_submission_line
from .registry import AnalyzerRegistry, default_registry
from .repository import InMemorySubmissionRepository
from .sources import InMemorySource, JsonlSource, StringIOSource

__version__ = "1.0.0"

__all__ = [
    "AIDeclaration",
    "AnalysisContext",
    "AnalysisReport",
    "AnalysisService",
    "Analyzer",
    "AnalyzerRegistry",
    "Assignment",
    "Evidence",
    "Finding",
    "FormatError",
    "InMemorySource",
    "InMemorySubmissionRepository",
    "IntakeService",
    "IntakeStatus",
    "JsonlSource",
    "StringIOSource",
    "Requirement",
    "SchemaError",
    "Submission",
    "TeacherDecision",
    "default_registry",
    "import_records",
    "import_source",
    "parse_submission",
    "parse_submission_line",
]
