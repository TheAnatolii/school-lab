import dataclasses
import unittest

from school_lab.errors import ErrorCode
from school_lab.importer import import_records
from school_lab.intake import IntakeService, IntakeStatus
from school_lab.repository import InMemorySubmissionRepository
from school_lab.sources import StringIOSource
import io
from tests.helpers import line, submission


class IntakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = InMemorySubmissionRepository()
        self.service = IntakeService(self.repo)

    def test_valid_submission_is_accepted(self) -> None:
        result = self.service.submit_line(line())
        self.assertIs(result.status, IntakeStatus.ACCEPTED)
        self.assertEqual(len(self.repo), 1)

    def test_duplicate_returns_existing_and_does_not_grow(self) -> None:
        first = self.service.submit(submission())
        again = self.service.submit(submission())
        self.assertIs(again.status, IntakeStatus.DUPLICATE)
        self.assertEqual(len(self.repo), 1)
        self.assertIs(again.submission, first.submission)

    def test_conflict_does_not_overwrite_original(self) -> None:
        original = submission(code="x = 1")
        self.service.submit(original)
        result = self.service.submit(submission(code="x = 2"))
        self.assertIs(result.status, IntakeStatus.CONFLICT)
        self.assertEqual(result.issue.code, ErrorCode.ID_CONFLICT)  # type: ignore[union-attr]
        self.assertEqual(result.issue.field, "submission_id")  # type: ignore[union-attr]
        self.assertEqual(self.repo.get("s-1"), original)
        self.assertEqual(len(self.repo), 1)

    def test_new_version_needs_new_id(self) -> None:
        self.service.submit(submission(submission_id="v1", code="x = 1"))
        result = self.service.submit(submission(submission_id="v2", code="x = 2"))
        self.assertIs(result.status, IntakeStatus.ACCEPTED)
        self.assertEqual(len(self.repo), 2)

    def test_submission_is_immutable(self) -> None:
        s = submission()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.code = "hacked"  # type: ignore[misc]


class ImportTests(unittest.TestCase):
    def run_import(self, lines: list[str]):
        repo = InMemorySubmissionRepository()
        with StringIOSource(io.StringIO("\n".join(lines) + "\n")).open() as records:
            report = import_records(records, IntakeService(repo))
        return repo, report

    def test_valid_import(self) -> None:
        repo, report = self.run_import([line(submission_id="a"), line(submission_id="b", code="y")])
        self.assertEqual(report.accepted, ["a", "b"])
        self.assertEqual((report.duplicate, report.errors), ([], []))
        self.assertEqual(len(repo), 2)

    def test_broken_json_line_does_not_stop_import(self) -> None:
        repo, report = self.run_import([line(submission_id="a"), '{"oops": ', line(submission_id="c", code="z")])
        self.assertEqual(report.accepted, ["a", "c"])
        self.assertEqual([e.line_no for e in report.errors], [2])
        self.assertEqual(report.errors[0].issue.code, ErrorCode.INVALID_JSON)

    def test_mixed_file_reports_each_category(self) -> None:
        lines = [
            line(submission_id="a"),
            line(submission_id="a"),  # дубликат
            line(submission_id="a", code="другое"),  # конфликт
            line(submission_id="b", student_id=""),  # схема
            "not json",  # формат
        ]
        repo, report = self.run_import(lines)
        self.assertEqual(report.accepted, ["a"])
        self.assertEqual(report.duplicate, ["a"])
        kinds = {(e.line_no, e.issue.kind.value) for e in report.errors}
        self.assertEqual(kinds, {(3, "conflict"), (4, "schema"), (5, "format")})
        self.assertEqual(len(repo), 1)

    def test_blank_lines_are_errors_and_line_numbers_kept(self) -> None:
        _, report = self.run_import([line(submission_id="a"), "", "   ", "{"])
        self.assertEqual([e.line_no for e in report.errors], [2, 3, 4])

    def test_report_to_dict_shape(self) -> None:
        _, report = self.run_import([line(), "{"])
        d = report.to_dict()
        self.assertEqual(set(d), {"accepted", "duplicate", "errors", "counts"})
        self.assertEqual(d["errors"][0]["line"], 2)


if __name__ == "__main__":
    unittest.main()
