import copy
import unittest

from school_lab.assignments import parse_assignments
from school_lab.errors import SchemaError


class AssignmentTests(unittest.TestCase):
    def test_plain_lecture_requirements_and_multiline_template(self):
        raw = [{'assignment_id':'a','requirements':['Функция solve'],'allowed_template':'a\nb\n'}]
        before = copy.deepcopy(raw)
        assignment = parse_assignments(raw).get('a')
        self.assertEqual(assignment.allowed_template, ('a','b'))
        self.assertEqual(assignment.requirements[0].keywords, ())
        self.assertEqual(raw, before)

    def test_bad_assignment_fields_and_duplicate_ids_are_rejected(self):
        base = {'assignment_id':'a','requirements':[],'allowed_template':[]}
        for change in ({'assignment_id':' '}, {'requirements':42}, {'requirements':[None]},
                       {'requirements':[{'id':'r','description':'x','keywords':['']}]},
                       {'allowed_template':42}, {'title':None}, {'extra':1}):
            with self.subTest(change=change), self.assertRaises(SchemaError):
                parse_assignments([{**base,**change}])
        with self.assertRaises(SchemaError):
            parse_assignments([base,base])
        with self.assertRaises(SchemaError):
            parse_assignments({'assignments':[base], 'extra':1})
        with self.assertRaises(SchemaError):
            parse_assignments([{'assignment_id':'a'}])
