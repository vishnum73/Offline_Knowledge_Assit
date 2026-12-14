import json
import unittest

from utils.citations import cited_indices, make_snippet
from utils.quiz_generator import QuizError, build_quiz_prompt, validate_quiz


def good_question(i, answer="B"):
    return {
        "question": f"What is fact {i}?",
        "options": ["First", "Second", "Third", "Fourth"],
        "answer": answer,
    }


class CitationTests(unittest.TestCase):
    def test_only_valid_passage_numbers_are_kept(self):
        self.assertEqual(cited_indices("Fact [2] and fact [1] and [9].", 3), [1, 2])

    def test_answer_without_citations_has_none(self):
        self.assertEqual(cited_indices("Some claim with no source.", 3), [])

    def test_snippet_is_collapsed_and_truncated(self):
        snippet = make_snippet("word  " * 200, limit=50)
        self.assertLessEqual(len(snippet), 50)
        self.assertTrue(snippet.endswith("..."))


class QuizValidationTests(unittest.TestCase):
    def test_valid_quiz_is_accepted_and_labelled(self):
        raw = json.dumps([good_question(1), good_question(2, "c")])
        questions = validate_quiz(raw, 5)
        self.assertEqual(len(questions), 2)
        self.assertEqual(questions[0].options[0], "A) First")
        self.assertEqual(questions[1].answer, "C")

    def test_fenced_json_is_accepted(self):
        raw = "```json\n" + json.dumps([good_question(1)]) + "\n```"
        self.assertEqual(len(validate_quiz(raw, 3)), 1)

    def test_option_letters_written_by_the_model_are_removed(self):
        item = good_question(1)
        item["options"] = ["A) First", "B. Second", "C: Third", "d) Fourth"]
        questions = validate_quiz(json.dumps([item]), 3)
        self.assertEqual(questions[0].options, ["A) First", "B) Second", "C) Third", "D) Fourth"])

    def test_questions_without_exactly_four_options_are_dropped(self):
        bad = good_question(1)
        bad["options"] = ["only", "two"]
        good = good_question(2)
        questions = validate_quiz(json.dumps([bad, good]), 5)
        self.assertEqual([q.question for q in questions], ["What is fact 2?"])

    def test_invalid_answer_letter_is_dropped(self):
        bad = good_question(1, answer="E")
        with self.assertRaises(QuizError):
            validate_quiz(json.dumps([bad]), 3)

    def test_duplicate_questions_and_duplicate_options_are_dropped(self):
        dup_option = good_question(1)
        dup_option["options"] = ["Same", "Same", "Other", "More"]
        questions = validate_quiz(json.dumps([good_question(2), good_question(2), dup_option]), 5)
        self.assertEqual(len(questions), 1)

    def test_no_json_raises_quiz_error(self):
        with self.assertRaises(QuizError):
            validate_quiz("Sorry, I cannot make a quiz.", 3)

    def test_count_limits_the_number_of_questions(self):
        raw = json.dumps([good_question(i) for i in range(6)])
        self.assertEqual(len(validate_quiz(raw, 3)), 3)

    def test_prompt_contains_count_and_context(self):
        prompt = build_quiz_prompt("PASSAGE TEXT", 4)
        self.assertIn("Create 4 multiple-choice", prompt)
        self.assertIn("PASSAGE TEXT", prompt)


if __name__ == "__main__":
    unittest.main()
