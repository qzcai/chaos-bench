import unittest

from chaos_bench.evaluate import page_recall, summarize


class EvaluationTests(unittest.TestCase):
    def test_whole_word_case_insensitive_and_literal(self):
        changes = [{"ocr_ans": "Abcut"}, {"ocr_ans": "cf"}, {"ocr_ans": "a+b"}]
        score, hits = page_recall("ABCUT, coffee and (A+B)", changes)
        self.assertEqual(hits, [True, False, True])
        self.assertEqual(score, 2 / 3)

    def test_page_macro_and_failed_page(self):
        rows = [{"status": "scored", "recall": 1.0}, {"status": "scored", "recall": 0.5}]
        self.assertEqual(summarize(rows)["pageRecall"], 0.75)
        rows.append({"status": "inference_error", "recall": None})
        self.assertIsNone(summarize(rows)["pageRecall"])
        self.assertEqual(summarize(rows)["scored"], 2)

    def test_repeated_annotation_is_one_word_in_page_set(self):
        score, hits = page_recall("yes", [{"ocr_ans": "yes"}, {"ocr_ans": "yes"}, {"ocr_ans": "no"}])
        self.assertEqual((score, hits), (0.5, [True, False]))

    def test_empty_annotations_fail(self):
        with self.assertRaises(ValueError):
            page_recall("anything", [])
