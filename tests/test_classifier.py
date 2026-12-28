import unittest
from armenian_ai_toolkit import TextClassifier

class ClassifierTests(unittest.TestCase):
    def test_predict_and_abstain(self):
        model = TextClassifier().fit([
            ("Բարև ընկեր", "hello"), ("Բարի լույս", "hello"),
            ("Անձրև քամի", "weather"), ("Ձյուն անձրև", "weather")
        ])
        result = model.predict("անձրև")
        self.assertEqual(result["label"], "weather")
        self.assertEqual(result["known_tokens"], 1)
        self.assertAlmostEqual(sum(s["score"] for s in result["scores"]), 1, places=5)
        self.assertIsNone(model.predict("ծաղիկ")["label"])

    def test_needs_multiple_labels(self):
        with self.assertRaises(ValueError):
            TextClassifier().fit([("Բարև", "hello")])
        with self.assertRaises(ValueError):
            TextClassifier().predict("Բարև")

    def test_from_jsonl(self):
        model = TextClassifier.from_jsonl("examples/classification.jsonl")
        self.assertEqual(model.predict("Բարև ընկեր")["label"], "ողջույն")
