import json
import tempfile
import unittest
from pathlib import Path
from armenian_ai_toolkit import normalize, tokenize, analyze, to_latin, validate_dataset
from armenian_ai_toolkit.cli import main


class TextTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  Բարև\u200b   աշխարհ\r\n\n\n Հայերեն "), "Բարև աշխարհ\n\nՀայերեն")

    def test_tokenize(self):
        self.assertEqual(tokenize("Ինչպե՞ս ես, Գյումրի-Երևան։ 2026"), ["Ինչպե՞ս", "ես", "Գյումրի-Երևան", "2026"])

    def test_script(self):
        self.assertEqual(analyze("աբ ab 12")["armenian_ratio"], 0.5)
        self.assertEqual(analyze("123")["armenian_ratio"], 0.0)
        self.assertEqual(analyze("՜՞։")["armenian_letters"], 0)

    def test_romanize(self):
        self.assertEqual(to_latin("Բարև աշխարհ"), "Barev ashkharh")
        self.assertEqual(to_latin("ուր"), "ur")
        self.assertEqual(to_latin("Երևան"), "Yerevan")
        self.assertEqual(to_latin("Ոսկի"), "Voski")

class DatasetTests(unittest.TestCase):
    def test_validation_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            output = Path(tmp) / "clean.jsonl"
            source.write_text(
                '\n'.join([
                    '{"instruction":"  Բարև ","output":"Լույս։","tag":1}',
                    '{"instruction":"Բարև","input":"","output":"Լույս։"}',
                    '{"instruction":"x","output":"y"}',
                    '{"instruction":"bad","output":3}',
                    '{"instruction": "x"',
                    '[]',
                    ''
                ]), encoding="utf-8")
            result = validate_dataset(source, output=output, min_armenian_ratio=0.5)
            self.assertEqual((result.rows, result.valid, result.invalid, result.duplicates, result.low_armenian, result.exported), (6, 2, 3, 1, 1, 1))
            item = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(item, {"instruction":"Բարև","input":"","output":"Լույս։","tag":1})
            with self.assertRaises(FileExistsError):
                validate_dataset(source, output=output)
            with self.assertRaises(ValueError):
                validate_dataset(source, output=source)

    def test_cli_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            source.write_text("bad", encoding="utf-8")
            self.assertEqual(main(["validate", str(source), "--strict"]), 2)

if __name__ == "__main__":
    unittest.main()
