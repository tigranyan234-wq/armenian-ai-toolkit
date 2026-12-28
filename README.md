# Armenian AI Toolkit

Offline Python utilities for preparing Armenian-language text and AI training
datasets. No cloud services, API keys, model downloads or paid dependencies. Includes a small trainable Naive Bayes classifier.
This is an early-stage toolkit, not a trained language model.

## Features

- Unicode normalization without converting Armenian punctuation to English.
- Armenian-aware tokenization and script-coverage statistics.
- Approximate Eastern Armenian romanization (human-readable, not reversible).
- Streaming JSONL dataset validation, normalized duplicate detection and
  export. Keep extra metadata fields.
- Train a lightweight text classifier on your own labeled JSONL examples.
- CLI, importable Python API and automated tests.

## Quick start

Requires Python 3.10+. Clone or download this repository and open its folder.

```sh
python -m armenian_ai_toolkit analyze --text "Բարև աշխարհ։"
python -m armenian_ai_toolkit normalize --text "  Բարև   Հայաստան։ "
python -m armenian_ai_toolkit romanize --text "Գյումրի"
python -m armenian_ai_toolkit classify examples/classification.jsonl --text "Բարև ընկեր"
python -m armenian_ai_toolkit validate examples/instructions.jsonl --strict
python -m armenian_ai_toolkit validate examples/instructions.jsonl --output clean.jsonl --min-armenian-ratio 0.5
```

The output filename must not already exist. For an installed shell command,
run `python -m pip install -e .` then use `armenian-ai` instead of
`python -m armenian_ai_toolkit`.

## Python API

```python
from armenian_ai_toolkit import normalize, tokenize, analyze, to_latin, validate_dataset

print(normalize("  Բարև   աշխարհ։ "))
print(tokenize("Ինչպե՞ս ես։"))
print(analyze("Բարև, Armenia"))
print(to_latin("Երևան"))
report = validate_dataset("examples/instructions.jsonl")
print(report.as_dict())
```

## Train a small classifier

Each training row has a text string and label string:

```json
{"text":"Բարի լույս","label":"ողջույն"}
```

```python
from armenian_ai_toolkit import TextClassifier

model = TextClassifier.from_jsonl("examples/classification.jsonl")
print(model.predict("Բարև ընկեր"))
```

The algorithm learns token frequencies from your examples, not from a cloud
model. It abstains when no training vocabulary overlaps with a query. Relative
scores are not calibrated confidence. The tiny synthetic example corpus only
demonstrates the API; create and evaluate larger datasets for real tasks.

## Dataset format

Each JSONL line is one object. Required fields: `instruction` and `output`
(nonempty strings). Optional field: `input` (string). Other fields are retained
on export. Example:

```json
{"instruction":"Գրիր մեկ քաղաք։","input":"","output":"Գյումրի։"}
```

`valid` counts unique structurally valid rows, including rows below the selected
script-ratio threshold. `exported` counts rows written after filtering.
`--strict` returns status 2 if malformed rows, duplicates or filtered rows are
found. It does not test factual accuracy, grammar, licensing or model quality.

## Հայերեն

Այս գործիքակազմն օգնում է մաքրել հայերեն տեքստերը, բաժանել բառերի,
հաշվել հայատառ նիշերի բաժինը, կատարել մոտավոր լատինատառ փոխակերպում և
ստուգել AI ուսուցման համար նախատեսված JSONL տվյալները, ինչպես նաև սովորեցնել պարզ տեքստային դասակարգիչ։ Աշխատում է
առանց համացանցի և API բանալիների։

Փորձարկման համար՝

```sh
python -m unittest discover -s tests -v
```

## Limitations

Script coverage is not language detection. Romanization is a simple heuristic
for Eastern Armenian and does not handle all dialects, pronunciation or
spelling conventions. Duplicate checking holds normalized record signatures
in memory. Export only data you have permission to use.

## Contributing

Real-world Armenian examples, tests and bug reports are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md). The initial version does not include an LLM,
translation service or a production-scale corpus.

License: MIT.
