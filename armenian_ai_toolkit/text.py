"""Unicode-aware Armenian text helpers; no network or AI model required."""
import re
import unicodedata as ud
from collections import Counter

# Modern Armenian letters plus classical ligature and historic small letters.
def is_armenian_letter(char: str) -> bool:
    return bool(char) and (
        "\u0531" <= char <= "\u0556" or "\u0560" <= char <= "\u0588"
    ) and ud.category(char).startswith("L")


def normalize(text: str, *, lowercase: bool = False) -> str:
    """NFC, remove invisible format controls, normalize whitespace.
    Preserve Armenian punctuation, letter ligatures and paragraph boundaries.
    """
    text = ud.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if ud.category(c) != "Cf")
    text = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip()
                     for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text.lower() if lowercase else text


def tokenize(text: str) -> list[str]:
    """Extract words and numbers; preserve internal hyphens/apostrophes
    and Armenian stress/question/exclamation marks inside words.
    """
    words, buf = [], []
    text = normalize(text)
    joiners = "-֊'’՚"
    marks = "՛՜՞"
    def word_char(c):
        return ud.category(c)[0] in "LN" and c not in joiners + marks
    for i, c in enumerate(text):
        if word_char(c):
            buf.append(c)
        elif c in marks and buf:
            buf.append(c)
        elif c in joiners and buf and i + 1 < len(text) and word_char(text[i+1]):
            buf.append(c)
        elif ud.category(c).startswith("M") and buf:
            buf.append(c)
        else:
            if buf:
                words.append("".join(buf))
                buf.clear()
    if buf:
        words.append("".join(buf))
    return words


def analyze(text: str) -> dict:
    """Report basic corpus metrics (script ratio, not language detection)."""
    value = normalize(text)
    tokens = tokenize(value)
    letters = sum(ud.category(c).startswith("L") for c in value)
    armenian = sum(is_armenian_letter(c) for c in value)
    frequency = Counter(w.casefold() for w in tokens)
    return {
        "characters": len(value),
        "tokens": len(tokens),
        "armenian_letters": armenian,
        "letter_count": letters,
        "armenian_ratio": round(armenian / letters, 4) if letters else 0.0,
        "unique_tokens": len(frequency),
        "top_tokens": frequency.most_common(10),
    }


# A practical, readable Eastern Armenian romanization, not a formal reversible
# transliteration. Vowels and contextual pronunciation may differ by dialect.
_LETTERS = dict(zip(
    "աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցփքօֆ",
    ["a","b","g","d","e","z","e","y","t","zh","i","l","kh","ts","k","h",
     "dz","gh","ch","m","y","n","sh","o","ch","p","j","rr","s","v","t",
     "r","ts","p","q","o","f"]
))
_LETTERS["և"] = "ev"


def to_latin(text: str) -> str:
    """Approximate Eastern Armenian romanization; intentionally lossy."""
    text = normalize(text)
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if text[i:i+2].lower() == "ու":
            out.append("U" if c.isupper() else "u")
            i += 2
            continue
        lower = c.lower()
        item = _LETTERS.get(lower, c)
        # Initial ե/ո often sound like ye/vo in Eastern Armenian.
        if lower in ("ե", "ո") and (i == 0 or not is_armenian_letter(text[i-1])):
            item = "ye" if lower == "ե" else "vo"
        if c.isupper() and lower in _LETTERS:
            item = item.upper() if i+1 < len(text) and text[i+1].isupper() else item.capitalize()
        out.append(item)
        i += 1
    return "".join(out)
