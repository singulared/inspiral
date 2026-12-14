"""Writes the test data of the tokenizer: `uv run --locked tokenizer.py` in this directory.

The reference is the tokenizer in the repository of Qwen4-35B-A3B at the revision below (`tokenization_qwen4.py`
on tiktoken). It is Python code from that repository, so it runs only with `trust_remote_code`; the revision is
fixed, so the code that runs is the code that was read.

The script writes into `crates/tokenizer/tests/`:

- `data/qwen4/tiktoken.model` and `data/qwen4/LICENSE`: the vocabulary file and its licence, from that revision;
- `fixtures/qwen4.txt`: lines of fields that tabs separate, after comment lines that start with `#`:
  - `control ID NAME`: the control token with this id;
  - `text HEX ORDINARY WITH_CONTROLS`: a text in UTF-8 as hexadecimal, its ids as text only
    (`allow_special=False`) and its ids with control-token strings as control tokens (`allow_special=True`);
  - `decode IDS HEX`: ids, and the text that the reference decodes from them (invalid UTF-8 becomes U+FFFD) in
    UTF-8 as hexadecimal.

  Ids are separated by commas; `-` stands for no ids.
"""

import base64
import random
import shutil
from pathlib import Path

import transformers.dynamic_module_utils as dynamic_modules
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPOSITORY = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TESTS = Path(__file__).resolve().parent.parent / "crates" / "tokenizer" / "tests"

# The reference imports `xgrammar` inside one method, for SGLang only. transformers refuses to load code whose
# imports are not installed, so this script skips that check instead of installing xgrammar.
dynamic_modules.check_imports = dynamic_modules.get_relative_imports

TEXTS = [
    "",
    "Hello, world!",
    "Write a Python function to merge two sorted linked lists. <think>",
    "def merge(a, b):\n    if not a:\n        return b\n\treturn a\n",
    "I'M here, they'LL go, it's done, we'VE seen, she'D know, you're right",
    # A contraction directly before letters is a piece of its own, in any case; in these words that changes the
    # tokens.
    "IT'STOP DON'TER I'MON WE'LLED it'sfine SHE'Dgo",
    "1234567890 3.14159 1,000,000 0x1F 1e-9 ٣٤٥ ⅣⅫ ²³",
    # Each digit is a piece, though the vocabulary has the tokens "１０" and "２０" of full-width digits.
    "１０ ２０ ２０２６年",
    "abc123def 42nd",
    "中文分词测试：你好，世界！",
    "日本語のテキスト、カタカナとひらがな。",
    "한국어 문장입니다.",
    "العربية مع التشكيل: مَرْحَبًا",
    "हिन्दी में लिखा गया वाक्य।",
    "ภาษาไทยไม่มีช่องว่าง",
    "Ελληνικά και Кириллица",
    "emoji 😀👍🏽 👨‍👩‍👧‍👦 🇺🇦 ❤️",
    "e\u0301 \u00e9 a\u0308\u0304 Z\u0335\u0321a\u0337l\u0336g\u0338o",
    "  leading spaces",
    "trailing spaces   ",
    "a \n b",
    "line\r\nbreak\r\n",
    "\n\n\n",
    "\t\ttabs\t",
    "no\u00a0break\u3000space\u2028separator\u200bzero\ufeffbom",
    "\x00\x01\x1f\x7f control bytes",
    "<|im_start|>user\nhi<|im_end|>\n",
    "<think></think><tool_call>\n</tool_call>",
    "<|reserved_token_248100|> <|reserved_token_248319|>",
    "<|im_sta <|im_start|<|im_start|>> <<|endoftext|>>",
    "<|endoftext|><|endoftext|>",
    "https://example.com/path?q=1&r=two#frag",
    '{"key": [1, 2.5, "three"], "nested": {"a": null}}',
    "## Heading\n\n- item *one*\n- item **two**\n\n```rust\nfn main() {}\n```",
    r"\frac{a}{b} + \sum_{i=0}^{n} x_i^2",
    "a" * 3000,
    " " * 2000 + "x",
    "1" * 500,
    "😀" * 200,
    "ab " * 400,
    # "ſ" folds to "s", so "'ſ" is a contraction.
    "IT'ſ it'ſ",
    "a\x0bb\x0cc\x85d\u2028e\u2029f",
    "a\rb\r\r\nc",
    "...\n\n\nx  ...\r\n",
    "a  <|im_end|>  b\n\n<think>\n\n",
    "<tts_text_bos><tts_text_bos_single>",
    # Combining marks after white space, a digit and punctuation.
    "x  \u0301y",
    "1\u0301",
    ".\u0301.",
    # The classes of the pattern follow the Unicode tables of the regular-expression engine: letters that Unicode 16
    # added, code points that Unicode 16 leaves unassigned, and characters that are white space in Python but not
    # in Unicode.
    "x\u1c89y x\U00010d50y x\U000105c0y",
    "x\U00010940y x\U000323b0y x\U00016ea0y x\U0001e6c0y x\U00011db0y",
    " \u180e  \x1c\x1d\x1e x",
]

# Characters for random texts: ASCII, Latin-1, Cyrillic, CJK, kana, Hangul, combining marks, emoji, white space,
# digits of other scripts, and code points of any plane apart from surrogates.
POOLS = [
    [chr(c) for c in range(0x20, 0x7F)],
    [chr(c) for c in range(0xA0, 0x100)],
    [chr(c) for c in range(0x400, 0x460)],
    [chr(c) for c in range(0x4E00, 0x4F00)],
    [chr(c) for c in range(0x3040, 0x3100)],
    [chr(c) for c in range(0xAC00, 0xAD00)],
    [chr(c) for c in range(0x300, 0x370)],
    [chr(c) for c in range(0x1F600, 0x1F650)] + ["\u200d", "\ufe0f"],
    [" ", "  ", "\n", "\t", "\r\n", "\u00a0", "\u3000"],
    [chr(c) for c in range(0x660, 0x66A)] + [chr(c) for c in range(0x966, 0x970)],
    ["'s", "'LL", "'t", "<|im_end|>", "<think>", "<|", "|>"],
]


def random_code_point(rng: random.Random) -> str:
    while True:
        code = rng.randrange(0x110000)
        if not 0xD800 <= code < 0xE000:
            return chr(code)


def random_texts(rng: random.Random, count: int) -> list[str]:
    texts = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randrange(1, 40)):
            if rng.random() < 0.05:
                parts.append(random_code_point(rng))
            else:
                parts.append(rng.choice(rng.choice(POOLS)))
        texts.append("".join(parts))
    return texts


def long_pieces(rng: random.Random) -> list[str]:
    """Long runs of varied characters, which the pattern keeps as one piece or as few: many merges each."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    symbols = "!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~"
    thai = [chr(c) for c in range(0x0E01, 0x0E3B)] + [chr(c) for c in range(0x0E40, 0x0E4F)]
    return [
        "".join(rng.choice(letters) for _ in range(2000)),
        "".join(chr(rng.randrange(0x4E00, 0xA000)) for _ in range(600)),
        "".join(rng.choice(thai) for _ in range(600)),
        "".join(rng.choice(symbols) for _ in range(1000)),
        base64.b64encode(rng.randbytes(900)).decode(),
    ]


def ids(values: list[int]) -> str:
    return ",".join(map(str, values)) or "-"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(REPOSITORY, revision=REVISION, trust_remote_code=True)
    data = TESTS / "data" / "qwen4"
    data.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tokenizer.vocab_file, data / "tiktoken.model")
    shutil.copyfile(hf_hub_download(REPOSITORY, "LICENSE", revision=REVISION), data / "LICENSE")

    lines = [f"# From {REPOSITORY} at revision {REVISION}, by oracle/tokenizer.py."]
    for name, token_id in sorted(tokenizer.special_tokens.items(), key=lambda item: item[1]):
        lines.append(f"control\t{token_id}\t{name}")

    rng = random.Random(61)
    texts = TEXTS + long_pieces(random.Random(62)) + random_texts(rng, 300)
    for text in texts:
        ordinary = tokenizer.tokenize_segment(text, allow_special=False)
        with_controls = tokenizer.tokenize_segment(text, allow_special=True)
        lines.append(f"# {text[:60]!r}")
        lines.append(f"text\t{text.encode().hex()}\t{ids(ordinary)}\t{ids(with_controls)}")

    # Decoding: random base tokens, which include parts of UTF-8 characters, with some control tokens.
    base = tokenizer.num_base_tokens
    partial = [i for i in range(base) if not is_utf8(tokenizer.model.decode_single_token_bytes(i))]
    lines.append(f"# {len(partial)} base tokens are not valid UTF-8 on their own.")
    for _ in range(200):
        values = []
        for _ in range(rng.randrange(1, 12)):
            kind = rng.random()
            if kind < 0.4:
                values.append(rng.choice(partial))
            elif kind < 0.9:
                values.append(rng.randrange(base))
            else:
                values.append(rng.randrange(base, tokenizer.vocab_size))
        lines.append(f"decode\t{ids(values)}\t{tokenizer.decode(values).encode().hex()}")

    fixtures = TESTS / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    (fixtures / "qwen4.txt").write_text("\n".join(lines) + "\n")
    print(len(texts), "texts,", len(lines), "lines,", len(partial), "partial tokens")


def is_utf8(value: bytes) -> bool:
    try:
        value.decode()
    except UnicodeDecodeError:
        return False
    return True


if __name__ == "__main__":
    main()
