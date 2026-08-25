"""
rion_text.py  --  Sanitize text for the TinyStories SentencePiece tokenizer.

The tokenizer was trained only on TinyStories, so many ordinary characters
are out-of-vocabulary and encode to UNK ('[', '|', '{', '}', '<', '>', '=',
'%', '@', '\\', '^', em-dashes, arrows, accented letters, emoji, ...).
Measured on the rion_memory vault: 4.2% of all tokens were UNK before
sanitization. UNK tokens poison both fine-tuning data and retrieved context.

sanitize() makes any text losslessly tokenizable:
  1. Markdown cleanup ([[wikilinks]], [md](links), table pipes/rules)
  2. Transliteration of OOV characters to in-vocab equivalents
  3. Unicode accent stripping (NFKD)
  4. Whitelist filter: every char verified present in the tokenizer vocab
"""

import re
import unicodedata

# Wikilinks must be unwrapped BEFORE '[' is transliterated.
_WIKILINK_ALIAS = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")   # [[target|alias]]
_WIKILINK = re.compile(r"\[\[([^\]]+)\]\]")                  # [[target]]
_MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")            # [text](url)
_TABLE_RULE = re.compile(r"^[\s|:\-]+$", re.MULTILINE)       # |---|:---| rows
_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SP = re.compile(r"[ \t]{2,}")

# Benign typographic normalizations ONLY. tokenizer_v2 has byte-fallback, so we no longer
# transliterate structural/math chars ( < > = [ ] { } % | \ ^ @ ) or whitelist-filter -- that was a
# TinyStories-tokenizer workaround, and it mangled code, math, comparisons, URLs, and the <tool>
# markers. The 125M/TinyStories path is legacy; v2 represents these characters natively.
_TRANSLATE = {
    "—": "-", "–": "-",            # em/en dash
    "‘": "'", "’": "'",            # curly single quotes
    "“": '"', "”": '"',            # curly double quotes
    "…": "...",
    "→": " to ", "←": " from ", "↔": " and ",   # arrows
    "×": "x", "•": "-", "°": " degrees ",
    "✅": "(done)", "⚠": "(warning)",
}
_TRANSLATE_TABLE = {ord(k): v for k, v in _TRANSLATE.items()}


def sanitize(text: str) -> str:
    """Return text containing only characters the Rion tokenizer knows."""
    if not text:
        return text
    # 1. markdown structure
    text = _WIKILINK_ALIAS.sub(r"\1", text)
    text = _WIKILINK.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _TABLE_RULE.sub("", text)
    # 2. transliterate known OOV chars
    text = text.translate(_TRANSLATE_TABLE)
    # 3. strip accents (e -> e), drop other combining marks
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    # tidy whitespace
    text = _MULTI_SP.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()
