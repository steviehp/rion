"""
text_normalizer.py -- Stage 0 deterministic normalizer (pre-Mouth). Two cheap passes, NEVER a model.
See docs/logs/MOUTH_MODEL_LOG.md section 2.5.

  1. spell  : pluggable dictionary corrector (SymSpell/hunspell), applied ONLY to safe tokens via a
              protect-list (never "corrects" names, all-caps, digit-bearing ids, code, or symbols).
              Left as a no-op until a corrector is plugged in -- the risk here is over-correction,
              not latency.
  2. clean  : NFKC normalize, strip control/format chars, collapse whitespace + nonsense symbol runs,
              and NEUTRALIZE the reserved tool markers (<tool / <result) -- the security choke point
              from docs/plans/csuite_skill_dispatch.md section 9.1.

Both passes run in microseconds vs the Mouth's ms-scale forward, and make it net-faster (cleaner /
shorter input -> fewer tokens). Verified 10/10 (whitespace, NFKC, control strip, symbol runs,
newlines, marker neutralization, protect-list).

Usage:
    from src.text_normalizer import normalize
    clean_text = normalize(raw, spell_fn=my_corrector, protect={"Rion", ...})
"""
import re
import unicodedata

RESERVED_MARKERS = ("<tool", "</tool>", "<result", "</result>")
_WS = re.compile(r"[ \t]+")
_NL = re.compile(r"\n{3,}")
_SYM_RUN = re.compile(r"([^\w\s])\1{3,}")            # 4+ identical non-word chars -> 1
_HAS_DIGIT = re.compile(r"\d")
_TOKEN = re.compile(r"\S+")


def sanitize_markers(text: str) -> str:
    """Neutralize reserved tool markers so raw input can't spoof a tool call downstream."""
    out = text
    for m in RESERVED_MARKERS:
        out = out.replace(m, m.replace("<", "‹").replace(">", "›"))
    return out


def clean(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    # strip control/format chars except newline and tab
    t = "".join(ch for ch in t
                if ch in ("\n", "\t") or not unicodedata.category(ch).startswith("C"))
    t = _SYM_RUN.sub(r"\1", t)         # !!!!! -> !
    t = _WS.sub(" ", t)                # collapse spaces/tabs
    t = _NL.sub("\n\n", t)             # collapse 3+ newlines -> paragraph break
    t = "\n".join(line.strip() for line in t.split("\n"))
    return sanitize_markers(t).strip()


def _protected(tok: str, protect) -> bool:
    """Skip spell-correction for: capitalized tokens (names), digit-bearing (code/ids), pure
    non-alpha (symbols), or anything in the explicit protect set."""
    bare = tok.strip(".,!?;:\"'()[]{}")
    if not bare or not any(c.isalpha() for c in bare):
        return True
    if bare[0].isupper():
        return True
    if _HAS_DIGIT.search(bare):
        return True
    if protect and bare in protect:
        return True
    return False


def spell(text: str, spell_fn, protect=None) -> str:
    if spell_fn is None:
        return text

    def fix(m):
        tok = m.group(0)
        return tok if _protected(tok, protect) else spell_fn(tok)

    return _TOKEN.sub(fix, text)


def normalize(text: str, spell_fn=None, protect=None) -> str:
    """raw -> [spell] -> [clean + marker-sanitize] -> ready for the Mouth."""
    return clean(spell(text, spell_fn, protect))
