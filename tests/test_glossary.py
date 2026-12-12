"""Other names for vault notes (gem #30): src/glossary.py on a small made-up vault."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.glossary import Glossary  # noqa: E402

NOTES = {
    "04-Concepts/Concept-Supervised-Fine-Tuning.md":
        "---\ntype: knowledge\ndescription: Adapting a pretrained model with labeled pairs.\n---\n\n"
        "# Concept: Supervised Fine-Tuning (SFT)\n\nSFT is the second stage.\n",
    "04-Concepts/Concept-Low-Rank-Adaptation.md": "# Concept: Low-Rank Adaptation\n\nCheap adapters.\n",
    "04-Concepts/Concept-Breathe-Cycle.md":
        "---\naliases: grow-prune-rewind\n---\n# Breathe Cycle\n\nGrow, prune, rewind.\n",
    "02-Projects/Rion-125M-Training.md": "# Rion-125M Training (Phase 1)\n\nThe first run.\n",
    "02-Projects/Notes-A.md": "# Notes A\n\nWe used [[Concept-Low-Rank-Adaptation|LoRA]] and "
                              "[[Concept-Low-Rank-Adaptation|LoRA]] again; see [[Rion-125M-Training|the first run]].\n",
    "03-Knowledge/Widget-One.md": "# Widget One\n\nCalled [[Widget-Two|the widget]] and [[Widget-Two|the widget]].\n",
    "03-Knowledge/Widget-Two.md": "# Widget Two\n\nSee [[Widget-One|the widget]], [[Widget-One|the widget]].\n",
    "00-Core/Glossary.md": "# Glossary\n\n- **Breathe Cycle**: lung schedule, BC loop\n",
}


def make_vault():
    d = tempfile.mkdtemp()
    for rel, text in NOTES.items():
        p = Path(d, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return d


G = Glossary(make_vault())


def test_short_forms_expand_to_the_real_name():
    assert G.expand("What is SFT?") == "What is SFT? (Supervised Fine-Tuning)"
    assert G.expand("How does LoRA work?").endswith("(Low-Rank Adaptation)")


def test_short_forms_match_only_as_written():
    assert G.expand("what about the sft") == "what about the sft"     # all-capitals form only
    assert G.expand("what is lora") == "what is lora"                # mixed-case form only
    assert G.expand("What is LORA?").endswith("(Low-Rank Adaptation)")


def test_frontmatter_and_hand_written_aliases():
    assert G.expand("explain grow prune rewind").endswith("(Breathe Cycle)")
    assert G.expand("what is the lung schedule").endswith("(Breathe Cycle)")


def test_subtitles_one_off_links_and_shared_names_are_not_aliases():
    assert G.expand("what is phase 1") == "what is phase 1"         # "(Phase 1)" is a subtitle
    assert G.expand("tell me about the first run") == "tell me about the first run"   # one link, and a phrase
    assert G.expand("where is widget") == "where is widget"
    assert all(a != "the widget" for a in G.alias)


def test_no_change_when_the_real_name_is_used():
    assert G.expand("What is Supervised Fine-Tuning (SFT)?") == "What is Supervised Fine-Tuning (SFT)?"


def test_define_uses_description_then_first_sentence():
    assert G.define("SFT") == "Adapting a pretrained model with labeled pairs."
    assert G.define("Breathe Cycle") == "Grow, prune, rewind."
