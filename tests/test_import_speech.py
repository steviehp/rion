"""PDF import (src/pdf_import.py) and offline dictation (src/speech.py)."""
import unittest
import wave

import numpy as np

from src import pdf_import, speech


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one text line per page (Helvetica), built by hand."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


class PdfImport(unittest.TestCase):
    def test_single_page(self):
        r = pdf_import.pdf_to_markdown(make_pdf(["Rion reads PDFs now."]))
        self.assertEqual(r["pages"], 1)
        self.assertIn("Rion reads PDFs now.", r["content"])
        self.assertNotIn("## Page", r["content"])

    def test_pages_get_headings(self):
        r = pdf_import.pdf_to_markdown(make_pdf(["First page.", "Second page."]))
        self.assertIn("## Page 1\n\nFirst page.", r["content"])
        self.assertIn("## Page 2\n\nSecond page.", r["content"])

    def test_no_text_layer(self):
        with self.assertRaisesRegex(ValueError, "no text layer"):
            pdf_import.pdf_to_markdown(make_pdf([""]))

    def test_not_a_pdf(self):
        with self.assertRaisesRegex(ValueError, "isn't a PDF"):
            pdf_import.pdf_to_markdown(b"hello")

    def test_clean_joins_layout_lines(self):
        self.assertEqual(pdf_import._clean("one two\nthree hyph-\nenated\n\nnext"),
                         "one two three hyphenated\n\nnext")


class Speech(unittest.TestCase):
    def test_split_keeps_every_sample(self):
        x = np.random.default_rng(0).standard_normal(16000 * 70).astype(np.float32)
        parts = speech._split(x, 16000)
        self.assertGreaterEqual(len(parts), 3)
        self.assertEqual(sum(p.size for p in parts), x.size)
        self.assertTrue(all(p.size <= speech.CHUNK_SECONDS * 16000 for p in parts))

    def test_silence_and_too_long(self):
        self.assertEqual(speech.transcribe(np.zeros(16000, np.float32)), "")
        with self.assertRaises(ValueError):
            speech.transcribe(np.zeros(16000 * (speech.MAX_SECONDS + 1), np.float32))
        with self.assertRaises(ValueError):
            speech.transcribe_pcm16(b"abc")

    @unittest.skipUnless(speech.available(), "speech model not installed")
    def test_transcribes_sample(self):
        w = wave.open(str(speech.MODEL_DIR / "test_wavs" / "0.wav"))
        pcm = w.readframes(w.getnframes())
        text = speech.transcribe_pcm16(pcm, w.getframerate()).lower()
        self.assertIn("yellow lamps would light up", text)
        self.assertTrue(text.startswith("after early nightfall"))


if __name__ == "__main__":
    unittest.main()
