"""Unit and ASGI integration tests for SarcasTone."""

from __future__ import annotations

import asyncio
import json
import unittest
import zipfile

import numpy as np
from pypdf import PdfReader

from sarcastone.config import ARTIFACTS_DIR, DELIVERABLES_DIR, SAMPLE_RATE, WEB_DIR
from sarcastone.corpus import synthesize_prosodic_speech
from sarcastone.inference import SarcasToneEngine
from sarcastone.prosody import PROSODY_FEATURE_NAMES, extract_prosody
from sarcastone.server import (
    analyze_sample,
    get_evaluation,
    health,
    list_deliverables,
    list_samples,
)
from sarcastone.text_features import analyze_text_surface


class _FakeRequest:
    def __init__(self, payload: dict | None = None) -> None:
        self._payload = payload or {}

    async def json(self) -> dict:
        return self._payload


class TestSarcasToneCore(unittest.TestCase):
    def test_prosody_feature_extraction(self) -> None:
        rng = np.random.default_rng(7)
        audio = synthesize_prosodic_speech("That's just great.", "deadpan_tense", 130.0, rng)
        analysis = extract_prosody(audio, SAMPLE_RATE)

        self.assertEqual(len(analysis.feature_vector), len(PROSODY_FEATURE_NAMES))
        self.assertFalse(np.isnan(analysis.feature_vector).any())
        self.assertGreater(analysis.duration_sec, 0.5)
        self.assertEqual(len(analysis.times_sec), len(analysis.waveform_envelope))
        self.assertEqual(len(analysis.times_sec), len(analysis.f0_contour_hz))

    def test_text_surface_polarity(self) -> None:
        pos = analyze_text_surface("That's just great.")
        neg = analyze_text_surface("This traffic is completely unbearable today.")
        self.assertGreater(pos.literal_valence, 0.3)
        self.assertLess(neg.literal_valence, -0.3)

    def test_multimodal_resolves_mismatch_and_congruence(self) -> None:
        engine = SarcasToneEngine()
        rng = np.random.default_rng(11)

        sarc_audio = synthesize_prosodic_speech("That's just great.", "deadpan_tense", 125.0, rng)
        warm_audio = synthesize_prosodic_speech("That's just great.", "warm_upbeat", 180.0, rng)
        frust_audio = synthesize_prosodic_speech(
            "This traffic is completely unbearable today.", "frustrated_sincere", 135.0, rng
        )

        res_sarc = engine.analyze("That's just great.", sarc_audio, SAMPLE_RATE)
        res_warm = engine.analyze("That's just great.", warm_audio, SAMPLE_RATE)
        res_frust = engine.analyze("This traffic is completely unbearable today.", frust_audio, SAMPLE_RATE)

        self.assertTrue(res_sarc["verdict"]["is_sarcastic"])
        self.assertFalse(res_warm["verdict"]["is_sarcastic"])
        self.assertFalse(res_frust["verdict"]["is_sarcastic"])
        self.assertGreater(
            res_sarc["attribution"]["mismatch_index"],
            res_warm["attribution"]["mismatch_index"],
        )

    def test_eval_artifacts_and_deliverables_exist(self) -> None:
        eval_path = ARTIFACTS_DIR / "eval_results.json"
        self.assertTrue(eval_path.exists())
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        self.assertGreater(
            data["models"]["multimodal"]["f1"],
            data["models"]["text_only"]["f1"],
        )
        self.assertGreater(
            data["models"]["multimodal"]["f1"],
            data["models"]["speech_only"]["f1"],
        )

        pdf = DELIVERABLES_DIR / "SarcasTone_IEEE_Paper.pdf"
        docx = DELIVERABLES_DIR / "SarcasTone_IEEE_Paper.docx"
        pptx = DELIVERABLES_DIR / "SarcasTone_Presentation.pptx"
        slides_html = DELIVERABLES_DIR / "SarcasTone_Slides.html"
        self.assertTrue(pdf.exists() and len(PdfReader(str(pdf)).pages) >= 2)
        self.assertTrue(docx.exists() and zipfile.is_zipfile(docx))
        self.assertTrue(pptx.exists() and zipfile.is_zipfile(pptx))
        self.assertTrue(slides_html.exists())


def _run_coro(coro):
    """Step an async coroutine without creating a Windows Proactor socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestSarcasToneAPI(unittest.TestCase):
    def test_api_endpoints(self) -> None:
        async def _run() -> None:
            self.assertTrue((WEB_DIR / "index.html").exists())
            self.assertTrue((WEB_DIR / "static" / "styles.css").exists())
            self.assertTrue((WEB_DIR / "static" / "app.js").exists())

            r_health = await health(_FakeRequest())
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(json.loads(r_health.body)["status"], "ready")

            r_samples = await list_samples(_FakeRequest())
            self.assertEqual(r_samples.status_code, 200)
            samples = json.loads(r_samples.body)["samples"]
            self.assertGreaterEqual(len(samples), 6)

            r_analyze = await analyze_sample(_FakeRequest({"sample_id": samples[0]["uid"]}))
            self.assertEqual(r_analyze.status_code, 200)
            body = json.loads(r_analyze.body)
            self.assertIn("verdict", body)
            self.assertIn("contours", body)
            self.assertIn("models", body)

            r_eval = await get_evaluation(_FakeRequest())
            self.assertEqual(r_eval.status_code, 200)
            self.assertIn("models", json.loads(r_eval.body))

            r_deliv = await list_deliverables(_FakeRequest())
            self.assertEqual(r_deliv.status_code, 200)
            self.assertGreaterEqual(len(json.loads(r_deliv.body)["deliverables"]), 4)

        _run_coro(_run())


if __name__ == "__main__":
    unittest.main()
