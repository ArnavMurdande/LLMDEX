import unittest

from pipeline.identity import normalize_family_name
from pipeline.consensus import build_consensus
from pipeline.identity import enrich_aa_rows
from pipeline.validate_publication import validate_metrics
from scraper.scrape_artificialanalysis import _model_to_scraped_row
from pipeline.scoring import compute_composite_index, compute_speed_index


class PublicationMetrics(unittest.TestCase):
    def setUp(self):
        self.model = {"name": "Test 5.6 Max, Default Fallback", "source_rank": 1,
                      "source_details": {
                          "Artificial Analysis Intelligence Index": "65",
                          "Average tok/s": "129", "First Token (s)": "126.76",
                          "First Answer Token (s)": "133.5",
                          "Cache Hit Price USD/1M Tokens": "$0.20",
                          "Cache Write Price USD/1M Tokens": "$5",
                          "Terminal-Bench 4.1 Coding": "96%",
                          "Terminal-Bench 2.1 Agentic coding": "74%",
                          "SciCode Coding": "56%", "AA-Omniscience Net Score": "-1"}}

    def test_current_headers_and_speed_weight(self):
        row = _model_to_scraped_row(self.model)
        self.assertEqual(row.latency_first_token, 133.5)
        self.assertEqual(row.latency_seconds, 126.76)
        self.assertEqual(row.tokens_per_second, 129)
        self.assertEqual(row.cache_read_cost_per_1m, 0.2)
        self.assertEqual(row.cache_write_cost_per_1m, 5)
        self.assertEqual(row.aa_official_coding_index, 65)
        self.assertEqual(row.omniscience_index, -1)
        speed = compute_speed_index(row.to_dict())
        self.assertEqual(speed, 12.9)
        self.assertEqual(compute_composite_index(65, 89.6, speed), 61.96)

    def test_loss_fails_publication(self):
        row = _model_to_scraped_row(self.model).to_dict()
        row.update(speed_index=12.9, cost_index=None, composite_index=None)
        validate_metrics([row])
        for key in ("speed_index", "latency_seconds", "tokens_per_second", "terminalbench_v21"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_metrics([{**row, key: None}])

    def test_distinct_editions_and_zero(self):
        details = self.model["source_details"]
        del details["Terminal-Bench 2.1 Agentic coding"]
        details["Median Tokens/s"] = "0"
        row = _model_to_scraped_row(self.model)
        self.assertIsNone(row.aa_official_coding_index)
        self.assertEqual(row.tokens_per_second, 0)

    def test_fallback_is_not_a_model_release(self):
        self.assertEqual(normalize_family_name(self.model["name"]), "Test 5.6")
        self.assertEqual(normalize_family_name("Test 5.6 Preview"), "Test 5.6 Preview")

    def test_shared_top_badge(self):
        aa, registry = enrich_aa_rows([
            dict(canonical_name=name, model_name=name, provider="OpenAI",
                 license_type="Proprietary", intelligence_score=score, performance_rank=i)
            for i, (name, score) in enumerate([("Alpha 1", 65), ("Beta 1", 60)], 1)])
        other = [dict(source_name=name, provider="OpenAI", general_score=score)
                 for name, score in [("Alpha 1", 50), ("Beta 1", 60)]]
        result = build_consensus(aa, other, registry)
        self.assertEqual([r["llmdex_score"] for r in result["aa_rows"]], [50, 50])
        self.assertTrue(all(r["is_sota"] for r in result["aa_rows"]))
