from __future__ import annotations

import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pipeline.scoring import score_dataset
from pipeline.sentiment_pipeline import (
    _extract_community_examples,
    _filter_model_relevance,
    _sample_mentions,
    _scrape_model_mentions,
    get_models_for_sentiment,
)
from pipeline.build_family_history import (
    build_family_history,
    extract_embedded_model_catalog,
    extract_release_date,
    infer_release_date,
)
from pipeline.gemini_advisor import _extract_compact_snapshot, _load_dataset
from pipeline.merge_data import merge_rows_with_provenance
from scraper.scrape_artificialanalysis import _model_to_scraped_row, _number


class SentimentPipelineRegressionTests(unittest.TestCase):
    def test_fresh_scrape_returns_same_list_contract_as_cache_hit(self):
        mention = {
            "source": "HackerNews",
            "text": "Example Model has impressive benchmark performance",
            "score": 10,
            "url": "https://example.test/item",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "pipeline.sentiment_pipeline._load_mention_cache",
                    return_value=None,
                ),
                patch(
                    "pipeline.sentiment_pipeline.scrape_reddit_mentions",
                    return_value=[],
                ),
                patch(
                    "pipeline.sentiment_pipeline.scrape_hackernews_mentions",
                    return_value=[mention],
                ),
                patch(
                    "pipeline.sentiment_pipeline.scrape_github_mentions",
                    return_value=[],
                ),
                patch(
                    "pipeline.sentiment_pipeline.scrape_web_mentions",
                    return_value=[],
                ),
                patch(
                    "pipeline.sentiment_pipeline.scrape_x_mentions",
                    return_value=[],
                ),
                patch("pipeline.sentiment_pipeline._save_mention_cache"),
            ):
                model_name, mentions = _scrape_model_mentions(
                    "Example Model", str(Path(temp_dir))
                )

        self.assertEqual(model_name, "Example Model")
        self.assertIsInstance(mentions, list)
        self.assertEqual(len(mentions), 1)
        self.assertEqual(mentions[0]["source"], "HackerNews")

    def test_sentiment_tracks_top_ten_distinct_current_models(self):
        rows = [
            {
                "canonical_name": "GPT-5.6 Sol (max)",
                "performance_rank": 1,
            },
            {
                "canonical_name": "GPT-5.6 Sol (xhigh)",
                "performance_rank": 2,
            },
        ]
        rows.extend(
            {
                "canonical_name": f"Current Model {rank}",
                "performance_rank": rank,
            }
            for rank in range(3, 14)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "latest.json"
            index_path.write_text(json.dumps(rows), encoding="utf-8")
            selected = get_models_for_sentiment(str(index_path))

        self.assertEqual(len(selected), 10)
        self.assertEqual(selected[0], "GPT-5.6 Sol")
        self.assertNotIn("GPT-5.6 Sol (xhigh)", selected)

    def test_sentiment_rejects_broad_family_false_positives(self):
        mentions = [
            {"text": "Claude Sonnet 5 is much better for this workflow."},
            {"text": "Claude usage limits made me switch to another model."},
            {"text": "Sonnet 4.5 remains affordable."},
        ]

        relevant = _filter_model_relevance("Claude Sonnet 5", mentions)

        self.assertEqual(len(relevant), 1)
        self.assertIn("Sonnet 5", relevant[0]["text"])

    def test_sentiment_samples_only_balanced_community_sources(self):
        mentions = [
            {
                "source": "GitHub",
                "text": "Files changed by Claude Sonnet 5",
                "score": 99,
            },
            {
                "source": "HackerNews",
                "text": "Claude Sonnet 5 feels slow for coding",
                "score": 2,
            },
            {
                "source": "Reddit",
                "text": "I switched to Claude Sonnet 5 because it is more reliable",
                "score": 1,
            },
        ]

        sampled = _sample_mentions("Claude Sonnet 5", mentions)

        self.assertEqual({item["source"] for item in sampled}, {"HackerNews", "Reddit"})
        self.assertEqual(sampled[0]["source"], "Reddit")

    def test_community_examples_reject_developer_artifacts(self):
        mentions = [
            {
                "source": "GitHub",
                "text": "Updated to Claude Sonnet 5. Files changed: src/agent/prompt.rs",
                "score": 100,
            },
            {
                "source": "Reddit",
                "text": "I tried Claude Sonnet 5 for coding and it is much more reliable.",
                "score": 4,
            },
        ]

        examples = _extract_community_examples(mentions, max_quotes=3)

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["source"], "Reddit")

    def test_sentiment_strips_unparenthesized_and_fallback_suffixes(self):
        rows = [
            {"canonical_name": "Claude Fable 5.2 Max, Default Fallback", "performance_rank": 1},
            {"canonical_name": "GPT-6.3 Astra Max", "performance_rank": 2},
            {"canonical_name": "GPT-6.3 Astra High", "performance_rank": 3},
            {"canonical_name": "Gemini 4 Neon Xhigh", "performance_rank": 4},
            {"canonical_name": "Qwen4 Max", "performance_rank": 5},
            {"canonical_name": "Mistral Medium", "performance_rank": 6},
        ]
        rows.extend(
            {"canonical_name": f"Release {rank}", "performance_rank": rank}
            for rank in range(7, 14)
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "latest.json"
            index_path.write_text(json.dumps(rows), encoding="utf-8")
            selected = get_models_for_sentiment(str(index_path))

        self.assertEqual(len(selected), 10)
        self.assertEqual(selected[0], "Claude Fable 5.2")
        self.assertEqual(selected[1], "GPT-6.3 Astra")
        self.assertEqual(selected[2], "Gemini 4 Neon")
        self.assertEqual(selected[3], "Qwen4 Max")
        self.assertEqual(selected[4], "Mistral Medium")

    def test_community_examples_center_window_on_punctuated_model_name(self):
        prefix = "I use this every single day for coding and debugging tasks across multiple repos. " * 2
        mentions = [
            {
                "source": "HackerNews",
                "text": prefix + "Honestly Claude Fable 5.2 is much faster and more reliable for me.",
                "score": 0,
                "url": "https://news.ycombinator.com/item?id=1",
            }
        ]
        examples = _extract_community_examples(
            mentions,
            max_quotes=1,
            model_name="Claude Fable 5.2",
        )
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["source"], "Hacker News")
        self.assertIn("Claude Fable 5.2", examples[0]["text"])

    def test_hackernews_scraper_collects_comments_and_handles_null_points(self):
        from unittest.mock import MagicMock
        from pipeline.sentiment_pipeline import scrape_hackernews_mentions

        def fake_get(url, params=None, timeout=15):
            resp = MagicMock()
            resp.status_code = 200
            if params and params.get("tags") == "comment":
                resp.json.return_value = {
                    "hits": [
                        {
                            "objectID": "101",
                            "comment_text": "GPT-6.3 Astra feels super fast for coding.<p>Much better than before.",
                            "points": None,
                            "created_at": "2026-12-12T00:00:00Z",
                        }
                    ]
                }
            else:
                resp.json.return_value = {
                    "hits": [
                        {
                            "objectID": "102",
                            "title": "GPT-6.3 Astra launch benchmarks",
                            "story_text": None,
                            "points": 42,
                            "created_at": "2026-12-12T00:00:00Z",
                        }
                    ]
                }
            return resp

        with patch("pipeline.sentiment_pipeline.requests.get", side_effect=fake_get), patch("pipeline.sentiment_pipeline.time.sleep"):
            mentions = scrape_hackernews_mentions("GPT-6.3 Astra", limit=20)

        self.assertEqual(len(mentions), 2)
        self.assertEqual(mentions[0]["score"], 0)
        self.assertNotIn("<p>", mentions[0]["text"])
        self.assertEqual(mentions[1]["score"], 42)


class FamilyGrowthRegressionTests(unittest.TestCase):
    def test_fable_is_preserved_and_effort_variants_are_collapsed(self):
        rows = [
            {
                "canonical_name": "Claude Fable 5 (with fallback)",
                "provider": "Anthropic",
                "adjusted_performance": 60,
                "performance_rank": 1,
            },
            {
                "canonical_name": "Claude Opus 4.8 (max)",
                "provider": "Anthropic",
                "adjusted_performance": 58,
                "performance_rank": 2,
            },
            {
                "canonical_name": "Claude Opus 4.8 (xhigh)",
                "provider": "Anthropic",
                "adjusted_performance": 57,
                "performance_rank": 3,
            },
        ]

        history = build_family_history(rows)

        self.assertIn("Claude Fable", history)
        self.assertEqual(history["Claude Fable"][0]["name"], "Claude Fable 5")
        self.assertEqual(len(history["Claude Opus"]), 1)
        self.assertEqual(history["Claude Opus"][0]["variant_count"], 2)

    def test_release_dates_are_extracted_from_model_records_and_names(self):
        page = "When was Example released? It was released on July 9, 2026."

        self.assertEqual(extract_release_date(page), "2026-07-09")
        self.assertEqual(infer_release_date("Model Preview 20250805"), "2025-08-05")

    def test_embedded_historical_catalog_is_parsed(self):
        page = (
            r'prefix {\"id\":\"1\",\"slug\":\"claude-3-opus\",'
            r'\"name\":\"Claude 3 Opus\",\"shortName\":\"Opus\",'
            r'\"releaseDate\":\"2024-03-04\",\"intelligenceIndex\":11.8,'
            r'\"deprecated\":true,\"creator\":{\"name\":\"Anthropic\"},'
            r'\"outputModalityVideo\":false} suffix'
        )

        rows = extract_embedded_model_catalog(page)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["canonical_name"], "Claude 3 Opus")
        self.assertEqual(rows[0]["release_date"], "2024-03-04")

    def test_claude_historical_progression_across_product_lines(self):
        rows = [
            {
                "canonical_name": "Claude Instant",
                "provider": "Anthropic",
                "adjusted_performance": 3.36,
                "model_url": "https://artificialanalysis.ai/models/claude-instant",
                "release_date": "2023-03-14",
            },
            {
                "canonical_name": "Claude 2.0",
                "provider": "Anthropic",
                "adjusted_performance": 4.84,
                "model_url": "https://artificialanalysis.ai/models/claude-2",
                "release_date": "2023-07-11",
            },
            {
                "canonical_name": "Claude 3 Opus",
                "provider": "Anthropic",
                "adjusted_performance": 19.41,
                "model_url": "https://artificialanalysis.ai/models/claude-3-opus",
                "release_date": "2024-03-04",
            },
            {
                "canonical_name": "Claude Opus 5.5 (max with fallback)",
                "provider": "Anthropic",
                "adjusted_performance": 58.0,
                "model_url": "https://artificialanalysis.ai/models/claude-opus-5-5",
                "release_date": "2026-09-22",
            },
            {
                "canonical_name": "Claude Sonnet 5.5 (max with fallback)",
                "provider": "Anthropic",
                "adjusted_performance": 56.0,
                "model_url": "https://artificialanalysis.ai/models/claude-sonnet-5-5",
                "release_date": "2026-09-28",
            },
        ]
        history = build_family_history(rows)
        self.assertIn("Claude", history)
        self.assertIn("Claude Opus", history)
        self.assertIn("Claude Sonnet", history)
        self.assertEqual(history["Claude"][0]["name"], "Claude Instant")
        self.assertEqual(history["Claude"][1]["name"], "Claude 2.0")
        self.assertEqual(len(history["Claude Opus"]), 2)
        self.assertEqual(history["Claude Opus"][0]["name"], "Claude 3 Opus")
        self.assertEqual(history["Claude Opus"][1]["name"], "Claude Opus 5.5")


class RankingRegressionTests(unittest.TestCase):
    def test_blended_cost_is_published_from_input_and_output_prices(self):
        scored = score_dataset(
            pd.DataFrame(
                [
                    {
                        "model_name": "Priced Model",
                        "intelligence_score": 50,
                        "input_cost_per_1m": 2,
                        "output_cost_per_1m": 8,
                    }
                ]
            )
        )
        self.assertAlmostEqual(scored.iloc[0]["blended_cost_per_1m"], 4.4)

    def test_value_requires_price_and_only_redistributes_missing_speed(self):
        scored = score_dataset(
            pd.DataFrame(
                [
                    {
                        "model_name": "Unpriced Model",
                        "intelligence_score": 50,
                        "tokens_per_second": 100,
                    },
                    {
                        "model_name": "Priced Model Without Speed",
                        "intelligence_score": 50,
                        "blended_cost_per_1m": 2,
                    },
                ]
            )
        ).set_index("model_name")

        self.assertTrue(pd.isna(scored.loc["Unpriced Model", "composite_index"]))
        self.assertTrue(pd.isna(scored.loc["Unpriced Model", "value_rank"]))

        priced = scored.loc["Priced Model Without Speed"]
        expected = round(
            (
                priced["adjusted_performance"] * 0.50
                + priced["cost_index"] * 0.30
            )
            / 0.80,
            2,
        )
        self.assertEqual(priced["composite_index"], expected)
        self.assertEqual(priced["value_rank"], 1)

    def test_efficiency_percentiles_use_only_the_eligible_population(self):
        scored = score_dataset(
            pd.DataFrame(
                [
                    {
                        "model_name": "Excluded Low Performance",
                        "intelligence_score": 10,
                        "blended_cost_per_1m": 0.1,
                    },
                    {
                        "model_name": "Eligible Lower Efficiency",
                        "intelligence_score": 25,
                        "blended_cost_per_1m": 10,
                    },
                    {
                        "model_name": "Eligible Higher Efficiency",
                        "intelligence_score": 50,
                        "blended_cost_per_1m": 1,
                    },
                    {
                        "model_name": "Eligible Higher Efficiency Twin",
                        "intelligence_score": 50,
                        "blended_cost_per_1m": 1,
                    },
                ]
            )
        ).set_index("model_name")

        excluded = scored.loc["Excluded Low Performance"]
        self.assertTrue(pd.isna(excluded["efficiency_score"]))
        self.assertTrue(pd.isna(excluded["efficiency_rank"]))
        self.assertEqual(
            scored.loc["Eligible Lower Efficiency", "efficiency_score"], 0.0
        )
        self.assertEqual(
            scored.loc["Eligible Higher Efficiency", "efficiency_score"], 100.0
        )
        self.assertEqual(
            scored.loc["Eligible Higher Efficiency Twin", "efficiency_score"],
            100.0,
        )
        self.assertEqual(
            scored.loc["Eligible Higher Efficiency", "efficiency_rank"], 1
        )

    def test_stronger_tier_two_model_can_outrank_weaker_tier_one_model(self):
        rows = pd.DataFrame(
            [
                {
                    "model_name": "Cross Referenced But Weaker",
                    "data_tier": 1,
                    "intelligence_score": 35.0,
                    "coding_score": 35.0,
                    "gpqa": 35.0,
                    "arena_elo": 1300,
                    "blended_cost_per_1m": 2.0,
                },
                {
                    "model_name": "Newer Strong Model",
                    "data_tier": 2,
                    "intelligence_score": 60.0,
                    "coding_score": 60.0,
                    "gpqa": 80.0,
                    "blended_cost_per_1m": 2.0,
                },
            ]
        )

        scored = score_dataset(rows).set_index("model_name")

        self.assertGreater(
            scored.loc["Newer Strong Model", "adjusted_performance"],
            scored.loc["Cross Referenced But Weaker", "adjusted_performance"],
        )
        self.assertEqual(scored.loc["Newer Strong Model", "performance_rank"], 1)
        self.assertEqual(
            scored.loc["Cross Referenced But Weaker", "performance_rank"], 2
        )

    def test_performance_rank_follows_artificial_analysis_intelligence(self):
        rows = pd.DataFrame(
            [
                {
                    "model_name": "Claude Fable 5 (with fallback)",
                    "intelligence_score": 60.0,
                    "source_rank": 1,
                },
                {
                    "model_name": "GPT-5.6 Sol (max)",
                    "intelligence_score": 59.0,
                    "source_rank": 2,
                },
                {
                    "model_name": "Gemini 3.1 Pro",
                    "intelligence_score": 46.0,
                    "source_rank": 30,
                },
            ]
        )

        scored = score_dataset(rows).set_index("model_name")
        self.assertEqual(scored.loc["Claude Fable 5 (with fallback)", "performance_rank"], 1)
        self.assertEqual(scored.loc["GPT-5.6 Sol (max)", "performance_rank"], 2)
        self.assertEqual(scored.loc["Gemini 3.1 Pro", "performance_rank"], 3)


class ArtificialAnalysisScraperRegressionTests(unittest.TestCase):
    def test_expanded_fields_are_typed_and_raw_values_are_preserved(self):
        details = {
            "Model": "GPT-5.6 Sol (max)",
            "Context Window": "1M",
            "Creator": "OpenAI",
            "License": "Proprietary",
            "Artificial Analysis Intelligence Index": "59",
            "Artificial Analysis Omniscience Index": "22",
            "Terminal-Bench Hard Agentic Coding & Terminal Use": "66%",
            "Terminal-Bench v2.1 Agentic Coding & Terminal Use": "88%",
            "SciCode Coding": "56%",
            "ITBench-AA Kubernetes Incident Root-Cause Analysis": "56%",
            "Blended USD/1M Tokens": "$4.35",
            "Input Price USD/1M Tokens": "$5.00",
            "Output Price USD/1M Tokens": "$30.00",
            "Median Tokens/s": "53",
            "P95 Tokens/s": "81",
            "Latency First Chunk (s)": "130.34",
            "Total Response (s)": "139.75",
        }
        row = _model_to_scraped_row(
            {
                "name": details["Model"],
                "source_rank": 2,
                "model_url": "https://artificialanalysis.ai/models/gpt-5-6-sol",
                "providers_url": "https://artificialanalysis.ai/models/gpt-5-6-sol/providers",
                "source_details": details,
            }
        )

        self.assertEqual(row.intelligence_score, 59.0)
        self.assertEqual(row.coding_score, 66.5)
        self.assertEqual(row.output_cost_per_1m, 30.0)
        self.assertEqual(row.source_details, details)
        self.assertEqual(_number("−10"), -10.0)

    def test_reasoning_effort_variants_are_not_collapsed(self):
        base = {
            "source": "Artificial Analysis",
            "scraped_at": "2026-07-19T00:00:00+00:00",
            "provider": "OpenAI",
            "confidence": 1.0,
        }
        merged = merge_rows_with_provenance(
            [
                {
                    **base,
                    "model_name": "GPT-5.6 Sol (max)",
                    "intelligence_score": 59.0,
                    "source_rank": 2,
                },
                {
                    **base,
                    "model_name": "GPT-5.6 Sol (xhigh)",
                    "intelligence_score": 58.0,
                    "source_rank": 3,
                },
            ]
        )

        self.assertEqual(len(merged), 2)
        self.assertEqual({row["source_rank"] for row in merged}, {2, 3})


class AdvisorRegressionTests(unittest.TestCase):
    def test_family_contract_is_loaded_and_consensus_fields_reach_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "families.json"
            path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "canonical_family_name": "Consensus Leader",
                                "provider": "Example",
                                "llmdex_rank": 1,
                                "llmdex_score": 100,
                                "score_status": "consensus",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rows = _load_dataset(str(path))

        snapshot = _extract_compact_snapshot(rows)
        self.assertEqual(snapshot[0]["model_name"], "Consensus Leader")
        self.assertEqual(snapshot[0]["llmdex_score"], 100.0)
        self.assertEqual(snapshot[0]["score_status"], "consensus")

    def test_query_match_outside_top_models_is_included_in_context(self):
        rows = [
            {
                "canonical_name": f"Model {index}",
                "provider": "Example",
                "performance_rank": index,
                "value_rank": index,
                "efficiency_rank": index,
            }
            for index in range(1, 80)
        ]
        rows[-1]["canonical_name"] = "Special Comparison Model"
        rows[-1]["aliases"] = ["special-model"]

        snapshot = _extract_compact_snapshot(
            rows,
            user_query="Compare special-model with the performance leader",
        )

        names = {row["model_name"] for row in snapshot}
        self.assertIn("Special Comparison Model", names)
        self.assertIn("Model 1", names)
        self.assertLessEqual(len(snapshot), 50)

    def test_capability_contract_falls_back_when_live_columns_are_insufficient(self):
        from pipeline.multisource import _capability_contract

        health = {}
        contract = _capability_contract("coding", [], "2026-10-23T00:00:00Z", health)
        self.assertGreaterEqual(len(contract.get("benchmark_columns") or []), 10)
        self.assertTrue(contract.get("rows"))
        self.assertTrue(
            any("preserving last-known-good" in w for w in health.get("warnings", []))
        )


class CloudflarePagesContractTests(unittest.TestCase):
    def test_published_static_assets_stay_under_cloudflare_pages_limit(self):
        root = Path(__file__).resolve().parents[1]
        max_bytes = 25 * 1024 * 1024
        self.assertFalse(
            (root / "data" / "history" / "family_snapshots.json").exists(),
            "Redundant family_snapshots.json exceeds Cloudflare Pages 25 MiB limit and must not be generated",
        )
        multisource_src = (root / "pipeline" / "multisource.py").read_text(encoding="utf-8")
        self.assertNotIn("family_snapshots.json", multisource_src)
        ignored_dirs = {"raw", "archive", "pipeline_reports", "sentiment_cache"}
        for root_dir in (root / "website", root / "data"):
            for file_path in root_dir.rglob("*"):
                if not file_path.is_file() or any(part in ignored_dirs for part in file_path.parts):
                    continue
                self.assertLess(
                    file_path.stat().st_size,
                    max_bytes,
                    f"{file_path.relative_to(root)} exceeds Cloudflare Pages 25 MiB limit",
                )


if __name__ == "__main__":
    unittest.main()
