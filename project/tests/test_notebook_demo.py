"""Small synthetic audits for notebook replay and the fresh-clone fallback."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import file_hash
from experiments import rows_for, split_manifest
from notebook_demo import _aligned_archive, reproduce_holdout
from ranking import NDCG, subset, write_json
from test_ranking import toy_bundle


def archive_values(target, order=None):
    order = np.arange(len(target.labels)) if order is None else order
    return dict(query_ids=target.query_ids[order], doc_ids=target.doc_ids[order],
                labels=target.labels[order], baseline=target.X[order, 0],
                lexical=target.X[order, 1], selected=target.X[order, 2])


class ArchiveAlignmentTests(unittest.TestCase):
    def test_alignment_uses_pair_identity_not_file_row_order(self):
        target = subset(toy_bundle(), np.arange(12))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.npz"
            np.savez(path, **archive_values(target, np.arange(12)[::-1]))
            result = _aligned_archive(path, target)
            np.testing.assert_array_equal(result["bm25f"], target.X[:, 0])
            np.testing.assert_array_equal(result["ltr"], target.X[:, 1])
            np.testing.assert_array_equal(result["final"], target.X[:, 2])

    def test_bad_pair_labels_shapes_and_nonfinite_scores_are_rejected(self):
        target = subset(toy_bundle(), np.arange(12))
        cases = {
            "duplicate pair": ("pairs differ", lambda a: a["doc_ids"].__setitem__(1, a["doc_ids"][0])),
            "unknown pair": ("pairs differ", lambda a: a["query_ids"].__setitem__(0, "unknown")),
            "changed label": ("labels differ", lambda a: a["labels"].__setitem__(0, 3)),
            "matrix score": ("shapes differ", lambda a: a.update(selected=a["selected"][:, None])),
            "nan score": ("nonfinite", lambda a: a["selected"].__setitem__(0, np.nan)),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.npz"
            for name, (message, mutate) in cases.items():
                with self.subTest(name=name):
                    arrays = archive_values(target)
                    mutate(arrays)
                    np.savez(path, **arrays)
                    with self.assertRaisesRegex(ValueError, message):
                        _aligned_archive(path, target)


class NotebookHoldoutTests(unittest.TestCase):
    def fixture(self, directory, *, include_archive):
        root = Path(directory)
        output = root / "reports/notebook"
        output.mkdir(parents=True)
        bundle = toy_bundle()
        split = split_manifest(bundle)
        rows = rows_for(bundle, split["query_ids"]["holdout"])
        target = subset(bundle, rows)
        archive = root / "holdout.npz"
        np.savez(archive, **archive_values(target, np.arange(len(rows))[::-1]))
        metric = NDCG(target.labels, target.query_ids, target.doc_ids)
        report = {}
        for column, stem in enumerate(("bm25f", "lexical", "selected")):
            scores = target.X[:, column]
            report[f"{stem}_ndcg"] = metric.mean(scores)
            report[f"per_query_{stem}"] = dict(zip(metric.query_ids, metric.per_query(scores)))
        report_path = root / "report.json"
        write_json(report_path, report)
        manifest = {"holdout_report": {"path": report_path.name, "sha256": file_hash(report_path)},
                    "holdout_predictions": {"path": archive.name, "sha256": file_hash(archive)}}
        write_json(root / "notebook_manifest.json", manifest)
        if not include_archive:
            archive.unlink()
        selection = {"seed": 42, "baseline": {"family": "column", "column": "bm25f_default"}}
        ctx = dict(root=root, output_dir=output, bundle=bundle, split=split,
                   data_dir=root / "data", cache_dir=root / "cache",
                   neural_model_dir=root / "neural", selection=selection,
                   runtime_selection=selection, force_recompute=False,
                   fusion={"config": {"neural_weight": .75, "top_k": 0, "entropy_threshold": 0.},
                           "neural": {"max_length": 256, "window_words": 110,
                                      "stride": 55, "title_words": 40}})
        return ctx, target, rows

    def test_verified_frozen_archive_does_not_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx, target, _ = self.fixture(directory, include_archive=True)
            with patch("notebook_demo.fit_predict_selection") as fit:
                result = reproduce_holdout(ctx)
            fit.assert_not_called()
            self.assertIn("verified frozen", result["source"])
            np.testing.assert_array_equal(result["final"], target.X[:, 2])

    def test_corrupted_frozen_archive_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx, _, _ = self.fixture(directory, include_archive=True)
            with (ctx["root"] / "holdout.npz").open("ab") as stream:
                stream.write(b"tamper")
            with patch("notebook_demo.fit_predict_selection") as fit:
                with self.assertRaisesRegex(ValueError, "archive changed"):
                    reproduce_holdout(ctx)
            fit.assert_not_called()

    def test_verified_archive_must_agree_with_per_query_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx, target, _ = self.fixture(directory, include_archive=True)
            path = ctx["root"] / "report.json"
            report = json.loads(path.read_text())
            report["per_query_selected"][str(target.query_ids[0])] += .1
            write_json(path, report)
            manifest_path = ctx["root"] / "notebook_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["holdout_report"]["sha256"] = file_hash(path)
            write_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "per-query audit differs"):
                reproduce_holdout(ctx)

    def test_fresh_clone_refits_only_fit_tune_then_reuses_verified_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx, target, holdout_rows = self.fixture(directory, include_archive=False)
            bundle = ctx["bundle"]
            expected_fit = set(ctx["split"]["query_ids"]["fit"] + ctx["split"]["query_ids"]["tune"])

            def fake_fit(train, validation_target, selection, threads):
                self.assertEqual(set(train.query_ids), expected_fit)
                self.assertFalse(set(train.query_ids) & set(validation_target.query_ids))
                np.testing.assert_array_equal(validation_target.query_ids, target.query_ids)
                self.assertIs(selection, ctx["runtime_selection"])
                return validation_target.X[:, 1].copy(), []

            def fake_score(pairs, database, model_dir, output_file, selected_rows, **kwargs):
                np.testing.assert_array_equal(selected_rows, holdout_rows)
                scores = np.full(len(bundle.labels), np.nan)
                available = np.zeros(len(scores), dtype=bool)
                scores[selected_rows] = bundle.X[selected_rows, 2]
                available[selected_rows] = True
                return scores, available, {}

            with patch("notebook_demo.fit_predict_selection", side_effect=fake_fit) as fit, \
                    patch("notebook_demo.load_pairs", return_value=bundle), \
                    patch("neural.download_model"), patch("neural.score_pairs", side_effect=fake_score) as infer:
                fresh = reproduce_holdout(ctx)
                self.assertIn("fixed CatBoost refit", fresh["source"])
                cached = reproduce_holdout(ctx)
                self.assertIn("verified notebook prediction cache", cached["source"])
                np.testing.assert_array_equal(fresh["final"], cached["final"])
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(infer.call_count, 1)
                ctx["force_recompute"] = True
                reproduce_holdout(ctx)
                self.assertEqual(fit.call_count, 2)
                self.assertEqual(infer.call_count, 2)


if __name__ == "__main__":
    unittest.main()
