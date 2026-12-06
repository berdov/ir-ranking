"""Reproduction helpers for defense.ipynb; model selection stays frozen.

No labels or prediction arrays are bundled with the notebook. A local verified
audit archive speeds up the demonstration; without it we refit on fit+tune and
infer holdout using the same fixed configuration. Public Kaggle labels are not
available here, so only Kaggle itself can evaluate the regenerated test CSV.
"""
from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

from data import FILE_NAMES, file_hash, load_pairs
from experiments import dataset_hash, fit_predict_selection, rows_for, split_manifest
from features import build_features
from fusion import fuse_scores, required_rows
from portability import adapt_selection_for_runtime
from ranking import NDCG, json_hash, predict_component, subset, write_json


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_context(root, data_dir, neural_model_dir, *, force_recompute=False):
    root, data_dir, neural_model_dir = map(Path, (root, data_dir, neural_model_dir))
    missing = [name for name in FILE_NAMES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing competition files in {data_dir}: {missing}. "
            "Extract Download All from Kaggle and set IR_PROJECT_DATA.")
    selection, fusion = _read(root / "best_config.json"), _read(root / "fusion_config.json")
    freeze = _read(root / "reports/official/fusion-freeze.json")
    for name, digest in freeze["implementation_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Frozen implementation changed: {name}")
    if json_hash(selection) != freeze["lexical_selection_sha256"]:
        raise ValueError("Frozen lexical configuration changed")
    if json_hash(fusion) != freeze["fusion_config_sha256"]:
        raise ValueError("Frozen fusion configuration changed")
    bundle = build_features(data_dir, root / "cache")
    runtime_selection, provenance = adapt_selection_for_runtime(
        bundle, selection, data_dir, root / "portability_manifest.json")
    output_dir = root / "reports/notebook"
    output_dir.mkdir(parents=True, exist_ok=True)
    return dict(root=root, data_dir=data_dir, cache_dir=root / "cache",
                neural_model_dir=neural_model_dir, output_dir=output_dir,
                bundle=bundle, split=split_manifest(bundle, selection["seed"]),
                selection=selection, runtime_selection=runtime_selection,
                fusion=fusion, provenance=provenance,
                force_recompute=bool(force_recompute))


def reproduce_submission(ctx):
    from solution import run

    root, out = ctx["root"], ctx["output_dir"]
    path = out / "submission.csv"
    report = run(Namespace(
        data_dir=ctx["data_dir"], cache_dir=ctx["cache_dir"],
        model_dir=root / "models/final", neural_model_dir=ctx["neural_model_dir"],
        selection_file=root / "best_config.json", fusion_file=root / "fusion_config.json",
        portability_file=root / "portability_manifest.json", submission_file=path,
        report_file=out / "submission-reproduction.json", device="cpu",
        batch_size=16, threads=4, offline=False, lexical_only=False))
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ObjectId", "Score"]:
            raise ValueError("Incorrect submission header")
        records = list(reader)
    ids = [row["ObjectId"] for row in records]
    with (ctx["data_dir"] / "objects.csv").open(newline="", encoding="utf-8") as stream:
        expected = [row["ObjectId"] for row in csv.DictReader(stream)]
    with (ctx["data_dir"] / "sample_submission.csv").open(newline="", encoding="utf-8") as stream:
        sample_ids = [row["ObjectId"] for row in csv.DictReader(stream)]
    scores = np.asarray([float(row["Score"]) for row in records])
    if ids != expected or len(set(ids)) != len(ids) or set(ids) != set(sample_ids):
        raise ValueError("Submission IDs differ from competition files")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite submission scores")
    digest = file_hash(path)
    kaggle = _read(root / "reports/official/kaggle-result.json")
    return dict(path=str(path), rows=len(ids), sha256=digest,
                matches_kaggle_submission=digest == kaggle["local_submission_sha256"],
                seconds=report["elapsed_seconds"], reproduction_report=report)


def _aligned_archive(path, target):
    """Align by pair identity, never by an assumed archive row order."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in
                  ("query_ids", "doc_ids", "labels", "baseline", "lexical", "selected")}
    count = len(arrays["labels"])
    if any(value.shape != (count,) for value in arrays.values()):
        raise ValueError("Holdout archive shapes differ")
    keys = list(zip(arrays["query_ids"].astype(str), arrays["doc_ids"].astype(str), strict=True))
    wanted = list(zip(target.query_ids.astype(str), target.doc_ids.astype(str), strict=True))
    if len(set(keys)) != len(keys) or len(set(wanted)) != len(wanted) or set(keys) != set(wanted):
        raise ValueError("Holdout archive pairs differ")
    lookup = {key: i for i, key in enumerate(keys)}
    order = np.asarray([lookup[key] for key in wanted])
    if not np.array_equal(arrays["labels"][order], target.labels):
        raise ValueError("Holdout archive labels differ")
    result = {name: arrays[key][order] for name, key in
              (("bm25f", "baseline"), ("ltr", "lexical"), ("final", "selected"))}
    if any(not np.isfinite(values).all() for values in result.values()):
        raise ValueError("Holdout archive contains nonfinite scores")
    return dict(query_ids=target.query_ids, doc_ids=target.doc_ids,
                labels=target.labels, **result)


def reproduce_holdout(ctx):
    """Return actual per-document predictions, not precomputed scalar metrics."""
    root, bundle = ctx["root"], ctx["bundle"]
    rows = rows_for(bundle, ctx["split"]["query_ids"]["holdout"])
    target = subset(bundle, rows)
    manifest = _read(root / "notebook_manifest.json")
    report_path = root / manifest["holdout_report"]["path"]
    if file_hash(report_path) != manifest["holdout_report"]["sha256"]:
        raise ValueError("Recorded holdout reference changed")
    report = _read(report_path)
    expected = {"bm25f": report["bm25f_ndcg"], "ltr": report["lexical_ndcg"],
                "final": report["selected_ndcg"]}
    official = root / manifest["holdout_predictions"]["path"]
    if official.exists() and not ctx["force_recompute"]:
        if file_hash(official) != manifest["holdout_predictions"]["sha256"]:
            raise ValueError("Frozen holdout prediction archive changed")
        result = _aligned_archive(official, target)
        metric = NDCG(target.labels, target.query_ids, target.doc_ids)
        for name, report_key in (("bm25f", "per_query_bm25f"),
                                 ("ltr", "per_query_lexical"), ("final", "per_query_selected")):
            reference = [report[report_key][qid] for qid in metric.query_ids]
            if not np.allclose(metric.per_query(result[name]), reference, rtol=0, atol=1e-12):
                raise ValueError(f"Frozen per-query audit differs: {name}")
        return dict(result, source="verified frozen holdout predictions; metric recalculated",
                    expected_metrics=expected)

    # This identity also binds cached notebook predictions to fit/tune features,
    # immutable code and configs (verified by load_context), and holdout inputs.
    identity = {"selection": json_hash(ctx["runtime_selection"]),
                "fusion": json_hash(ctx["fusion"]), "holdout": dataset_hash(target),
                "helper": file_hash(Path(__file__))}
    path, info_path = ctx["output_dir"] / "holdout-predictions.npz", ctx["output_dir"] / "holdout-cache.json"
    if path.exists() and info_path.exists() and not ctx["force_recompute"]:
        saved = _read(info_path)
        if saved.get("identity") == identity and saved.get("sha256") == file_hash(path):
            return dict(_aligned_archive(path, target), source="verified notebook prediction cache",
                        expected_metrics=expected)

    train_rows = rows_for(bundle, ctx["split"]["query_ids"]["fit"] + ctx["split"]["query_ids"]["tune"])
    print("Refitting frozen CatBoost on fit+tune; holdout is evaluation-only.", flush=True)
    lexical, _ = fit_predict_selection(subset(bundle, train_rows), target,
                                      ctx["runtime_selection"], threads=4)
    baseline = predict_component(None, target, ctx["selection"]["baseline"])
    needed = required_rows(target.query_ids, target.doc_ids, lexical, ctx["fusion"]["config"])
    from neural import MODEL_FILES, download_model, score_pairs
    if any(not (ctx["neural_model_dir"] / name).is_file() for name in MODEL_FILES):
        download_model(ctx["neural_model_dir"])
    pairs = load_pairs(ctx["data_dir"])
    for name in ("query_ids", "doc_ids", "labels", "object_ids"):
        if not np.array_equal(getattr(pairs, name), getattr(bundle, name)):
            raise ValueError(f"Feature and neural rows differ: {name}")
    settings = {key: ctx["fusion"]["neural"][key] for key in
                ("max_length", "window_words", "stride", "title_words")}
    neural, available, _ = score_pairs(
        pairs, ctx["cache_dir"] / "documents.sqlite", ctx["neural_model_dir"],
        ctx["cache_dir"] / f"neural-cpu-b16-{json_hash(settings)[:10]}.npz",
        rows[needed], device="cpu", batch_size=16, threads=4, **settings)
    final = fuse_scores(target.query_ids, target.doc_ids, lexical,
                        neural[rows], available[rows], ctx["fusion"]["config"])
    np.savez_compressed(path, query_ids=target.query_ids, doc_ids=target.doc_ids,
                        labels=target.labels, baseline=baseline, lexical=lexical, selected=final)
    write_json(info_path, {"identity": identity, "sha256": file_hash(path),
                          "policy": "fixed fit+tune refit; no holdout tuning"})
    return dict(_aligned_archive(path, target), source="fixed CatBoost refit + CPU neural inference (valid neural cache reused)",
                expected_metrics=expected)
