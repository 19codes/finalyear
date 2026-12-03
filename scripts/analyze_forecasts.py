"""Execute the pre-registered D-026/D-027 forecast analysis protocol on MLflow runs."""

from __future__ import annotations

import argparse
import hashlib
import math
import platform
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from numpy.typing import NDArray

from driftcl.analysis.gate import (
    GateError,
    TierSummary,
    compare_to_logged,
    load_stream_context,
    logged_tier_summary,
    score_forecasts_like_logger,
)
from driftcl.analysis.panel import (
    SeriesInfo,
    SeriesKey,
    assert_same_valid_pattern,
    average_abs_errors,
    build_abs_error_matrix,
    build_series_info,
)
from driftcl.analysis.report import (
    ALL_TIERS,
    BLOCK_LENGTHS,
    DEFAULT_CALENDAR_YEARS,
    DEFAULT_EXPECTED_RUNS,
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    EXPECTED_EVAL_TICKS,
    EXPECTED_META_SHA256,
    EXPECTED_SERIES_SHA256,
    GATE_RTOL,
    MODEL_ORDER,
    ExpectedRunsSpec,
    ForecastAnalysisResult,
    GateCheckRow,
    ProvenanceMetadata,
    RunRecord,
    SeedIdentityRow,
    analyze_and_render,
    evaluate_seed_average_identity,
)
from driftcl.config import load_config
from driftcl.evaluation.harness import StreamForecastResult, score_forecast_result
from driftcl.evaluation.mlflow_logger import reconstruct_forecasts_df_from_parquet


@dataclass(frozen=True)
class AnalysisRunOutcome:
    """Result container returned by run_analysis."""

    gate_rows: tuple[GateCheckRow, ...]
    seed_identity_rows: tuple[SeedIdentityRow, ...]
    analysis_result: ForecastAnalysisResult | None
    markdown: str | None


def _compute_file_sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def _get_git_info(repo_dir: Path) -> tuple[str, bool]:
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        return sha_proc.stdout.strip(), len(status_proc.stdout.strip()) == 0
    except Exception:
        return "unknown", False


def _discover_and_validate_runs(
    client: MlflowClient,
    experiment_name: str,
    expected_runs: ExpectedRunsSpec,
) -> list[tuple[str, int, Any]]:
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise GateError(f"Experiment '{experiment_name}' does not exist")

    raw_runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.phase = 'evaluation'",
        max_results=5000,
    )
    finished = [r for r in raw_runs if getattr(r.info, "status", None) == "FINISHED"]

    by_model: dict[str, list[tuple[int, Any]]] = defaultdict(list)
    for r in finished:
        model = r.data.tags.get("model") or r.data.params.get("model_name")
        if not model:
            raise GateError(f"Run '{r.info.run_id}' missing model tag/param")
        seed_raw = r.data.params.get("seed")
        if seed_raw is None:
            raise GateError(f"Run '{r.info.run_id}' (model={model}) missing seed param")
        try:
            seed_int = int(seed_raw)
        except ValueError as exc:
            raise GateError(
                f"Run '{r.info.run_id}' (model={model}) has non-integer seed: {seed_raw!r}"
            ) from exc
        by_model[str(model)].append((seed_int, r))

    if set(by_model.keys()) != set(expected_runs.keys()):
        raise GateError(
            f"Model set mismatch: found {sorted(by_model.keys())}, "
            f"expected {sorted(expected_runs.keys())}"
        )

    ordered_runs: list[tuple[str, int, Any]] = []
    model_names = [m for m in MODEL_ORDER if m in expected_runs]
    for m in sorted(expected_runs.keys()):
        if m not in model_names:
            model_names.append(m)

    for model in model_names:
        spec = expected_runs[model]
        found = by_model[model]
        if spec is None:
            if len(found) != 1:
                raise GateError(f"Model '{model}' expected exactly 1 run, found {len(found)}")
        else:
            seeds = [s for s, _ in found]
            if len(seeds) != len(set(seeds)):
                raise GateError(f"Model '{model}' has duplicate seeds: {sorted(seeds)}")
            if set(seeds) != set(spec):
                raise GateError(
                    f"Model '{model}' seed mismatch: found {sorted(seeds)}, expected {sorted(spec)}"
                )
        for seed_val, run_obj in sorted(found, key=lambda x: (x[0], x[1].info.run_id)):
            ordered_runs.append((model, seed_val, run_obj))

    return ordered_runs


def _format_gate_tables(
    gate_rows: Sequence[GateCheckRow],
    seed_rows: Sequence[SeedIdentityRow],
) -> str:
    lines: list[str] = []
    lines.append("PER-RUN GATE TABLE:")
    lines.append("| Model | Seed | Run ID | Tier | Status |")
    lines.append("|---|---|---|---|---|")
    for g in gate_rows:
        status = "PASS" if g.passed else "FAIL"
        lines.append(f"| {g.model} | {g.seed} | {g.run_id} | {g.tier} | {status} |")

    if seed_rows:
        lines.append("")
        lines.append("SEED-AVERAGE IDENTITY TABLE:")
        lines.append("| Model | Tier | Metric | Recomputed | Logged Mean | Rel Diff | Status |")
        lines.append("|---|---|---|---|---|---|---|")
        for s in seed_rows:
            status = "PASS" if s.passed else "FAIL"
            rel_str = "N/A" if math.isnan(s.rel_diff) else f"{s.rel_diff:.2e}"
            lines.append(
                f"| {s.model} | {s.tier} | {s.metric} | {s.recomputed:.4f} | "
                f"{s.logged_mean:.4f} | {rel_str} | {status} |"
            )
    return "\n".join(lines)


def _check_series_info_equal(base: SeriesInfo, other: SeriesInfo, run_id: str) -> None:
    if base.series_ids != other.series_ids:
        raise GateError(f"Series IDs mismatch in run '{run_id}'")
    if base.tiers != other.tiers:
        raise GateError(f"Series tiers mismatch in run '{run_id}'")
    if not np.array_equal(base.mae_included, other.mae_included):
        raise GateError(f"mae_included flags mismatch in run '{run_id}'")
    if not np.array_equal(base.mase_included, other.mase_included):
        raise GateError(f"mase_included flags mismatch in run '{run_id}'")
    if not np.array_equal(base.scale, other.scale, equal_nan=True):
        raise GateError(f"MASE scale mismatch in run '{run_id}'")


def _extract_tick_years(forecasts_df: pd.DataFrame, ticks: Sequence[int]) -> NDArray[np.int32]:
    tick_year_map: dict[int, int] = {}
    for t_val, d_val in zip(forecasts_df["tick"], forecasts_df["date"], strict=True):
        t_int = int(t_val)
        y_int = int(pd.Timestamp(d_val).year)
        if t_int in tick_year_map and tick_year_map[t_int] != y_int:
            raise GateError(f"Inconsistent date year for tick {t_int}")
        tick_year_map[t_int] = y_int
    return np.array([tick_year_map[int(t)] for t in ticks], dtype=np.int32)


def run_analysis(
    *,
    config_path: Path = Path("configs/project.yaml"),
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "driftcl-evaluation",
    output_path: Path = Path("docs/results/forecast_analysis.md"),
    gate_only: bool = False,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    expected_runs: ExpectedRunsSpec = DEFAULT_EXPECTED_RUNS,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
    expected_eval_ticks: Sequence[int] = EXPECTED_EVAL_TICKS,
    years: Sequence[int] = DEFAULT_CALENDAR_YEARS,
    block_lengths: tuple[int, ...] = BLOCK_LENGTHS,
    command_line: str | None = None,
) -> AnalysisRunOutcome:
    """Execute gate verification and optional full D-026/D-027 report generation."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    cfg = load_config(config_path)
    processed_dir = cfg.paths.processed_dir
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"
    if not series_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Processed data files not found in {processed_dir}")

    actual_series_sha = _compute_file_sha256_upper(series_path)
    actual_meta_sha = _compute_file_sha256_upper(meta_path)
    if actual_series_sha != expected_series_sha256.upper():
        raise GateError(
            f"series.parquet SHA-256 mismatch: got {actual_series_sha}, "
            f"expected {expected_series_sha256.upper()}"
        )
    if actual_meta_sha != expected_meta_sha256.upper():
        raise GateError(
            f"series_meta.parquet SHA-256 mismatch: got {actual_meta_sha}, "
            f"expected {expected_meta_sha256.upper()}"
        )

    client = MlflowClient(tracking_uri=tracking_uri)
    discovered = _discover_and_validate_runs(client, experiment_name, expected_runs)

    context = load_stream_context(
        processed_dir=processed_dir,
        eval_config=cfg.evaluation,
        simulator_config=cfg.simulator,
        data_config=cfg.data,
    )
    series_ids: list[SeriesKey] = sorted(context.tiers.keys())
    expected_ticks_tuple = tuple(int(t) for t in expected_eval_ticks)

    run_records: list[RunRecord] = []
    gate_rows: list[GateCheckRow] = []
    gate_failures: list[str] = []

    runs_by_model: dict[str, list[RunRecord]] = defaultdict(list)
    run_matrices: dict[str, NDArray[np.float64]] = {}
    matrices_by_model: dict[str, list[NDArray[np.float64]]] = defaultdict(list)

    base_series_set: set[SeriesKey] | None = None
    base_series_info: SeriesInfo | None = None
    base_tick_years: NDArray[np.int32] | None = None

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for model, run_seed, run_obj in discovered:
            run_id = str(run_obj.info.run_id)
            run_dir = tmp_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            downloaded = Path(
                client.download_artifacts(run_id, "forecasts.parquet", dst_path=str(run_dir))
            )
            if not downloaded.is_file():
                raise GateError(f"Missing forecasts.parquet artifact for run '{run_id}'")

            recomputed = score_forecasts_like_logger(downloaded, context, cfg.evaluation)
            logged = logged_tier_summary(run_obj.data.metrics)

            # Check whole comparison + per-tier status
            try:
                compare_to_logged(recomputed, logged, rtol=GATE_RTOL)
            except GateError as exc:
                gate_failures.append(f"Run {run_id} ({model}, seed={run_seed}): {exc}")

            for tier in ALL_TIERS:
                if tier not in recomputed and tier not in logged:
                    continue
                rec_s = recomputed.get(
                    tier, TierSummary(float("nan"), float("nan"), None, None, None)
                )
                log_s = logged.get(tier, TierSummary(float("nan"), float("nan"), None, None, None))
                tier_ok = True
                if tier in recomputed and tier in logged:
                    try:
                        compare_to_logged({tier: rec_s}, {tier: log_s}, rtol=GATE_RTOL)
                    except GateError:
                        tier_ok = False
                else:
                    tier_ok = False
                gate_rows.append(
                    GateCheckRow(
                        model=model,
                        seed=run_seed,
                        run_id=run_id,
                        tier=tier,
                        passed=tier_ok,
                        recomputed_mae=rec_s.macro_mae,
                        logged_mae=log_s.macro_mae,
                        recomputed_mase=rec_s.macro_mase,
                        logged_mase=log_s.macro_mase,
                        recomputed_series_count=rec_s.series_count,
                        logged_series_count=log_s.series_count,
                    )
                )

            forecasts_df = pd.read_parquet(downloaded)
            run_ticks = tuple(sorted(int(t) for t in forecasts_df["tick"].unique()))
            if run_ticks != expected_ticks_tuple:
                raise GateError(
                    f"Evaluation ticks mismatch in run '{run_id}': "
                    f"len={len(run_ticks)} range=({run_ticks[0] if run_ticks else None}.."
                    f"{run_ticks[-1] if run_ticks else None}), "
                    f"expected len={len(expected_ticks_tuple)}"
                )

            run_series_set = {
                (str(c), str(w))
                for c, w in zip(forecasts_df["category"], forecasts_df["warehouse"], strict=True)
            }
            if base_series_set is None:
                base_series_set = run_series_set
            elif run_series_set != base_series_set:
                raise GateError(f"Series set mismatch in run '{run_id}'")

            tick_years = _extract_tick_years(forecasts_df, expected_ticks_tuple)
            if base_tick_years is None:
                base_tick_years = tick_years
            elif not np.array_equal(tick_years, base_tick_years):
                raise GateError(f"Tick calendar year mismatch in run '{run_id}'")

            mat = build_abs_error_matrix(forecasts_df, expected_ticks_tuple, series_ids)
            run_matrices[run_id] = mat
            matrices_by_model[model].append(mat)

            # Build official SeriesMetrics & verify identical inclusion/scales across all runs
            table_df = reconstruct_forecasts_df_from_parquet(downloaded)
            f_res = StreamForecastResult(
                model_name=model,
                eval_start_tick=cfg.evaluation.eval_start_tick,
                n_ticks=len(expected_ticks_tuple),
                forecasts=table_df,
                issued_forecasts=(),
                history_by_series=cast(dict[Any, Any], context.history_by_series),
                first_seen_tick=cast(dict[Any, int], context.first_seen_tick),
                canonical_hash="",
            )
            off_rep = score_forecast_result(
                forecast_result=f_res,
                series_meta_df=context.series_meta_df,
                eval_config=cfg.evaluation,
            )
            all_per_series = off_rep.by_tier["all"].unmasked_metrics.per_series
            s_info = build_series_info(
                all_per_series, series_ids, context.tiers, context.history_by_series
            )
            if base_series_info is None:
                base_series_info = s_info
            else:
                _check_series_info_equal(base_series_info, s_info, run_id)

            rec_obj = RunRecord(
                model=model,
                seed=run_seed,
                run_id=run_id,
                logged_summaries=logged,
                recomputed_summaries=recomputed,
            )
            run_records.append(rec_obj)
            runs_by_model[model].append(rec_obj)

    if base_series_info is None or base_tick_years is None:
        raise GateError("No runs processed")

    try:
        assert_same_valid_pattern(run_matrices)
    except ValueError as exc:
        raise GateError(f"Valid/NaN pattern mismatch across runs: {exc}") from exc

    seed_averaged_by_model: dict[str, NDArray[np.float64]] = {}
    for model, mats in matrices_by_model.items():
        if len(mats) == 1:
            seed_averaged_by_model[model] = mats[0]
        else:
            seed_averaged_by_model[model] = average_abs_errors(mats)

    seed_identity_rows = evaluate_seed_average_identity(
        seed_averaged_by_model,
        runs_by_model,
        base_series_info,
        tiers=ALL_TIERS,
        rtol=GATE_RTOL,
    )
    for sid_row in seed_identity_rows:
        if not sid_row.passed:
            gate_failures.append(
                f"Seed identity failed for {sid_row.model} [{sid_row.tier}] {sid_row.metric}: "
                f"recomputed={sid_row.recomputed}, logged_mean={sid_row.logged_mean}"
            )

    if gate_only:
        print(_format_gate_tables(gate_rows, seed_identity_rows))

    if gate_failures:
        raise GateError("Gate verification failed:\n  " + "\n  ".join(gate_failures))

    if gate_only:
        return AnalysisRunOutcome(
            gate_rows=tuple(gate_rows),
            seed_identity_rows=tuple(seed_identity_rows),
            analysis_result=None,
            markdown=None,
        )

    repo_root = config_path.resolve().parent.parent
    git_sha, git_clean = _get_git_info(repo_root)
    cmd_str = (
        command_line
        if command_line is not None
        else " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
    )
    provenance = ProvenanceMetadata(
        command_line=cmd_str,
        git_sha=git_sha,
        git_clean=git_clean,
        data_series_sha256=actual_series_sha,
        data_meta_sha256=actual_meta_sha,
        eval_config=cfg.evaluation,
        n_resamples=n_resamples,
        seed=seed,
        block_lengths=tuple(block_lengths),
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
        runs=tuple(run_records),
    )

    result, markdown = analyze_and_render(
        abs_err_by_model=seed_averaged_by_model,
        series_info=base_series_info,
        tick_years=base_tick_years,
        provenance=provenance,
        gate_rows=gate_rows,
        seed_identity_rows=seed_identity_rows,
        block_lengths=block_lengths,
        years=years,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrote_file = False
    try:
        output_path.write_text(markdown, encoding="utf-8", newline="\n")
        wrote_file = True
    except Exception:
        if wrote_file or output_path.exists():
            output_path.unlink(missing_ok=True)
        raise

    return AnalysisRunOutcome(
        gate_rows=tuple(gate_rows),
        seed_identity_rows=tuple(seed_identity_rows),
        analysis_result=result,
        markdown=markdown,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute D-026/D-027 forecast analysis protocol on MLflow evaluation runs."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", type=str, default="driftcl-evaluation")
    parser.add_argument("--output", type=Path, default=Path("docs/results/forecast_analysis.md"))
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    expected_runs: ExpectedRunsSpec = DEFAULT_EXPECTED_RUNS,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
    expected_eval_ticks: Sequence[int] = EXPECTED_EVAL_TICKS,
    years: Sequence[int] = DEFAULT_CALENDAR_YEARS,
) -> int:
    """CLI entrypoint for D-026/D-027 forecast analysis."""
    args = _parse_args(argv)
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    cmd_str = " ".join(["scripts/analyze_forecasts.py", *arg_list])
    try:
        run_analysis(
            config_path=args.config,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment,
            output_path=args.output,
            gate_only=args.gate_only,
            n_resamples=args.n_resamples,
            seed=args.seed,
            expected_runs=expected_runs,
            expected_series_sha256=expected_series_sha256,
            expected_meta_sha256=expected_meta_sha256,
            expected_eval_ticks=expected_eval_ticks,
            years=years,
            command_line=cmd_str,
        )
        return 0
    except (GateError, FileNotFoundError, ValueError) as exc:
        print(f"HARD STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
