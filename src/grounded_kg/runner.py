"""Command-line entry points for fetching, indexing, and processing abstracts."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import zip_longest
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any
from xml.etree.ElementTree import ParseError

from . import __version__, db
from .adapters import AdapterRequestError, BioRxivAdapter, CanonicalSourceItem, PubMedAdapter, load_fixture_items
from .embed import NullEmbedder, OllamaEmbedder, OpenAICompatibleEmbedder, hybrid_match_concepts
from .judge import (
    DeterministicFixtureJudge,
    HeuristicExtractiveJudge,
    OpenAICompatibleJudge,
    SubprocessCLIBackend,
    audit_grounding,
    distill_and_route,
    export_raw_claim_findings,
)
from .vault import apply_decisions_to_vault, index_existing_vault, rebuild_indexes

SOURCE_KINDS = ("pubmed", "biorxiv", "medrxiv")
RUN_COUNTERS = (
    "sources_processed",
    "concepts_merged",
    "concepts_created",
    "skipped_redundant",
    "quarantined",
    "needs_review",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sources(value: str) -> tuple[str, ...]:
    kinds = tuple(dict.fromkeys(part.strip().lower() for part in value.split(",")))
    if any(kind not in SOURCE_KINDS for kind in kinds):
        raise argparse.ArgumentTypeError("choose from pubmed, biorxiv, and medrxiv")
    return kinds


def _nonnegative(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a non-negative integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def _source_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sources", type=_sources, default=("pubmed", "biorxiv"),
                        help="comma-separated live sources (default: pubmed,biorxiv)")
    parser.add_argument("--max-items", type=_nonnegative, default=20,
                        help="maximum number of new or retryable sources (default: 20)")


def _vault_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--vault-dir", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, required=True)


def _embedding_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--embedder", choices=("null", "ollama", "http"), default="null")
    parser.add_argument("--embedding-url", help="base URL for the selected embedding service")
    parser.add_argument("--embedding-model")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="grounded-kg", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="save live abstracts as a replayable JSON fixture")
    fetch.add_argument("--query", required=True)
    fetch.add_argument("--out", type=Path, required=True)
    _source_options(fetch)

    index = commands.add_parser("index-vault", help="index concept notes in SQLite")
    _vault_options(index)
    _embedding_options(index)

    preview = commands.add_parser("preview-queue", help="list new or retryable abstract sources")
    preview.add_argument("--db-path", type=Path, required=True)
    preview_input = preview.add_mutually_exclusive_group(required=True)
    preview_input.add_argument("--fixture", type=Path)
    preview_input.add_argument("--live-query", dest="query")
    _source_options(preview)

    rebuild = commands.add_parser("rebuild-indexes", help="regenerate Markdown indexes")
    _vault_options(rebuild)

    run = commands.add_parser("run", help="process abstracts and update a vault")
    _vault_options(run)
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fixture", type=Path)
    inputs.add_argument("--query")
    _source_options(run)
    run.add_argument("--judge", choices=("fixture", "heuristic", "cli", "http"),
                     help="default: fixture if decisions are bundled, otherwise heuristic")
    run.add_argument("--judge-command", help="command and arguments for the CLI judge")
    run.add_argument("--judge-url", help="base URL for OpenAI-compatible chat completions")
    run.add_argument("--judge-model")
    run.add_argument("--export-claims", type=Path)
    _embedding_options(run)
    return parser


def _source_key(item):
    return item.source_uid, item.source_version


def _queue_window(items, max_items, done):
    """Keep the distinct versions encountered while filling the pending-source limit."""
    selected = []
    seen = set()
    pending = 0
    for item in items:
        if pending == max_items:
            break
        key = _source_key(item)
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        pending += key not in done
    return selected, pending


def _live_items(query: str, sources: tuple[str, ...], max_items: int, done=frozenset()) -> list[CanonicalSourceItem]:
    if not query.strip():
        raise ValueError("query must contain text")
    if max_items == 0:
        return []
    adapters = [PubMedAdapter() if source == "pubmed" else BioRxivAdapter(server=source)
                for source in sources]
    fetch_limit = max_items
    batches = [adapter.fetch(query, max_items=fetch_limit) for adapter in adapters]
    while True:
        interleaved = (item for group in zip_longest(*batches) for item in group if item is not None)
        selected, pending = _queue_window(interleaved, max_items, done)
        if pending == max_items or all(len(batch) < fetch_limit for batch in batches):
            return selected
        larger_limit = fetch_limit * 2
        batches = [adapter.fetch(query, max_items=larger_limit) if len(batch) >= fetch_limit else batch
                   for adapter, batch in zip(adapters, batches, strict=True)]
        fetch_limit = larger_limit


def _load_queue(args: argparse.Namespace, done) -> tuple[list[CanonicalSourceItem], dict]:
    if args.fixture is not None:
        items, decisions = load_fixture_items(args.fixture)
        return _queue_window(items, args.max_items, done)[0], decisions
    return _live_items(args.query, args.sources, args.max_items, done), {}


def _build_judge(args: argparse.Namespace, fixture_decisions: dict) -> tuple[str, Any]:
    backend = args.judge or ("fixture" if fixture_decisions else "heuristic")
    if backend == "fixture":
        if args.fixture is None:
            raise ValueError("--judge fixture requires --fixture")
        return backend, DeterministicFixtureJudge(fixture_decisions)
    if backend == "cli":
        if not args.judge_command:
            raise ValueError("--judge cli requires --judge-command")
        return backend, SubprocessCLIBackend(shlex.split(args.judge_command))
    if backend == "http":
        if not (args.judge_url and args.judge_model):
            raise ValueError("--judge http requires --judge-url and --judge-model")
        return backend, OpenAICompatibleJudge(
            args.judge_url, args.judge_model, api_key=os.environ.get("GROUNDED_KG_JUDGE_API_KEY"),
        )
    return backend, HeuristicExtractiveJudge()


def _build_embedder(args: argparse.Namespace):
    if args.embedder == "ollama":
        return OllamaEmbedder(
            model=args.embedding_model or "nomic-embed-text",
            base_url=args.embedding_url or "http://127.0.0.1:11434",
        )
    if args.embedder == "http":
        if not (args.embedding_url and args.embedding_model):
            raise ValueError("--embedder http requires --embedding-url and --embedding-model")
        return OpenAICompatibleEmbedder(
            args.embedding_url, args.embedding_model,
            api_key=os.environ.get("GROUNDED_KG_EMBEDDING_API_KEY"),
        )
    return NullEmbedder()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _write_json(path: Path, value: Any) -> None:
    contents = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            output.write(contents)
            output.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _claim_source(conn, item):
    conn.execute(
        """
        INSERT INTO sources (
            source_uid, source_kind, source_version, license, title, journal_or_server,
            authors_json, published_at, url, status, processed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'in_progress', ?)
        ON CONFLICT(source_uid, source_version) DO UPDATE SET
            source_kind = excluded.source_kind,
            license = excluded.license, title = excluded.title,
            journal_or_server = excluded.journal_or_server, authors_json = excluded.authors_json,
            published_at = excluded.published_at, url = excluded.url, status = excluded.status,
            decisions_json = '[]', error_detail = '',
            processed_at = excluded.processed_at
        """,
        (item.source_uid, item.source_kind, item.source_version, item.license, item.title,
         item.journal_or_server, _json_text(item.authors), item.published_at, item.url,
         _timestamp()),
    )


def _source_record(conn, key):
    return conn.execute(
        "SELECT * FROM sources WHERE source_uid = ? AND source_version = ?", key,
    ).fetchone()


def _save_source_result(conn, key, status, decisions=(), *, error_detail=""):
    conn.execute(
        """UPDATE sources SET status = ?, decisions_json = ?, error_detail = ?, processed_at = ?
           WHERE source_uid = ? AND source_version = ?""",
        (status, _json_text(decisions), error_detail, _timestamp(), *key),
    )


def _source_error(exc, judge_name):
    if isinstance(exc, subprocess.CalledProcessError):
        return f"{judge_name} judge exited with status {exc.returncode}"
    if isinstance(exc, subprocess.TimeoutExpired):
        return f"{judge_name} judge timed out after {exc.timeout} seconds"
    return f"{type(exc).__name__}: {exc}"


def _process_source(vault_dir, conn, item, judge, embed_fn, *, judge_name):
    key = _source_key(item)
    # Hold the claim in the write transaction so process death releases it. Commit
    # the audited decisions before any Markdown writes, which can survive rollback.
    with db.write_transaction(conn):
        row = _source_record(conn, key)
        if row is not None and row["status"] in (*db.TERMINAL_SOURCE_STATUSES, "in_progress"):
            return None, ""
        if row is None or row["status"] != "audited":
            _claim_source(conn, item)
            if not item.corpus_text.strip():
                _save_source_result(conn, key, "skipped_empty")
                return {}, ""
            try:
                query = "\n".join((item.title, item.summary_text or item.corpus_text))
                candidates = hybrid_match_concepts(conn, query, embed_fn=embed_fn)
                routed = distill_and_route(item, candidates, judge=judge)
                audited = audit_grounding(item, routed)
            except Exception as exc:
                error = _source_error(exc, judge_name)
                _save_source_result(conn, key, "error", error_detail=error)
                return {}, error
            _save_source_result(conn, key, "audited" if audited else "skipped_screen", audited)
            if not audited:
                return {}, ""

    with db.write_transaction(conn):
        row = _source_record(conn, key)
        if row["status"] != "audited":
            return None, ""
        audited = json.loads(row["decisions_json"])
        outcomes = []
        try:
            with db.write_transaction(conn):
                stats = apply_decisions_to_vault(
                    vault_dir, conn, SimpleNamespace(**dict(row)), audited,
                    embed_fn=embed_fn, outcomes=outcomes,
                )
                decisions = [dict(decision, **outcome) for decision, outcome in zip(audited, outcomes, strict=True)]
                _save_source_result(conn, key, "ok", decisions)
        except Exception as exc:
            error = _source_error(exc, judge_name)
            _save_source_result(conn, key, "audited", audited, error_detail=error)
            return {}, error
    return stats, ""


def _finish_run(conn, run_id, summary) -> None:
    conn.execute(
        """
        UPDATE runs SET finished_at = ?, status = ?, notes = ?, sources_processed = ?,
            concepts_merged = ?, concepts_created = ?, skipped_redundant = ?,
            quarantined = ?, needs_review = ? WHERE id = ?
        """,
        (
            summary["finished_at"], summary["status"], summary["notes"],
            *(summary[key] for key in RUN_COUNTERS), run_id,
        ),
    )


def _claim_findings(conn, items):
    findings = []
    for key in dict.fromkeys(map(_source_key, items)):
        row = _source_record(conn, key)
        if row is None or row["status"] != "ok":
            continue
        decisions = json.loads(row["decisions_json"])
        for decision in decisions:
            if decision.get("audit_status") != "verified" or "vault_outcome" in decision:
                continue
            # Older decisions have a grounding verdict but no application result.
            concept_id = decision.get("target_concept_id") or decision.get("concept_id")
            if concept_id and db.contribution_exists(
                conn, concept_id, key[0], decision.get("claim_summary"), source_version=key[1],
            ):
                decision.update(vault_outcome="applied", vault_reason="contribution_receipt")
            else:
                decision.update(vault_outcome="needs_review", vault_reason="application_outcome_unrecorded")
        findings.extend(export_raw_claim_findings(dict(row), decisions))
    return findings


def _run(args: argparse.Namespace, conn: sqlite3.Connection) -> dict[str, Any]:
    processed = db.load_processed_source_keys(conn)
    items, fixture_decisions = _load_queue(args, processed)
    judge_name, judge = _build_judge(args, fixture_decisions)
    embedder = _build_embedder(args)
    embed_fn = None if isinstance(embedder, NullEmbedder) else embedder.embed
    mode = "fixture" if args.fixture is not None else "live"
    started_at = _timestamp()
    run_id = conn.execute(
        "INSERT INTO runs (mode, started_at, status) VALUES (?, ?, 'running')",
        (mode, started_at),
    ).lastrowid
    summary = dict.fromkeys(RUN_COUNTERS, 0)
    summary.update(run_id=run_id, mode=mode, judge=judge_name, started_at=started_at,
                   sources_already_processed=0, errors=0, status="ok", notes="")
    try:
        index_existing_vault(args.vault_dir, conn, embed_fn=embed_fn)
        for item in items:
            if _source_key(item) in processed:
                summary["sources_already_processed"] += 1
                continue
            stats, error = _process_source(args.vault_dir, conn, item, judge, embed_fn, judge_name=judge_name)
            if stats is None:
                summary["sources_already_processed"] += 1
                continue
            summary["sources_processed"] += 1
            if error:
                summary["errors"] += 1
                print(f"{item.source_uid}: {error}", file=sys.stderr)
                continue
            for key in RUN_COUNTERS[1:]:
                summary[key] += stats.get(key, 0)

        if summary["errors"]:
            summary.update(status="partial_error", notes=f"{summary['errors']} sources can be retried")
        summary["finished_at"] = _timestamp()
        rebuild_indexes(args.vault_dir, conn, run_summary=summary)
        if args.export_claims is not None:
            _write_json(args.export_claims, _claim_findings(conn, items))
    except BaseException:
        summary.update(status="error", finished_at=_timestamp(), notes="Run did not complete")
        raise
    finally:
        _finish_run(conn, run_id, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "run" and args.export_claims is not None:
        inputs = [path.resolve() for path in (args.db_path, args.fixture) if path is not None]
        if args.export_claims.resolve() in inputs:
            parser.error("--export-claims must differ from --db-path and --fixture")

    try:
        if args.command == "fetch":
            items = _live_items(args.query, args.sources, args.max_items)
            _write_json(args.out, {"items": [asdict(item) for item in items]})
            result = {"items_fetched": len(items), "out": str(args.out)}
        else:
            with closing(db.connect(args.db_path)) as conn:
                if args.command == "index-vault":
                    embedder = _build_embedder(args)
                    embed_fn = None if isinstance(embedder, NullEmbedder) else embedder.embed
                    result = index_existing_vault(args.vault_dir, conn, embed_fn=embed_fn)
                elif args.command == "preview-queue":
                    done = db.load_processed_source_keys(conn)
                    items, _ = _load_queue(args, done)
                    queued = [item for item in items if _source_key(item) not in done]
                    result = {"queued": len(queued), "items": [
                        {"source_uid": item.source_uid, "source_version": item.source_version,
                         "title": item.title, "url": item.url}
                        for item in queued
                    ]}
                elif args.command == "rebuild-indexes":
                    result = rebuild_indexes(args.vault_dir, conn)
                else:
                    result = _run(args, conn)
    except (AdapterRequestError, OSError, ValueError, sqlite3.Error, ParseError) as exc:
        print(f"grounded-kg: {exc}", file=sys.stderr)
        return 1
    print(_json_text(result))
    return int(result.get("errors", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
