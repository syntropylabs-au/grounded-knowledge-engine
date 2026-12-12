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
import sys
from tempfile import NamedTemporaryFile
from typing import Any
from xml.etree.ElementTree import ParseError

from . import __version__, db
from .adapters import BioRxivAdapter, CanonicalSourceItem, PubMedAdapter, load_fixture_items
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
                        help="maximum number of sources to load (default: 20)")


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


def _live_items(query: str, sources: tuple[str, ...], max_items: int) -> list[CanonicalSourceItem]:
    if not query.strip():
        raise ValueError("query must contain text")
    if max_items == 0:
        return []
    batches = []
    for source in sources:
        adapter = PubMedAdapter() if source == "pubmed" else BioRxivAdapter(server=source)
        batches.append(adapter.fetch(query, max_items=max_items))
    selected = []
    seen = set()
    for group in zip_longest(*batches):
        for item in group:
            if item is None or item.source_uid in seen:
                continue
            seen.add(item.source_uid)
            selected.append(item)
            if len(selected) == max_items:
                return selected
    return selected


def _load_queue(args: argparse.Namespace) -> tuple[list[CanonicalSourceItem], dict]:
    if args.fixture is not None:
        items, decisions = load_fixture_items(args.fixture)
        return items[:args.max_items], decisions
    return _live_items(args.query, args.sources, args.max_items), {}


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


def _save_source(
    conn: sqlite3.Connection,
    item: CanonicalSourceItem,
    status: str,
    decisions: list[dict[str, Any]],
    *,
    error_detail: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO sources (
            source_uid, source_kind, source_version, license, title, journal_or_server,
            authors_json, published_at, url, status, decisions_json, error_detail, processed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_uid) DO UPDATE SET
            source_kind = excluded.source_kind, source_version = excluded.source_version,
            license = excluded.license, title = excluded.title,
            journal_or_server = excluded.journal_or_server, authors_json = excluded.authors_json,
            published_at = excluded.published_at, url = excluded.url, status = excluded.status,
            decisions_json = excluded.decisions_json, error_detail = excluded.error_detail,
            processed_at = excluded.processed_at
        WHERE sources.status NOT IN ('ok', 'skipped_empty', 'skipped_screen')
        """,
        (item.source_uid, item.source_kind, item.source_version, item.license, item.title,
         item.journal_or_server, _json_text(item.authors), item.published_at, item.url,
         status, _json_text(decisions), error_detail, _timestamp()),
    )


def _process_source(vault_dir, conn, item, judge, embed_fn):
    if not item.corpus_text.strip():
        _save_source(conn, item, "skipped_empty", [])
        return {}
    # Register provenance before any contribution can reference this source.
    _save_source(conn, item, "error", [], error_detail="Processing incomplete")
    query = "\n".join((item.title, item.summary_text or item.corpus_text))
    candidates = hybrid_match_concepts(conn, query, embed_fn=embed_fn)
    routed = distill_and_route(item, candidates, judge=judge)
    audited = audit_grounding(item, routed)
    stats = apply_decisions_to_vault(vault_dir, conn, item, audited, embed_fn=embed_fn)
    _save_source(conn, item, "ok" if audited else "skipped_screen", audited)
    return stats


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
    seen = set()
    for item in items:
        if item.source_uid in seen:
            continue
        seen.add(item.source_uid)
        row = conn.execute(
            "SELECT decisions_json FROM sources WHERE source_uid = ? AND status = 'ok'",
            (item.source_uid,),
        ).fetchone()
        if row is not None:
            findings.extend(export_raw_claim_findings(item, json.loads(row["decisions_json"])))
    return findings


def _run(args: argparse.Namespace, conn: sqlite3.Connection) -> dict[str, Any]:
    items, fixture_decisions = _load_queue(args)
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
        processed = db.load_processed_source_uids(conn)
        for item in items:
            if item.source_uid in processed:
                summary["sources_already_processed"] += 1
                continue
            summary["sources_processed"] += 1
            try:
                stats = _process_source(args.vault_dir, conn, item, judge, embed_fn)
            except Exception as exc:
                _save_source(conn, item, "error", [], error_detail=f"{type(exc).__name__}: {exc}")
                summary["errors"] += 1
                print(f"{item.source_uid}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            processed.add(item.source_uid)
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
                    items, _ = _load_queue(args)
                    done = db.load_processed_source_uids(conn)
                    queued = {item.source_uid: item for item in items if item.source_uid not in done}
                    result = {"queued": len(queued), "items": [
                        {"source_uid": item.source_uid, "title": item.title, "url": item.url}
                        for item in queued.values()
                    ]}
                elif args.command == "rebuild-indexes":
                    result = rebuild_indexes(args.vault_dir, conn)
                else:
                    result = _run(args, conn)
    except (OSError, ValueError, sqlite3.Error, ParseError) as exc:
        print(f"grounded-kg: {exc}", file=sys.stderr)
        return 1
    print(_json_text(result))
    return int(result.get("errors", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
