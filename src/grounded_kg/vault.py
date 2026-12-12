"""Read and update the Markdown concept vault and its derived indexes."""

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote, urlsplit

try:
    import yaml
except ImportError:
    yaml = None

from .db import (
    contribution_exists,
    record_contribution,
    upsert_concept,
    utc_now,
    write_transaction,
)


_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}\Z")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|$)", re.M | re.S)
_FIELD = re.compile(r"(?m)^([a-zA-Z_][a-zA-Z\d_-]*):[ \t]*([^\r\n]*)")
_HEADING = re.compile(r"(?m)^ {0,3}(#{1,6})[ \t]+([^\r\n]+)")
_GENERATED = "<!-- grounded-kg index -->\n"
_COUNTERS = (
    "concepts_created", "concepts_merged", "skipped_redundant", "quarantined", "needs_review",
)


def compute_body_hash(body: str) -> str:
    """Return the SHA-256 digest of the UTF-8 Markdown."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _slugify(value):
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", ascii_value.lower()).strip("-")[:120].rstrip("-")


def _directory(root, name, *, create=False):
    directory = root / name
    if directory.is_symlink() or directory.resolve().parent != root:
        raise ValueError(f"Unsafe vault directory: {name}")
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def _note_path(directory, slug):
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
        raise ValueError("Invalid vault note ID")
    path = directory / f"{slug}.md"
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError(f"Unsafe vault note: {path.name}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Vault note is not a regular file: {path.name}")
    return path


def _read_note(path):
    return path.read_bytes().decode("utf-8") if path.exists() else None


def _write_note(path, body, *, previous):
    if body == previous:
        return
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".grounded-kg-", suffix=".tmp", delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(body.encode("utf-8"))
            temporary.flush()
            os.fsync(temporary.fileno())
            if path.is_symlink() or path.parent.is_symlink() or _read_note(path) != previous:
                raise RuntimeError(f"Vault note changed during processing: {path.name}")
            if previous is not None:
                os.chmod(temporary_path, path.stat().st_mode & 0o777)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _yaml_scalar(value):
    value = value.strip()
    try:
        return json.loads(value)
    except ValueError:
        if value.startswith("'") and value.endswith("'"):
            return value[1:-1].replace("''", "'")
        return value.split(" #", 1)[0]


def _frontmatter(body):
    match = _FRONTMATTER.match(body)
    if match is None:
        return {}, body
    raw = match.group(1)
    if yaml is not None:
        try:
            parsed = yaml.safe_load(raw)
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed, body[match.end():]
    fields = {}
    for field in _FIELD.finditer(raw):
        key, value = field.groups()
        items = re.match(r"(?:\r?\n[ \t]*-[ \t]+[^\r\n]*)+", raw[field.end():])
        if not value and items:
            fields[key] = [_yaml_scalar(line.split("-", 1)[1]) for line in items.group().splitlines()[1:]]
        else:
            fields[key] = _yaml_scalar(value)
            if value.startswith("[") and value.endswith("]") and isinstance(fields[key], str):
                fields[key] = [_yaml_scalar(item) for item in value[1:-1].split(",") if item.strip()]
    return fields, body[match.end():]


def _strings(value):
    return [item for item in value if isinstance(item, str) and item] if isinstance(value, (list, tuple)) else []


def _section(body, name):
    headings = list(_HEADING.finditer(body))
    for i, heading in enumerate(headings):
        if heading.group(2).strip(" #\t").casefold() == name.casefold():
            end = next(
                (following.start() for following in headings[i + 1:]
                 if len(following.group(1)) <= len(heading.group(1))),
                len(body),
            )
            return heading.end(), end
    return None


def _metadata(body, concept_id):
    fields, prose = _frontmatter(body)
    heading = next((h for h in _HEADING.finditer(prose) if h.group(1) == "#"), None)
    core = _section(prose, "Core Idea")
    return {
        "title": str(fields.get("title") or (heading.group(2) if heading else concept_id)),
        "core_idea": prose[slice(*core)].strip() if core else str(fields.get("core_idea") or ""),
        "topics": _strings(fields.get("topics")),
        "updated_at": str(fields.get("updated_at") or "") or None,
    }


def _index_note(conn, concept_id, body, embed_fn):
    digest = compute_body_hash(body)
    existing = conn.execute(
        "SELECT body_hash, embedding_json FROM concepts WHERE concept_id = ?", (concept_id,),
    ).fetchone()
    unchanged = existing is not None and existing["body_hash"] == digest
    if unchanged and (json.loads(existing["embedding_json"]) or embed_fn is None):
        return False, False
    embedding = embed_fn(body) if embed_fn is not None else None
    if unchanged and not embedding:
        return False, False
    upsert_concept(conn, concept_id, body=body, body_hash=digest, embedding=embedding,
                   **_metadata(body, concept_id))
    return True, bool(embedding)


def _existing_concepts(directory):
    """Read note IDs from frontmatter, falling back to the filename stem."""
    for path in sorted(directory.glob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        body = _read_note(path)
        if body is None:
            continue
        fields, _ = _frontmatter(body)
        concept_id = fields.get("concept_id") or path.stem
        if isinstance(concept_id, str) and _SLUG.fullmatch(concept_id):
            yield concept_id, path, body


def _concept_notes(directory):
    """Prefer a canonical path and exclude ambiguous noncanonical paths."""
    notes = {}
    ambiguous = set()
    for concept_id, path, body in _existing_concepts(directory):
        if path.stem == concept_id:
            ambiguous.discard(concept_id)
            notes[concept_id] = (path, body)
        elif concept_id in notes and notes[concept_id][0].stem != concept_id:
            ambiguous.add(concept_id)
        elif concept_id not in notes:
            notes[concept_id] = (path, body)
    return {concept_id: note for concept_id, note in notes.items() if concept_id not in ambiguous}


def index_existing_vault(vault_dir, conn, *, embed_fn=None) -> dict[str, int]:
    """Index changed concept notes and backfill embeddings when available."""
    directory = _directory(Path(vault_dir).resolve(), "Concepts")
    stats = dict.fromkeys(("concepts_scanned", "concepts_indexed", "embeddings_generated"), 0)
    with write_transaction(conn):
        notes = _concept_notes(directory)
        stats["concepts_scanned"] = len(notes)
        for concept_id, (_, body) in notes.items():
            indexed, embedded = _index_note(conn, concept_id, body, embed_fn)
            stats["concepts_indexed"] += indexed
            stats["embeddings_generated"] += embedded
    return stats


def _locate_concept(directory, concept_id):
    path = _note_path(directory, concept_id)
    body = _read_note(path)
    if body is not None:
        fields, _ = _frontmatter(body)
        if fields.get("concept_id") in (None, "", concept_id):
            return path, body
    matches = [(candidate, contents) for identifier, candidate, contents in _existing_concepts(directory)
               if identifier == concept_id]
    if len(matches) > 1 or (not matches and body is not None):
        raise ValueError(f"Ambiguous vault concept ID: {concept_id}")
    return matches[0] if matches else (path, None)


def _link_text(value):
    return str(value).replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("\n", " ")


def _citation(item):
    source = item.source_uid
    prefix, _, identifier = source.partition(":")
    if prefix.lower() == "pmid" and identifier:
        label = f"PMID {identifier}"
    elif prefix.lower() == "doi" and identifier:
        doi = re.sub(r"@v\d+\Z", "", identifier)
        label = f"DOI {doi}"
    else:
        label = source
    try:
        url = urlsplit(item.url)
    except ValueError:
        url = None
    if url and url.scheme in {"http", "https"} and url.netloc:
        escaped_url = quote(item.url, safe=":/?#[]@!$&'*+,;=%")
        return f"[{_link_text(label)}]({escaped_url})"
    return _link_text(label)


def _set_frontmatter(body, updates):
    match = _FRONTMATTER.match(body)
    if match is None:
        lines = [f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in updates.items()]
        return "---\n" + "\n".join(lines) + "\n---\n" + body
    raw = match.group(1)
    for key, value in updates.items():
        replacement = f"{key}: {json.dumps(value, ensure_ascii=False)}"
        field = next((field for field in _FIELD.finditer(raw) if field.group(1) == key), None)
        if field is None:
            raw += replacement + "\n"
            continue
        end = field.end()
        if not field.group(2):
            items = re.match(r"(?:\r?\n[ \t]*-[ \t]+[^\r\n]*)+", raw[end:])
            if items:
                end += items.end()
        raw = raw[:field.start()] + replacement + raw[end:]
    return body[:match.start(1)] + raw + body[match.end(1):]


def _append_to_section(body, name, entry):
    _, prose = _frontmatter(body)
    section = _section(prose, name)
    if section is None:
        return _append_paragraph(body, f"## {name}\n\n{entry}")
    end = len(body) - len(prose) + section[1]
    return _append_paragraph(body[:end], entry) + (f"\n{body[end:]}" if end < len(body) else "")


def _append_paragraph(body, paragraph):
    if body and not re.search(r"\n\r?\n\Z", body):
        body += "\n" if body.endswith("\n") else "\n\n"
    return body + paragraph + "\n"


def _render_update(previous, concept_id, item, decision, marker, citation, timestamp):
    if previous is None:
        title = decision["title"].strip()
        core_idea = decision["core_idea"].strip()
        previous = _set_frontmatter(
            f"\n# {title}\n\n## Core Idea\n\n{core_idea}\n",
            {"concept_id": concept_id, "title": title, "topics": _strings(decision.get("topics"))},
        )
    fields, _ = _frontmatter(previous)
    sources = list(dict.fromkeys([*_strings(fields.get("sources")), item.source_uid]))
    note = _set_frontmatter(previous, {"updated_at": timestamp, "sources": sources})
    claim = "\n  ".join(decision["claim_summary"].splitlines())
    evidence = "\n  ".join(decision["evidence_quote"].splitlines())
    limits = "\n  ".join(decision["limits"].splitlines())
    return _append_to_section(
        note, "Evidence & Perspectives",
        f"{marker}\n- {claim}\n  **Evidence:** “{evidence}” ({citation})\n  **Limits:** {limits}",
    )


def _apply_decision(root, conn, item, decision, embed_fn):
    action = decision.get("action")
    audit_status = decision.get("audit_status")
    if audit_status in {"quarantined", "needs_review"}:
        return audit_status
    if action in {"quarantined", "needs_review"}:
        return action
    if action == "skip_redundant":
        return "skipped_redundant"
    if (action not in {"create_concept", "merge_evidence"}
            or audit_status not in (None, "verified") or decision.get("grounding_passed") is not True):
        return "needs_review"

    if action == "create_concept":
        title = decision.get("title") or ""
        concept_id = decision.get("concept_id") or _slugify(title)
    else:
        concept_id = decision.get("target_concept_id")
    claim = decision.get("claim_summary") or ""
    if not isinstance(concept_id, str) or not _SLUG.fullmatch(concept_id):
        return "needs_review"

    with write_transaction(conn):
        if contribution_exists(conn, concept_id, item.source_uid, claim):
            return "skipped_redundant"
        try:
            directory = _directory(root, "Concepts")
            path, previous = _locate_concept(directory, concept_id)
        except ValueError:
            return "needs_review"
        marker_key = json.dumps([concept_id, item.source_uid, claim], ensure_ascii=False)
        marker = f"<!-- grounded-kg contribution: {compute_body_hash(marker_key)} -->"
        if previous is None and action == "merge_evidence":
            return "needs_review"
        if previous is not None:
            fields, _ = _frontmatter(previous)
            if fields.get("concept_id") not in (None, "", concept_id):
                return "needs_review"
            if action == "create_concept" and marker not in previous:
                return "needs_review"

        timestamp = utc_now()
        citation = _citation(item)
        # A file replacement can survive a crash before SQLite commits. Its marker
        # lets the next attempt restore the database without duplicating Markdown.
        if previous is not None and marker in previous:
            body = previous
        else:
            body = _render_update(previous, concept_id, item, decision, marker, citation, timestamp)
        if not record_contribution(
            conn, concept_id, item.source_uid, claim, decision["evidence_quote"],
            decision["limits"], citation, float(decision.get("decision_value", 0)), timestamp,
        ):
            return "skipped_redundant"
        _index_note(conn, concept_id, body, embed_fn)
        if body != previous:
            _directory(root, "Concepts", create=True)
            _write_note(path, body, previous=previous)
        return "concepts_created" if action == "create_concept" else "concepts_merged"


def apply_decisions_to_vault(vault_dir, conn, item, audited_decisions, *, embed_fn=None) -> dict[str, int]:
    """Apply grounded decisions and return counters for the current call."""
    root = Path(vault_dir).resolve()
    stats = dict.fromkeys(_COUNTERS, 0)
    for decision in audited_decisions:
        stats[_apply_decision(root, conn, item, decision, embed_fn)] += 1
    return stats


def _concept_link(concept, note_names, prefix="Concepts/"):
    concept_id = concept["concept_id"]
    filename = quote(note_names.get(concept_id, f"{concept_id}.md"), safe="")
    return f"[{_link_text(concept['title'])}]({prefix}{filename})"


def _write_group_indexes(root, directory_name, groups, concepts, note_names):
    directory = _directory(root, directory_name, create=True)
    used = set()
    for name, identifiers in sorted(groups.items(), key=lambda group: (group[0].casefold(), group[0])):
        slug = _slugify(name) or "index"
        path, previous = _group_index_path(directory, slug, name, used)
        used.add(path.stem)
        lines = [f"- {_concept_link(concept, note_names, '../Concepts/')}" for concept in concepts
                 if concept["concept_id"] in identifiers]
        body = _GENERATED + f"# {name}\n\n" + "\n".join(lines) + "\n"
        _write_note(path, body, previous=previous)
    for path in sorted(directory.glob("*.md")):
        if not path.is_symlink() and path.is_file() and path.stem not in used:
            if _is_generated_index(path):
                path.unlink()


def _is_generated_index(path):
    marker = _GENERATED.encode("utf-8")
    with path.open("rb") as existing:
        return existing.read(len(marker)) == marker


def _group_index_path(directory, slug, name, used):
    digest = compute_body_hash(name)[:12]
    suffix = 0
    while True:
        if suffix == 0:
            candidate = slug
        elif suffix == 1:
            candidate = f"{slug}-{digest}"
        else:
            candidate = f"{slug}-{digest}-{suffix}"
        suffix += 1
        path = directory / f"{candidate}.md"
        if candidate in used or path.is_symlink() or (path.exists() and not path.is_file()):
            continue
        path = _note_path(directory, candidate)
        if not path.exists():
            return path, None
        if _is_generated_index(path):
            return path, _read_note(path)


def rebuild_indexes(vault_dir, conn, *, run_summary=None) -> dict[str, int]:
    """Regenerate the knowledge, author, topic, and changes indexes from SQLite."""
    with write_transaction(conn):
        return _rebuild_indexes(Path(vault_dir).resolve(), conn, run_summary)


def _rebuild_indexes(root, conn, run_summary):
    concepts = list(conn.execute(
        "SELECT * FROM concepts ORDER BY title COLLATE NOCASE, title, concept_id",
    ))
    changes = list(conn.execute(
        """SELECT contributions.*, sources.authors_json FROM contributions
           LEFT JOIN sources USING (source_uid)
           ORDER BY contributions.created_at DESC, contributions.id DESC""",
    ))
    directory = _directory(root, "Concepts")
    note_names = {concept_id: path.name for concept_id, (path, _) in _concept_notes(directory).items()}
    concepts = [concept for concept in concepts if _SLUG.fullmatch(concept["concept_id"])]
    concepts_by_id = {concept["concept_id"]: concept for concept in concepts}
    topics = defaultdict(set)
    authors = defaultdict(set)
    for concept in concepts:
        for topic in _strings(json.loads(concept["topics_json"])):
            topics[topic].add(concept["concept_id"])

    for change in changes:
        if change["authors_json"]:
            for author in _strings(json.loads(change["authors_json"])):
                authors[author].add(change["concept_id"])

    _write_group_indexes(root, "Authors", authors, concepts, note_names)
    _write_group_indexes(root, "Topics", topics, concepts, note_names)
    knowledge = ["# Knowledge", "", *(f"- {_concept_link(concept, note_names)}" for concept in concepts)]
    log = ["# Changes", ""]
    if run_summary:
        log.extend(["## Latest run", ""])
        summary_fields = ("sources_processed", *_COUNTERS)
        log.extend(f"- {key.replace('_', ' ').capitalize()}: {run_summary[key]}"
                   for key in summary_fields if key in run_summary)
        log.extend(["", "## Contributions", ""])
    for change in changes:
        concept = concepts_by_id.get(change["concept_id"])
        if concept is not None:
            claim = " ".join(change["claim_summary"].splitlines())
            link = _concept_link(concept, note_names)
            log.append(f"- {change['created_at']} · {link} · {claim} ({change['citation']})")
    for name, lines in (("Knowledge", knowledge), ("Changes", log)):
        path = _note_path(root, name)
        _write_note(path, "\n".join(lines).rstrip() + "\n", previous=_read_note(path))
    return {"concepts": len(concepts), "authors": len(authors), "topics": len(topics),
            "contributions": len(changes)}
