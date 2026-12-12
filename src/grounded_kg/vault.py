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
    remove_stale_concepts,
    upsert_concept,
    utc_now,
    write_transaction,
)
from .embed import embedding_identity


_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,159}\Z")
_FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|$)", re.M | re.S)
_FRONTMATTER_OPEN = re.compile(r"\A---[ \t]*(?:\r?\n|$)")
_FIELD = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*):(?=[ \t\r\n]|$)[ \t]*")
_BLOCK_SCALAR = re.compile(r"[|>](?:[1-9][+-]?|[+-][1-9]?)?(?:[ \t]+#.*)?\Z")
_QUOTED = r'''(?:"(?:\\.|[^"\\\r\n])*"|'(?:''|[^'\r\n])*')'''
_FLOW_TOKEN = re.compile(r"\s+|\#[^\r\n]*|[,\[\]]|" + _QUOTED
                         + r'''|[^\s,\[\]#'"][^,\[\]#\r\n]*''')
_FLOW_STRUCTURE = re.compile(_QUOTED + r"|(?<!\S)#[^\r\n]*|[\[\]{}]")
_MARKDOWN_BLOCK = re.compile(
    r"(?m)^(?P<indent> *)(?:(?P<list_marker>(?:[-+*]|[0-9]{1,9}[.)]) {1,4})?"
    r"(?P<fence>`{3,}|~{3,})(?P<tail>[^\r\n]*)|(?P<heading>#{1,6})[ \t]+(?P<title>[^\r\n]+))",
)
_GENERATED = "<!-- grounded-kg index -->\n"
_GENERATED_PREFIXES = (_GENERATED.encode("utf-8"), _GENERATED.replace("\n", "\r\n").encode("utf-8"))
_COUNTERS = (
    "concepts_created", "concepts_merged", "skipped_redundant", "quarantined", "needs_review",
)


def compute_body_hash(body: str) -> str:
    """Return the SHA-256 digest of the UTF-8 Markdown."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _slugify(value):
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_value.lower()).strip("-")[:120].rstrip("-")
    if not slug and value.strip():
        slug = f"note-{compute_body_hash(unicodedata.normalize('NFC', value.strip()))[:16]}"
    return slug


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


class _InvalidFrontmatter(ValueError):
    pass


def _yaml_scalar(value):
    value = value.strip()
    if value.startswith(("'", '"')):
        quoted = re.fullmatch(_QUOTED + r"(?:[ \t]+#.*)?", value)
        if not quoted:
            raise _InvalidFrontmatter
        value = re.match(_QUOTED, value).group()
        if value.startswith("'"):
            return value[1:-1].replace("''", "'")
    else:
        value = re.split(r"[ \t]+#", value, maxsplit=1)[0]
        if value.startswith(("&", "*", "!", "{", "}", "[", "]", "@", "#")) or re.search(r":(?:\s|$)", value):
            raise _InvalidFrontmatter
    if value.lower() in {"", "~", "null"}:
        return None
    try:
        return json.loads(value)
    except ValueError as exc:
        if value.startswith('"'):
            raise _InvalidFrontmatter from exc
        return value


def _yaml_flow_list(value):
    tokens = []
    offset = 0
    while offset < len(value):
        match = _FLOW_TOKEN.match(value, offset)
        if match is None:
            raise _InvalidFrontmatter
        token = match.group().strip()
        if token and not token.startswith("#"):
            tokens.append(token)
        offset = match.end()
    if len(tokens) < 2 or tokens[0] != "[" or tokens[-1] != "]":
        raise _InvalidFrontmatter
    items = tokens[1:-1]
    if any(token != "," for token in items[1::2]) or any(
        token in {"[", "]", ","} for token in items[::2]
    ):
        raise _InvalidFrontmatter
    return [_yaml_scalar(token) for token in items[::2]]


def _yaml_field_spans(raw):
    """Find full top-level field spans while keeping intervening layout."""
    fields = {}
    offset = 0
    pending = False
    flow = []
    for line in raw.splitlines(keepends=True):
        field = _FIELD.match(line) if not flow else None
        if field:
            key = field.group(1)
            if key in fields:
                raise _InvalidFrontmatter
            fields[key] = (offset, offset + field.end())
            value = line[field.end():]
            pending = not value.strip() or value.startswith("#")
        elif flow:
            value = line
        else:
            value = ""
            if line.strip() and not line.startswith("#") and (
                not fields or (not line[0].isspace() and not re.match(r"-[ \t]", line))
            ):
                raise _InvalidFrontmatter
            if pending and line.strip() and not line.lstrip().startswith("#"):
                pending = False
                value = line.lstrip()
        if flow or value.startswith(("[", "{")):
            for token in _FLOW_STRUCTURE.findall(value):
                if token in ("[", "{"):
                    flow.append("]" if token == "[" else "}")
                elif token in ("]", "}") and (not flow or flow.pop() != token):
                    raise _InvalidFrontmatter
        offset += len(line)
    if flow:
        raise _InvalidFrontmatter
    spans = {}
    starts = [start for start, _ in fields.values()]
    for index, (key, (start, value_start)) in enumerate(fields.items()):
        end = starts[index + 1] if index + 1 < len(starts) else len(raw)
        lines = raw[start:end].splitlines(keepends=True)
        scalar = _BLOCK_SCALAR.fullmatch(raw[value_start:end].splitlines()[0].strip())
        while len(lines) > 1 and (
            not lines[-1].strip() or (
                lines[-1].lstrip().startswith("#") and (not scalar or lines[-1].startswith("#"))
            )
        ):
            end -= len(lines.pop())
        spans[key] = (start, value_start, end)
    return spans


def _yaml_value(raw):
    head, *tail = raw.splitlines()
    head = head.strip()
    if head.startswith("["):
        return _yaml_flow_list(raw)
    if _BLOCK_SCALAR.fullmatch(head):
        if any(line.strip() and not line.startswith(" ") for line in tail):
            raise _InvalidFrontmatter
        separator = "\n" if head.startswith("|") else " "
        return separator.join(line.strip() for line in tail)
    if not head or head.startswith("#"):
        first_item = next((line.lstrip() for line in tail if line.strip()
                           and not line.lstrip().startswith("#")), "")
        if first_item.startswith("["):
            return _yaml_flow_list(raw)
        items = []
        indent = None
        for line in tail:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            item = re.fullmatch(r"( *)-[ \t]+(.+)", line)
            if not item or (indent is not None and item.group(1) != indent):
                raise _InvalidFrontmatter
            indent = item.group(1)
            items.append(_yaml_scalar(item.group(2)))
        return items or None
    if any(line.strip() and not line.lstrip().startswith("#") for line in tail):
        raise _InvalidFrontmatter
    return _yaml_scalar(head)


def _frontmatter(body, *, strict=False):
    match = _FRONTMATTER.match(body)
    if match is None:
        if strict and _FRONTMATTER_OPEN.match(body):
            raise _InvalidFrontmatter
        return {}, body
    raw = match.group(1)
    if yaml is not None:
        try:
            parsed = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            if strict:
                raise _InvalidFrontmatter from exc
        else:
            if isinstance(parsed, dict):
                return parsed, body[match.end():]
            if parsed is None:
                return {}, body[match.end():]
            if strict:
                raise _InvalidFrontmatter
    try:
        spans = _yaml_field_spans(raw)
    except _InvalidFrontmatter:
        if strict:
            raise
        return {}, body[match.end():]
    fields = {}
    for key, (_, value_start, end) in spans.items():
        try:
            fields[key] = _yaml_value(raw[value_start:end])
        except _InvalidFrontmatter:
            if strict and key in {"concept_id", "sources", "updated_at"}:
                raise
    return fields, body[match.end():]


def _strings(value):
    return [item for item in value if isinstance(item, str) and item] if isinstance(value, (list, tuple)) else []


def _markdown_structure(body):
    headings = []
    fence = ""
    list_indent = 0
    for block in _MARKDOWN_BLOCK.finditer(body):
        run, tail, marker = block.group("fence", "tail", "list_marker")
        indent = len(block["indent"])
        if indent < list_indent:
            fence = ""
            list_indent = 0
        if fence:
            if (run and not marker and indent <= list_indent + 3 and run[0] == fence[0]
                    and len(run) >= len(fence) and not tail.strip(" \t")):
                fence = ""
                list_indent = 0
        elif run:
            continuation = indent + len(marker) if marker else 0
            if indent <= 3 and continuation <= 3 and (run[0] != "`" or "`" not in tail):
                fence = run
                list_indent = continuation
        elif indent <= 3:
            headings.append(block)
    return headings, bool(fence)


def _section(headings, name, body_end):
    for i, heading in enumerate(headings):
        if heading["title"].strip(" #\t").casefold() == name.casefold():
            end = next(
                (following.start() for following in headings[i + 1:]
                 if len(following["heading"]) <= len(heading["heading"])),
                body_end,
            )
            return heading.end(), end
    return None


def _metadata(body, concept_id):
    fields, prose = _frontmatter(body)
    headings, _ = _markdown_structure(prose)
    heading = next((h for h in headings if h["heading"] == "#"), None)
    core = _section(headings, "Core Idea", len(prose))
    return {
        "title": str(fields.get("title") or (heading["title"] if heading else concept_id)),
        "core_idea": prose[slice(*core)].strip() if core else str(fields.get("core_idea") or ""),
        "topics": _strings(fields.get("topics")),
        "updated_at": str(fields.get("updated_at") or "") or None,
    }


def _index_note(conn, concept_id, body, embed_fn):
    digest = compute_body_hash(body)
    existing = conn.execute(
        "SELECT body_hash, embedding_json, embedding_identity FROM concepts WHERE concept_id = ?",
        (concept_id,),
    ).fetchone()
    identity = embedding_identity(embed_fn)
    unchanged = existing is not None and existing["body_hash"] == digest
    if unchanged and (embed_fn is None or (
        existing["embedding_identity"] == identity and json.loads(existing["embedding_json"])
    )):
        return False, False
    embedding = embed_fn(body) if embed_fn is not None else None
    if unchanged and not embedding:
        return False, False
    upsert_concept(conn, concept_id, body=body, body_hash=digest, embedding=embedding,
                   embedding_identity=identity if embedding else None,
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
    """Reconcile the concept and search indexes with the current vault."""
    directory = _directory(Path(vault_dir).resolve(), "Concepts")
    stats = dict.fromkeys(("concepts_scanned", "concepts_indexed", "embeddings_generated"), 0)
    with write_transaction(conn):
        notes = _concept_notes(directory)
        stats["concepts_scanned"] = len(notes)
        for concept_id, (_, body) in notes.items():
            indexed, embedded = _index_note(conn, concept_id, body, embed_fn)
            stats["concepts_indexed"] += indexed
            stats["embeddings_generated"] += embedded
        remove_stale_concepts(conn, notes.keys())
    return stats


class _AmbiguousConceptId(ValueError):
    pass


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
        raise _AmbiguousConceptId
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
        if _FRONTMATTER_OPEN.match(body):
            raise _InvalidFrontmatter
        lines = [f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in updates.items()]
        return "---\n" + "\n".join(lines) + "\n---\n" + body
    raw = match.group(1)
    spans = _yaml_field_spans(raw)
    newline = "\r\n" if body[:match.start(1)].endswith("\r\n") else "\n"
    edits = []
    for key, value in updates.items():
        replacement = f"{key}: {json.dumps(value, ensure_ascii=False)}{newline}"
        start, _, end = spans.get(key, (len(raw), len(raw), len(raw)))
        edits.append((start, end, replacement))
    for start, end, replacement in reversed(sorted(edits, key=lambda edit: edit[0])):
        raw = raw[:start] + replacement + raw[end:]
    updated = body[:match.start(1)] + raw + body[match.end(1):]
    _frontmatter(updated, strict=True)
    return updated


class _UnclosedFence(ValueError):
    pass


def _append_to_section(body, name, entry):
    _, prose = _frontmatter(body)
    headings, unclosed_fence = _markdown_structure(prose)
    section = _section(headings, name, len(prose))
    if unclosed_fence and (section is None or section[1] == len(prose)):
        raise _UnclosedFence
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
    fields, _ = _frontmatter(previous, strict=True)
    existing_sources = fields.get("sources")
    if existing_sources is not None and (
        not isinstance(existing_sources, list) or any(not isinstance(source, str) for source in existing_sources)
    ):
        raise _InvalidFrontmatter
    sources = list(dict.fromkeys([*(existing_sources or ()), item.source_uid]))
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
    reason = decision.get("reason")
    if audit_status in {"quarantined", "needs_review"}:
        return audit_status, reason or f"audit_{audit_status}"
    if action in {"quarantined", "needs_review"}:
        return action, reason or action
    if action == "skip_redundant":
        return "skipped_redundant", reason or "routed_redundant"
    if (action not in {"create_concept", "merge_evidence"}
            or audit_status not in (None, "verified") or decision.get("grounding_passed") is not True):
        return "needs_review", "unverified_decision"

    if action == "create_concept":
        title = decision.get("title") or ""
        concept_id = decision.get("concept_id") or _slugify(title)
    else:
        concept_id = decision.get("target_concept_id")
    claim = decision.get("claim_summary") or ""
    if not isinstance(concept_id, str) or not _SLUG.fullmatch(concept_id):
        return "needs_review", "invalid_concept_id"

    source_version = getattr(item, "source_version", "1")
    with write_transaction(conn):
        if contribution_exists(conn, concept_id, item.source_uid, claim, source_version=source_version):
            return "skipped_redundant", "duplicate_contribution"
        try:
            directory = _directory(root, "Concepts")
            path, previous = _locate_concept(directory, concept_id)
        except _AmbiguousConceptId:
            return "needs_review", "ambiguous_concept_id"
        except ValueError:
            return "needs_review", "unsafe_concept_path"
        marker_parts = [concept_id, item.source_uid, claim]
        if source_version != "1":
            marker_parts.append(source_version)
        marker_key = json.dumps(marker_parts, ensure_ascii=False)
        marker = f"<!-- grounded-kg contribution: {compute_body_hash(marker_key)} -->"
        if previous is None and action == "merge_evidence":
            return "needs_review", "missing_merge_target"
        if previous is not None:
            fields, _ = _frontmatter(previous)
            if fields.get("concept_id") not in (None, "", concept_id):
                return "needs_review", "ambiguous_concept_id"
            if action == "create_concept" and marker not in previous:
                return "needs_review", "concept_already_exists"

        timestamp = utc_now()
        citation = _citation(item)
        # A file replacement can survive a crash before SQLite commits. Its marker
        # lets the next attempt restore the database without duplicating Markdown.
        if previous is not None and marker in previous:
            body = previous
        else:
            try:
                body = _render_update(previous, concept_id, item, decision, marker, citation, timestamp)
            except _InvalidFrontmatter:
                return "needs_review", "invalid_frontmatter"
            except _UnclosedFence:
                return "needs_review", "unclosed_markdown_fence"
        if not record_contribution(
            conn, concept_id, item.source_uid, claim, decision["evidence_quote"],
            decision["limits"], citation, float(decision.get("decision_value", 0)), timestamp,
            source_version=source_version,
        ):
            return "skipped_redundant", "duplicate_contribution"
        _index_note(conn, concept_id, body, embed_fn)
        if body != previous:
            _directory(root, "Concepts", create=True)
            _write_note(path, body, previous=previous)
        outcome = "concepts_created" if action == "create_concept" else "concepts_merged"
        return outcome, None


def apply_decisions_to_vault(
    vault_dir, conn, item, audited_decisions, *, embed_fn=None, outcomes=None,
) -> dict[str, int]:
    """Return application counters and optionally collect one outcome per decision."""
    root = Path(vault_dir).resolve()
    stats = dict.fromkeys(_COUNTERS, 0)
    for decision in audited_decisions:
        outcome, reason = _apply_decision(root, conn, item, decision, embed_fn)
        stats[outcome] += 1
        if outcomes is not None:
            status = "applied" if outcome in {"concepts_created", "concepts_merged"} else outcome
            outcomes.append({"vault_outcome": status, "vault_reason": reason})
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
    with path.open("rb") as existing:
        return existing.read(len(_GENERATED_PREFIXES[1])).startswith(_GENERATED_PREFIXES)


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
           LEFT JOIN sources USING (source_uid, source_version)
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
        if change["authors_json"] and change["concept_id"] in concepts_by_id:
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
        candidate = root / f"{name}.md"
        if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
            continue
        path = _note_path(root, name)
        previous = path.read_bytes() if path.exists() else None
        if previous is not None and not previous.startswith(_GENERATED_PREFIXES):
            continue
        _write_note(path, _GENERATED + "\n".join(lines).rstrip() + "\n",
                    previous=previous.decode("utf-8") if previous is not None else None)
    return {"concepts": len(concepts), "authors": len(authors), "topics": len(topics),
            "contributions": len(changes)}
