# Grounded Knowledge Engine

Grounded Knowledge Engine turns PubMed, bioRxiv, and medRxiv abstracts into an evidence-linked Markdown vault for Obsidian or GitHub. It keeps source and contribution receipts in SQLite and builds browseable indexes for concepts, authors, topics, and changes.

```mermaid
flowchart LR
    A["PubMed, bioRxiv, medRxiv or JSON fixture"] --> B["Canonical source and version"]
    B --> C["Retrieve candidate concepts"]
    C --> D["Distill and route claims"]
    D --> E["Verify quote, claim, limits and verdict"]
    E -->|"Pass"| F["Markdown evidence and SQLite receipt"]
    E -->|"Quarantine or needs review"| G["SQLite audit record"]
    F --> H["Knowledge, Authors, Topics and Changes"]
    E --> I["Optional claim JSON"]
```

- **Replay-safe writes.** A contribution is identified by concept, source version, and claim summary. Reprocessing an existing contribution leaves its note unchanged.
- **Fail-closed audit.** A merge or creation requires a supported quote, a sufficiently detailed claim and limitation, and an explicit `passed` or `verified` verdict. A missing verdict goes to review. An unsupported quote is quarantined.
- **Versioned provenance.** PubMed records use `pmid:<id>`. Preprints use `doi:<doi>@v<version>`, so a new revision can contribute evidence while retaining earlier receipts.
- **Hybrid retrieval.** SQLite FTS5 retrieves lexical matches in BM25 order. With compatible stored embeddings, ranking blends 72% positive cosine similarity and 28% lexical score. With no compatible embeddings, ranking uses BM25 alone.

## Install

Python 3.11 or later with SQLite FTS5 is required. The engine uses only the Python standard library at runtime.

```sh
python -m pip install .
grounded-kg --help
```

The same commands are available through `python -m grounded_kg.runner`. The `yaml` extra enables richer YAML frontmatter parsing where available. The `dev` extra installs pytest.

## Offline demo

From the repository root, run the bundled fixture and save the claim audit alongside the vault.

```sh
grounded-kg run \
  --fixture examples/demo_abstracts.json \
  --vault-dir demo-vault --db-path demo.sqlite \
  --judge fixture --export-claims demo-claims.json
```

The first run processes six records and reports two concept creations, two evidence merges, one quarantine, and one claim needing review. Run the same command again to see zero new concepts or merges. The demo uses excerpts and summaries of public abstracts, including an adapted summary for the first preprint revision. The fixture marks which form each corpus uses.

Open `demo-vault/Knowledge.md` to browse the concepts and the generated author, topic, and change indexes. `preview-queue` lists unprocessed and retryable sources. Use `index-vault` after changing concept notes and `rebuild-indexes` to refresh navigation pages.

```sh
grounded-kg preview-queue --fixture examples/demo_abstracts.json --db-path demo.sqlite
grounded-kg index-vault --vault-dir demo-vault --db-path demo.sqlite
grounded-kg rebuild-indexes --vault-dir demo-vault --db-path demo.sqlite
```

## Live abstracts

Use `fetch` to save a batch for later processing, or pass the query and sources directly to `run`. PubMed uses E-utilities search syntax. For bioRxiv and medRxiv, the adapters match keywords against titles, abstracts, and categories for the past seven days through today in UTC. A DOI query can fetch specific preprint revisions outside that window. [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/sites/books/NBK25499/) · [bioRxiv and medRxiv API](https://api.biorxiv.org/)

```sh
grounded-kg fetch --query "motor learning" --sources pubmed,biorxiv \
  --max-items 20 --out abstracts.json

grounded-kg run --fixture abstracts.json --judge heuristic \
  --vault-dir research-vault --db-path research.sqlite
```

```sh
grounded-kg run --query "sleep memory" --sources pubmed,biorxiv,medrxiv \
  --max-items 20 --judge heuristic --vault-dir research-vault --db-path research.sqlite
```

The heuristic judge extracts evidence verbatim and records a limitation. Use `--judge cli --judge-command 'command arguments'` to send a JSON request to a command on stdin and receive a JSON decisions object on stdout. Use `--judge http --judge-url URL --judge-model MODEL` for an OpenAI-compatible chat completions endpoint. The HTTP judge reads `GROUNDED_KG_JUDGE_API_KEY` if set.

Use `--embedder ollama` with `run` or `index-vault` to enable local `nomic-embed-text` embeddings. For an OpenAI-compatible embeddings service, pass `--embedder http --embedding-url URL --embedding-model MODEL`. It reads `GROUNDED_KG_EMBEDDING_API_KEY` if set. Use the same embedding model when indexing notes and querying them.

## Claim export

Pass `--export-claims claims.json` to save a JSON array for downstream evaluation with tools such as `syntropy-eval`. Each raw finding includes source identity and version, the claim, quote, limitations, score, and grounding outcome. Findings that were quarantined or need review carry their reason. Python integrations can call `export_raw_claim_findings(item, audited_decisions)` directly to produce the same records.

## Verification

```sh
./verify.sh
```

The verifier compiles the package, runs the unit and integration tests, and executes the offline CLI demo twice. It checks run counts, contribution receipts, and byte-for-byte equality of the concept notes after replay. The script blocks network calls throughout the offline checks.

Apache-2.0. See [LICENSE](LICENSE).
