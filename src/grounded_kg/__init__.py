"""Evidence-grounded Markdown knowledge bases from biomedical abstracts."""

from .adapters import (
    BioRxivAdapter,
    CanonicalSourceItem,
    PubMedAdapter,
    load_fixture_items,
    parse_biorxiv_payload,
    parse_pubmed_efetch_xml,
)
from .embed import (
    Embedder,
    NullEmbedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    cosine_similarity,
    hybrid_match_concepts,
)
from .judge import (
    CREATE_MIN_VALUE,
    MERGE_MIN_VALUE,
    DeterministicFixtureJudge,
    HeuristicExtractiveJudge,
    OpenAICompatibleJudge,
    SubprocessCLIBackend,
    audit_grounding,
    distill_and_route,
    export_raw_claim_findings,
    verify_quote_in_corpus,
)
from .vault import apply_decisions_to_vault, compute_body_hash, index_existing_vault, rebuild_indexes

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BioRxivAdapter",
    "CanonicalSourceItem",
    "PubMedAdapter",
    "load_fixture_items",
    "parse_biorxiv_payload",
    "parse_pubmed_efetch_xml",
    "Embedder",
    "NullEmbedder",
    "OllamaEmbedder",
    "OpenAICompatibleEmbedder",
    "cosine_similarity",
    "hybrid_match_concepts",
    "CREATE_MIN_VALUE",
    "MERGE_MIN_VALUE",
    "DeterministicFixtureJudge",
    "HeuristicExtractiveJudge",
    "OpenAICompatibleJudge",
    "SubprocessCLIBackend",
    "audit_grounding",
    "distill_and_route",
    "export_raw_claim_findings",
    "verify_quote_in_corpus",
    "apply_decisions_to_vault",
    "compute_body_hash",
    "index_existing_vault",
    "rebuild_indexes",
]
