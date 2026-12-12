"""Public literature sources and offline fixture loading."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree


@dataclass(frozen=True)
class CanonicalSourceItem:
    source_uid: str
    source_kind: str
    source_version: str
    title: str
    journal_or_server: str
    published_at: str
    authors: tuple[str, ...]
    summary_text: str
    corpus_text: str
    url: str
    license: str
    metadata: dict[str, Any]


def _text(element: ElementTree.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _pubmed_date(element: ElementTree.Element) -> str:
    year, month, day = (element.findtext(key, "").strip() for key in ("Year", "Month", "Day"))
    if not year:
        return element.findtext("MedlineDate", "").strip()
    if month.isalpha():
        months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
        abbreviation = month[:3].lower()
        if abbreviation in months:
            month = str(months.index(abbreviation) + 1)
    parts = [year]
    if month.isdecimal() and 1 <= int(month) <= 12:
        parts.append(month.zfill(2))
        if day.isdecimal() and 1 <= int(day) <= 31:
            parts.append(day.zfill(2))
    return "-".join(parts)


def parse_pubmed_efetch_xml(xml_text: str | bytes) -> list[CanonicalSourceItem]:
    """Normalize journal articles and book records in an EFetch response."""
    root = ElementTree.fromstring(xml_text)
    error = root if root.tag.upper() == "ERROR" else root.find(".//ERROR")
    if error is not None:
        raise ValueError(f"PubMed EFetch failed: {_text(error)}")
    records = [root] if root.tag in {"PubmedArticle", "PubmedBookArticle"} else list(root)
    items = []
    for record in records:
        article = record.find("./MedlineCitation/Article")
        pmid = record.find("./MedlineCitation/PMID")
        if article is None:
            article = record.find("BookDocument")
            pmid = record.find("./BookDocument/PMID")
        identifier = _text(pmid)
        if article is None or not identifier or pmid is None:
            continue
        title = _text(article.find("ArticleTitle")) or _text(article.find("Book/BookTitle"))
        sections = []
        for section in article.findall("Abstract/AbstractText"):
            content = _text(section)
            label = section.get("Label")
            if content:
                sections.append(f"{label}: {content}" if label else content)
        abstract = "\n".join(sections)
        authors = []
        for author in article.findall("AuthorList/Author"):
            name = _text(author.find("CollectiveName"))
            if not name:
                given = _text(author.find("ForeName")) or _text(author.find("Initials"))
                name = " ".join(part for part in (given, _text(author.find("LastName"))) if part)
            if name:
                authors.append(name)
        publication_date = ""
        for path in ("Journal/JournalIssue/PubDate", "Book/PubDate", "ArticleDate"):
            element = article.find(path)
            if element is not None and (publication_date := _pubmed_date(element)):
                break
        journal = _text(article.find("Journal/Title")) or _text(article.find("Book/BookTitle"))
        article_ids = record.findall("PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
        doi = next(filter(None, map(_text, article_ids)), "")
        if not doi:
            locations = article.findall("ELocationID[@EIdType='doi']")
            valid_locations = (_text(item) for item in locations if item.get("ValidYN") != "N")
            doi = next(filter(None, valid_locations), "")
        items.append(CanonicalSourceItem(
            source_uid=f"pmid:{identifier}",
            source_kind="pubmed",
            source_version=pmid.get("Version", "1"),
            title=title,
            journal_or_server=journal,
            published_at=publication_date,
            authors=tuple(authors),
            summary_text=abstract,
            corpus_text=abstract,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/",
            license="PubMed Abstract",
            metadata={"pmid": identifier, **({"doi": doi} if doi else {})},
        ))
    return items


def _server(server: str) -> str:
    server = server.strip().lower()
    if server not in {"biorxiv", "medrxiv"}:
        raise ValueError("server must be biorxiv or medrxiv")
    return server


def _string(value: Any) -> str:
    return "" if value is None else str(value).strip()


def parse_biorxiv_payload(
    payload: dict[str, Any], *, server: str = "biorxiv"
) -> list[CanonicalSourceItem]:
    """Normalize a bioRxiv or medRxiv content-details response."""
    server = _server(server)
    items = []
    for record in payload.get("collection", []):
        doi = _string(record.get("doi")).lower()
        version = _string(record.get("version"))
        if not doi or not version:
            continue
        title, abstract = (_string(record.get(key)) for key in ("title", "abstract"))
        authors = tuple(name.strip() for name in _string(record.get("authors")).split(";") if name.strip())
        items.append(CanonicalSourceItem(
            source_uid=f"doi:{doi}@v{version}",
            source_kind=server,
            source_version=version,
            title=title,
            journal_or_server=server,
            published_at=_string(record.get("date")),
            authors=authors,
            summary_text=abstract,
            corpus_text=abstract,
            url=f"https://www.{server}.org/content/{quote(doi, safe='/')}v{version}",
            license=_string(record.get("license")),
            metadata=dict(record),
        ))
    return items


def load_fixture_items(
    path: str | Path,
) -> tuple[list[CanonicalSourceItem], dict[str, list[dict[str, Any]]]]:
    """Load canonical items and per-source decision lists from a JSON fixture."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("fixture must contain an items array")
    items = []
    for index, record in enumerate(payload["items"]):
        try:
            fields = dict(record)
            if "source_version" not in fields and "version" in fields:
                fields["source_version"] = fields.pop("version")
            fields["source_version"] = str(fields["source_version"])
            if not isinstance(fields["authors"], list):
                raise TypeError("authors must be a list")
            fields["authors"] = tuple(fields["authors"])
            item = CanonicalSourceItem(**fields)
            if not all(isinstance(getattr(item, field), str) for field in (
                "source_uid", "source_kind", "source_version", "title", "journal_or_server",
                "published_at", "summary_text", "corpus_text", "url", "license",
            )):
                raise TypeError("canonical text fields must be strings")
            if not isinstance(item.metadata, dict) or not all(isinstance(name, str) for name in item.authors):
                raise TypeError("invalid metadata or authors")
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"invalid fixture item at index {index}: {exc}") from exc
        items.append(item)
    decisions = payload.get("decisions", payload.get("fixture_decisions", {}))
    if not isinstance(decisions, dict) or any(not isinstance(value, list) for value in decisions.values()):
        raise ValueError("fixture decisions must map source UIDs to lists")
    return items, decisions


load_fixture = load_fixture_items


def _retry_delay(error: HTTPError) -> float:
    value = error.headers.get("Retry-After") if error.headers else None
    if value:
        try:
            return max(0.0, float(value)) if value.isdecimal() else max(
                0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            )
        except (ValueError, TypeError, OverflowError):
            pass
    return 0.0


class AdapterRequestError(RuntimeError):
    """A live literature request failed and cannot be retried further."""


class _LiveAdapter:
    def __init__(self, *, min_interval_seconds: float, retries: int, timeout: float):
        if min_interval_seconds < 0 or retries < 0 or timeout <= 0:
            raise ValueError("invalid request timing")
        self.min_interval_seconds = min_interval_seconds
        self.retries = retries
        self.timeout = timeout
        self._last_request: float | None = None

    def _get(self, url: str, *, data: bytes | None = None) -> bytes:
        request = Request(url, data=data, headers={"User-Agent": "grounded-kg"})
        for attempt in range(self.retries + 1):
            if self._last_request is not None:
                delay = self.min_interval_seconds - (time.monotonic() - self._last_request)
                if delay > 0:
                    time.sleep(delay)
            self._last_request = time.monotonic()
            retry_after = 0.0
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as error:
                error.close()
                if attempt == self.retries or (error.code != 429 and not 500 <= error.code <= 599):
                    raise AdapterRequestError(f"HTTP request failed with status {error.code}") from error
                retry_after = _retry_delay(error)
            except (URLError, IncompleteRead, ConnectionResetError, TimeoutError) as error:
                if attempt == self.retries:
                    raise AdapterRequestError(f"HTTP request failed ({type(error).__name__})") from error
            time.sleep(max(retry_after, 0.5 * 2 ** attempt))
        raise AssertionError("unreachable retry state")


class PubMedAdapter(_LiveAdapter):
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, *, min_interval_seconds: float = 0.35, retries: int = 3, timeout: float = 30):
        super().__init__(min_interval_seconds=min_interval_seconds, retries=retries, timeout=timeout)

    def fetch(self, query: str, *, max_items: int = 20) -> list[CanonicalSourceItem]:
        if max_items <= 0:
            return []
        params = urlencode({"db": "pubmed", "term": query, "retmode": "xml", "retmax": max_items})
        result = ElementTree.fromstring(self._get(f"{self.base_url}/esearch.fcgi?{params}"))
        error = result.find("ERROR")
        if result.tag == "ERROR" or error is not None:
            raise ValueError(f"PubMed ESearch failed: {_text(error if error is not None else result)}")
        ids = [_text(identifier) for identifier in result.findall("IdList/Id")][:max_items]
        items = []
        for offset in range(0, len(ids), 200):
            batch = ids[offset:offset + 200]
            form = urlencode({"db": "pubmed", "id": ",".join(batch), "retmode": "xml"})
            xml = self._get(f"{self.base_url}/efetch.fcgi", data=form.encode("ascii"))
            by_pmid = {item.metadata["pmid"]: item for item in parse_pubmed_efetch_xml(xml)}
            items.extend(by_pmid[pmid] for pmid in batch if pmid in by_pmid)
        return items


class BioRxivAdapter(_LiveAdapter):
    base_url = "https://api.biorxiv.org/details"

    def __init__(
        self, server: str = "biorxiv", *, min_interval_seconds: float = 0.35,
        retries: int = 3, timeout: float = 30,
    ):
        super().__init__(min_interval_seconds=min_interval_seconds, retries=retries, timeout=timeout)
        self.server = _server(server)

    def fetch(
        self, query: str, *, max_items: int = 20,
        start_date: str | date | None = None, end_date: str | date | None = None,
    ) -> list[CanonicalSourceItem]:
        if max_items <= 0:
            return []
        end = date.fromisoformat(str(end_date)) if end_date else datetime.now(timezone.utc).date()
        start = date.fromisoformat(str(start_date)) if start_date else end - timedelta(days=7)
        if start > end:
            raise ValueError("start_date must precede or equal end_date")
        base = f"{self.base_url}/{self.server}"
        doi = re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", query.strip(), flags=re.IGNORECASE)
        if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
            payload = self._payload(f"{base}/{quote(doi.lower(), safe='/')}/na/json")
            return parse_biorxiv_payload(payload, server=self.server)[:max_items]

        terms = set(re.findall(r"\w+", query.casefold()))
        items = []
        seen = set()
        cursor = 0
        while len(items) < max_items:
            payload = self._payload(f"{base}/{start}/{end}/{cursor}/json")
            for item in parse_biorxiv_payload(payload, server=self.server):
                search_text = f"{item.title} {item.summary_text} {item.metadata.get('category', '')}"
                if item.source_uid not in seen and terms <= set(re.findall(r"\w+", search_text.casefold())):
                    items.append(item)
                    seen.add(item.source_uid)
            count = len(payload.get("collection", ()))
            if not count:
                break
            cursor += count
            messages = payload.get("messages") or [{}]
            total = messages[0].get("total")
            if total is not None and cursor >= int(total):
                break
        return items[:max_items]

    def _payload(self, url: str) -> dict[str, Any]:
        payload = json.loads(self._get(url))
        for message in payload.get("messages", ()):
            status = _string(message.get("status"))
            if status and status.lower() != "ok":
                if not payload.get("collection") and status.lower() in {
                    "no results found", "no results", "no posts found", "no records found",
                }:
                    return payload
                raise ValueError(f"{self.server} request failed: {status}")
        return payload
