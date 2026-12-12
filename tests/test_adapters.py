from dataclasses import FrozenInstanceError, asdict
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from grounded_kg.adapters import (
    AdapterRequestError,
    BioRxivAdapter,
    PubMedAdapter,
    load_fixture,
    parse_biorxiv_payload,
    parse_pubmed_efetch_xml,
)


PUBMED_XML = """<PubmedArticleSet>
<PubmedArticle>
  <MedlineCitation>
    <PMID Version="2">12345</PMID>
    <Article>
      <Journal>
        <Title>Example Journal</Title>
        <JournalIssue><PubDate><Year>2025</Year><Month>Feb</Month><Day>3</Day></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Test of <i>structured</i> records</ArticleTitle>
      <Abstract>
        <AbstractText Label="METHODS">An <b>example</b>.</AbstractText>
        <AbstractText>Another section.</AbstractText>
      </Abstract>
      <AuthorList>
        <Author><LastName>Lee</LastName><ForeName>Sam</ForeName></Author>
        <Author><CollectiveName>Study Group</CollectiveName></Author>
      </AuthorList>
    </Article>
  </MedlineCitation>
  <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1101/example</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle>
</PubmedArticleSet>"""


def preprint(doi="10.1101/example", **overrides):
    return {
        "doi": doi, "version": "2", "title": "Test preprint", "date": "2025-02-03",
        "authors": "Lee, Sam; Study Group", "abstract": "A short abstract.",
        "license": "cc_by", "category": "Computational Biology", **overrides,
    }


class AdapterTests(unittest.TestCase):
    def test_parse_pubmed(self):
        item, = parse_pubmed_efetch_xml(PUBMED_XML)
        self.assertEqual(item.source_uid, "pmid:12345")
        self.assertEqual(item.source_version, "2")
        self.assertEqual(item.title, "Test of structured records")
        self.assertEqual(item.published_at, "2025-02-03")
        self.assertEqual(item.authors, ("Sam Lee", "Study Group"))
        self.assertEqual(item.summary_text, "METHODS: An example.\nAnother section.")
        self.assertEqual(item.corpus_text, item.summary_text)
        self.assertEqual(item.license, "PubMed Abstract")
        self.assertEqual(item.metadata["doi"], "10.1101/example")
        with self.assertRaises(FrozenInstanceError):
            item.title = "changed"

    def test_pubmed_doi_ignores_references(self):
        xml = PUBMED_XML.replace(
            "<PubmedData>",
            '<PubmedData><ReferenceList><Reference><ArticleIdList>'
            '<ArticleId IdType="doi">10.1101/reference</ArticleId>'
            '</ArticleIdList></Reference></ReferenceList>',
        ).replace(
            "</Article>",
            '<ELocationID EIdType="doi" ValidYN="N">10.1101/invalid</ELocationID>'
            '<ELocationID EIdType="doi">10.1101/location</ELocationID></Article>',
        )
        item, = parse_pubmed_efetch_xml(xml)
        self.assertEqual(item.metadata["doi"], "10.1101/example")

        xml = xml.replace('<ArticleId IdType="doi">10.1101/example</ArticleId>', "")
        item, = parse_pubmed_efetch_xml(xml)
        self.assertEqual(item.metadata["doi"], "10.1101/location")

        xml = xml.replace('<ELocationID EIdType="doi">10.1101/location</ELocationID>', "")
        item, = parse_pubmed_efetch_xml(xml)
        self.assertNotIn("doi", item.metadata)

    def test_parse_biorxiv_and_fixture(self):
        item, = parse_biorxiv_payload({"collection": [preprint()]}, server="medRxiv")
        self.assertEqual(item.source_uid, "doi:10.1101/example@v2")
        self.assertEqual(item.source_kind, "medrxiv")
        self.assertEqual(item.url, "https://www.medrxiv.org/content/10.1101/examplev2")
        self.assertEqual(item.authors, ("Lee, Sam", "Study Group"))
        self.assertIn(item.summary_text, item.corpus_text)
        record = asdict(item)
        record["version"] = int(record.pop("source_version"))
        decisions = {item.source_uid: [{"decision": "REVIEW"}]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps({"items": [record], "fixture_decisions": decisions}), encoding="utf-8")
            self.assertEqual(load_fixture(path), ([item], decisions))

    @patch("grounded_kg.adapters.time.sleep")
    @patch("grounded_kg.adapters.urlopen")
    def test_pubmed_search_fetch_and_retry(self, urlopen, sleep):
        urlopen.side_effect = [
            HTTPError("https://example.org", 429, "throttled", {"Retry-After": "2"}, None),
            BytesIO(b"<eSearchResult><IdList><Id>12345</Id></IdList></eSearchResult>"),
            BytesIO(PUBMED_XML.encode("utf-8")),
        ]
        item, = PubMedAdapter(min_interval_seconds=0, retries=1).fetch("title & abstract", max_items=1)
        self.assertEqual(item.source_uid, "pmid:12345")
        search_request = urlopen.call_args_list[1].args[0]
        query = parse_qs(urlsplit(search_request.full_url).query)
        self.assertEqual(query["term"], ["title & abstract"])
        self.assertEqual(query["retmode"], ["xml"])
        fetch_request = urlopen.call_args.args[0]
        self.assertEqual(parse_qs(fetch_request.data.decode())["id"], ["12345"])
        sleep.assert_called_once_with(2.0)

    @patch("grounded_kg.adapters.time.sleep")
    @patch("grounded_kg.adapters.urlopen")
    def test_retry_incomplete_and_interrupted_responses(self, urlopen, sleep):
        class InterruptedResponse(BytesIO):
            def read(self):
                raise IncompleteRead(b"partial", 1)

        urlopen.side_effect = [
            InterruptedResponse(), ConnectionResetError(), TimeoutError(),
            BytesIO(b"<eSearchResult />"),
        ]
        adapter = PubMedAdapter(min_interval_seconds=0, retries=3)
        self.assertEqual(adapter.fetch("test"), [])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.5, 1.0, 2.0])

    @patch("grounded_kg.adapters.urlopen")
    def test_final_transport_error_has_controlled_message(self, urlopen):
        urlopen.side_effect = TimeoutError("raw transport detail")
        adapter = PubMedAdapter(min_interval_seconds=0, retries=0)
        with self.assertRaisesRegex(AdapterRequestError, r"^HTTP request failed \(TimeoutError\)$"):
            adapter.fetch("test")
        urlopen.assert_called_once()

    @patch("grounded_kg.adapters.urlopen")
    def test_biorxiv_filter_pagination_and_doi(self, urlopen):
        urlopen.side_effect = [
            BytesIO(json.dumps({"collection": [preprint(category="Other")], "messages": [{"total": "2"}]}).encode()),
            BytesIO(json.dumps({"collection": [preprint("10.1101/next")], "messages": [{"total": "2"}]}).encode()),
            BytesIO(json.dumps({"collection": [preprint()]}).encode()),
        ]
        adapter = BioRxivAdapter(min_interval_seconds=0)
        item, = adapter.fetch(
            "computational biology", start_date="2025-02-01", end_date="2025-02-04",
        )
        self.assertEqual(item.source_uid, "doi:10.1101/next@v2")
        self.assertTrue(urlopen.call_args.args[0].full_url.endswith("/2025-02-01/2025-02-04/1/json"))
        item, = adapter.fetch("https://doi.org/10.1101/example")
        self.assertEqual(item.source_uid, "doi:10.1101/example@v2")
        self.assertTrue(urlopen.call_args.args[0].full_url.endswith("/10.1101/example/na/json"))


if __name__ == "__main__":
    unittest.main()
