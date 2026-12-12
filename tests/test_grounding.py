import json
import subprocess
import sys
import traceback
import unittest
from unittest.mock import patch

from grounded_kg.judge import (
    DeterministicFixtureJudge,
    HeuristicExtractiveJudge,
    SubprocessCLIBackend,
    audit_grounding,
    distill_and_route,
    export_raw_claim_findings,
    verify_quote_in_corpus,
)


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "source_uid": "fixture:123",
            "source_kind": "fixture",
            "source_version": "1",
            "title": "Temperature stability in the test chamber",
            "url": "https://example.org/report",
            "corpus_text": (
                "The recorded temperature, after calibration, remained within five degrees "
                "of the specified test chamber range throughout all six runs."
            ),
        }
        self.decision = {
            "action": "create_concept",
            "decision_value": 8,
            "title": "Test chamber temperature",
            "core_idea": "Temperatures stayed within the calibration tolerance.",
            "claim_summary": "Temperature stayed within the specified range in the test chamber.",
            "evidence_quote": self.item["corpus_text"],
            "limits": "The recorded measurements cover six runs in one test chamber.",
            "audit_verdict": "verified",
        }

    def audit(self, **changes):
        audited, = audit_grounding(self.item, [{**self.decision, **changes}])
        return audited

    def route(self, *decisions, cap=3):
        backend = DeterministicFixtureJudge({self.item["source_uid"]: list(decisions)})
        return distill_and_route(
            self.item, [{"concept_id": "known"}], judge=backend, max_creates_per_source=cap,
        )

    def test_exact_quote_normalizes_punctuation_whitespace_and_case(self):
        audited = self.audit(evidence_quote="AFTER calibration\nremained within five degrees")
        self.assertEqual(audited["audit_status"], "verified")
        self.assertIs(audited["grounding_passed"], True)

    def test_four_gram_overlap_tolerates_a_minor_difference(self):
        audited = self.audit(evidence_quote=self.item["corpus_text"] + " End.")
        self.assertIs(audited["grounding_passed"], True)
        self.assertEqual(audited["quote_match_method"], "ngram_overlap")
        self.assertEqual(verify_quote_in_corpus("test chamber range", self.item["corpus_text"]),
                         (True, "exact_match"))

    def test_exact_quote_requires_whole_tokens(self):
        for quote, corpus in (
            ("estimated reaction", "underestimated reaction"),
            ("estimated reaction", "estimated reactions"),
            ("5 points below baseline", "-5 points below baseline"),
            ("the exact reading reached 5", "the exact reading reached 5%"),
        ):
            with self.subTest(quote=quote, corpus=corpus):
                self.assertEqual(verify_quote_in_corpus(quote, corpus), (False, "ungrounded_quote"))
        self.assertEqual(
            verify_quote_in_corpus(
                "Temperature was <= - 5 % below baseline",
                "TEMPERATURE was ≤ −5% below baseline.",
            ),
            (True, "exact_match"),
        )

    def test_approximate_quote_requires_matching_measurements_in_context(self):
        prefix = "After repeated calibration runs the carefully monitored "
        suffix = (
            " below the recorded baseline throughout every trial in the test chamber "
            "and the control apparatus remained stable throughout the entire inspection."
        )
        corpus = prefix + "reading stayed <= -5%" + suffix + " A different instrument recorded plus 5%."
        for measurement in ("< -5%", ">= -5%", "= -5%", "<= +5%", "<= 5%", "<= -5", "<= -6%", ""):
            quote = prefix + "reading stayed " + measurement + suffix
            with self.subTest(measurement=measurement):
                self.assertEqual(verify_quote_in_corpus(quote, corpus), (False, "ungrounded_quote"))
        quote = corpus.replace("entire inspection", "full inspection")
        self.assertEqual(verify_quote_in_corpus(quote, corpus), (True, "ngram_overlap"))

    def test_quote_outside_corpus_cannot_pass(self):
        self.item["summary_text"] = "The device was deemed safe for unrestricted use."
        audited = self.audit(evidence_quote=self.item["summary_text"])
        self.assertEqual(audited["quarantine_reason"], "ungrounded_quote")
        self.assertEqual(audited["audit_status"], "quarantined")
        self.assertIs(audited["grounding_passed"], False)

    def test_short_or_empty_evidence_fields_fail_closed(self):
        for field, value, reason in (
            ("evidence_quote", "after", "ungrounded_quote"),
            ("claim_summary", "Too short", "short_claim_summary"),
            ("limits", None, "short_limits"),
        ):
            with self.subTest(field=field):
                audited = self.audit(**{field: value})
                self.assertEqual(audited["quarantine_reason"], reason)
                self.assertIs(audited["grounding_passed"], False)

    def test_missing_or_unparseable_verdict_requires_review(self):
        for value in (None, "", " ", "not_checked", "unparseable", True):
            with self.subTest(value=value):
                audited = self.audit(audit_verdict=value)
                self.assertEqual(audited["audit_status"], "needs_review")
                self.assertEqual(audited["quarantine_reason"], "missing_audit_verdict")
                self.assertIs(audited["grounding_passed"], False)
        decision = dict(self.decision)
        del decision["audit_verdict"]
        self.assertEqual(audit_grounding(self.item, [decision])[0]["audit_status"], "needs_review")

    def test_audit_callable_supplies_explicit_verdict(self):
        decision = {**self.decision, "audit_verdict": None}
        audited, = audit_grounding(self.item, [decision], audit_fn=lambda *_: {"verdict": "passed"})
        self.assertIs(audited["grounding_passed"], True)
        rejected, = audit_grounding(self.item, [decision], audit_fn=lambda *_: "failed")
        self.assertEqual(rejected["audit_status"], "quarantined")

    def test_audit_does_not_approve_unknown_actions(self):
        audited = self.audit(action="unknown")
        self.assertEqual(audited["quarantine_reason"], "invalid_action")
        self.assertIs(audited["grounding_passed"], False)

    def test_merge_thresholds_and_capped_unknown_target_fallback(self):
        merge = {**self.decision, "action": "merge_evidence", "target_concept_id": "known"}
        unknown = {**merge, "target_concept_id": "missing"}
        low_merge, good_merge, low_create, unknown_at_seven, fallback, capped_fallback, capped_create = (
            self.route(
                {**merge, "decision_value": 6.9},
                {**merge, "decision_value": 7, "trace": {"example": True}},
                {**self.decision, "decision_value": 7.9},
                {**unknown, "decision_value": 7},
                unknown,
                unknown,
                self.decision,
                cap=1,
            )
        )
        self.assertEqual(low_merge["reason"], "below_threshold")
        self.assertEqual(low_create["reason"], "below_threshold")
        self.assertEqual(good_merge["action"], "merge_evidence")
        self.assertEqual(good_merge["trace"], {"example": True})
        self.assertEqual(unknown_at_seven["action"], "quarantined")
        self.assertEqual(fallback["action"], "create_concept")
        self.assertIsNone(fallback["target_concept_id"])
        self.assertEqual(capped_fallback["action"], "quarantined")
        self.assertEqual(capped_create["action"], "quarantined")

    def test_unknown_merge_can_create_from_claim_and_source_title(self):
        merge = {**self.decision, "action": "merge_evidence", "target_concept_id": "missing"}
        del merge["title"], merge["core_idea"]
        routed, = self.route(merge)
        self.assertEqual(routed["action"], "create_concept")
        self.assertEqual(routed["title"], self.item["title"])
        self.assertEqual(routed["core_idea"], merge["claim_summary"])

    def test_invalid_scores_quarantine(self):
        for score in (True, "9", float("nan"), float("inf"), 11):
            with self.subTest(score=score):
                routed, = self.route({**self.decision, "decision_value": score})
                self.assertEqual(routed["action"], "quarantined")
                self.assertIsNone(routed["decision_value"])

    def test_operational_failure_is_available_to_retry(self):
        def unavailable(item, candidates):
            raise OSError("temporary transport error")

        with self.assertRaises(OSError):
            distill_and_route(self.item, [], judge=unavailable)

    def test_heuristic_extracts_from_the_corpus(self):
        routed, = distill_and_route(self.item, [], judge=HeuristicExtractiveJudge())
        self.assertIn(routed["evidence_quote"], self.item["corpus_text"])
        self.assertIs(audit_grounding(self.item, [routed])[0]["grounding_passed"], True)

    def test_subprocess_backend_uses_stdin_stdout_json(self):
        command = [sys.executable, "-c", (
            "import json, sys; request = json.load(sys.stdin); "
            "assert request['source_item']['source_uid'] == 'fixture:123'; "
            "assert request['response_schema']['properties']['decisions']; "
            "print(json.dumps({'decisions': [{'action': 'skip_redundant'}]}))"
        )]
        routed, = distill_and_route(self.item, [], judge=SubprocessCLIBackend(command))
        self.assertEqual(routed["action"], "skip_redundant")

    def test_subprocess_failures_expose_only_backend_and_status_or_timeout(self):
        command = ["some-cli", "example-command-argument"]
        for failure, message in (
            (subprocess.CalledProcessError(
                7, command, output="example-stdout", stderr="example-stderr",
            ), "SubprocessCLIBackend exited with status 7"),
            (subprocess.TimeoutExpired(
                command, 3, output="example-stdout", stderr="example-stderr",
            ), "SubprocessCLIBackend timed out after 3 seconds"),
        ):
            with self.subTest(failure=type(failure)), patch(
                "grounded_kg.judge.subprocess.run", side_effect=failure,
            ):
                try:
                    SubprocessCLIBackend(command, timeout=3).judge(self.item, [])
                except RuntimeError as error:
                    self.assertEqual(str(error), message)
                    self.assertIsNone(error.__context__)
                    self.assertIsNone(error.__cause__)
                    formatted = "".join(traceback.format_exception(error))
                    for marker in (*command, "example-stdout", "example-stderr"):
                        self.assertNotIn(marker, formatted)
                else:
                    self.fail("Backend failure did not propagate")

    def test_raw_claim_export_is_json_ready_and_retains_audit_status(self):
        findings = export_raw_claim_findings(self.item, [
            self.audit(),
            self.audit(evidence_quote="A fabricated finding about the test chamber."),
        ])
        self.assertEqual(json.loads(json.dumps(findings, allow_nan=False)), findings)
        verified, quarantined = findings
        self.assertEqual(verified["source_uid"], self.item["source_uid"])
        self.assertEqual(verified["source_url"], self.item["url"])
        self.assertEqual(verified["claim_summary"], self.decision["claim_summary"])
        self.assertEqual(verified["evidence_quote"], self.decision["evidence_quote"])
        self.assertIs(verified["grounding_passed"], True)
        self.assertEqual(quarantined["quarantine_reason"], "ungrounded_quote")

    def test_claim_export_preserves_grounding_when_vault_needs_review(self):
        decision = {
            **self.audit(),
            "vault_outcome": "needs_review",
            "vault_reason": "unknown_target",
        }
        finding, = export_raw_claim_findings(self.item, [decision])
        self.assertEqual(finding["audit_status"], "needs_review")
        self.assertEqual(finding["audit_verdict"], "verified")
        self.assertIs(finding["grounding_passed"], True)
        self.assertEqual(finding["vault_outcome"], "needs_review")
        self.assertEqual(finding["vault_reason"], "unknown_target")
