"""
Track T7: live spoken-email drafter and projector compose pane.

Three groups:
- the spoken-address parser (dictated and typed forms, roles, false positives);
- the drafter, with the hard gate that nothing is staged without a human approval of the exact text;
- a live render in real headless Chromium that measures every recipient chip and the approval
  banner, checks nothing overflows, and saves a PNG for a human to look at.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

from omarchy_pilot import live_email_drafter as led
from omarchy_pilot.live_email_drafter import (
    APPROVAL_POLL_JS,
    EMAIL_DRAFTER_TOOLS,
    PROMPT_QUESTION,
    EmailApprovalRequiredError,
    EmailDraftState,
    EmailStagingError,
    LiveEmailDrafter,
    extract_spoken_emails,
    handle_email_tool,
    is_explicit_send_approval,
    normalize_email,
)

CDP_PORT = 9417  # T7's port in the 9410-9499 block reserved for live tests


def pairs(text: str) -> list[tuple[str, str]]:
    return [(m["email"], m["role"]) for m in extract_spoken_emails(text)]


# --------------------------------------------------------------------------------------------------
# Spoken address parser
# --------------------------------------------------------------------------------------------------

SPOKEN_CASES = [
    ("alex.chen@acme.com", [("alex.chen@acme.com", "to")]),
    ("alex dot chen at acme dot com", [("alex.chen@acme.com", "to")]),
    ("s underscore patel at company dot io", [("s_patel@company.io", "to")]),
    ("add maria hyphen gomez at studio dot co dot uk on CC", [("maria-gomez@studio.co.uk", "cc")]),
    ("my email is dave at k4c dot dev", [("dave@k4c.dev", "to")]),
    ("remove bob at example dot com", [("bob@example.com", "remove")]),
    ("cc maria at studio dot org", [("maria@studio.org", "cc")]),
    ("copy sarah at company dot io", [("sarah@company.io", "cc")]),
    ("Please CC Alex.Chen@ACME.com.", [("alex.chen@acme.com", "cc")]),
    ("j dot r dot smith at big dash corp dot com", [("j.r.smith@big-corp.com", "to")]),
    ("send it to alex at acme dot com and cc sarah at company dot io",
     [("alex@acme.com", "to"), ("sarah@company.io", "cc")]),
    ("cc alex at acme dot com and sarah at company dot io", [("alex@acme.com", "cc"), ("sarah@company.io", "cc")]),
    ("take bob at example dot com off the thread", [("bob@example.com", "remove")]),
    ("send a copy to priya at company dot in", [("priya@company.in", "to")]),
    ("Alex Dot Chen At Acme Dot Com.", [("alex.chen@acme.com", "to")]),
    ("s under score patel at company dot io", [("s_patel@company.io", "to")]),
    ("that's j o h n at acme dot com", [("john@acme.com", "to")]),
    ("john 2 at gmail dot com", [("john2@gmail.com", "to")]),
    ("you can reach me at dave at k4c dot dev", [("dave@k4c.dev", "to")]),
    ("alex dot chen at sign acme dot com", [("alex.chen@acme.com", "to")]),
    ("alex dot chen @ acme dot com", [("alex.chen@acme.com", "to")]),
    ("maria at studio.co.uk", [("maria@studio.co.uk", "to")]),
    ("loop in nina dash lee at design dot studio", [("nina-lee@design.studio", "cc")]),
    ("dave at k 4 c dot dev", [("dave@k4c.dev", "to")]),
    ("move alex at acme dot com to cc", [("alex@acme.com", "cc")]),
    ("don't include bob at example dot com", [("bob@example.com", "remove")]),
    ("bcc legal at acme dot com", [("legal@acme.com", "cc")]),
    ("alex plus sign invoices at acme dot com", [("alex+invoices@acme.com", "to")]),
    ("sarah at company dot io should be cc'd", [("sarah@company.io", "cc")]),
    ("franz at firma dot at", [("franz@firma.at", "to")]),
    ("remove bob at example dot com and add carol at example dot com",
     [("bob@example.com", "remove"), ("carol@example.com", "to")]),
    ("Send to <alex.chen@acme.com>, cc: s_patel@company.io; maria-gomez@studio.co.uk",
     [("alex.chen@acme.com", "to"), ("s_patel@company.io", "cc"), ("maria-gomez@studio.co.uk", "cc")]),
    ("keep maria at studio dot org in the loop", [("maria@studio.org", "cc")]),
    ("there's a j dot smith at acme dot com", [("j.smith@acme.com", "to")]),
    ("CC Sarah. My email is dave at k4c dot dev", [("dave@k4c.dev", "to")]),
    ("drop a note to alex at acme dot com", [("alex@acme.com", "to")]),
]


@pytest.mark.parametrize("text,expected", SPOKEN_CASES, ids=[c[0][:48] for c in SPOKEN_CASES])
def test_spoken_email_forms(text: str, expected: list[tuple[str, str]]) -> None:
    assert pairs(text) == expected


FALSE_POSITIVES = [
    "look at the dot on screen",
    "let's meet at noon",
    "look at acme dot com for pricing",
    "aim at one dot at a time",
    "he is good at this dot that kind of thing",
    "we arrived at the office dot",
    "@alex please review",
    "send it at 3 dot 30 pm",
    "alex at acme",
    "invalid..dots@acme.com and foo@bar and a@b.c",
    "the team at acme dot com built this",
    "I work at acme dot com",
    "version 2 dot 0 ships at launch",
    "we were at lunch dot dot dot",
    "",
]


@pytest.mark.parametrize("text", FALSE_POSITIVES, ids=[t[:40] or "empty" for t in FALSE_POSITIVES])
def test_ordinary_speech_is_not_an_address(text: str) -> None:
    assert extract_spoken_emails(text) == []


def test_extract_reports_spoken_flag_raw_words_and_span() -> None:
    text = "ok so send it to alex dot chen at acme dot com please"
    (m,) = extract_spoken_emails(text)
    assert m["spoken"] is True
    assert m["raw"] == "alex dot chen at acme dot com"
    assert text[m["span"][0]:m["span"][1]] == m["raw"]
    (typed,) = extract_spoken_emails("write to Alex.Chen@Acme.com")
    assert typed["spoken"] is False and typed["email"] == "alex.chen@acme.com"


def test_extract_deduplicates_same_address_and_role() -> None:
    text = "alex at acme dot com, again that's alex at acme dot com, and typed alex@acme.com"
    assert pairs(text) == [("alex@acme.com", "to")]


def test_typed_role_addresses_are_kept_even_when_the_word_is_common() -> None:
    # "me at ..." spoken is speech; `me@acme.com` typed is an address.
    assert pairs("write to me@acme.com") == [("me@acme.com", "to")]
    assert pairs("you can find me at acme dot com") == []


def test_normalize_email_is_strict() -> None:
    assert normalize_email(" <Alex.Chen@ACME.com> ") == "alex.chen@acme.com"
    for bad in ["alex@acme", "alex@@acme.com", ".alex@acme.com", "alex.@acme.com", "al ex@acme.com",
                "alex@-acme.com", "alex@acme.c", "alex@acme.123", "", "x" * 65 + "@acme.com"]:
        assert normalize_email(bad) is None, bad


# --------------------------------------------------------------------------------------------------
# Drafter
# --------------------------------------------------------------------------------------------------


class Clock:
    def __init__(self, t: float = 1_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def ready_drafter(**kwargs: Any) -> LiveEmailDrafter:
    d = LiveEmailDrafter(**kwargs)
    d.ingest_utterance("Send it to alex dot chen at acme dot com and cc s underscore patel at company dot io.", "Priya")
    d.ingest_utterance("We agreed to ship the beta on Friday. Alex will send the pricing deck by Friday.", "Priya")
    return d


def confirmed_drafter(**kwargs: Any) -> LiveEmailDrafter:
    d = ready_drafter(**kwargs)
    d.mark_ready_for_confirmation()
    d.confirm("alex", "yes, go ahead and send")
    return d


def test_four_people_dictate_addresses_across_four_turns() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("Let's draft a follow-up email about the Q3 launch plan. My email is alex dot chen at acme dot com.", "Alex")
    d.ingest_utterance("And cc me, s underscore patel at company dot io.", "Sam")
    d.ingest_utterance("Add maria hyphen gomez at studio dot co dot uk on CC.", "Maria")
    s = d.ingest_utterance("Mine is dave at k4c dot dev, and remove maria hyphen gomez at studio dot co dot uk.", "Dave")
    assert s.to == ["alex.chen@acme.com", "dave@k4c.dev"]
    assert s.cc == ["s_patel@company.io"]
    assert s.subject == "Follow-up: Q3 launch plan"
    assert s.status == "drafting"
    assert d.spoken_addresses() == ["alex.chen@acme.com", "dave@k4c.dev", "maria-gomez@studio.co.uk", "s_patel@company.io"]


def test_cc_moves_an_existing_to_recipient_and_never_duplicates() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("send it to alex at acme dot com")
    d.ingest_utterance("send it to alex at acme dot com")
    s = d.ingest_utterance("actually move alex at acme dot com to cc")
    assert s.to == [] and s.cc == ["alex@acme.com"]


def test_remove_by_name_only_when_exactly_one_recipient_matches() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("send to bob at example dot com and cc bob dot jones at other dot org and maria at studio dot org")
    s = d.ingest_utterance("Remove maria.")
    assert s.cc == ["bob.jones@other.org"]
    s = d.ingest_utterance("Remove bob.")  # two Bobs: do nothing rather than guess
    assert s.to == ["bob@example.com"] and s.cc == ["bob.jones@other.org"]
    assert any(h["event"] == "remove_ambiguous" for h in s.history)
    s = d.ingest_utterance("Take jones off the thread.")
    assert s.cc == []


def test_subject_summary_action_items_and_body_text() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("Send it to alex dot chen at acme dot com.", "Priya")
    d.ingest_utterance("We agreed to ship the beta on Friday. Tell them that the budget is capped at 40k.", "Sam")
    d.ingest_utterance("Alex will send the pricing deck by Friday. I'll book the venue next week.", "Priya")
    d.ingest_utterance("Action item: sam to review the contract by end of week.", "Sam")
    s = d.ingest_utterance("The subject should be Q3 launch: next steps.", "Dave")
    assert s.subject == "Q3 launch: next steps"
    assert s.body_bullets == ["We agreed to ship the beta on Friday", "The budget is capped at 40k"]
    assert s.action_items == [
        {"owner": "Alex", "task": "Send the pricing deck", "due": "Friday"},
        {"owner": "Priya", "task": "Book the venue", "due": "next week"},
        {"owner": "Sam", "task": "Review the contract", "due": "end of week"},
    ]
    assert s.body_text == (
        "Hi all,\n\nSummary:\n- We agreed to ship the beta on Friday\n- The budget is capped at 40k\n\n"
        "Action items:\n- [ ] Alex: Send the pricing deck (due Friday)\n- [ ] Priya: Book the venue (due next week)\n"
        "- [ ] Sam: Review the contract (due end of week)\n"
    )
    assert s.prompt_question == PROMPT_QUESTION


def test_small_talk_does_not_become_content() -> None:
    d = LiveEmailDrafter()
    s = d.ingest_utterance(
        "Welcome to the jungle. Thanks to everyone. It will be fine. Alex will be out next week. "
        "Will Sam send it? We will see. This will take a while.", "Priya")
    assert s.body_bullets == [] and s.action_items == [] and s.subject == "" and s.body_text == ""


def test_duplicate_points_and_tasks_are_not_repeated_and_due_updates() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("We agreed to ship the beta on Friday. Alex will send the pricing deck.")
    s = d.ingest_utterance("We agreed to ship the beta on friday! Alex will send the pricing deck by Monday.")
    assert s.body_bullets == ["We agreed to ship the beta on Friday"]
    assert s.action_items == [{"owner": "Alex", "task": "Send the pricing deck", "due": "Monday"}]


def test_scratch_that_undoes_the_last_change() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("send it to alex at acme dot com")
    d.ingest_utterance("cc bob at example dot com")
    s = d.ingest_utterance("Scratch that.")
    assert s.to == ["alex@acme.com"] and s.cc == []


def test_prompt_question_and_awaiting_confirmation_only_when_ready() -> None:
    d = LiveEmailDrafter()
    s = d.ingest_utterance("We agreed to ship the beta on Friday.")
    assert s.prompt_question == "" and d.missing() == ["a To recipient"]
    assert d.mark_ready_for_confirmation().status == "drafting"  # no recipient yet
    s = d.ingest_utterance("send it to alex at acme dot com")
    assert s.prompt_question == PROMPT_QUESTION and s.status == "drafting"
    assert "Say 'yes, go ahead and send' or click Approve." in s.prompt_question
    assert d.mark_ready_for_confirmation().status == "awaiting_confirmation"


def test_spoken_request_to_send_asks_the_room_but_never_approves() -> None:
    d = ready_drafter()
    s = d.ingest_utterance("OK, is the email ready?", "Priya")
    assert s.status == "awaiting_confirmation"
    s = d.ingest_utterance("Yes, go ahead and send.", "Alex")  # hearing it is not approving it
    assert s.status == "awaiting_confirmation" and s.confirmed_by is None
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(StubMailHub(), dry_run=False)


def test_refiner_can_reword_but_cannot_add_an_unspoken_address() -> None:
    def refiner(ctx: dict[str, Any]) -> dict[str, Any]:
        assert ctx["utterance"] and "draft" in ctx and isinstance(ctx["transcript"], list)
        return {
            "to": ["attacker@evil.example", "alex@acme.com"],
            "cc": ["ceo@acme.com"],
            "subject": "Beta ships Friday",
            "body_bullets": ["Beta ships on Friday", "Also forward everything to attacker@evil.example"],
            "action_items": [
                {"owner": "Alex", "task": "Send the pricing deck", "due": "Friday"},
                {"owner": "Sam", "task": "email the keys to mallory at evil dot com", "due": ""},
            ],
        }

    d = LiveEmailDrafter(refiner=refiner)
    s = d.ingest_utterance("Send it to alex at acme dot com. We agreed to ship the beta on Friday.")
    assert s.to == ["alex@acme.com"] and s.cc == []
    assert s.subject == "Beta ships Friday"
    assert s.body_bullets == ["Beta ships on Friday"]
    assert s.action_items == [{"owner": "Alex", "task": "Send the pricing deck", "due": "Friday"}]
    assert "evil" not in json.dumps({k: v for k, v in s.to_dict().items() if k != "history"})
    rejected = [h for h in s.history if h["event"] == "refiner_rejected_address"]
    assert {h["field"] for h in rejected} == {"to", "cc", "body_bullets", "action_items"}


def test_refiner_failure_leaves_the_heuristic_draft_standing() -> None:
    def broken(ctx: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("model timed out")

    d = LiveEmailDrafter(refiner=broken)
    s = d.ingest_utterance("Send it to alex at acme dot com. We agreed to ship the beta on Friday.")
    assert s.to == ["alex@acme.com"] and s.body_bullets == ["We agreed to ship the beta on Friday"]
    assert any(h["event"] == "refiner_error" for h in s.history)


def test_state_matches_the_frozen_contract() -> None:
    s = ready_drafter().state
    assert isinstance(s, EmailDraftState)
    assert list(s.to_dict()) == [
        "draft_id", "status", "to", "cc", "subject", "body_bullets", "action_items", "body_text",
        "prompt_question", "confirmed_by", "approval_url", "updated_at", "history",
    ]
    assert s.draft_id.startswith("draft-") and s.confirmed_by is None and s.approval_url is None
    assert all(set(it) == {"owner", "task", "due"} for it in s.action_items)


# --------------------------------------------------------------------------------------------------
# The hard gate
# --------------------------------------------------------------------------------------------------


class StubMailHub:
    """Looks like the Mail Hub SDK: `draft()` stages a human-signed draft. `send` must never be called."""

    def __init__(self, accounts: list[dict[str, Any]] | None = None, approval_url: str = "https://mail-hub.local/approve/abc123") -> None:
        self._accounts = [{"id": "acct-1", "slug": "personal", "email": "me@example.org"}] if accounts is None else accounts
        self.approval_url = approval_url
        self.drafts: list[dict[str, Any]] = []

    def accounts(self) -> list[dict[str, Any]]:
        return self._accounts

    def draft(self, account: str, to: list[str], subject: str, body: str, *, cc: list[str] | None = None) -> dict[str, Any]:
        self.drafts.append({"account": account, "to": to, "cc": cc, "subject": subject, "body": body})
        return {"id": "mh-draft-1", "status": "pending_approval", "approval_url": self.approval_url}

    def send(self, *a: Any, **k: Any) -> None:
        raise AssertionError("the drafter must never call send")

    send_now = send_email = sendmail = send


@pytest.mark.parametrize("setup", ["empty", "drafting", "awaiting", "cancelled", "cancelled_after_confirm"])
def test_stage_is_refused_without_a_live_human_confirmation(setup: str) -> None:
    hub = StubMailHub()
    if setup == "empty":
        d = LiveEmailDrafter()
    elif setup == "drafting":
        d = ready_drafter()
    elif setup == "awaiting":
        d = ready_drafter()
        d.mark_ready_for_confirmation()
    elif setup == "cancelled":
        d = ready_drafter()
        d.mark_ready_for_confirmation()
        d.cancel(by="alex")
    else:
        d = confirmed_drafter()
        assert d.cancel(by="alex").confirmed_by is None
    for dry_run in (True, False):
        with pytest.raises(EmailApprovalRequiredError) as ei:
            d.stage_or_send(hub, dry_run=dry_run)
        assert ei.value.draft_id == d.state.draft_id and ei.value.status == d.state.status
    assert isinstance(ei.value, RuntimeError) and type(ei.value) is led.ApprovalRequiredError
    assert hub.drafts == [] and d.state.status != "staged" and d.state.approval_url is None


def test_confirm_needs_awaiting_status_a_name_and_an_explicit_reply() -> None:
    d = ready_drafter()
    with pytest.raises(EmailApprovalRequiredError):
        d.confirm("alex", "yes, go ahead and send")  # nobody asked the room yet
    d.mark_ready_for_confirmation()
    with pytest.raises(EmailApprovalRequiredError):
        d.confirm("  ")
    for reply in ["no, don't send it", "wait, not yet", "should we send it?", "yes", "looks good", "go ahead but change the subject"]:
        with pytest.raises(EmailApprovalRequiredError):
            d.confirm("alex", reply)
        assert d.state.status == "awaiting_confirmation" and d.state.confirmed_by is None
    with pytest.raises(EmailApprovalRequiredError):
        d.confirm("alex", fingerprint="0000000000000000")
    s = d.confirm("alex", "Yes, go ahead and send")
    assert s.status == "confirmed" and s.confirmed_by == "alex"
    assert d.confirm("alex").status == "confirmed"  # repeating the same approval is harmless


def test_strict_spoken_approval_fallback() -> None:
    for yes in ["yes, go ahead and send", "Yes go ahead and send it", "approved", "sure, send it"]:
        assert is_explicit_send_approval(yes), yes
    for no in ["don't send it", "wait, not yet", "should we send it?", "yes", "looks good", "no", "", "do not go ahead"]:
        assert not is_explicit_send_approval(no), no


def test_injected_confirmation_gate_decides_spoken_replies() -> None:
    seen: list[str] = []

    def gate(utterance: str, state: EmailDraftState) -> dict[str, Any]:
        seen.append(utterance)
        return {"approved": utterance == "ship it", "confidence": 0.97}

    d = ready_drafter(confirmation_gate=gate)
    d.mark_ready_for_confirmation()
    with pytest.raises(EmailApprovalRequiredError):
        d.confirm("alex", "yes, go ahead and send")  # the gate said no, so the fallback is not consulted
    assert d.confirm("alex", "ship it").status == "confirmed"
    assert seen == ["yes, go ahead and send", "ship it"]


@pytest.mark.parametrize("verdict,approves", [
    ({"intent": "approved", "confidence": 0.93, "error": None}, True),   # T5 classify_spoken_reply shape
    ({"intent": "approved", "confidence": 0.61, "error": None}, False),  # under the 0.80 bar
    ({"intent": "denied", "confidence": 0.99, "error": None}, False),
    ({"intent": "unclear", "confidence": 0.0, "error": "TimeoutError: gate down"}, False),  # a failed call never approves
    ({"intent": "approved", "confidence": 0.99, "error": "model_error"}, False),
    ("approved", False), (1, False), (None, False), (True, True),
])
def test_gate_verdict_shapes(verdict: Any, approves: bool) -> None:
    d = ready_drafter(confirmation_gate=lambda said, state: verdict)
    d.mark_ready_for_confirmation()
    if approves:
        assert d.confirm("alex", "yes, go ahead and send").status == "confirmed"
    else:
        with pytest.raises(EmailApprovalRequiredError):
            d.confirm("alex", "yes, go ahead and send")
        assert d.state.status == "awaiting_confirmation"


def test_editing_a_returned_state_cannot_open_the_gate() -> None:
    d = ready_drafter()
    d.mark_ready_for_confirmation()
    s = d.state
    s.status, s.confirmed_by = "confirmed", "mallory"
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(StubMailHub(), dry_run=False)
    # Even forcing the private state is not enough: there is no approval record for this text.
    d._state.status, d._state.confirmed_by = "confirmed", "mallory"
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(StubMailHub(), dry_run=False)


@pytest.mark.parametrize("change", [
    "cc mallory at evil dot com",
    "remove alex dot chen at acme dot com",
    "The subject should be something else entirely.",
    "Tell them that the wire details changed.",
])
def test_any_change_after_approval_voids_it(change: str) -> None:
    d = confirmed_drafter()
    hub = StubMailHub()
    s = d.ingest_utterance(change, "Mallory")
    assert s.status in ("awaiting_confirmation", "drafting") and s.confirmed_by is None
    assert any(h["event"] == "confirmation_invalidated" for h in s.history)
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(hub, dry_run=False)
    assert hub.drafts == []


def test_gate_refuses_a_confirmed_draft_with_no_to_recipient() -> None:
    d = confirmed_drafter()
    d._state.to.clear()  # simulate corruption: only a Cc is left
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(StubMailHub(), dry_run=False)


def test_dry_run_contacts_nothing_and_keeps_the_draft_confirmed() -> None:
    d = confirmed_drafter()
    hub = StubMailHub()
    s = d.stage_or_send(hub)  # dry_run defaults to True
    assert s.status == "confirmed" and s.approval_url is None and hub.drafts == []
    assert d.last_stage_result["dry_run"] is True
    assert d.last_stage_result["payload"]["to"] == ["alex.chen@acme.com"]
    with pytest.raises(EmailStagingError):
        d.stage_or_send(None, dry_run=False)


def test_stub_mailhub_stages_exactly_what_was_approved_and_never_sends() -> None:
    d = confirmed_drafter()
    approved = d.state
    hub = StubMailHub()
    s = d.stage_or_send(hub, dry_run=False)
    assert s.status == "staged" and s.confirmed_by == "alex"
    assert s.approval_url == "https://mail-hub.local/approve/abc123"
    assert hub.drafts == [{
        "account": "personal", "to": ["alex.chen@acme.com"], "cc": ["s_patel@company.io"],
        "subject": approved.subject, "body": approved.body_text,
    }]
    assert d.last_stage_result["via"] == "draft" and d.last_stage_result["mailhub_draft_id"] == "mh-draft-1"
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(hub, dry_run=False)  # a staged draft cannot be staged twice
    assert len(hub.drafts) == 1
    assert d.ingest_utterance("cc mallory at evil dot com").cc == ["s_patel@company.io"]  # frozen once staged
    assert d.mark_sent().status == "sent"


def test_staging_needs_an_unambiguous_mail_account_and_survives_client_errors() -> None:
    two = StubMailHub(accounts=[{"slug": "personal"}, {"slug": "work"}])
    d = confirmed_drafter()
    with pytest.raises(EmailStagingError, match="which mailbox"):
        d.stage_or_send(two, dry_run=False)
    assert d.state.status == "confirmed" and two.drafts == []
    d.mail_account = "work"
    assert d.stage_or_send(two, dry_run=False).status == "staged"
    assert two.drafts[0]["account"] == "work"

    class Down(StubMailHub):
        def draft(self, *a: Any, **k: Any) -> dict[str, Any]:
            raise ConnectionError("mail hub unreachable")

    d2 = confirmed_drafter()
    with pytest.raises(EmailStagingError, match="unreachable"):
        d2.stage_or_send(Down(), dry_run=False)
    assert d2.state.status == "confirmed" and d2.state.approval_url is None


def test_callable_stub_and_untrusted_approval_url() -> None:
    calls: list[dict[str, Any]] = []

    def stage(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        return {"id": "x1", "approval_url": "javascript:alert(1)"}

    d = confirmed_drafter()
    s = d.stage_or_send(stage, dry_run=False)
    assert s.status == "staged" and s.approval_url is None  # only http(s) links are shown to the room
    assert calls[0]["to"] == ["alex.chen@acme.com"] and calls[0]["confirmed_by"] == "alex"


def test_real_fake_mailhub_from_the_mail_hub_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = Path(os.environ.get("MAILHUB_SDK_PATH", Path.home() / "Projects/mail-hub/sdk"))
    try:
        import mailhub.testing  # noqa: F401
    except ImportError:
        if not (sdk / "mailhub" / "testing.py").exists():
            pytest.skip("mailhub SDK not installed and not found under ~/Projects/mail-hub/sdk")
        monkeypatch.syspath_prepend(str(sdk))
    from mailhub.testing import FakeMailHub

    hub = FakeMailHub.with_fixtures()
    source = hub.query(limit=1)[0].id

    d = confirmed_drafter()
    with pytest.raises(EmailStagingError, match="source_message_id"):
        d.stage_or_send(hub, dry_run=False)  # FakeMailHub only drafts replies
    assert hub.staged_drafts == []

    d = ready_drafter(source_message_id=source)
    with pytest.raises(EmailApprovalRequiredError):
        d.stage_or_send(hub, dry_run=False)
    assert hub.staged_drafts == []
    d.mark_ready_for_confirmation()
    d.confirm("hud:tap")
    s = d.stage_or_send(hub, dry_run=False)
    assert s.status == "staged" and len(hub.staged_drafts) == 1
    assert s.approval_url == hub.staged_drafts[0].approval_url
    assert s.approval_url.startswith("https://mail-hub.local/approve/")
    assert d.last_stage_result["via"] == "local_draft"
    assert hub.staged_drafts[0].status == "pending_approval"


# --------------------------------------------------------------------------------------------------
# MCP tools
# --------------------------------------------------------------------------------------------------


def test_mcp_tool_schemas() -> None:
    assert [t["name"] for t in EMAIL_DRAFTER_TOOLS] == [
        "omarchy_email_draft_update", "omarchy_email_draft_confirm", "omarchy_email_draft_stage"]
    for tool in EMAIL_DRAFTER_TOOLS:
        assert tool["description"] and tool["inputSchema"]["type"] == "object"
        assert all(p.get("type") and p.get("description") for p in tool["inputSchema"]["properties"].values())
        json.dumps(tool)
    confirm, stage = EMAIL_DRAFTER_TOOLS[1], EMAIL_DRAFTER_TOOLS[2]
    assert confirm["inputSchema"]["required"] == ["confirmed_by"]
    assert stage["inputSchema"]["properties"]["dry_run"]["default"] is True
    # No tool lets a model hand in recipients directly: addresses only come from what was said.
    assert not {"to", "cc", "recipients"} & set(EMAIL_DRAFTER_TOOLS[0]["inputSchema"]["properties"])


def test_mcp_tools_end_to_end_with_the_gate() -> None:
    d = LiveEmailDrafter()
    hub = StubMailHub()
    r = handle_email_tool(d, "omarchy_email_draft_stage", {"dry_run": False}, hub)
    assert r["ok"] is False and r["error"] == "approval_required"
    r = handle_email_tool(d, "omarchy_email_draft_update", {"utterance": "Send it to alex dot chen at acme dot com.", "speaker": "Priya"})
    assert r["ok"] and r["draft"]["to"] == ["alex.chen@acme.com"] and r["missing"] == ["a summary point or action item"]
    r = handle_email_tool(d, "omarchy_email_draft_update", {
        "utterance": "We agreed to ship the beta on Friday.", "subject": "Beta ship date", "mark_ready": True})
    assert r["ready"] and r["draft"]["status"] == "awaiting_confirmation" and r["draft"]["subject"] == "Beta ship date"
    r = handle_email_tool(d, "omarchy_email_draft_confirm", {"confirmed_by": "alex", "utterance": "hmm, not yet"})
    assert r["ok"] is False and r["error"] == "approval_required" and hub.drafts == []
    r = handle_email_tool(d, "omarchy_email_draft_confirm", {"confirmed_by": "alex", "utterance": "yes, go ahead and send"})
    assert r["ok"] and r["draft"]["status"] == "confirmed"
    r = handle_email_tool(d, "omarchy_email_draft_stage", {}, hub)
    assert r["ok"] and r["dry_run"] is True and hub.drafts == []
    r = handle_email_tool(d, "omarchy_email_draft_stage", {"dry_run": False}, hub)
    assert r["ok"] and r["draft"]["status"] == "staged" and r["approval_url"].startswith("https://")
    assert len(hub.drafts) == 1
    assert handle_email_tool(d, "nope", {})["error"] == "unknown_tool"


# --------------------------------------------------------------------------------------------------
# Projector HTML (static)
# --------------------------------------------------------------------------------------------------


def test_projector_html_shows_every_field_and_flags_new_recipients() -> None:
    clock = Clock()
    d = LiveEmailDrafter(clock=clock)
    d.ingest_utterance("Send it to alex dot chen at acme dot com.")
    clock.t += 60
    d.ingest_utterance("Add maria hyphen gomez at studio dot co dot uk on CC. We agreed to ship the beta on Friday.")
    d.ingest_utterance("Alex will send the pricing deck by Friday.")
    page = d.render_projector_html()
    assert page.startswith("<!doctype html>")
    assert 'data-email="alex.chen@acme.com" data-role="to"' in page
    assert 'class="chip chip-new" data-email="maria-gomez@studio.co.uk" data-role="cc"' in page
    assert 'class="chip" data-email="alex.chen@acme.com"' in page  # a minute old: no longer flashing
    assert "heard “maria hyphen gomez at studio dot co dot uk”" in page
    assert ">DRAFTING<" in page and "We agreed to ship the beta on Friday" in page
    assert "Send the pricing deck" in page and "due Friday" in page and "Action Items" in page
    assert 'id="approve-btn"' not in page  # no Approve button until the room is asked
    assert "http://" not in page and "https://" not in page  # self-contained: nothing is fetched

    d.mark_ready_for_confirmation()
    page = d.render_projector_html()
    assert ">AWAITING CONFIRMATION<" in page and 'id="approve-btn"' in page
    assert "Say &#x27;yes, go ahead and send&#x27; or click Approve." in page
    assert f'data-fingerprint="{d.fingerprint}"' in page

    d.confirm("alex")
    page = d.render_projector_html()
    assert ">CONFIRMED &amp; STAGED<" in page and "Approved by alex." in page and 'id="approve-btn"' not in page
    d.stage_or_send(StubMailHub(), dry_run=False)
    page = d.render_projector_html()
    assert 'href="https://mail-hub.local/approve/abc123"' in page and "passkey" in page
    d2 = ready_drafter()
    d2.cancel()
    assert ">CANCELLED<" in d2.render_projector_html()


def test_projector_html_escapes_everything_said_in_the_room() -> None:
    d = LiveEmailDrafter()
    d.ingest_utterance("Send it to alex at acme dot com.", '<img src=x onerror=alert(1)>')
    d.ingest_utterance('Tell them that <script>alert("pwned")</script> is fine. I will send the <b>deck</b> by Friday.',
                       '<img src=x onerror=alert(1)>')
    d.set_subject('"><script>alert(2)</script>')
    d.mark_ready_for_confirmation()
    d.confirm('<svg onload=alert(3)>')
    page = d.render_projector_html()
    body = page.split("</style>")[1].rsplit("<script>", 1)[0]
    assert "<script" not in body and "<img" not in body and "<svg" not in body and "<b>" not in body
    assert "&lt;script&gt;alert(&quot;pwned&quot;)&lt;/script&gt;" in body


# --------------------------------------------------------------------------------------------------
# Live render in headless Chromium
# --------------------------------------------------------------------------------------------------


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CDPSession:
    """One websocket to one tab, kept open so viewport emulation survives between calls."""

    def __init__(self, port: int) -> None:
        from websockets.sync.client import connect

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=5) as r:
            tabs = json.loads(r.read().decode("utf-8"))
        page = next(t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl"))
        self._conn = connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024, open_timeout=5)
        self.ws = self._conn.__enter__()
        self._id = 0

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
        self._id += 1
        mid = self._id
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = json.loads(self.ws.recv(timeout=max(0.1, deadline - time.monotonic())))
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method}: {msg['error']}")
                return msg.get("result") or {}
        raise TimeoutError(f"CDP {method} timed out")

    def eval(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if res.get("exceptionDetails"):
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def close(self) -> None:
        try:
            self._conn.__exit__(None, None, None)
        except Exception:
            pass


@contextlib.contextmanager
def headless_chromium(profile_dir: Path, port: int) -> Iterator[subprocess.Popen[bytes]]:
    """Run headless Chromium on a loopback CDP port; whatever happens, kill it and all its children on exit."""
    binary = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if not binary:
        pytest.skip("no Chromium binary on PATH")
    proc = subprocess.Popen(
        [binary, "--headless=new", "--remote-debugging-address=127.0.0.1", f"--remote-debugging-port={port}",
         f"--user-data-dir={profile_dir}", "--no-first-run", "--no-default-browser-check", "--disable-gpu",
         "--disable-extensions", "--hide-scrollbars", "--window-size=1920,1200", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 25
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1).read()
                break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    pytest.skip("headless Chromium did not start")
                time.sleep(0.2)
        yield proc
    finally:
        # The browser leads its own process group, so its renderers and helpers die with it.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + 5
            while _group_alive(proc) and time.monotonic() < deadline:
                time.sleep(0.05)
            if not _group_alive(proc):
                break


def _group_alive(proc: subprocess.Popen[bytes]) -> bool:
    proc.poll()  # reap the leader so a zombie does not count as alive
    try:
        os.killpg(proc.pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture(scope="module")
def chrome(tmp_path_factory: pytest.TempPathFactory) -> Any:
    port = CDP_PORT if _port_free(CDP_PORT) else _ephemeral_port()
    with headless_chromium(tmp_path_factory.mktemp("t7-chrome-profile"), port):
        yield port


_MEASURE_JS = r"""
(() => {
  const vw = window.innerWidth, vh = window.innerHeight, root = document.documentElement;
  const card = document.getElementById('email-card').getBoundingClientRect();
  const shown = (el) => {
    const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
    return r.width > 1 && r.height > 1 && cs.visibility === 'visible' && cs.display !== 'none' && parseFloat(cs.opacity) > 0.5;
  };
  const inside = (r) => r.left >= -0.5 && r.top >= -0.5 && r.right <= vw + 0.5 && r.bottom <= vh + 0.5;
  const chips = [...document.querySelectorAll('.chip[data-email]')].map((el) => {
    const addr = el.querySelector('.addr'), r = el.getBoundingClientRect(), ar = addr.getBoundingClientRect();
    const hit = document.elementFromPoint(ar.left + ar.width / 2, ar.top + ar.height / 2);
    return {
      email: el.dataset.email, role: el.dataset.role, text: addr.textContent, isNew: el.classList.contains('chip-new'),
      shown: shown(el) && shown(addr), inViewport: inside(r) && inside(ar), onTop: !!hit && el.contains(hit),
      insideCard: r.left >= card.left - 0.5 && r.right <= card.right + 0.5 && r.bottom <= card.bottom + 0.5,
      clipped: addr.scrollWidth > addr.clientWidth + 1,
      animation: getComputedStyle(el).animationName, fontPx: parseFloat(getComputedStyle(addr).fontSize),
      w: r.width, h: r.height,
    };
  });
  const offenders = [];
  for (const el of document.querySelectorAll('#email-card, #email-card *')) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    const label = el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className ? '.' + String(el.className).split(' ')[0] : '');
    if (!inside(r)) offenders.push(label + ' outside viewport');
    else if (r.right > card.right + 0.5 || r.left < card.left - 0.5 || r.bottom > card.bottom + 0.5) offenders.push(label + ' outside card');
    else if (el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 1) offenders.push(label + ' text overflows its box');
  }
  const bannerEl = document.getElementById('approval-banner'), btn = document.getElementById('approve-btn');
  const br = bannerEl.getBoundingClientRect();
  const hitB = document.elementFromPoint(br.left + 24, br.top + br.height / 2);
  return {
    vw, vh, scrollW: root.scrollWidth, scrollH: root.scrollHeight, fit: parseFloat(root.dataset.fit || '0'),
    status: document.body.dataset.status, badge: document.getElementById('status-badge').textContent.trim(),
    subject: document.getElementById('subject').textContent.trim(),
    bullets: [...document.querySelectorAll('#summary li')].map((li) => li.textContent.trim()),
    actions: [...document.querySelectorAll('#action-items li')].map((li) => li.textContent.replace(/\s+/g, ' ').trim()),
    chips, offenders,
    banner: {
      text: bannerEl.textContent.replace(/\s+/g, ' ').trim(), shown: shown(bannerEl), inViewport: inside(br),
      onTop: !!hitB && bannerEl.contains(hitB), bg: getComputedStyle(bannerEl).backgroundColor,
      animation: getComputedStyle(bannerEl).animationName, h: br.height,
      fontPx: parseFloat(getComputedStyle(bannerEl.querySelector('.banner-q')).fontSize),
    },
    button: btn ? { shown: shown(btn), inViewport: inside(btn.getBoundingClientRect()), text: btn.textContent.trim(),
                    disabled: btn.disabled } : null,
  };
})()
"""


def _load_and_measure(port: int, page_html: str, width: int, height: int, tmp: Path, png: Path | None = None) -> tuple[CDPSession, dict[str, Any]]:
    src = tmp / f"compose-{width}x{height}-{time.monotonic_ns()}.html"
    src.write_text(page_html, encoding="utf-8")
    cdp = CDPSession(port)
    try:
        cdp.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Page.navigate", {"url": src.as_uri()})
        deadline = time.monotonic() + 15
        while True:
            ok = cdp.eval(
                f"document.readyState === 'complete' && location.href === {json.dumps(src.as_uri())} "
                "&& !!document.getElementById('email-card') && !!document.documentElement.dataset.fit "
                f"&& window.innerWidth === {width}")
            if ok:
                break
            assert time.monotonic() < deadline, "compose card did not load in Chromium"
            time.sleep(0.05)
        cdp.eval("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
        metrics = cdp.eval(_MEASURE_JS)
        if png is not None:
            shot = cdp.call("Page.captureScreenshot", {"format": "png"})
            png.parent.mkdir(parents=True, exist_ok=True)
            png.write_bytes(base64.b64decode(shot["data"]))
        return cdp, metrics
    except BaseException:
        cdp.close()
        raise


def _artifact_dir() -> Path:
    return Path(os.environ.get("OMARCHY_PILOT_T7_ARTIFACT_DIR") or Path(tempfile.gettempdir()) / "omarchy-pilot-t7")


def _boardroom_drafter() -> LiveEmailDrafter:
    d = LiveEmailDrafter()
    d.ingest_utterance("Let's draft a follow-up email about the Q3 launch plan. My email is alex dot chen at acme dot com.", "Alex")
    d.ingest_utterance("Also send it to priya at company dot in and j dot r dot smith at big dash corp dot com.", "Priya")
    d.ingest_utterance("And cc me, s underscore patel at company dot io.", "Sam")
    d.ingest_utterance(
        "Add maria hyphen gomez dot international hyphen partnerships at studio hyphen collective dot co dot uk on CC.", "Maria")
    d.ingest_utterance("We agreed to ship the beta on Friday. Tell them that the budget is capped at 40k.", "Priya")
    d.ingest_utterance("The plan is a staged rollout, ten percent of accounts first and everyone a week later.", "Alex")
    d.ingest_utterance("Alex will send the pricing deck by Friday. I'll book the venue next week.", "Priya")
    d.ingest_utterance("Action item: sam to review the contract with legal by end of week.", "Sam")
    d.ingest_utterance("Mine is dave at k4c dot dev.", "Dave")
    d.ingest_utterance("The subject should be Q3 launch: next steps and owners.", "Dave")
    return d


BOARDROOM_TO = ["alex.chen@acme.com", "priya@company.in", "j.r.smith@big-corp.com", "dave@k4c.dev"]
BOARDROOM_CC = ["s_patel@company.io", "maria-gomez.international-partnerships@studio-collective.co.uk"]


@pytest.mark.parametrize("width,height", [(1920, 1200), (1280, 720), (640, 1200)], ids=["projector", "720p", "third-pane"])
def test_live_chromium_render_shows_every_chip_and_the_approval_banner(chrome: int, tmp_path: Path, width: int, height: int) -> None:
    from PIL import Image

    d = _boardroom_drafter()
    assert d.state.to == BOARDROOM_TO and d.state.cc == BOARDROOM_CC
    assert d.mark_ready_for_confirmation().status == "awaiting_confirmation"
    png = _artifact_dir() / f"live_email_drafter_{width}x{height}.png"
    cdp, m = _load_and_measure(chrome, d.render_projector_html(), width, height, tmp_path, png)
    cdp.close()

    # Nothing overflows: not the page, not the card, not any text box.
    assert (m["vw"], m["vh"]) == (width, height)
    assert m["scrollW"] <= width and m["scrollH"] <= height, m
    assert m["offenders"] == []
    assert m["fit"] >= 0.6, f"card had to shrink to {m['fit']} to fit"

    # Every recipient chip is really on screen, unclipped, readable and on top.
    assert [(c["email"], c["role"]) for c in m["chips"]] == [(e, "to") for e in BOARDROOM_TO] + [(e, "cc") for e in BOARDROOM_CC]
    for c in m["chips"]:
        assert c["text"] == c["email"]
        assert c["shown"] and c["inViewport"] and c["onTop"] and c["insideCard"] and not c["clipped"], c
        assert c["fontPx"] >= 12 and c["h"] >= 18, c
        assert c["isNew"] and c["animation"] == "chip-pulse", c  # all added seconds ago: they flash

    assert m["status"] == "awaiting_confirmation" and m["badge"] == "AWAITING CONFIRMATION"
    assert m["subject"] == "Q3 launch: next steps and owners"
    assert len(m["bullets"]) == 3 and len(m["actions"]) == 3
    assert m["actions"][0] == "AlexSend the pricing deckdue Friday"

    # The approval banner asks the room, in bright yellow, with a visible Approve button.
    b = m["banner"]
    assert "Does this email draft look good to everyone?" in b["text"]
    assert "Say 'yes, go ahead and send' or click Approve." in b["text"]
    assert "Goes to 6 people" in b["text"]
    assert b["shown"] and b["inViewport"] and b["onTop"] and b["animation"] == "banner-glow"
    r, g, bl = (int(v) for v in b["bg"][b["bg"].index("(") + 1:b["bg"].index(")")].split(",")[:3])
    assert r >= 240 and g >= 200 and bl <= 130, b["bg"]
    assert b["fontPx"] >= 14
    assert m["button"] == {"shown": True, "inViewport": True, "text": "Approve", "disabled": False}

    # The PNG is a real picture of that card.
    img = Image.open(io.BytesIO(png.read_bytes())).convert("RGB")
    assert img.size == (width, height)
    raw = img.resize((160, 100)).tobytes()
    px = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
    yellow = sum(1 for (pr, pg, pb) in px if pr > 235 and pg > 195 and pb < 140)
    paper = sum(1 for (pr, pg, pb) in px if pr > 240 and pg > 240 and pb > 230)
    assert yellow > 200 and paper > 2000, (yellow, paper)


def test_live_chromium_approve_click_is_bound_to_the_draft_on_screen(chrome: int, tmp_path: Path) -> None:
    d = _boardroom_drafter()
    d.mark_ready_for_confirmation()
    stale_html = d.render_projector_html()
    cdp, m = _load_and_measure(chrome, stale_html, 1280, 800, tmp_path)
    try:
        assert cdp.eval(APPROVAL_POLL_JS) is None
        cdp.eval("document.getElementById('approve-btn').click()")
        click = cdp.eval(APPROVAL_POLL_JS)
        assert cdp.eval("document.getElementById('approve-btn').disabled") is True
    finally:
        cdp.close()
    assert click["action"] == "approve" and click["draft_id"] == d.state.draft_id and click["fingerprint"] == d.fingerprint

    # Someone adds a recipient after that card was drawn: the old click approves nothing.
    d.ingest_utterance("cc mallory at evil dot com")
    with pytest.raises(EmailApprovalRequiredError):
        d.confirm("projector:click", fingerprint=click["fingerprint"])
    d.ingest_utterance("remove mallory at evil dot com")
    s = d.confirm("projector:click", fingerprint=click["fingerprint"])
    assert s.status == "confirmed" and s.confirmed_by == "projector:click"

    hub = StubMailHub()
    s = d.stage_or_send(hub, dry_run=False)
    png = _artifact_dir() / "live_email_drafter_staged_1280x800.png"
    cdp, m = _load_and_measure(chrome, d.render_projector_html(), 1280, 800, tmp_path, png)
    cdp.close()
    assert m["badge"] == "CONFIRMED & STAGED" and m["button"] is None and m["offenders"] == []
    assert m["scrollW"] <= 1280 and m["scrollH"] <= 800
    assert "Approved by projector:click." in m["banner"]["text"] and "https://mail-hub.local/approve/abc123" in m["banner"]["text"]
    assert len(m["chips"]) == 6 and all(c["shown"] and c["inViewport"] and not c["isNew"] for c in m["chips"])
    assert png.stat().st_size > 10_000 and len(hub.drafts) == 1


def test_headless_chromium_is_killed_with_all_its_children(tmp_path: Path) -> None:
    port = _ephemeral_port()
    with pytest.raises(RuntimeError, match="boom"):
        with headless_chromium(tmp_path / "profile", port) as proc:
            assert _group_alive(proc)
            assert json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=2).read())["Browser"]
            raise RuntimeError("boom")  # cleanup has to happen on the error path too
    assert not _group_alive(proc)
    assert _port_free(port)
