"""
Speaker diarization for YouTube captions (v10_ambient_room, track T9).

Why: `v9_dwarkesh_eval` credited Dwarkesh Patel's imitation-learning argument and his "LLM next-token
prediction is short-horizon RL" analogy to Richard Sutton, who rejects both ("No, of course not",
"There's nothing where you have training"). The slides LLM was given unlabeled caption text and guessed.

What this module does, with no model call:

* `parse_speaker_roles(speaker_hint)` turns an episode's speaker hint into host / guests / panelists and a
  mode (`solo | interview | debate_2p | panel`).
* `diarize_transcript_window(...)` labels every caption sentence with a speaker. It reads the turn markers
  captions carry (`>>` in YouTube ASR, `- ` / `- [Name]` in manual captions) and, where a transcript has no
  markers (Dwarkesh's manual captions put turn changes mid-line), scores each sentence boundary for a turn
  change: answer after a question, reaction openers ("No, of course not", "Really?", "I agree."), host
  requests ("Give me a sense of...", "Maybe it's interesting to compare..."), evaluations of what the
  other person just said ("I think this is more of a semantic distinction"), interruptions ("…" followed
  by a question), self-repair that keeps the floor ("Okay, I shouldn't have said never"), tag questions
  that keep the floor ("You don't think so?"), and a per-speaker vocabulary profile. Panels use direct
  address ("…you could argue the opposite, Chamath") and rebuttal callbacks ("I'm not debating…").
* `format_diarized_window(turns)` renders `[mm:ss] [Speaker]` / `[Speaker (est.)]` lines for the slides LLM.
  A panel turn that cannot be resolved is labeled `[Other panelist (not X)]`, never with a guessed name.

What it does with a decision model:

* `verify_speaker_attribution(diarized_text, claims, gate)` asks Gemini Decision 1 one `choice` per slide
  claim (`accurate | swapped | ungrounded`) in a single batched request, next to a deterministic
  word-overlap check against the labeled turns.

Heuristics are heuristics: every inferred label carries its cues, and `(est.)` marks the ones a slide
should hedge on. Accuracy numbers are measured against hand-labeled sentences in
`tests/test_v10_diarization.py`, on three windows only; treat them as a smoke check, not a benchmark.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------------------------------------
# Speaker roles
# ---------------------------------------------------------------------------------------------------------

SPEAKER_MODES = ("solo", "interview", "debate_2p", "panel")

_HINT_SEP = re.compile(r"\s*(?:&|,|/|\band\b|\bvs\.?(?=\s)|\bversus\b)\s*", re.I)
_HOST_ROLE = re.compile(r"\b(?:hosts?|interviewer|moderator|narrat\w*|presenter)\b", re.I)
_GUEST_ROLE = re.compile(r"\b(?:guests?|interviewees?|panelists?|experts?|physicists?|scientists?)\b", re.I)
_PLURAL_ROLE = re.compile(r"\b(?:hosts|guests|panelists|co-hosts)\b", re.I)

# Spellings YouTube ASR uses for some names, and common nicknames. Keys are surnames from speaker hints.
_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "Sacks": ("Sax",),
    "Calacanis": ("J-Cal", "JCal", "Jay Cal"),
    "Friedberg": ("Freeberg", "Freiberg"),
    "Palihapitiya": ("Chamath",),
}

UNIDENTIFIED_PANELIST = "Other panelist"
UNNAMED_GUEST = "Interviewee"


def _mask_parens(text: str) -> str:
    """Hide separators inside "(Guest, ex-Tesla, OpenAI)" so they never split speakers."""
    return re.sub(r"\([^)]*\)", lambda m: "(" + "x" * (len(m.group(0)) - 2) + ")", text)


def parse_speaker_roles(speaker_hint: str) -> dict[str, Any]:
    """
    Parse an `EpisodeSpec.speaker_hint` into roles.

    Returns `{"mode", "host", "hosts", "guests", "panelists", "speakers", "unnamed_guest", "aliases",
    "ambiguous_aliases", "note"}`:

    - `speakers`: named people in hint order; `host` is the first host or None.
    - `panelists`: every named speaker when `mode == "panel"`, else [].
    - `unnamed_guest`: "Interviewee" when the hint names a group ("physicist interviewees"), else "".
    - `aliases`: lower-cased first name / surname / known ASR spelling -> full name, only when the alias
      points to exactly one speaker (two Davids on All-In make "david" ambiguous).
    """
    raw = " ".join((speaker_hint or "").split())
    parts = re.split(r"\s+[—–]\s+|\s+--\s+", raw, maxsplit=1)
    head = parts[0].strip()
    note = parts[1].strip() if len(parts) > 1 else ""
    lower = raw.lower()

    masked = _mask_parens(head)
    chunks: list[tuple[str, str]] = []  # (name, role text)
    pos = 0
    for m in list(_HINT_SEP.finditer(masked)) + [None]:
        end = m.start() if m else len(head)
        chunk = head[pos:end]
        pos = m.end() if m else len(head)
        role = " ".join(re.findall(r"\(([^)]*)\)", chunk))
        name = " ".join(re.sub(r"\([^)]*\)", " ", chunk).split()).strip(" .;:")
        if name:
            chunks.append((name, role))

    named: list[tuple[str, str]] = []
    unnamed_guest = ""
    for name, role in chunks:
        if name[:1].isupper():
            named.append((name, role))
        elif _GUEST_ROLE.search(name) or _GUEST_ROLE.search(role):
            unnamed_guest = UNNAMED_GUEST

    # "Ben Gilbert & David Rosenthal (Hosts)": a plural role covers the untagged names before it.
    resolved: list[list[str]] = [[n, r] for n, r in named]
    for i, (_, role) in enumerate(named):
        if role and _PLURAL_ROLE.search(role):
            j = i - 1
            while j >= 0 and not named[j][1]:
                resolved[j][1] = role
                j -= 1

    hosts = [n for n, r in resolved if _HOST_ROLE.search(r)]
    guests = [n for n, r in resolved if _GUEST_ROLE.search(r) and n not in hosts]
    speakers = [n for n, _ in resolved]

    debate = bool(re.search(r"\bvs\.?\s|\bversus\b|\bdebate\b", lower))
    solo = bool(re.search(r"\bsolo\b|\bmonologue\b|\blecture\b", lower))
    if solo or (len(speakers) == 1 and not unnamed_guest):
        mode = "solo"
    elif len(speakers) == 2 and (debate or not (hosts or guests)):
        mode = "debate_2p"
    elif len(speakers) == 2 or (len(speakers) == 1 and unnamed_guest):
        mode = "interview"
    elif len(speakers) >= 3:
        mode = "panel"
    else:
        mode = "solo"

    alias_targets: dict[str, set[str]] = {}
    for full in speakers:
        toks = full.split()
        keys = {full.lower(), toks[0].lower(), toks[-1].lower()}
        for alias in _NAME_ALIASES.get(toks[-1], ()):
            keys.add(alias.lower())
        for k in keys:
            if len(k) >= 3:
                alias_targets.setdefault(k, set()).add(full)
    aliases = {k: next(iter(v)) for k, v in alias_targets.items() if len(v) == 1}
    ambiguous = sorted(k for k, v in alias_targets.items() if len(v) > 1)

    return {
        "mode": mode,
        "host": hosts[0] if hosts else None,
        "hosts": hosts,
        "guests": guests,
        "panelists": list(speakers) if mode == "panel" else [],
        "speakers": speakers,
        "unnamed_guest": unnamed_guest,
        "aliases": aliases,
        "ambiguous_aliases": ambiguous,
        "note": note,
    }


def _resolve_name(name: str, roles: dict[str, Any]) -> str:
    """Map a caption label ("Derek", "SUTTON") to a full speaker name; unknown labels are kept as given."""
    key = " ".join(name.split()).lower()
    return roles["aliases"].get(key, " ".join(name.split()))


# ---------------------------------------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------------------------------------


@dataclass
class DiarizedTurn:
    speaker: str
    start_s: float
    end_s: float
    text: str
    confidence: str = "estimated"  # explicit | inferred | estimated | unknown
    cues: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    is_question: bool = False
    is_concession: bool = False
    is_backchannel: bool = False
    not_speakers: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.confidence == "unknown":
            if self.not_speakers:
                return f"[{self.speaker} (not {', '.join(self.not_speakers)})]"
            return f"[{self.speaker}]"
        if self.confidence == "estimated":
            return f"[{self.speaker} (est.)]"
        return f"[{self.speaker}]"


@dataclass
class _Sentence:
    t: float
    text: str
    marker: bool = False      # a caption turn marker starts here
    named: str = ""           # caption speaker label ("- [Derek]")
    block: int = 0


# ---------------------------------------------------------------------------------------------------------
# Caption parsing
# ---------------------------------------------------------------------------------------------------------

_NON_SPEECH = {"music", "applause", "laughter", "laughs", "laughing", "inaudible", "crosstalk", "silence", "__"}
_BRACKET_LABEL = re.compile(r"^\[([^\]]{1,40})\]\s*")
_COLON_LABEL = re.compile(r"^([A-Z][A-Za-z.'-]+(?:\s[A-Z][A-Za-z.'-]+){0,2}):\s+")
_SENT_RE = re.compile(r".+?(?:(?:[.!?]+|…|\.\.\.)(?:[\"”’)\]]+)?(?=\s|$)|$)", re.S)


def _clean(text: str) -> str:
    return text.replace("\xa0", " ").replace("’", "'").replace("‘", "'")


def _caption_pieces(text: str) -> list[tuple[bool, str, str]]:
    """Split one caption segment into `(marker, speaker_label, text)` pieces at `>>` and `- ` markers."""
    out: list[tuple[bool, str, str]] = []
    for line in _clean(text).split("\n"):
        line = line.strip()
        if not line:
            continue
        dash = False
        if re.match(r"^-\s*(?=\S)", line) and not re.match(r"^-\d", line):
            dash = True
            line = re.sub(r"^-\s*", "", line)
        pieces = re.split(r"(?:^|\s)>>\s*", line)
        for i, piece in enumerate(pieces):
            marker = (i > 0) or (dash and i == 0)
            piece = piece.strip()
            if not piece:
                if marker:
                    out.append((True, "", ""))
                continue
            name = ""
            m = _BRACKET_LABEL.match(piece)
            if m:
                inner = m.group(1).strip()
                piece = piece[m.end():]
                if inner.lower() in _NON_SPEECH:
                    if not piece.strip():
                        continue
                else:
                    name, marker = inner, True
            else:
                m = _COLON_LABEL.match(piece)
                if m and (marker or i == 0):
                    name, marker, piece = m.group(1), True, piece[m.end():]
            out.append((marker, name, piece.strip()))
    return out


def _window_sentences(segments: list[dict[str, Any]], start_s: float, end_s: float) -> tuple[list[_Sentence], bool]:
    """Sentences spoken in `[start_s, end_s]` (by caption start, like `slice_transcript`) and whether
    the captions carry any turn marker."""
    blocks: list[dict[str, Any]] = []
    has_markers = False
    for seg in segments:
        st = float(seg.get("start", 0.0))
        if not (start_s <= st <= end_s):
            continue
        for marker, name, text in _caption_pieces(str(seg.get("text", ""))):
            has_markers |= marker
            if marker or not blocks:
                blocks.append({"t": st, "marker": marker, "named": name, "parts": []})
            if text:
                blocks[-1]["parts"].append((st, text))
    sents: list[_Sentence] = []
    for bi, b in enumerate(blocks):
        joined, offsets = "", []
        for st, text in b["parts"]:
            if joined:
                joined += " "
            offsets.append((len(joined), st))
            joined += text
        first = True
        for m in _SENT_RE.finditer(joined):
            s = " ".join(m.group(0).split())
            if not s:
                continue
            t = next((st for off, st in reversed(offsets) if off <= m.start()), b["t"])
            sents.append(_Sentence(t=t, text=s, marker=b["marker"] and first, named=b["named"] if first else "", block=bi))
            first = False
        if first and b["marker"]:  # an empty marker block still ends the previous turn
            sents.append(_Sentence(t=b["t"], text="", marker=True, named=b["named"], block=bi))
    return [s for s in sents if s.text or s.marker], has_markers


# ---------------------------------------------------------------------------------------------------------
# Sentence cues
# ---------------------------------------------------------------------------------------------------------

_STOP = set(
    """about above after again against also although always among another anyone anything around because been
    before being below between both cannot could didn't does doesn't doing don't down during each either else
    even ever every everything first from further going gonna have haven't having here hers himself into isn't
    it'll it's itself just kind know like likely made make many maybe might more most much must myself never
    nothing okay once only other ought ours over quite rather really right said same says should since some
    something sort still such sure than that that's their theirs them then there there's these they they're
    thing things think this those though through thus together too under until upon very want wanted wants
    well were what what's when where whether which while whom whose will with within without won't would
    wouldn't yeah years your yours yourself versus actually basically literally probably""".split()
)

_REACT_SOLO = re.compile(
    r"^(?:no|nope|yes|yeah|yep|yup|really|right|sure|okay|ok|exactly|absolutely|totally|indeed|interesting|"
    r"hmm+|oh|true|correct|i agree|i disagree|of course|not really|not at all|no,? of course not|i see|"
    r"got it|fair enough|good question|great question|that's right|that's true)[.!?…]*$"
)
_REACT_OPENER = re.compile(
    r"^(?:no|yes|yeah|yep|well|okay|ok|sure|right|really|i don't know|i don't think so|oh|hmm+|look|listen|"
    r"honestly|absolutely|exactly|totally|of course)\s*[,.!?]"
)
_AGREE_CLAUSE = re.compile(r"^i (?:agree|disagree)\b")
_EVAL_PREV = re.compile(
    r"^(?:i think |i'd say |well,? )?(?:that|this|it)(?:'s| is) (?:more of |just |really |kind of |sort of |"
    r"a bit |not )?(?:a |an )?(?:semantic|fair|good|great|interesting|different|subtle|key|crucial|important|"
    r"big|false|weird|strange|surprising|fascinating|wrong)\b"
)
_SELF_REPAIR = re.compile(
    r"\b(?:i shouldn't have said|i should not have said|what i meant|let me rephrase|i mean\b|"
    r"to put it differently|in other words)"
)
_CONTINUATION = re.compile(r"^(?:but|and|so|then|because|or|which|as|even|also|plus|now|whereas|while)\b")
_TAG_Q = re.compile(
    r"^(?:you don't think so|don't you think|you know|right|no|isn't it|wouldn't you say|you agree|agreed|"
    r"yeah|correct|true)\?$"
)
_REQUEST = re.compile(r"^(?:give me|tell me|walk me through|talk me through|help me understand|say more|explain)\b")
_HOST_CUE = re.compile(
    r"^(?:give me|tell me|walk me through|talk me through|help me understand|say more|can you|could you|"
    r"would you|do you|did you|have you|how do you|what do you|why do you|where do you|"
    r"maybe it's interesting to|it'd be interesting to|it would be interesting to|let's talk about|"
    r"let me ask|i want to ask|i'm curious|switching gears|going back to|let's go back|one more question|"
    r"final question)\b"
)
_FRESH_NP = re.compile(r"^(?:the|a|an)\s")
_CONCESSION = re.compile(
    r"\b(?:in the face of new evidence|i shouldn't have said|i should not have said|i stand corrected|"
    r"fair point|fair enough|you're right|that's fair|i concede|i admit|i was wrong|good point|point taken|"
    r"i'll give you that|i take your point)\b|^i agree\b"
)
_BACKCHANNEL = re.compile(
    r"^(?:yeah|yep|yes|right|sure|okay|ok|got it|mhm|mm-?hmm|uh-?huh|exactly|totally|true|wow|interesting|"
    r"ha|haha|for sure|of course)[.!?]*$"
)
_DEFENSIVE = re.compile(
    r"^(?:i'm not (?:debating|saying|arguing|disputing)|what i'm saying|what i am saying|my point is|"
    r"i'm saying|to be clear|i'm just saying|that's not what i)"
)
_SUPPORT = re.compile(r"\b(?:back up what you're saying|to your point|building on what|i agree with you|you're right)\b")
_CHALLENGE = re.compile(
    r"\b(?:argue the opposite|i disagree|you're wrong|that's not true|but you|i'd push back|the opposite)\b"
)


def _norm(s: str) -> str:
    return _clean(s).strip().lstrip("\"“'-– ").lower()


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _content_words(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z'-]+|\d+", _clean(text).lower())
    return [_stem(w.strip("'-")) for w in words if (len(w) >= 4 or w.isdigit()) and w not in _STOP]


def _bigrams(text: str) -> set[tuple[str, str]]:
    ws = _content_words(text)
    return set(zip(ws, ws[1:]))


def _is_question(s: str) -> bool:
    return bool(re.search(r"\?[\"”')\]]*$", s.strip())) or bool(_REQUEST.match(_norm(s)))


def _n_words(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", s))


def _vocatives(text: str, roles: dict[str, Any]) -> list[str]:
    """Speakers addressed by name ("…the opposite, Chamath.", "maybe Jason is…", "Richard, do you…")."""
    out: list[str] = []
    for alias, full in roles["aliases"].items():
        if " " in alias:
            continue
        a = re.escape(alias)
        pat = (
            rf"(?:^|[,.;!?]\s*|\b(?:maybe|right|okay|ok|look|hey|so|well|but)\s+)({a})\b"
            rf"(?=\s*[,.?!]|\s*$|\s+(?:is|you|what|do|did|would|could|can|i|i'm|we|that|this|it's|here|there)\b)"
        )
        for m in re.finditer(pat, text, flags=re.I):
            word = text[m.start(1):m.end(1)]
            if word[:1].isupper() and full not in out:
                out.append(full)
    return out


# ---------------------------------------------------------------------------------------------------------
# Diarization
# ---------------------------------------------------------------------------------------------------------

SWITCH_THRESHOLD = 1.0       # summed cue score at which a sentence starts a new turn (no-marker captions)
INFERRED_THRESHOLD = 2.0     # at or above: label without "(est.)"
LONG_HOST_RUN = 5            # host turns longer than this many sentences are rare in interviews


def _two_speakers(roles: dict[str, Any]) -> tuple[str, str] | None:
    sp = roles["speakers"]
    if roles["mode"] == "interview" and roles["host"]:
        other = next((s for s in sp if s != roles["host"]), roles["unnamed_guest"] or None)
        return (roles["host"], other) if other else None
    if roles["mode"] in ("interview", "debate_2p") and len(sp) == 2:
        return sp[0], sp[1]
    return None


def _switch_score(
    prev: _Sentence | None,
    cur: _Sentence,
    *,
    speaker: str,
    other: str,
    roles: dict[str, Any],
    run_len: int,
    profiles: dict[str, set[tuple[str, str]]],
) -> tuple[float, list[str]]:
    s = _norm(cur.text)
    score, cues = 0.0, []

    def add(v: float, cue: str) -> None:
        nonlocal score
        score += v
        cues.append(cue)

    cur_q = _is_question(cur.text)
    prev_q = prev is not None and _is_question(prev.text)
    prev_interjection = prev is not None and _n_words(prev.text) <= 2
    host = roles.get("host")

    if _REACT_SOLO.match(s):
        add(1.3, "reaction")
    elif _REACT_OPENER.match(s):
        add(1.0, "reaction_opener")
    elif _AGREE_CLAUSE.match(s):
        add(0.4, "agree_clause")
    if _EVAL_PREV.match(s):
        add(1.0, "evaluates_previous")
    if _SELF_REPAIR.search(s):
        add(-2.0, "self_repair")
    if _CONTINUATION.match(s):
        add(-0.5, "continuation")
    if cur_q and (_TAG_Q.match(s) or (_n_words(s) <= 5 and re.match(r"^(?:you don't|you didn't|don't you|wouldn't you|isn't that)", s))):
        add(-1.5, "tag_question")
    if prev_q and not prev_interjection and not cur_q:
        add(1.0, "answers_question")
        if len(set(_content_words(prev.text)) & set(_content_words(cur.text))) >= 2:
            add(0.3, "echoes_question")
    if prev is not None and re.search(r"(?:…|\.\.\.|—)[\"”']?$", prev.text.strip()) and (cur_q or _REACT_OPENER.match(s) or _REACT_SOLO.match(s)):
        add(1.0, "interrupts")
    if roles["mode"] == "interview" and host and _HOST_CUE.match(s):
        add(1.2 if speaker != host else -0.5, "host_cue")
    if roles["mode"] == "interview" and speaker == host and run_len >= LONG_HOST_RUN and _FRESH_NP.match(s):
        add(0.5, "long_host_turn")
    bg = _bigrams(cur.text)
    mine, theirs = bg & profiles.get(speaker, set()), bg & profiles.get(other, set())
    if theirs and not mine:
        add(0.6, "other_speaker_vocabulary")
    elif mine and not theirs:
        add(-0.3, "own_vocabulary")
    voc = _vocatives(cur.text, roles)
    if speaker in voc:
        add(2.0, "addresses_current_speaker")
    elif other in voc:
        add(-0.5, "addresses_other_speaker")
    return score, cues


def _label_two_party(sents: list[_Sentence], roles: dict[str, Any], pair: tuple[str, str], initial: str | None,
                     has_markers: bool) -> list[tuple[str, str, list[str]]]:
    """Per-sentence `(speaker, confidence, cues)` for interviews and 2-person debates."""
    a, b = pair
    out: list[tuple[str, str, list[str]]] = []
    profiles: dict[str, set[tuple[str, str]]] = {a: set(), b: set()}
    speaker, conf, run_len = None, "estimated", 0
    prev: _Sentence | None = None
    for i, cur in enumerate(sents):
        cues: list[str] = []
        if cur.named:
            speaker, conf, cues = _resolve_name(cur.named, roles), "explicit", ["caption_label"]
            run_len = 0
        elif speaker is None:
            if initial:
                speaker, conf, cues = _resolve_name(initial, roles), "inferred", ["initial_speaker"]
            elif roles["mode"] == "interview" and roles["host"] and (_is_question(cur.text) or _HOST_CUE.match(_norm(cur.text))):
                speaker, conf, cues = roles["host"], "estimated", ["opens_with_question"]
            else:
                speaker, conf, cues = (b if roles["mode"] == "interview" else a), "estimated", ["default_first_speaker"]
        elif cur.marker:
            # A caption turn marker: the other party, unless a named label says otherwise.
            other = b if speaker == a else a
            if speaker not in (a, b):  # a named interviewee: hand back to the host / first speaker
                other = a
            conf = "inferred" if roles["mode"] == "debate_2p" or speaker == roles.get("host") else "estimated"
            speaker, cues, run_len = other, ["turn_marker"], 0
        elif not has_markers:
            other = b if speaker == a else a
            score, cues = _switch_score(prev, cur, speaker=speaker, other=other, roles=roles,
                                        run_len=run_len, profiles=profiles)
            if score >= SWITCH_THRESHOLD:
                speaker, run_len = other, 0
                conf = "inferred" if score >= INFERRED_THRESHOLD else "estimated"
            else:
                cues = []
        run_len += 1
        profiles.setdefault(speaker, set()).update(_bigrams(cur.text))
        out.append((speaker, conf, cues))
        prev = cur
    return out


def _label_panel(sents: list[_Sentence], roles: dict[str, Any], initial: str | None) -> list[tuple[str, str, list[str], list[str]]]:
    """Per-sentence `(speaker, confidence, cues, not_speakers)` for 3+ speaker panels (turn markers required)."""
    blocks: dict[int, list[int]] = {}
    for i, s in enumerate(sents):
        blocks.setdefault(s.block, []).append(i)
    labels: list[tuple[str, str, list[str], list[str]]] = [("", "unknown", [], [])] * len(sents)
    prev_main: str | None = None          # last non-backchannel speaker
    before_question: str | None = None   # main speaker before an open "you" question
    pending: tuple[str, str] | None = None  # (addressee, confidence) expected to answer next
    challenged: str | None = None
    first = True
    for bi in sorted(blocks):
        idx = blocks[bi]
        text = " ".join(sents[i].text for i in idx).strip()
        norm = _norm(text)
        voc = _vocatives(text, roles)
        backchannel = bool(_BACKCHANNEL.match(norm)) or (0 < _n_words(text) <= 2 and not _is_question(text))
        exclude = set(voc)
        if prev_main and not first:
            exclude.add(prev_main)
        speaker, conf, cues = "", "unknown", []
        head = sents[idx[0]]
        if head.named:
            speaker, conf, cues = _resolve_name(head.named, roles), "explicit", ["caption_label"]
        elif first and not head.marker:
            if initial:
                speaker, conf, cues = _resolve_name(initial, roles), "inferred", ["initial_speaker"]
        elif backchannel:
            cues = ["backchannel"]
        elif _DEFENSIVE.match(norm) and challenged and challenged not in exclude:
            speaker, conf, cues = challenged, "estimated", ["rebuts_challenge"]
        elif pending and pending[0] not in exclude and not _SUPPORT.search(norm):
            speaker, conf, cues = pending[0], pending[1], ["addressed_by_name"]
        elif before_question and before_question not in exclude:
            speaker, conf, cues = before_question, "estimated", ["answers_question"]
        if speaker and speaker in exclude and conf != "explicit":
            speaker, conf = "", "unknown"
        not_speakers = sorted(exclude) if not speaker else []
        if not speaker:
            speaker = UNIDENTIFIED_PANELIST
        for i in idx:
            labels[i] = (speaker, conf, cues, not_speakers)

        if backchannel:
            first = False
            continue  # a backchannel neither takes the floor nor answers anything
        pending = None  # an address only predicts the very next substantive turn
        before_question = None
        is_q = _is_question(sents[idx[-1]].text)
        if voc:
            pending = (voc[0], "inferred" if is_q else "estimated")
            if _CHALLENGE.search(norm):
                challenged = voc[0]
        elif is_q and re.search(r"\byou\b", norm):
            before_question = prev_main  # "Haven't you been saying…?" is put to the previous speaker
        prev_main = speaker if speaker != UNIDENTIFIED_PANELIST else None
        first = False

    # A turn marker means a different person: an unresolved turn is not its known direct neighbours.
    order = sorted(blocks)
    for k, bi in enumerate(order):
        sp, conf, cues, nots = labels[blocks[bi][0]]
        if sp != UNIDENTIFIED_PANELIST or "backchannel" in cues:
            continue
        extra = set(nots)
        for nb in (order[k - 1] if k else None, order[k + 1] if k + 1 < len(order) else None):
            if nb is None:
                continue
            nsp, _, ncues, _ = labels[blocks[nb][0]]
            if nsp != UNIDENTIFIED_PANELIST and "backchannel" not in ncues:
                extra.add(nsp)
        for i in blocks[bi]:
            labels[i] = (sp, conf, cues, sorted(extra))
    return labels


def diarize_transcript_window(
    segments: list[dict[str, Any]],
    start_s: float,
    end_s: float,
    speaker_hint: str,
    initial_speaker: str | None = None,
) -> list[DiarizedTurn]:
    """
    Label every caption sentence spoken in `[start_s, end_s]` and group them into speaker turns.

    `segments` are `load_transcript_segments()` dicts (`start`, `text`, optional `dur`). `initial_speaker`
    is who holds the floor at `start_s` (the caller usually knows it from the previous window); without it
    the first speaker is estimated.
    """
    roles = parse_speaker_roles(speaker_hint)
    sents, has_markers = _window_sentences(segments, start_s, end_s)
    if not sents:
        return []

    per: list[tuple[str, str, list[str], list[str]]]
    pair = _two_speakers(roles)
    if roles["mode"] == "solo":
        solo = roles["speakers"][0] if roles["speakers"] else (initial_speaker or "Speaker")
        per = [((_resolve_name(s.named, roles) if s.named else solo), "explicit" if s.named else "inferred", [], []) for s in sents]
    elif roles["mode"] == "panel" or pair is None:
        per = _label_panel(sents, roles, initial_speaker)
    else:
        per = [(sp, c, cu, []) for sp, c, cu in _label_two_party(sents, roles, pair, initial_speaker, has_markers)]

    turns: list[DiarizedTurn] = []
    for i, (s, (speaker, conf, cues, nots)) in enumerate(zip(sents, per)):
        new_turn = (
            not turns
            or turns[-1].speaker != speaker
            or s.marker
            or (roles["mode"] == "panel" and s.block != sents[i - 1].block)
        )
        if new_turn:
            turns.append(DiarizedTurn(speaker=speaker, start_s=s.t, end_s=s.t, text="", confidence=conf,
                                      cues=list(cues), not_speakers=list(nots)))
        t = turns[-1]
        if s.text:
            t.sentences.append(s.text)
        t.end_s = max(t.end_s, s.t)
    for t in turns:
        t.text = " ".join(t.sentences)
        t.is_question = bool(t.sentences) and _is_question(t.sentences[-1])
        t.is_concession = any(_CONCESSION.search(_norm(x)) for x in t.sentences)
        t.is_backchannel = "backchannel" in t.cues or bool(t.text) and bool(_BACKCHANNEL.match(_norm(t.text)))
    return [t for t in turns if t.text]


def _mmss(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def format_diarized_window(turns: list[DiarizedTurn]) -> str:
    """One `[mm:ss] [Speaker] text` line per turn; `(concedes)` marks a concession, `(interjects)` a backchannel."""
    lines = []
    for t in turns:
        tags = " (concedes)" if t.is_concession else ""
        tags += " (interjects)" if t.is_backchannel else ""
        lines.append(f"[{_mmss(t.start_s)}] {t.label}{tags} {t.text}")
    return "\n".join(lines)


def speaker_turn_index(turns: list[DiarizedTurn], text_snippet: str) -> int:
    """Index of the turn containing `text_snippet` (case-insensitive), or -1."""
    needle = " ".join(_clean(text_snippet).split()).lower()
    for i, t in enumerate(turns):
        if needle in " ".join(_clean(t.text).split()).lower():
            return i
    return -1


SPEAKER_PROMPT_RULES = (
    "SPEAKER LABELS: every transcript line starts with [Speaker] or [Speaker (est.)]. Credit each node to the "
    "labeled speaker. A host's question, hypothetical or analogy is never the guest's claim: when the guest "
    "rejects it, draw the host's claim and the guest's objection as two nodes. Hedge `(est.)` speakers with the "
    "role (Host/Guest) instead of a name if the claim is contested. Never name an [Other panelist] line; use "
    "'Panelist'. Lines marked (concedes) are concessions: keep them as their own node for that speaker."
)

# ---------------------------------------------------------------------------------------------------------
# System-1 attribution check (Gemini Decision 1)
# ---------------------------------------------------------------------------------------------------------

# One `choice` per slide claim, all claims of a slide in ONE request. `{claim}` and `{speaker}` are filled
# in per claim. The exit is `ungrounded` (never said, or unclear who said it), not `other`: the three verdict
# names are the contract with the slides agent, like `edge_polarity`. Exact ties go to the first key,
# `accurate`, so a verdict only counts as confident at or above the cutoff (ties are at <= 0.5).
SPEAKER_VERIFY_QUESTIONS: dict[str, Any] = {
    "speaker_attribution": {
        "type": "choice",
        "instructions": (
            'In this speaker-labeled transcript, the slide credits the claim "{claim}" to {speaker}. '
            "Which option matches who says or argues that claim in the transcript?"
        ),
        "criteria": {
            "accurate": "{speaker} is the person who says or argues this claim in the transcript.",
            "swapped": (
                "A different speaker says or argues this claim, while {speaker} only asks about it, "
                "pushes back on it, or rejects it."
            ),
            "ungrounded": (
                "Nobody in the transcript states this claim, or the transcript leaves it unclear who said it."
            ),
        },
    },
}
SPEAKER_VERDICTS = ("accurate", "swapped", "ungrounded")
SPEAKER_VERIFY_CUTOFF = 0.70     # starting value; not tuned on labeled claims yet
MAX_CLAIMS_PER_CALL = 8
CLAIM_MAX_CHARS = 110
DIARIZED_MAX_CHARS = 6000        # ~1500 tokens, the most recent part of the window

_LINE_RE = re.compile(r"^\[(\d{1,3}:\d{2})\]\s+\[([^\]]+?)\](?:\s+\((?:concedes|interjects)\))*\s+(.*)$")


def _q_text(value: Any, limit: int = CLAIM_MAX_CHARS) -> str:
    """One bounded line of plain text that can sit inside a quoted question."""
    return " ".join(str(value or "").split()).replace('"', "'")[:limit].strip()


def _label_name(label: str) -> str:
    return re.sub(r"\s*\((?:est\.|not [^)]*)\)\s*$", "", label).strip()


def _same_speaker(a: str, b: str) -> bool:
    ta = set(re.findall(r"[a-z]+", (a or "").lower()))
    tb = set(re.findall(r"[a-z]+", (b or "").lower()))
    return bool(ta and tb) and (ta <= tb or tb <= ta)


def parse_diarized_text(diarized_text: str) -> list[tuple[str, str]]:
    """`(speaker, text)` per `format_diarized_window` line; other lines are skipped."""
    out = []
    for line in (diarized_text or "").splitlines():
        m = _LINE_RE.match(line.strip())
        if m:
            out.append((_label_name(m.group(2)), m.group(3)))
    return out


def _local_attribution(turns: list[tuple[str, str]], claim: str, speaker: str) -> dict[str, Any]:
    """Deterministic check: the labeled turn sharing the most content words with the claim."""
    cw = set(_content_words(claim))
    best_sp, best_ov = "", 0.0
    for sp, text in turns:
        tw = set(_content_words(text))
        if not cw or not tw:
            continue
        ov = len(cw & tw) / len(cw)
        if ov > best_ov:
            best_sp, best_ov = sp, ov
    if best_ov < 0.4 or len(cw) < 2:
        verdict = "ungrounded"
    elif _same_speaker(best_sp, speaker):
        verdict = "accurate"
    elif best_sp.startswith(UNIDENTIFIED_PANELIST):
        verdict = "ungrounded"
    else:
        verdict = "swapped"
    return {"verdict": verdict, "best_turn_speaker": best_sp, "overlap": round(best_ov, 3)}


def verify_speaker_attribution(
    diarized_text: str,
    claims: list[dict[str, Any]],
    gate: Any,
    *,
    cutoff: float = SPEAKER_VERIFY_CUTOFF,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """
    Check who said each slide claim, in ONE Gemini Decision 1 request.

    `claims` are `{"id", "claim", "speaker"}` dicts (a node's label + detail and its speaker tag). `gate` is a
    `GeminiDecisionGateClient` (anything with `call_raw(input, questions, timeout=)`), or None for the
    deterministic check only.

    Returns `{"verdicts": {id: {...}}, "unchecked": [ids], "latency_ms", "cutoff", "model", "source", "error"}`.
    Each verdict has `local` (word-overlap check against the labeled turns) and, with a gate, `model_verdict`,
    `confidence` and `confident` (`confidence >= cutoff`). `verdict` is the model's answer when it is
    confident, `review` when it is not (or the request failed), and the local verdict when no gate was given.
    `suggested_speaker` names the labeled speaker of the best-matching turn for a swapped claim.
    A failed request is reported in `error` with every verdict `review`; nothing is guessed.
    """
    turns = parse_diarized_text(diarized_text)
    verdicts: dict[str, dict[str, Any]] = {}
    unchecked: list[str] = []
    out: dict[str, Any] = {"verdicts": verdicts, "unchecked": unchecked, "latency_ms": 0.0, "cutoff": cutoff,
                           "model": getattr(gate, "model", None), "source": "local" if gate is None else "model",
                           "error": None}
    asked: dict[str, str] = {}
    questions: dict[str, Any] = {}
    template = SPEAKER_VERIFY_QUESTIONS["speaker_attribution"]
    for i, c in enumerate(claims or []):
        cid = str(c.get("id") or f"claim_{i}")
        claim, speaker = _q_text(c.get("claim")), _q_text(c.get("speaker"), 60)
        if not claim or not speaker:
            unchecked.append(cid)
            continue
        local = _local_attribution(turns, claim, speaker)
        v = {"local": local, "verdict": local["verdict"], "suggested_speaker": local["best_turn_speaker"]
             if local["verdict"] == "swapped" else ""}
        verdicts[cid] = v
        if gate is None:
            continue
        if len(questions) >= MAX_CLAIMS_PER_CALL or not diarized_text.strip():
            unchecked.append(cid)
            v["verdict"] = "review"
            continue
        key = f"claim_{i}"
        parts = {"claim": claim, "speaker": speaker}
        questions[key] = {
            "type": "choice",
            "instructions": template["instructions"].format(**parts),
            "criteria": {name: text.format(**parts) for name, text in template["criteria"].items()},
        }
        asked[key] = cid
    if gate is None or not questions:
        return out

    transcript = diarized_text.strip()[-DIARIZED_MAX_CHARS:]
    t0 = time.perf_counter()
    try:
        raw, ms = gate.call_raw(f"Speaker-labeled transcript:\n{transcript}", questions, timeout=timeout)
    except Exception as e:  # explicit review path for outages; never a silent fallback
        out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        for cid in asked.values():
            verdicts[cid]["verdict"] = "review"
        return out
    answers = (raw or {}).get("answers") or {}
    for key, cid in asked.items():
        ans = answers.get(key) or {}
        choice = str(ans.get("choice") or "")
        v = verdicts[cid]
        if choice not in SPEAKER_VERDICTS:
            unchecked.append(cid)
            v["verdict"] = "review"
            continue
        probs = ans.get("probabilities") or {}
        conf = float(ans.get("confidence", probs.get(choice, 0.0)) or 0.0)
        v.update(model_verdict=choice, confidence=round(conf, 4), confident=conf >= cutoff)
        v["verdict"] = choice if conf >= cutoff else "review"
        if choice == "swapped" and not v["suggested_speaker"]:
            names = {sp for sp, _ in turns if not _same_speaker(sp, verdicts[cid]["local"]["best_turn_speaker"] or "")}
            v["suggested_speaker"] = next(iter(names)) if len(names) == 1 else ""
    out["latency_ms"] = round(float(ms), 1)
    return out
