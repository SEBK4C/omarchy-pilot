from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from urllib.parse import quote

import pytest

from bench.live_stage.transcript_clock import (
    EPISODES,
    TRANSCRIPT_DIR,
    load_transcript_segments,
    slice_transcript,
)
from omarchy_pilot.predictive_prefetch import (
    PREFETCH_TOOLS,
    PredictivePrefetchEngine,
    PrefetchCandidate,
    PrefetchStats,
)


def _forecast(entity, confidence=0.8, **fields):
    return {"entity": entity, "confidence": confidence, "rationale": "The example leads here.", **fields}


def _wiki(query):
    return {
        "title": query,
        "url": "https://en.wikipedia.org/wiki/" + quote(query.replace(" ", "_")),
        "extract": f"Reference for {query}",
    }


@pytest.fixture
def engine():
    engines = []

    def create(*, predictor=None, wiki_resolver=_wiki, **options):
        prefetch = PredictivePrefetchEngine(
            predictor=predictor or (lambda text, _: [_forecast(text)]),
            wiki_resolver=wiki_resolver,
            **options,
        )
        engines.append(prefetch)
        return prefetch

    yield create
    for prefetch in engines:
        prefetch.shutdown()


def _ready(prefetch, expected):
    deadline = time.monotonic() + 2
    while True:
        cards = prefetch.top_ready()
        if {c.entity for c in cards} == set(expected):
            return cards
        assert time.monotonic() < deadline, cards
        time.sleep(0.002)


def test_empty_state(engine):
    prefetch = engine()
    assert prefetch.top_ready() == []
    assert prefetch.stats() == PrefetchStats(0, 0, 0, 0, 0.0, 0.0, 0.0)


def test_blank_window_does_not_call_predictor(engine):
    def predict(*_):
        pytest.fail("blank transcript was passed to predictor")

    assert engine(predictor=predict).observe_utterance("   \n", 4) == []


def test_displayed_names_are_forwarded_and_excluded(engine):
    def predict(text, displayed):
        assert text == "spoken words"
        assert displayed == ["ACME Inc"]
        return [_forecast("Acme, Inc."), _forecast("Xerox")]

    prefetch = engine(predictor=predict)
    assert [card.entity for card in prefetch.observe_utterance(" spoken words ", 4, ["ACME Inc"])] == ["Xerox"]


def test_displayed_alias_excludes_forecast(engine):
    prefetch = engine(predictor=lambda *_: [_forecast("Global Financial Crisis", aliases=["GFC"])])
    assert prefetch.observe_utterance("financial turmoil", 4, ["gfc"]) == []


def test_confidence_cutoff_and_sorting(engine):
    prefetch = engine(
        predictor=lambda *_: [_forecast("Low", 0.549), _forecast("At cutoff", 0.55), _forecast("High", 0.95)]
    )
    assert [card.entity for card in prefetch.observe_utterance("spoken words", 4)] == ["High", "At cutoff"]


def test_at_most_three_forecasts(engine):
    prefetch = engine(predictor=lambda *_: [_forecast(f"Entity {i}", i / 10) for i in range(10)])
    assert [c.entity for c in prefetch.observe_utterance("spoken words", 4)] == [
        "Entity 9", "Entity 8", "Entity 7",
    ]


def test_invalid_forecasts_are_skipped(engine):
    prefetch = engine(predictor=lambda *_: [
        None, _forecast("..."), _forecast("Nan", float("nan")), _forecast("Above", 1.1),
        _forecast("Boolean", True), _forecast("Text", "0.9"),
        _forecast("File", source_kind="file"), _forecast("Usable", query=""),
    ])
    assert [c.query for c in prefetch.observe_utterance("spoken words", 4)] == ["Usable"]


def test_injected_dataclass_is_forecast_only(engine):
    candidate = PrefetchCandidate("Example", "Example", "doc", 0.8, "Cue", -1, cached_url="old", consumed=True)
    prefetch = engine(predictor=lambda *_: [candidate])
    result, = prefetch.observe_utterance("spoken words", 12)
    assert (result.source_kind, result.predicted_at_s, result.cached_url, result.consumed) == ("doc", 12, "", False)


def test_relevance_gate_filters_unclear_predictions(engine):
    def score(transcript, candidates):
        assert transcript == "spoken words"
        assert [c.entity for c in candidates] == ["First", "Second", "Third"]
        return [0.55, 0.54]

    prefetch = engine(
        predictor=lambda *_: [_forecast(name) for name in ("First", "Second", "Third")],
        relevance_scorer=score,
    )
    assert [c.entity for c in prefetch.observe_utterance("spoken words", 4)] == ["First"]


@pytest.mark.parametrize("stage", ["prediction", "relevance"])
def test_unavailable_model_keeps_cache_usable(engine, stage):
    def unavailable(*_):
        raise TimeoutError

    options = (
        {"predictor": unavailable} if stage == "prediction" else {"relevance_scorer": unavailable}
    )
    prefetch = engine(**options)
    assert prefetch.observe_utterance("Example", 1) == []
    assert prefetch.stats().predictions_made == 0


def test_deduplicates_names_queries_and_aliases_in_one_prediction(engine):
    prefetch = engine(predictor=lambda *_: [
        _forecast("GFC", 0.65),
        _forecast("Financial crisis", 0.91, query="2008 financial crisis", aliases=["GFC"]),
        _forecast("Subprime crisis", 0.75, query="2008 Financial Crisis"),
        _forecast("Great Recession", 0.78),
    ])
    assert [c.entity for c in prefetch.observe_utterance("spoken words", 4)] == [
        "Financial crisis", "Great Recession",
    ]


def test_deduplicates_already_cached_prediction(engine):
    prefetch = engine()
    prefetch.observe_utterance("Entanglement", 1)
    _ready(prefetch, {"Entanglement"})
    assert prefetch.observe_utterance("entanglement", 8) == []
    assert prefetch.stats().predictions_made == 1


def test_fetch_runs_in_background_and_pending_forecasts_deduplicate(engine):
    entered, release = threading.Event(), threading.Event()

    def wiki(query):
        entered.set()
        assert release.wait(2)
        return _wiki(query)

    prefetch = engine(wiki_resolver=wiki)
    try:
        card, = prefetch.observe_utterance("David Bohm", 10)
        assert card.cached_url == ""
        assert entered.wait(1)
        assert prefetch.observe_utterance("david bohm", 11) == []
        assert prefetch.serve_instant("David Bohm", 12) is None
        assert prefetch.top_ready() == []
    finally:
        release.set()
    grounded, = _ready(prefetch, {"David Bohm"})
    assert grounded.cached_summary == "Reference for David Bohm"
    assert grounded.fetched_ms > 0
    assert prefetch.stats().prefetches_completed == 1


def test_concurrent_observations_submit_a_shared_candidate_once(engine):
    barrier = threading.Barrier(2)

    def predict(*_):
        barrier.wait(2)
        return [_forecast("Example")]

    prefetch = engine(predictor=predict)
    with ThreadPoolExecutor(2) as callers:
        first = callers.submit(prefetch.observe_utterance, "first", 1)
        second = callers.submit(prefetch.observe_utterance, "second", 2)
        assert len(first.result() + second.result()) == 1
    _ready(prefetch, {"Example"})


def test_canonical_title_dedup_merges_aliases(engine):
    prefetch = engine(wiki_resolver=lambda _: _wiki("J. Robert Oppenheimer"))
    prefetch.observe_utterance("Oppenheimer", 1)
    _ready(prefetch, {"Oppenheimer"})
    prefetch.observe_utterance("JRO", 5)
    prefetch.shutdown()
    assert prefetch.serve_instant("JRO", 8).entity == "Oppenheimer"
    assert prefetch.stats().prefetches_completed == 1


def test_distinct_canonical_pages_can_share_an_ambiguous_alias(engine):
    prefetch = engine()
    prefetch.observe_utterance("Mercury (planet)", 1)
    _ready(prefetch, {"Mercury (planet)"})
    prefetch.observe_utterance("Mercury (element)", 2)
    _ready(prefetch, {"Mercury (planet)", "Mercury (element)"})
    assert prefetch.serve_instant("Mercury (planet)", 3).cached_title == "Mercury (planet)"
    assert prefetch.serve_instant("Mercury (element)", 4).cached_title == "Mercury (element)"


@pytest.mark.parametrize("query", [
    "University of California, Berkeley",
    " ＵＣ BERKELEY ",
    "california berkeley university",
    "Berkeley campus",
    "university california berkeley campus",
])
def test_warm_lookup_accepts_title_alias_and_close_token_matches(engine, query):
    prefetch = engine(
        predictor=lambda *_: [_forecast("Berkeley University", aliases=["UC Berkeley"])],
        wiki_resolver=lambda _: {**_wiki("University of California, Berkeley"), "aliases": ["Berkeley campus"]},
    )
    prefetch.observe_utterance("particle physics", 10)
    _ready(prefetch, {"Berkeley University"})
    start = time.perf_counter()
    result = prefetch.serve_instant(query, 18)
    assert (time.perf_counter() - start) * 1000 < 50
    assert result.cached_title == "University of California, Berkeley"
    assert result.cached_url.startswith("https://")
    assert result.consumed and result.consumed_at_s == 18


def test_lookup_rejects_jaccard_below_cutoff(engine):
    prefetch = engine()
    prefetch.observe_utterance("University of Southern California", 2)
    _ready(prefetch, {"University of Southern California"})
    assert prefetch.serve_instant("University of Northern California Honolulu", 4) is None


def test_exact_name_takes_precedence_over_a_token_match(engine):
    prefetch = engine()
    prefetch.observe_utterance("large language model", 2)
    _ready(prefetch, {"large language model"})
    prefetch.observe_utterance("very large language model", 4)
    _ready(prefetch, {"large language model", "very large language model"})
    assert prefetch.serve_instant("large language model", 5).predicted_at_s == 2


def test_lookup_metrics_and_lookahead_use_video_time(engine):
    prefetch = engine()
    prefetch.observe_utterance("Alan Turing", 12.5)
    _ready(prefetch, {"Alan Turing"})
    assert prefetch.serve_instant("unrelated", 16) is None
    prefetch.serve_instant("Alan Turing", 20)
    prefetch.observe_utterance("", 45.5)
    assert prefetch.serve_instant("Alan Turing").consumed_at_s == 45.5
    stats = prefetch.stats()
    assert (stats.cache_hits, stats.cache_misses) == (2, 1)
    assert stats.hit_rate == pytest.approx(2 / 3)
    assert stats.mean_lookahead_s == pytest.approx((7.5 + 33) / 2)
    assert 0 < stats.mean_warm_serve_ms < 50


def test_top_ready_ranks_and_excludes_consumed_and_displayed(engine):
    prefetch = engine(predictor=lambda *_: [
        _forecast("One", 0.70), _forecast("Two", 0.90), _forecast("Three", 0.80),
    ])
    prefetch.observe_utterance("spoken words", 1)
    assert [c.entity for c in _ready(prefetch, {"One", "Two", "Three"})] == ["Two", "Three", "One"]
    assert [c.entity for c in prefetch.top_ready(1)] == ["Two"]
    assert prefetch.top_ready(0) == []
    prefetch.serve_instant("Two", 5)
    prefetch.observe_utterance("", 6, ["Three"])
    assert [c.entity for c in prefetch.top_ready()] == ["One"]


def test_returned_cards_cannot_mutate_the_cache(engine):
    prefetch = engine()
    predicted, = prefetch.observe_utterance("Example", 1)
    predicted.query = "tampered"
    ready, = _ready(prefetch, {"Example"})
    ready.cached_summary = "tampered"
    served = prefetch.serve_instant("Example", 3)
    assert served.query == "Example" and served.cached_summary == "Reference for Example"
    served.entity = "tampered"
    assert prefetch.serve_instant("Example", 4).entity == "Example"


def test_ttl_starts_at_fetch_and_is_not_extended_by_a_read(engine):
    wall_s = 100.0
    entered, release = threading.Event(), threading.Event()

    def wiki(query):
        entered.set()
        assert release.wait(2)
        return _wiki(query)

    prefetch = engine(clock=lambda: wall_s, ttl_s=10, wiki_resolver=wiki)
    try:
        prefetch.observe_utterance("Example", 20)
        assert entered.wait(1)
        wall_s = 120
    finally:
        release.set()
    _ready(prefetch, {"Example"})
    wall_s = 129.5
    assert prefetch.serve_instant("Example", 800)
    wall_s = 130
    assert prefetch.serve_instant("Example", 801) is None
    assert len(prefetch.observe_utterance("Example", 802)) == 1


def test_cache_eviction_is_least_recently_served(engine):
    prefetch = engine(max_cache=2)
    prefetch.observe_utterance("Apple", 1)
    _ready(prefetch, {"Apple"})
    prefetch.observe_utterance("Microsoft", 2)
    _ready(prefetch, {"Apple", "Microsoft"})
    assert prefetch.serve_instant("Apple", 3)
    prefetch.observe_utterance("Google", 4)
    _ready(prefetch, {"Google"})
    assert prefetch.serve_instant("Microsoft", 5) is None
    assert prefetch.serve_instant("Apple", 5)


@pytest.mark.parametrize("response", [
    None, {"url": "file:///tmp/foo", "extract": "invalid"}, {"url": "https://example.com", "extract": ""},
])
def test_failed_or_unusable_fetch_does_not_create_a_cache_entry(engine, response):
    prefetch = engine(wiki_resolver=lambda _: response)
    assert prefetch.observe_utterance("Example", 1)
    prefetch.shutdown()
    assert prefetch.top_ready() == []
    assert prefetch.serve_instant("Example", 4) is None
    assert prefetch.stats() == PrefetchStats(1, 0, 0, 1, 0.0, 0.0, 0.0)


def test_raising_resolver_releases_pending_key_for_retry(engine):
    attempts = 0

    def wiki(query):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError
        return _wiki(query)

    prefetch = engine(wiki_resolver=wiki)
    prefetch.observe_utterance("Example", 1)
    deadline = time.monotonic() + 2
    while not prefetch.observe_utterance("Example", 2):
        assert time.monotonic() < deadline
        time.sleep(0.002)
    _ready(prefetch, {"Example"})
    assert attempts == 2


def test_executor_limits_parallel_fetches_and_joins_workers(engine):
    release = threading.Event()
    all_started = threading.Event()
    workers = set()
    mutex = threading.Lock()

    def wiki(query):
        with mutex:
            workers.add(threading.current_thread())
            if len(workers) == 3:
                all_started.set()
        assert release.wait(2)
        return _wiki(query)

    with engine(wiki_resolver=wiki) as prefetch:
        try:
            for name in ("One", "Two", "Three", "Four", "Five"):
                prefetch.observe_utterance(name, 0)
            assert all_started.wait(1)
        finally:
            release.set()
    assert len(workers) == 3
    assert not any(worker.is_alive() for worker in workers)
    assert prefetch.stats().prefetches_completed == 5
    assert prefetch.observe_utterance("Six", 10) == []
    prefetch.shutdown()


@pytest.mark.parametrize("options", [{"max_cache": 0}, {"ttl_s": 0}, {"min_confidence": -0.1}])
def test_invalid_cache_configuration(options):
    with pytest.raises(ValueError):
        PredictivePrefetchEngine(**options)


def test_mcp_tool_schemas_match_observe_and_status_inputs():
    observe, status = PREFETCH_TOOLS
    assert observe["name"] == "omarchy_predictive_prefetch"
    assert observe["inputSchema"]["required"] == ["transcript_window", "video_t"]
    assert status["name"] == "omarchy_prefetch_status"
    assert status["inputSchema"]["properties"]["limit"]["default"] == 3


# Caption-aligned topic introductions. Labels and future transcript are evaluator inputs only.
_LIVE_REQUESTS = {
    "hinton_train": (
        (191, "Artificial neural network"),
        (232, "Ilya Sutskever"),
        (242, "John von Neumann"),
        (245, "Alan Turing"),
        (266, "AI safety"),
        (342, "ChatGPT"),
        (390, "Next-token prediction"),
    ),
    "veritasium_eval": (
        (656, "Gravitational potential"),
        (680, "Gauge invariance"),
        (721, "David Bohm"),
        (729, "J. Robert Oppenheimer"),
        (734, "Manhattan Project"),
        (744, "Leslie Groves"),
        (754, "Communist Party USA"),
        (798, "House Un-American Activities Committee"),
        (849, "Yakir Aharonov"),
        (866, "University of Bristol"),
    ),
}


def _replay_live_episode(episode_id):
    episode = EPISODES[episode_id]
    segments = load_transcript_segments(episode.youtube_id)
    # Give the viewer time to hear each new topic before issuing a reference request.
    # The same delay applies to every label, independently of forecast times and successes.
    requests = [(topic_s + 15, entity) for topic_s, entity in _LIVE_REQUESTS[episode_id]]
    displayed = []
    timings_ms = []
    hits = []
    playback_rate = 4.0
    start = time.monotonic()

    def wait_until(video_t):
        delay = start + (video_t - episode.start_s) / playback_rate - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def forecast():
        for video_t in range(int(episode.start_s), requests[-1][0], 12):
            wait_until(video_t)
            actual_t = episode.start_s + (time.monotonic() - start) * playback_rate
            if actual_t >= requests[-1][0]:
                break
            # Only use captions whose final word was available at forecast time.
            spoken = [s for s in segments if s["start"] + s["dur"] <= actual_t]
            window = slice_transcript(spoken, actual_t - 60, actual_t)
            prefetch.observe_utterance(window, actual_t, list(displayed))

    with PredictivePrefetchEngine() as prefetch, ThreadPoolExecutor(1) as observer:
        running = observer.submit(forecast)
        for video_t, entity in requests:
            wait_until(video_t)
            began = time.perf_counter()
            card = prefetch.serve_instant(entity, video_t)
            if card is not None:
                timings_ms.append((time.perf_counter() - began) * 1000)
                assert card.predicted_at_s < video_t
                assert card.cached_url and card.cached_summary
                hits.append(entity)
                displayed.append(entity)
        running.result()
    return prefetch.stats(), timings_ms, hits


@pytest.mark.skipif(
    any(not (TRANSCRIPT_DIR / f"{EPISODES[name].youtube_id}.json").is_file() for name in _LIVE_REQUESTS),
    reason="live benchmark requires the two cached source transcripts",
)
def test_live_transcript_prefetch_benchmark(capsys, record_property):
    """Replay two real clips at 4x with live prediction, gating and Wikipedia fetches."""
    with ThreadPoolExecutor(len(_LIVE_REQUESTS)) as replays:
        results = list(replays.map(_replay_live_episode, _LIVE_REQUESTS))

    for name, (stats, _, hits) in zip(_LIVE_REQUESTS, results):
        record_property(name, asdict(stats))
        with capsys.disabled():
            print(
                f"\n{name}: {stats.cache_hits}/{stats.cache_hits + stats.cache_misses} warm, "
                f"{stats.prefetches_completed}/{stats.predictions_made} forecasts grounded; {hits}"
            )
    total_hits = sum(stats.cache_hits for stats, _, _ in results)
    attempts = sum(stats.cache_hits + stats.cache_misses for stats, _, _ in results)
    timings = [ms for _, measured, _ in results for ms in measured]
    lookahead_s = sum(stats.mean_lookahead_s * stats.cache_hits for stats, _, _ in results)
    assert total_hits > 0, "Live replay produced no warm hits"
    with capsys.disabled():
        print(
            f"\nSpeculative hit rate {total_hits / attempts:.1%} ({total_hits}/{attempts}), "
            f"mean warm serve {sum(timings) / total_hits:.4f} ms, "
            f"max warm serve {max(timings):.4f} ms, mean lead {lookahead_s / total_hits:.2f} video seconds"
        )
    assert max(timings) < 50
