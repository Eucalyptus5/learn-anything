from tests.fakes import core, small
from tests.test_record import MARKS, answered, scored
from tutor.adapt import Due, drop_back, fired, hold_back, not_yet_streak, table_mode, threshold_weak
from tutor.lesson import Depth, RouteEntry
from tutor.record import Answered, LearnerRecord
from tutor.scorer import PriorHit, Scored, ScoreResult, TermHit
from tutor.subject_map import map_view

view = map_view(small())
ADVANTAGE_TERM = TermHit(term="advantage", idea="advantage")


def answers(codes: str) -> list[Answered]:
    return [answered(c) for c in codes.split()]


def wrong(prior: str | None = None, term: TermHit | None = None) -> ScoreResult:
    hit = PriorHit(idea=prior, misconception=0) if prior is not None else None
    return ScoreResult(marks=MARKS["wrong"], prior=hit, misused_term=term)


def record_of(**statuses: str) -> LearnerRecord:
    record = LearnerRecord()
    for idea, status in statuses.items():
        if status == "secure":
            record.apply(idea, scored("solid"), 1.0, scene=1)
            record.apply(idea, scored("solid"), 2.0, scene=2)
        elif status == "solid":
            record.apply(idea, scored("solid"), 1.0, scene=1)
        else:
            record.apply(idea, scored("partial"), 1.0, scene=1)
    return record


def route(depth: Depth) -> list[RouteEntry]:
    return [
        RouteEntry(idea="policy", depth="skip"),
        RouteEntry(idea="returns", depth=depth),
        RouteEntry(idea="advantage", depth="full"),
    ]


def test_two_weak_of_three_go_worked() -> None:
    assert table_mode(answers("s p w"), "open") == "worked"
    assert table_mode(answers("p s s"), "open") == "open"
    assert table_mode(answers("p w"), "open") == "worked"


def test_three_fast_solid_go_open() -> None:
    assert table_mode(answers("f f f"), "worked") == "open"
    assert table_mode(answers("f s f"), "worked") == "worked"
    assert table_mode(answers("f f ?"), "worked") == "worked"


def test_pending_is_neither() -> None:
    assert table_mode(answers("? ? p"), "open") == "open"


def test_three_not_yet_go_worked() -> None:
    assert table_mode(answers("n n n"), "open") == "worked"


def test_the_not_yet_streak() -> None:
    assert not_yet_streak(answers("s n n n"))
    assert not_yet_streak(answers("n n n n n n"))
    assert not not_yet_streak(answers("n n"))
    assert not not_yet_streak(answers("n n n n"))
    assert not not_yet_streak(answers("n n n s"))


def test_drop_back_to_a_skipped_need() -> None:
    assert drop_back(view, LearnerRecord(), route("skip"), "advantage") == ("returns", "full")


def test_drop_back_to_a_taught_need() -> None:
    record = LearnerRecord()
    record.taught("returns", 1.0, 1)
    assert drop_back(view, record, route("full"), "advantage") == ("returns", "catch_up")
    assert drop_back(view, record, route("skip"), "advantage") == ("returns", "catch_up")


def test_drop_back_passes_secure_needs() -> None:
    record = record_of(ratio="secure", advantage="partial")
    record.taught("advantage", 3.0, 2)
    assert drop_back(view, record, route("full"), "clip") == ("advantage", "catch_up")


def test_drop_back_from_the_bottom() -> None:
    assert drop_back(view, LearnerRecord(), route("full"), "policy") is None


def test_drop_back_passes_an_untaught_route_need() -> None:
    assert drop_back(view, LearnerRecord(), route("full"), "advantage") is None
    assert drop_back(view, LearnerRecord(), route("brief"), "advantage") is None


def test_drop_back_reads_the_map_core_before_the_rest_lands() -> None:
    record = LearnerRecord()
    record.taught("returns", 1.0, 1)
    assert drop_back(core(), LearnerRecord(), route("skip"), "advantage") == ("returns", "full")
    assert drop_back(core(), record, route("full"), "advantage") == ("returns", "catch_up")


def test_a_reask_still_wrong_fires_its_idea() -> None:
    earlier = scored("wrong", misconception=0)
    assert fired("clip", earlier, scored("wrong")) == Due("clip", False, "misconception")
    assert fired("clip", earlier, scored("partial")) is None
    assert fired("clip", scored("wrong"), scored("wrong")) is None
    assert fired("clip", earlier, scored("wrong", runs=1)) is None


def test_a_missing_prerequisite_fires_it() -> None:
    twice = Scored("wrong", True, [wrong("advantage"), wrong("advantage"), wrong()])
    once = Scored("wrong", True, [wrong("advantage"), wrong(), wrong()])
    hit = PriorHit(idea="advantage", misconception=0)
    assert fired("clip", None, twice) == Due("advantage", False, "prerequisite")
    assert fired("clip", None, once) is None
    assert fired("clip", None, scored("partial", prior=hit)) is None
    assert fired("clip", None, scored("wrong", runs=1, prior=hit)) is None


def test_a_misused_prerequisite_term_fires_it() -> None:
    ratio_term = TermHit(term="ratio", idea="ratio")
    twice = Scored("wrong", True, [wrong(term=ADVANTAGE_TERM)] * 2 + [wrong()])
    once = Scored("wrong", True, [wrong(term=ADVANTAGE_TERM), wrong(), wrong()])
    mixed = Scored("wrong", True, [wrong("ratio"), wrong(term=ratio_term), wrong()])
    both = Scored(
        "wrong",
        True,
        [wrong("ratio", ADVANTAGE_TERM), wrong("ratio"), wrong(term=ADVANTAGE_TERM)],
    )
    assert fired("clip", None, twice) == Due("advantage", False, "prerequisite")
    assert fired("clip", None, once) is None
    assert fired("clip", None, scored("partial", misused_term=ADVANTAGE_TERM)) is None
    assert fired("clip", None, mixed) is None
    assert fired("clip", None, both) == Due("ratio", False, "prerequisite")


def test_a_single_run_term_fires_nothing() -> None:
    assert fired("clip", None, scored("wrong", runs=1, misused_term=ADVANTAGE_TERM)) is None


def test_threshold_weak() -> None:
    assert threshold_weak(None, revealed=True)
    assert threshold_weak(None, revealed=False)
    assert not threshold_weak(scored("solid"), revealed=False)
    assert threshold_weak(scored("solid"), revealed=True)
    assert threshold_weak(scored("solid", agreed=False), revealed=False)
    assert threshold_weak(scored("solid", runs=1), revealed=False)


def test_hold_back_holds_weak_needs_of_the_next_idea() -> None:
    record = record_of(policy="partial", advantage="partial", ratio="partial", baseline="solid")
    assert hold_back(view, record, "clip", ()) == [
        Due("policy", True, "hold_back"),
        Due("advantage", True, "hold_back"),
        Due("ratio", True, "hold_back"),
    ]


def test_hold_back_skips_used_and_missing() -> None:
    record = record_of(policy="partial", advantage="partial", ratio="partial", baseline="solid")
    record.ideas["advantage"].missing = True
    assert hold_back(view, record, "clip", {"ratio"}) == [Due("policy", True, "hold_back")]


def test_hold_back_holds_a_taught_weak_threshold() -> None:
    record = record_of(advantage="partial")
    assert hold_back(view, record, "trust", ()) == []
    record.taught("advantage", 2.0, 1)
    assert hold_back(view, record, "trust", ()) == [Due("advantage", True, "hold_back")]
