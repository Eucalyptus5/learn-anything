from typing import Literal

from tests.fakes import small
from tutor.probe import Ask, ProbeResult, ProbeState, Result
from tutor.scorer import Scored
from tutor.subject_map import QuestionKind, map_view

view = map_view(small())
ok = Scored("solid", True, [])
weak = Scored("wrong", True, [])
split = Scored("partial", False, [])


def probe() -> ProbeState:
    return ProbeState(map_view(small()))


def ask(
    p: ProbeState,
    idea: str,
    result: Result | None = None,
    t: float = 0.0,
    kind: QuestionKind | Literal["follow_up"] = "explain",
) -> int:
    index = p.asked(Ask(idea, kind), t)
    if result is not None:
        p.answered(index, result)
    return index


def confirm(p: ProbeState, idea: str, scored: Scored, t: float = 0.0) -> int:
    index = p.asked(Ask(idea, "explain"), t)
    p.confirmed(index, scored)
    return index


def run(p: ProbeState, result: Result) -> list[Ask]:
    asks = []
    while (next_ask := p.next_ask(1.0)) is not None:
        asks.append(next_ask)
        p.answered(p.asked(next_ask, 1.0), result)
    return asks


def test_the_first_question_is_the_map_start_even_with_a_reading() -> None:
    assert probe().first() == Ask("policy", "explain")
    p = probe()
    p.placed = "advantage"
    assert p.first() == Ask("policy", "explain")
    assert p.next_ask(1.0) == Ask("policy", "explain")


def test_the_reading_places_the_questions_after_the_first() -> None:
    p = probe()
    ask(p, "policy", "solid")
    p.placed = "advantage"
    assert run(p, "solid") == [Ask("advantage", "explain"), Ask("clip", "explain")] + [
        Ask("ppo", "explain")
    ]
    p = probe()
    p.placed = "advantage"
    ask(p, "policy")
    assert p.next_ask(1.0) == Ask("advantage", "explain")
    assert p.moves(0, 1.0)["solid"] == Ask("advantage", "explain")
    assert p.moves(0, 1.0)["wrong"] == Ask("ratio", "explain")
    p = probe()
    ask(p, "policy", "solid")
    p.placed = "returns"
    assert p.next_ask(1.0) == Ask("returns", "explain")
    p = probe()
    p.placed = "policy"
    ask(p, "policy", "solid")
    assert p.next_ask(1.0) == Ask("returns", "explain")
    p = probe()
    p.placed = "advantage"
    ask(p, "policy", "solid")
    ask(p, "advantage")
    assert p.next_ask(1.0) == Ask("returns", "explain")


def test_the_placed_idea_one_above_the_highest_solid_is_asked_next() -> None:
    p = probe()
    p.placed = "returns"
    policy = ask(p, "policy")
    assert p.moves(policy, 1.0)["solid"] == Ask("returns", "explain")
    p = probe()
    p.placed = "clip"
    ask(p, "policy", "solid")
    ask(p, "returns", "solid")
    advantage = ask(p, "advantage")
    assert p.moves(advantage, 1.0)["solid"] == Ask("clip", "explain")
    p.answered(advantage, "solid")
    assert p.next_ask(1.0) == Ask("clip", "explain")


def test_the_second_lost_answer_stops_the_probe() -> None:
    p = probe()
    policy = ask(p, "policy")
    assert p.lost(policy) == 1
    assert p.stopped(1.0) is None
    assert p.answers == 0
    assert p.lost(policy) == 2
    assert p.stopped(1.0) == "lost"
    assert p.start(1.0) == "policy"
    assert p.questions == 1
    assert p.report().results == []
    assert p.report().unsettled == ["policy", "ratio", "baseline", "trust"]


def test_a_lost_stop_starts_from_confirmed_results() -> None:
    p = probe()
    policy = ask(p, "policy")
    p.lost(policy)
    p.answered(policy, "solid")
    returns = ask(p, "returns", t=1.0)
    assert p.lost(returns) == 2
    assert p.stopped(2.0) == "lost"
    assert p.start(2.0) is None
    p.confirmed(policy, ok)
    assert p.start(2.0) == "returns"
    report = p.report()
    assert report.results == [ProbeResult("policy", "solid", True, True)]
    assert report.unsettled == ["returns", "ratio", "baseline", "trust"]


def test_an_unheard_lost_answer_does_not_count() -> None:
    p = probe()
    p.lost(ask(p, "policy"))
    p.unasked(0)
    p.lost(ask(p, "policy", t=1.0))
    assert p.stopped(2.0) is None


def test_two_not_sure_answers_in_a_row_stop_the_probe_as_lost() -> None:
    p = probe()
    policy = ask(p, "policy", "not_yet")
    assert p.stopped(1.0) is None
    returns = ask(p, "returns", t=1.0)
    assert p.moves(returns, 1.0)["not_yet"] is None
    assert p.moves(returns, 1.0)["wrong"] is not None
    p.answered(returns, "not_yet")
    assert p.not_sure
    assert p.stopped(2.0) == "lost"
    assert p.next_ask(2.0) is None
    assert p.start(2.0) is None
    p.confirmed(policy, weak)
    p.confirmed(returns, weak)
    assert p.start(2.0) == "policy"
    assert p.report().unsettled == ["ratio", "baseline", "trust"]


def test_a_right_answer_between_not_sures_resets_the_run() -> None:
    for between in ("solid", "partial"):
        p = probe()
        ask(p, "advantage", "not_yet")
        ask(p, "policy", between, t=1.0)
        ask(p, "returns", "not_yet", t=2.0)
        assert not p.not_sure
        assert p.stopped(3.0) is None
        ask(p, "returns", "not_yet", t=3.0)
        assert p.stopped(4.0) == "lost"


def test_a_voided_not_sure_does_not_count() -> None:
    p = probe()
    ask(p, "policy", "not_yet")
    p.unasked(ask(p, "returns", "not_yet", t=1.0))
    assert not p.not_sure
    assert p.stopped(2.0) is None
    assert p.next_ask(2.0) is not None


def test_a_passed_silence_never_counts_toward_not_sure() -> None:
    p = probe()
    p.passed(ask(p, "policy"))
    assert p.next_ask(1.0) == Ask("ratio", "explain")
    ask(p, "ratio", "not_yet", t=1.0)
    assert not p.not_sure
    assert p.stopped(2.0) is None
    p.passed(ask(p, "baseline", t=2.0))
    assert not p.not_sure
    ask(p, "trust", "not_yet", t=3.0)
    assert p.not_sure


def test_a_passed_silence_is_settled_without_a_score() -> None:
    p = probe()
    p.passed(ask(p, "policy"))
    returns = ask(p, "returns", "not_yet", t=1.0)
    advantage = ask(p, "advantage", "not_yet", t=2.0)
    assert p.stopped(3.0) == "lost"
    assert p.start(3.0) is None
    p.confirmed(returns, weak)
    p.confirmed(advantage, weak)
    assert p.start(3.0) == "policy"
    assert ProbeResult("policy", "not_yet", False, False) in p.report().results


def test_the_climb_moves_one_idea() -> None:
    p = probe()
    ask(p, "policy", "solid")
    assert run(p, "solid") == [
        Ask("returns", "explain"),
        Ask("advantage", "explain"),
        Ask("clip", "explain"),
        Ask("ppo", "explain"),
    ]
    p = probe()
    ask(p, "policy", "solid")
    ask(p, "returns", "wrong")
    assert p.next_ask(1.0) == Ask("ratio", "explain")
    p = probe()
    ask(p, "policy", "wrong")
    assert p.next_ask(1.0) == Ask("ratio", "explain")
    p = probe()
    ask(p, "advantage", "not_yet")
    assert p.next_ask(1.0) == Ask("returns", "explain")
    p = probe()
    policy = ask(p, "policy")
    assert p.answers == 0
    p.answered(policy, "solid")
    assert p.answers == 1
    returns = ask(p, "returns", "wrong", t=1.0)
    p.unasked(returns)
    assert p.answers == 1


def test_weak_moves_down() -> None:
    for result in ("wrong", "not_yet"):
        p = probe()
        ask(p, "advantage", result)
        assert p.next_ask(1.0) == Ask("returns", "explain")


def test_partial_gets_one_follow_up() -> None:
    p = probe()
    first = ask(p, "advantage", "partial")
    assert p.follow_up_allowed(first, 1.0)
    follow_up = ask(p, "advantage", "partial", kind="follow_up")
    assert not p.follow_up_allowed(follow_up, 1.0)
    assert not p.follow_up_allowed(first, 1.0)
    assert p.next_ask(1.0) == Ask("returns", "explain")
    assert p.questions == 2


def test_an_idea_is_put_at_most_twice() -> None:
    p = probe()
    first = ask(p, "advantage", "partial")
    assert not p.spent("advantage")
    p.reasked(first)
    assert p.spent("advantage")
    assert not p.follow_up_allowed(first, 1.0)
    assert p.moves(first, 1.0)["partial"] == Ask("returns", "explain")
    p = probe()
    p.unasked(ask(p, "policy"))
    assert not p.spent("policy")
    again = ask(p, "policy", "partial", t=1.0)
    assert p.spent("policy")
    assert not p.follow_up_allowed(again, 1.0)


def test_an_unheard_ask_is_not_a_put() -> None:
    p = probe()
    p.unheard(ask(p, "advantage"))
    first = ask(p, "advantage", "partial", t=1.0)
    assert not p.spent("advantage")
    assert p.follow_up_allowed(first, 1.0)


def test_labels_bracket() -> None:
    p = probe()
    ask(p, "advantage", "solid")
    ask(p, "clip", "wrong")
    assert p.label_start() == "clip"
    p = probe()
    ask(p, "returns", "solid")
    ask(p, "advantage", "wrong")
    assert p.label_start() == "advantage"
    p = probe()
    ask(p, "policy", "wrong")
    assert p.label_start() == "policy"


def test_branches_above_the_bracket() -> None:
    p = probe()
    ask(p, "advantage", "solid")
    ask(p, "clip", "wrong")
    assert run(p, "solid") == [
        Ask("ratio", "explain"),
        Ask("baseline", "explain"),
        Ask("trust", "explain"),
    ]
    p = probe()
    ask(p, "advantage", "solid")
    ask(p, "clip", "solid")
    ask(p, "ppo", "wrong")
    assert run(p, "solid") == [Ask("trust", "explain")]


def test_known_ideas_are_not_asked() -> None:
    p = probe()
    confirm(p, "returns", ok)
    asks = run(p, "wrong")
    assert asks
    assert "policy" not in [a.idea for a in asks]


def test_the_cap_counts_questions() -> None:
    p = probe()
    for _ in range(5):
        ask(p, "advantage")
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "cap"


def test_the_cap_counts_time() -> None:
    p = probe()
    ask(p, "advantage", "solid", t=0.0)
    assert p.next_ask(239.9) == Ask("clip", "explain")
    assert p.next_ask(240.0) is None


def test_the_bracket_settles_on_its_scores() -> None:
    p = probe()
    advantage = ask(p, "advantage", "solid")
    clip = ask(p, "clip", "wrong")
    assert not p.bracket_settled()
    p.confirmed(advantage, ok)
    assert not p.bracket_settled()
    p.confirmed(clip, weak)
    assert p.bracket_settled()


def test_a_follow_up_reads_the_last_map_question() -> None:
    p = probe()
    ask(p, "advantage")
    assert p.question(Ask("advantage", "follow_up")) == view.idea("advantage").explain
    assert p.question(Ask("clip", "predict")) == view.idea("clip").predict


def test_an_overturn_recomputes() -> None:
    p = probe()
    advantage = ask(p, "advantage", "solid")
    ask(p, "clip", "wrong")
    p.confirmed(advantage, weak)
    assert p.next_ask(1.0) == Ask("returns", "explain")
    assert p.label_start() is None


def test_stopping_counts_only_confirmed_results() -> None:
    p = probe()
    labels = [("advantage", "solid"), ("clip", "solid"), ("ppo", "wrong"), ("trust", "solid")]
    indices = [ask(p, idea, result) for idea, result in labels]
    assert p.stopped(1.0) is None
    for index, scored in zip(indices[:3], (ok, ok, weak)):
        p.confirmed(index, scored)
    assert p.stopped(1.0) is None
    p.confirmed(indices[3], ok)
    assert p.stopped(1.0) == "rule"


def test_the_start() -> None:
    p = probe()
    confirm(p, "returns", ok)
    confirm(p, "advantage", weak)
    for idea in ("ratio", "baseline", "trust"):
        confirm(p, idea, ok)
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "advantage"
    p = probe()
    for idea in ("advantage", "returns", "policy", "ratio", "baseline"):
        confirm(p, idea, weak)
    assert p.stopped(1.0) == "cap"
    assert p.start(1.0) == "policy"
    p = probe()
    confirm(p, "ppo", ok)
    assert p.start(1.0) == "ppo"


def test_the_start_and_the_held_list_wait_for_every_score_in_flight() -> None:
    p = probe()
    confirm(p, "advantage", ok, 0.0)
    clip = ask(p, "clip", "solid", t=10.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) is None
    p.confirmed(clip, ok)
    assert p.start(240.0) == "ppo"
    p = probe()
    confirm(p, "advantage", ok, 0.0)
    confirm(p, "clip", weak, 10.0)
    ratio = ask(p, "ratio", "solid", t=20.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) is None
    p.confirmed(ratio, ok)
    assert p.start(240.0) == "clip"
    assert "ratio" not in p.report().held


def test_a_disagreement_is_weak_and_unsettled() -> None:
    p = probe()
    confirm(p, "advantage", split)
    assert p.next_ask(1.0) == Ask("returns", "explain")
    assert p.report().unsettled == ["advantage"]


def test_the_cap_leaves_ideas_unsettled() -> None:
    p = probe()
    confirm(p, "advantage", ok, 0.0)
    confirm(p, "clip", weak, 10.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) == "clip"
    report = p.report()
    assert report.unsettled == ["ratio", "baseline", "trust"]
    assert report.held == ["ratio", "baseline"]
    p = probe()
    confirm(p, "advantage", ok, 0.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) == "clip"
    assert p.report().unsettled == ["clip", "ratio", "baseline", "trust"]


def test_the_question_cap_reaches_the_report_unstopped() -> None:
    p = probe()
    confirm(p, "advantage", ok)
    confirm(p, "ratio", split)
    confirm(p, "policy", ok)
    ask(p, "baseline")
    ask(p, "trust")
    assert p.report().unsettled == ["clip", "ratio", "baseline", "trust"]


def test_weak_prerequisites_of_the_start_are_held() -> None:
    p = probe()
    confirm(p, "advantage", ok)
    confirm(p, "baseline", ok)
    for idea in ("clip", "ratio", "trust"):
        confirm(p, idea, weak)
    assert p.start(1.0) == "clip"
    assert p.report().held == ["ratio"]


def test_a_solid_top_starts_after_its_weak_branches() -> None:
    p = probe()
    confirm(p, "advantage", ok)
    clip = ask(p, "clip", "wrong")
    confirm(p, "ratio", weak)
    p.confirmed(clip, ok)
    confirm(p, "ppo", ok)
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "ppo"
    assert p.report().held == ["ratio"]


def test_moves_follow_each_result() -> None:
    p = probe()
    advantage = ask(p, "advantage", t=0.0)
    before = p.next_ask(1.0)
    assert p.moves(advantage, 1.0) == {
        "solid": Ask("clip", "explain"),
        "partial": Ask("advantage", "follow_up"),
        "wrong": Ask("returns", "explain"),
        "not_yet": Ask("returns", "explain"),
    }
    assert p.questions == 1
    assert p.next_ask(1.0) == before
    p.answered(advantage, "solid")
    assert p.next_ask(1.0) == Ask("clip", "explain")


def test_moves_mirror_branches_and_the_cap() -> None:
    p = probe()
    ask(p, "advantage", "solid")
    clip = ask(p, "clip")
    assert p.moves(clip, 1.0)["wrong"] == Ask("ratio", "explain")
    p = probe()
    ask(p, "advantage", "partial")
    follow_up = ask(p, "advantage", kind="follow_up")
    assert p.moves(follow_up, 1.0)["partial"] == Ask("returns", "explain")
    p = probe()
    indices = [ask(p, "advantage") for _ in range(5)]
    none = {"solid": None, "partial": None, "wrong": None, "not_yet": None}
    assert p.moves(indices[-1], 1.0) == none


def test_the_latest_answer_wins() -> None:
    p = probe()
    first = ask(p, "advantage", "partial")
    follow_up = ask(p, "advantage", kind="follow_up")
    p.confirmed(follow_up, ok)
    p.confirmed(first, Scored("partial", True, []))
    assert p.next_ask(1.0) == Ask("clip", "explain")


def test_every_probe_ask_is_explain() -> None:
    assert probe().first().kind == "explain"
    p = probe()
    ask(p, "advantage", "solid")
    assert p.next_ask(1.0).kind == "explain"
    p = probe()
    ask(p, "advantage", "wrong")
    assert p.next_ask(1.0).kind == "explain"


def test_an_unheard_ask_is_undone() -> None:
    p = probe()
    ask(p, "advantage", "solid")
    clip = ask(p, "clip", t=1.0)
    p.unasked(clip)
    assert p.questions == 1
    assert p.next_ask(2.0) == Ask("clip", "explain")


def test_the_report() -> None:
    p = probe()
    advantage = ask(p, "advantage", "solid")
    ask(p, "clip", "wrong")
    report = p.report()
    assert report.results == [
        ProbeResult("advantage", "solid", False, False),
        ProbeResult("clip", "wrong", False, False),
    ]
    assert report.known == []
    p.confirmed(advantage, ok)
    report = p.report()
    assert report.results[0] == ProbeResult("advantage", "solid", True, True)
    assert report.known == ["policy", "returns"]
