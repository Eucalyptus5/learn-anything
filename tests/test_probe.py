import pytest

from tests.fakes import core
from tutor.probe import PICKED_RIGHT, RESULTS, WHY, Ask, ProbeResult, ProbeState
from tutor.scorer import Scored, Status
from tutor.subject_map import main_chain

ok = Scored("solid", True, [])
weak = Scored("wrong", True, [])
split = Scored("partial", False, [])
OPEN_BRANCHES = ["ratio", "baseline", "trust"]


def probe() -> ProbeState:
    return ProbeState(core())


def run(p: ProbeState) -> list[Ask]:
    asks = []
    while (next_ask := p.next_ask(1.0)) is not None:
        asks.append(next_ask)
        index = p.asked(next_ask, 1.0)
        if next_ask.kind == "pick":
            p.picked(index)
        else:
            p.confirmed(index, ok)
    return asks


def pair(idea: str) -> list[Ask]:
    return [Ask(idea, "pick"), Ask(idea, "why")]


chain = main_chain(core())


def right(p: ProbeState, idea: str, t: float = 0.0) -> int:
    index = p.asked(Ask(idea, "pick"), t)
    p.picked(index)
    return index


def why(p: ProbeState, idea: str, scored: Scored | None = None, t: float = 0.0) -> int:
    index = p.asked(Ask(idea, "why"), t)
    if scored is not None:
        p.confirmed(index, scored)
    return index


def solid(p: ProbeState, idea: str, t: float = 0.0) -> None:
    right(p, idea, t)
    why(p, idea, ok, t)


def miss(p: ProbeState, idea: str, label: str = "picked_wrong", t: float = 0.0) -> int:
    index = p.asked(Ask(idea, "pick"), t)
    p.answered(index, RESULTS[label])
    return index


def test_the_check_asks_a_pick_then_a_why() -> None:
    p = probe()
    assert p.first() == Ask(chain[0], "pick")
    assert p.next_ask(0.0) == Ask(chain[0], "pick")
    right(p, chain[0])
    assert p.questions == 1
    assert p.next_ask(1.0) == Ask(chain[0], "why")
    asked = why(p, chain[0], t=1.0)
    assert p.questions == 1
    assert p.answers == 0
    p.answered(asked, "solid")
    assert p.questions == 1
    assert p.answers == 1


def test_a_wrong_pick_ends_the_check_there() -> None:
    p = probe()
    miss(p, chain[0])
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == chain[0]
    p = probe()
    solid(p, chain[0])
    miss(p, chain[1], t=1.0)
    assert p.next_ask(2.0) is None
    assert p.stopped(2.0) == "rule"
    assert p.start(2.0) == chain[1]


def test_not_sure_ends_the_check_at_once() -> None:
    for label in ("not_yet", "tell_me"):
        p = probe()
        miss(p, chain[0], label)
        assert p.next_ask(1.0) is None
        assert p.stopped(1.0) == "rule"
        assert p.start(1.0) == chain[0]


@pytest.mark.parametrize("status", ["partial", "wrong"])
def test_a_right_pick_with_a_weak_why_is_a_miss(status: Status) -> None:
    for before in (0, 1):
        p = probe()
        for idea in chain[:before]:
            solid(p, idea)
        right(p, chain[before], 1.0)
        asked = why(p, chain[before], t=1.0)
        p.answered(asked, status)
        assert p.next_ask(2.0) is None
        assert p.label_start() == chain[before]
        assert p.stopped(2.0) is None
        p.confirmed(asked, Scored(status, True, []))
        assert p.stopped(2.0) == "rule"
        assert p.start(2.0) == chain[before]


def missed(p: ProbeState, idea: str, how: str) -> None:
    if how in RESULTS:
        miss(p, idea, how, 1.0)
        return
    right(p, idea, 1.0)
    why(p, idea, Scored("partial", True, []), 1.0)


MISSES = ["picked_wrong", "not_yet", "weak_why"]


@pytest.mark.parametrize("how", MISSES)
def test_a_miss_on_the_reaches_jump_steps_down_one(how: str) -> None:
    p = probe()
    p.placed = chain[3]
    solid(p, chain[0])
    assert p.next_ask(1.0) == Ask(chain[3], "pick")
    missed(p, chain[3], how)
    assert p.next_ask(2.0) == Ask(chain[2], "pick")
    assert p.stopped(2.0) is None
    assert p.label_start() is None


@pytest.mark.parametrize("how", MISSES)
def test_a_second_miss_after_the_step_down_ends_the_check(how: str) -> None:
    p = probe()
    p.placed = chain[3]
    solid(p, chain[0])
    miss(p, chain[3], t=1.0)
    missed(p, chain[2], how)
    assert p.next_ask(3.0) is None
    assert p.stopped(3.0) == "rule"
    assert p.start(3.0) == chain[2]
    p = probe()
    p.placed = chain[3]
    solid(p, chain[0])
    miss(p, chain[3], t=1.0)
    solid(p, chain[2], 2.0)
    assert p.next_ask(3.0) is None
    assert p.stopped(3.0) == "rule"
    assert p.start(3.0) == chain[3]


def test_a_pick_and_its_why_are_one_question() -> None:
    p = probe()
    for idea in (*chain[:3], "ratio"):
        solid(p, idea)
    assert p.questions == 4
    assert p.answers == 4
    assert p.stopped(1.0) is None
    assert p.next_ask(1.0) == Ask(chain[3], "pick")
    right(p, chain[3], 1.0)
    assert p.questions == 5
    assert p.stopped(2.0) is None
    assert p.next_ask(2.0) == Ask(chain[3], "why")
    why(p, chain[3], ok, 2.0)
    assert p.questions == 5
    assert p.next_ask(3.0) is None
    assert p.stopped(3.0) == "cap"
    assert p.start(3.0) == chain[4]


def test_a_right_pick_on_the_last_idea_is_asked_why() -> None:
    p = probe()
    p.placed = chain[-1]
    solid(p, chain[0])
    assert p.next_ask(1.0) == Ask(chain[-1], "pick")
    right(p, chain[-1], 1.0)
    assert p.stopped(2.0) is None
    assert p.next_ask(2.0) == Ask(chain[-1], "why")
    why(p, chain[-1], ok, 2.0)
    assert p.stopped(3.0) == "rule"
    assert p.start(3.0) == chain[-1]
    p = probe()
    p.placed = chain[3]
    solid(p, chain[0])
    miss(p, chain[3], t=1.0)
    right(p, chain[2], 2.0)
    assert p.next_ask(3.0) == Ask(chain[2], "why")
    assert p.label_start() is None


def test_a_right_pick_past_the_time_cap_is_asked_why() -> None:
    p = probe()
    solid(p, chain[0], 0.0)
    right(p, chain[1], 241.0)
    assert p.stopped(241.0) is None
    assert p.next_ask(241.0) == Ask(chain[1], "why")
    asked = why(p, chain[1], t=242.0)
    assert p.stopped(242.0) is None
    p.answered(asked, "solid")
    assert p.next_ask(243.0) is None
    assert p.start(243.0) is None
    p.confirmed(asked, ok)
    assert p.stopped(243.0) == "cap"
    assert p.start(243.0) == chain[2]


def test_a_why_after_its_pick_has_its_own_puts() -> None:
    p = probe()
    assert p.question(Ask(chain[0], "why")).expects == core().opening.why
    pick = p.asked(Ask(chain[0], "pick"), 0.0)
    p.reasked(pick)
    assert p.spent(Ask(chain[0], "pick"))
    p.picked(pick)
    asked = why(p, chain[0], t=1.0)
    assert not p.spent(Ask(chain[0], "why"))
    p.reasked(asked)
    assert p.spent(Ask(chain[0], "why"))
    assert p.question(Ask(chain[0], "why")).expects == core().idea(chain[0]).pick.why
    p = probe()
    right(p, chain[0])
    why(p, chain[0], t=1.0)
    assert not p.spent(Ask(chain[0], "pick"))
    assert not p.spent(Ask(chain[0], "why"))


def test_the_brief_set_does_not_change_with_the_stop() -> None:
    bracketed = probe()
    solid(bracketed, chain[0])
    miss(bracketed, chain[1], t=1.0)
    assert bracketed.label_start() == chain[1]
    lost = probe()
    solid(lost, chain[0])
    asked = lost.asked(Ask(chain[1], "pick"), 1.0)
    lost.lost(asked)
    lost.lost(asked)
    assert lost.stopped(2.0) == "lost"
    assert lost.start(2.0) == chain[1]
    assert bracketed.report().unsettled == OPEN_BRANCHES
    assert lost.report().unsettled == OPEN_BRANCHES
    unstopped = probe()
    solid(unstopped, chain[0])
    assert unstopped.stopped(1.0) is None
    assert unstopped.report().unsettled == OPEN_BRANCHES


def test_the_brief_set_at_the_label_bracket_is_the_stops() -> None:
    p = probe()
    p.placed = chain[-1]
    solid(p, chain[0])
    right(p, chain[-1], 1.0)
    asked = why(p, chain[-1], t=1.0)
    p.answered(asked, "solid")
    assert p.label_start() == chain[-1]
    assert p.stopped(2.0) is None
    launched = p.report().unsettled
    p.confirmed(asked, ok)
    assert p.stopped(2.0) == "rule"
    assert launched == p.report().unsettled == []
    p = probe()
    p.placed = chain[-1]
    solid(p, chain[0])
    right(p, chain[-1], 1.0)
    asked = why(p, chain[-1], t=1.0)
    p.answered(asked, "solid")
    p.confirmed(asked, weak)
    assert p.report().unsettled == OPEN_BRANCHES


def test_a_story_why_is_the_first_question() -> None:
    p = probe()
    asked = p.asked(Ask(chain[0], "why"), 0.0)
    assert p.questions == 1
    p.answered(asked, "solid")
    p.confirmed(asked, ok)
    assert p.questions == 1
    assert p.answers == 1
    assert p.stopped(1.0) is None
    assert p.next_ask(1.0) == Ask(chain[1], "pick")
    p = probe()
    p.placed = chain[3]
    why(p, chain[0], ok)
    assert p.next_ask(1.0) == Ask(chain[3], "pick")
    p = probe()
    asked = why(p, chain[0])
    p.answered(asked, "solid")
    p.confirmed(asked, Scored("partial", True, []))
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == chain[0]


def test_the_first_question_is_the_map_start_even_with_a_reading() -> None:
    assert probe().first() == Ask("policy", "pick")
    p = probe()
    p.placed = "advantage"
    assert p.first() == Ask("policy", "pick")
    assert p.next_ask(1.0) == Ask("policy", "pick")


def test_the_reading_places_the_questions_after_the_first() -> None:
    p = probe()
    solid(p, "policy")
    p.placed = "advantage"
    assert run(p) == [*pair("advantage"), *pair("clip"), *pair("ppo")]
    p = probe()
    p.placed = "advantage"
    right(p, "policy")
    asked = why(p, "policy")
    assert p.moves(asked, 1.0)["answered_right"] == Ask("advantage", "pick")
    assert p.moves(asked, 1.0)["answered_wrong"] is None
    p.confirmed(asked, ok)
    assert p.next_ask(1.0) == Ask("advantage", "pick")
    p = probe()
    solid(p, "policy")
    p.placed = "returns"
    assert p.next_ask(1.0) == Ask("returns", "pick")
    p = probe()
    p.placed = "policy"
    solid(p, "policy")
    assert p.next_ask(1.0) == Ask("returns", "pick")
    p = probe()
    p.placed = "advantage"
    solid(p, "policy")
    p.unasked(p.asked(Ask("advantage", "pick"), 1.0))
    assert p.next_ask(1.0) == Ask("advantage", "pick")


def test_the_placed_idea_one_above_the_highest_solid_is_asked_next() -> None:
    p = probe()
    p.placed = "returns"
    right(p, "policy")
    policy = why(p, "policy")
    assert p.moves(policy, 1.0)["answered_right"] == Ask("returns", "pick")
    p = probe()
    p.placed = "clip"
    solid(p, "policy")
    solid(p, "returns")
    right(p, "advantage")
    advantage = why(p, "advantage")
    assert p.moves(advantage, 1.0)["answered_right"] == Ask("clip", "pick")
    p.answered(advantage, "solid")
    assert p.next_ask(1.0) == Ask("clip", "pick")


def test_the_second_lost_answer_stops_the_probe() -> None:
    p = probe()
    policy = p.asked(Ask("policy", "pick"), 0.0)
    assert p.lost(policy) == 1
    assert p.stopped(1.0) is None
    assert p.answers == 0
    assert p.lost(policy) == 2
    assert p.stopped(1.0) == "lost"
    assert p.start(1.0) == "policy"
    assert p.questions == 1
    assert p.report().results == []
    assert p.report().unsettled == OPEN_BRANCHES


def test_a_lost_stop_on_a_why_starts_at_its_idea() -> None:
    p = probe()
    right(p, "policy")
    asked = why(p, "policy")
    p.lost(asked)
    assert p.stopped(1.0) is None
    p.lost(asked)
    assert p.stopped(1.0) == "lost"
    assert p.start(1.0) == "policy"
    assert p.report().results == []


def test_a_lost_stop_starts_from_confirmed_results() -> None:
    p = probe()
    right(p, "policy")
    policy = why(p, "policy")
    p.lost(policy)
    p.answered(policy, "solid")
    returns = p.asked(Ask("returns", "pick"), 1.0)
    assert p.lost(returns) == 2
    assert p.stopped(2.0) == "lost"
    assert p.start(2.0) is None
    p.confirmed(policy, ok)
    assert p.start(2.0) == "returns"
    report = p.report()
    assert report.results == [ProbeResult("policy", "solid", True, True)]
    assert report.unsettled == OPEN_BRANCHES


def test_an_unheard_lost_answer_does_not_count() -> None:
    p = probe()
    p.lost(p.asked(Ask("policy", "pick"), 0.0))
    p.unasked(0)
    p.lost(p.asked(Ask("policy", "pick"), 1.0))
    assert p.stopped(2.0) is None


def test_a_voided_not_sure_does_not_count() -> None:
    p = probe()
    p.unasked(miss(p, "policy", "not_yet"))
    assert p.stopped(2.0) is None
    assert p.next_ask(2.0) == Ask("policy", "pick")
    assert p.questions == 0


def test_a_not_sure_on_a_why_is_settled_without_a_score() -> None:
    p = probe()
    right(p, "policy")
    p.answered(why(p, "policy"), "not_yet")
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "policy"
    assert p.report().results == [ProbeResult("policy", "not_yet", False, False)]


def test_the_climb_moves_one_idea() -> None:
    p = probe()
    solid(p, "policy")
    assert run(p) == [*pair("returns"), *pair("advantage"), *pair("clip"), *pair("ppo")]
    assert p.stopped(1.0) == "rule"
    p = probe()
    right(p, "policy")
    policy = why(p, "policy")
    assert p.answers == 0
    p.answered(policy, "solid")
    assert p.answers == 1
    returns = miss(p, "returns", t=1.0)
    assert p.answers == 2
    p.unasked(returns)
    assert p.answers == 1


def test_an_ask_is_put_at_most_twice() -> None:
    p = probe()
    first = p.asked(Ask("advantage", "pick"), 0.0)
    assert not p.spent(Ask("advantage", "pick"))
    p.reasked(first)
    assert p.spent(Ask("advantage", "pick"))
    assert not p.spent(Ask("advantage", "why"))
    p = probe()
    p.unasked(p.asked(Ask("policy", "pick"), 0.0))
    assert not p.spent(Ask("policy", "pick"))
    p.asked(Ask("policy", "pick"), 1.0)
    assert p.spent(Ask("policy", "pick"))


def test_an_unheard_ask_is_not_a_put() -> None:
    p = probe()
    p.unheard(p.asked(Ask("advantage", "pick"), 0.0))
    p.asked(Ask("advantage", "pick"), 1.0)
    assert not p.spent(Ask("advantage", "pick"))


def test_labels_bracket() -> None:
    p = probe()
    right(p, "advantage")
    p.answered(why(p, "advantage"), "solid")
    miss(p, "clip")
    assert p.label_start() == "clip"
    p = probe()
    right(p, "returns")
    p.answered(why(p, "returns"), "solid")
    right(p, "advantage")
    p.answered(why(p, "advantage"), "partial")
    assert p.label_start() == "advantage"
    p = probe()
    miss(p, "policy")
    assert p.label_start() == "policy"


def test_no_branch_is_asked_after_the_miss() -> None:
    p = probe()
    solid(p, "advantage")
    miss(p, "clip")
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "rule"
    assert p.report().unsettled == OPEN_BRANCHES
    p = probe()
    solid(p, "advantage")
    solid(p, "clip")
    miss(p, "ppo")
    assert p.next_ask(1.0) is None
    assert p.report().unsettled == ["trust"]


def test_known_ideas_are_not_asked() -> None:
    p = probe()
    solid(p, "returns")
    asks = run(p)
    assert asks
    assert "policy" not in [a.idea for a in asks]


def test_the_cap_counts_questions() -> None:
    p = probe()
    for _ in range(5):
        p.asked(Ask("advantage", "pick"), 0.0)
    assert p.next_ask(1.0) is None
    assert p.stopped(1.0) == "cap"


def test_the_cap_counts_time() -> None:
    p = probe()
    solid(p, "advantage", 0.0)
    assert p.next_ask(239.9) == Ask("clip", "pick")
    assert p.next_ask(240.0) is None


def test_the_bracket_settles_on_its_scores() -> None:
    p = probe()
    right(p, "advantage")
    advantage = why(p, "advantage")
    p.answered(advantage, "solid")
    right(p, "clip")
    clip = why(p, "clip")
    p.answered(clip, "wrong")
    assert p.label_start() == "clip"
    assert not p.bracket_settled()
    p.confirmed(advantage, ok)
    assert not p.bracket_settled()
    p.confirmed(clip, weak)
    assert p.bracket_settled()
    p = probe()
    right(p, "advantage")
    advantage = why(p, "advantage")
    p.answered(advantage, "solid")
    miss(p, "clip")
    assert not p.bracket_settled()
    p.confirmed(advantage, ok)
    assert p.bracket_settled()


def test_the_question_of_a_pick_and_of_its_why() -> None:
    p = probe()
    pick = core().idea("advantage").pick
    asked = p.question(Ask("advantage", "pick"))
    assert (asked.text, asked.expects) == (pick.text, pick.choices)
    right(p, "advantage")
    after = p.question(Ask("advantage", "why"))
    assert after.text == WHY.format(asked=pick.text, choice=pick.choices[pick.right])
    assert after.expects == pick.why
    opening = core().opening
    last = opening.pieces[-1]
    story = probe().question(Ask("policy", "why"))
    assert story.text == WHY.format(asked=last.asks, choice=last.picks[opening.right].says)
    assert story.expects == opening.why


def test_an_overturn_recomputes() -> None:
    p = probe()
    right(p, "advantage")
    advantage = why(p, "advantage")
    p.answered(advantage, "solid")
    miss(p, "clip")
    assert p.label_start() == "clip"
    p.confirmed(advantage, weak)
    assert p.next_ask(1.0) is None
    assert p.label_start() == "advantage"
    assert p.start(1.0) == "advantage"


def test_stopping_counts_only_confirmed_results() -> None:
    p = probe()
    indices = []
    for idea in ("advantage", "clip"):
        right(p, idea)
        indices.append(why(p, idea))
        p.answered(indices[-1], "solid")
    miss(p, "ppo")
    assert p.stopped(1.0) is None
    p.confirmed(indices[0], ok)
    assert p.stopped(1.0) is None
    p.confirmed(indices[1], ok)
    assert p.stopped(1.0) == "rule"


def test_the_start() -> None:
    p = probe()
    solid(p, "returns")
    right(p, "advantage")
    why(p, "advantage", weak)
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "advantage"
    p = probe()
    solid(p, "policy", 0.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) == "returns"
    p = probe()
    solid(p, "ppo")
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "ppo"


def test_the_start_and_the_held_list_wait_for_every_score_in_flight() -> None:
    p = probe()
    solid(p, "advantage", 0.0)
    right(p, "clip", 10.0)
    clip = why(p, "clip", t=10.0)
    p.answered(clip, "solid")
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) is None
    p.confirmed(clip, ok)
    assert p.start(240.0) == "ppo"
    p = probe()
    right(p, "advantage")
    advantage = why(p, "advantage")
    p.answered(advantage, "solid")
    miss(p, "ratio", t=5.0)
    miss(p, "clip", t=10.0)
    assert p.stopped(20.0) is None
    assert p.start(20.0) is None
    assert p.report().held == []
    p.confirmed(advantage, ok)
    assert p.start(20.0) == "clip"
    assert p.report().held == ["ratio"]


def test_a_disagreement_is_unsettled_unless_it_is_the_start() -> None:
    p = probe()
    right(p, "policy")
    why(p, "policy", Scored("solid", False, []))
    assert p.next_ask(1.0) == Ask("returns", "pick")
    assert p.report().unsettled == ["policy", *OPEN_BRANCHES]
    miss(p, "returns")
    assert p.start(1.0) == "returns"
    assert p.report().unsettled == ["policy", *OPEN_BRANCHES]
    assert p.report().held == ["policy"]
    p = probe()
    right(p, "advantage")
    why(p, "advantage", split)
    assert p.next_ask(1.0) is None
    assert p.start(1.0) == "advantage"
    assert p.report().unsettled == OPEN_BRANCHES


def test_the_stop_leaves_the_open_branches_unsettled() -> None:
    p = probe()
    solid(p, "advantage", 0.0)
    right(p, "clip", 10.0)
    why(p, "clip", weak, 10.0)
    assert p.stopped(20.0) == "rule"
    assert p.start(20.0) == "clip"
    report = p.report()
    assert report.unsettled == OPEN_BRANCHES
    assert report.held == []
    p = probe()
    solid(p, "advantage", 0.0)
    assert p.stopped(240.0) == "cap"
    assert p.start(240.0) == "clip"
    assert p.report().unsettled == OPEN_BRANCHES


def test_the_question_cap_reaches_the_report_unstopped() -> None:
    p = probe()
    solid(p, "advantage")
    right(p, "ratio")
    why(p, "ratio", split)
    solid(p, "policy")
    assert p.report().held == []
    p.asked(Ask("baseline", "pick"), 0.0)
    p.asked(Ask("trust", "pick"), 0.0)
    assert p.questions == 5
    assert p.report().unsettled == OPEN_BRANCHES
    assert p.report().held == ["ratio"]


def test_weak_prerequisites_of_the_start_are_held() -> None:
    p = probe()
    solid(p, "advantage")
    solid(p, "baseline")
    for idea in ("ratio", "trust", "clip"):
        miss(p, idea)
    assert p.start(1.0) == "clip"
    assert p.report().held == ["ratio"]


def test_a_solid_top_starts_after_its_weak_branches() -> None:
    p = probe()
    solid(p, "advantage")
    miss(p, "ratio")
    solid(p, "clip")
    solid(p, "ppo")
    assert p.stopped(1.0) == "rule"
    assert p.start(1.0) == "ppo"
    assert p.report().held == ["ratio"]


def test_moves_follow_each_label() -> None:
    p = probe()
    solid(p, "policy")
    advantage = p.asked(Ask("advantage", "pick"), 0.0)
    before = p.next_ask(1.0)
    ends = {"picked_wrong": None, "not_yet": None, "tell_me": None}
    assert p.moves(advantage, 1.0) == {PICKED_RIGHT: Ask("advantage", "why"), **ends}
    assert p.questions == 2
    assert p.next_ask(1.0) == before
    p.picked(advantage)
    asked = why(p, "advantage")
    assert p.moves(asked, 1.0) == {
        "answered_right": Ask("clip", "pick"),
        "answered_partly": None,
        "answered_wrong": None,
        "not_yet": None,
        "tell_me": None,
    }
    assert p.questions == 2
    p.answered(asked, "solid")
    assert p.next_ask(1.0) == Ask("clip", "pick")


def test_moves_mirror_the_step_down_and_the_cap() -> None:
    p = probe()
    p.placed = "clip"
    solid(p, "policy")
    clip = p.asked(Ask("clip", "pick"), 0.0)
    down = Ask("advantage", "pick")
    assert p.moves(clip, 1.0) == {
        PICKED_RIGHT: Ask("clip", "why"),
        "picked_wrong": down,
        "not_yet": down,
        "tell_me": down,
    }
    p = probe()
    indices = [p.asked(Ask("advantage", "pick"), 0.0) for _ in range(5)]
    ends = {"picked_wrong": None, "not_yet": None, "tell_me": None}
    assert p.moves(indices[-1], 1.0) == {PICKED_RIGHT: Ask("advantage", "why"), **ends}
    p = probe()
    for idea in ("policy", "returns", "advantage", "ratio"):
        solid(p, idea)
    right(p, "clip")
    asked = why(p, "clip")
    assert set(p.moves(asked, 1.0).values()) == {None}


def test_every_new_idea_is_asked_its_pick() -> None:
    assert probe().first().kind == "pick"
    p = probe()
    solid(p, "advantage")
    assert p.next_ask(1.0) == Ask("clip", "pick")
    p = probe()
    p.placed = "clip"
    solid(p, "policy")
    miss(p, "clip")
    assert p.next_ask(1.0) == Ask("advantage", "pick")


def test_an_unheard_ask_is_undone() -> None:
    p = probe()
    solid(p, "advantage")
    clip = p.asked(Ask("clip", "pick"), 1.0)
    p.unasked(clip)
    assert p.questions == 1
    assert p.next_ask(2.0) == Ask("clip", "pick")
    right(p, "clip", 2.0)
    asked = why(p, "clip", t=3.0)
    p.unheard(asked)
    assert p.questions == 2
    assert p.next_ask(4.0) == Ask("clip", "why")


def test_the_report() -> None:
    p = probe()
    right(p, "advantage")
    assert p.report().results == []
    advantage = why(p, "advantage")
    assert p.report().results == []
    p.answered(advantage, "solid")
    miss(p, "clip")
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
