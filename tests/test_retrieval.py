from tests.fakes import small
from tests.test_record import scored
from tutor.record import IdeaRecord, LearnerRecord
from tutor.reply import THINK_LINE
from tutor.retrieval import (
    PAIR_LEAD,
    RECALL_LEAD,
    RETURN_LEAD,
    Aside,
    Retrieval,
    aside_text,
    return_aside,
)
from tutor.subject_map import MapQuestion, Pair, map_view

base = map_view(small())
QUESTION = MapQuestion(text="Which one applies here, and why?", expects=["The one that fits."])
view = base.model_copy(
    update={
        "pairs": [
            Pair(ideas=["ratio", "clip"], question=QUESTION),
            Pair(ideas=["advantage", "baseline"], question=QUESTION),
        ]
    }
)


def recall(idea: str, n: int = 0) -> Aside:
    return Aside("recall", idea, view.idea(idea).recall[n], None)


def taught(*ideas: str, at: float = 0.0, scene: int = 1) -> LearnerRecord:
    record = LearnerRecord()
    for idea in ideas:
        record.taught(idea, at, scene)
    return record


def test_three_minutes_must_pass() -> None:
    record = taught("ratio")
    record.apply("ratio", scored("partial"), 0.0, scene=1)
    retrieval = Retrieval(view, started=0.0)
    assert retrieval.pick(record, 2, 179.0) is None
    assert retrieval.pick(record, 2, 180.0) == recall("ratio")


def test_the_scene_just_ended_is_not_asked() -> None:
    record = taught("ratio", scene=2)
    assert Retrieval(view, started=0.0).pick(record, 2, 1000.0) is None


def test_secure_ideas_are_not_asked() -> None:
    record = taught("ratio")
    record.apply("ratio", scored("solid"), 0.0, scene=1)
    record.apply("ratio", scored("solid"), 0.0, scene=2)
    assert record.ideas["ratio"].status == "secure"
    assert Retrieval(view, started=0.0).pick(record, 3, 300.0) is None


def test_the_order() -> None:
    record = taught("trust", "baseline", "advantage", "ratio")
    record.apply("ratio", scored("solid"), 50.0, scene=1)
    record.apply("advantage", scored("wrong", confidence="sure"), 20.0, scene=1)
    record.apply("baseline", scored("partial"), 0.0, scene=1)
    record.apply("trust", scored("solid"), 0.0, scene=1)
    assert record.ideas["advantage"].confident_errors == 1
    retrieval = Retrieval(view, started=0.0)
    retrieval.front("ratio")
    picked = []
    while (aside := retrieval.pick(record, 2, 300.0)) is not None:
        assert aside.kind == "recall"
        retrieval.asked(aside, 300.0)
        picked.append(aside.idea)
    assert picked == [
        "ratio",
        "advantage",
        "advantage",
        "baseline",
        "baseline",
        "trust",
        "trust",
        "ratio",
    ]


def test_unknown_comes_last() -> None:
    record = taught("returns", "baseline")
    record.apply("baseline", scored("solid"), 0.0, scene=1)
    assert Retrieval(view, started=0.0).pick(record, 2, 300.0) == recall("baseline")


def test_ties_go_to_the_longest_unasked() -> None:
    record = taught("advantage", "baseline")
    record.apply("advantage", scored("partial"), 100.0, scene=1)
    record.ideas["baseline"] = IdeaRecord(status="partial", last_taught=0.0, taught_scene=1)
    retrieval = Retrieval(view, started=0.0)
    assert retrieval.pick(record, 2, 300.0) == recall("baseline")
    record.apply("advantage", scored("partial"), 200.0, scene=1)
    record.apply("baseline", scored("partial"), 100.0, scene=1)
    assert retrieval.pick(record, 2, 300.0) == recall("baseline")
    record.apply("advantage", scored("partial"), 100.0, scene=1)
    assert retrieval.pick(record, 2, 300.0) == recall("advantage")


def test_recall_questions_run_out() -> None:
    record = taught("ratio")
    retrieval = Retrieval(view, started=0.0)
    assert retrieval.unused("ratio") == view.idea("ratio").recall[0]
    first = retrieval.pick(record, 2, 300.0)
    assert first == recall("ratio", 0)
    retrieval.asked(first, 300.0)
    assert retrieval.unused("ratio") == view.idea("ratio").recall[1]
    second = retrieval.pick(record, 2, 300.0)
    assert second == recall("ratio", 1)
    retrieval.asked(second, 300.0)
    assert retrieval.unused("ratio") is None
    assert retrieval.pick(record, 2, 300.0) is None


def test_a_pair_after_ten_minutes() -> None:
    record = taught("ratio", "clip")
    retrieval = Retrieval(view, started=0.0)
    assert retrieval.pick(record, 2, 599.0) == recall("ratio")
    pair = retrieval.pick(record, 2, 600.0)
    assert pair == Aside("pair", "ratio", view.pairs[0].question, 0)
    retrieval.asked(pair, 600.0)
    record.taught("advantage", 1000.0, 2)
    record.taught("baseline", 1000.0, 2)
    assert retrieval.pick(record, 2, 1199.0) == recall("ratio")
    assert retrieval.pick(record, 2, 1200.0) == Aside(
        "pair", "advantage", view.pairs[1].question, 1
    )


def test_the_mixed_clock_starts_at_adoption() -> None:
    record = taught("ratio", "clip")
    retrieval = Retrieval(view, started=100.0)
    assert retrieval.pick(record, 2, 699.0) == recall("ratio")
    assert retrieval.pick(record, 2, 700.0) == Aside("pair", "ratio", view.pairs[0].question, 0)


def test_the_first_pair_in_map_order_goes_first() -> None:
    record = taught("ratio", "clip", "advantage", "baseline")
    pick = Retrieval(view, started=0.0).pick(record, 2, 600.0)
    assert pick == Aside("pair", "ratio", view.pairs[0].question, 0)


def test_a_pair_needs_both_ideas_taught() -> None:
    record = taught("ratio")
    assert Retrieval(view, started=0.0).pick(record, 2, 600.0) == recall("ratio")


def test_front_clears_when_asked() -> None:
    record = taught("ratio", "baseline")
    record.apply("ratio", scored("solid"), 0.0, scene=1)
    record.apply("baseline", scored("partial"), 0.0, scene=1)
    retrieval = Retrieval(view, started=0.0)
    retrieval.front("ratio")
    first = retrieval.pick(record, 2, 300.0)
    assert first == recall("ratio")
    retrieval.asked(first, 300.0)
    assert retrieval.pick(record, 2, 300.0) == recall("baseline")


def test_the_front_list_keeps_its_order() -> None:
    record = taught("ratio", "trust")
    retrieval = Retrieval(view, started=0.0)
    retrieval.front("trust")
    retrieval.front("ratio")
    first = retrieval.pick(record, 2, 300.0)
    assert first == recall("trust")
    retrieval.asked(first, 300.0)
    assert retrieval.pick(record, 2, 300.0) == recall("ratio")


def test_aside_text() -> None:
    question = view.idea("ratio").recall[0]
    assert aside_text(recall("ratio")) == f"{RECALL_LEAD} {question.text}"
    pair = Aside("pair", "ratio", QUESTION, 0)
    assert aside_text(pair) == f"{PAIR_LEAD} {QUESTION.text}"
    explain = view.idea("ratio").explain
    back = Aside("return", "ratio", explain, None)
    assert aside_text(back) == f"{RETURN_LEAD} {explain.text} {THINK_LINE}"


def test_the_return_aside() -> None:
    assert return_aside(view, "ratio") == Aside("return", "ratio", view.idea("ratio").explain, None)
