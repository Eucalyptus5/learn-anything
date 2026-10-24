from tests.fakes import small
from tutor.record import IdeaRecord, LearnerRecord
from tutor.scorer import Scored, ScoreResult
from tutor.subject_map import map_view

view = map_view(small())


def run(marks: list[str], misconception: int | None = None) -> ScoreResult:
    return ScoreResult(marks=marks, misconception=misconception)


def test_record_apply() -> None:
    record = LearnerRecord()
    solid = run(["covered"])
    wrong = run(["missing"])

    record.apply("clip", Scored("solid", True, [solid] * 3), 10.0)
    assert record.ideas["clip"] == IdeaRecord(status="solid", misconceptions=[], last_asked=10.0)
    record.apply("ratio", Scored("wrong", True, [wrong] * 3), 11.0)
    assert record.ideas["ratio"].status == "partial"
    record.apply("clip", Scored("partial", False, [solid, solid, run(["partial"])]), 12.0)
    assert record.ideas["clip"].status == "partial"
    assert record.ideas["clip"].last_asked == 12.0

    twice = Scored("partial", False, [run(["covered"], 1), run(["covered"], 1), solid])
    once = Scored("partial", False, [run(["covered"], 0), solid, solid])
    record.apply("advantage", twice, 13.0)
    record.apply("advantage", twice, 14.0)
    record.apply("advantage", once, 15.0)
    assert record.ideas["advantage"].misconceptions == [1]
    record.apply("advantage", Scored("wrong", True, [run(["covered"], 0)]), 16.0)
    assert record.ideas["advantage"].misconceptions == [1, 0]
    record.apply("baseline", Scored("partial", False, [run(["covered"], 0)]), 17.0)
    assert record.ideas["baseline"].misconceptions == []


def test_record_text() -> None:
    record = LearnerRecord()
    seen = Scored("wrong", True, [run(["covered"], 1)] * 3)
    record.apply("clip", seen, 1.0)
    record.apply("clip", Scored("wrong", True, [run(["covered"], 0)]), 1.5)
    record.apply("ratio", Scored("solid", True, [run(["covered"])] * 3), 2.0)

    assert record.text(view) == (
        "The probability ratio (ratio): solid; misconceptions seen: none\n"
        "Clipping the ratio (clip): partial; misconceptions seen: "
        "The clip applies the same way whatever the sign of the advantage., "
        "Clipping stops the policy from changing at all."
    )
