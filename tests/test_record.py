from tests.fakes import small
from tutor.record import Answered, Confidence, IdeaRecord, LearnerRecord
from tutor.scorer import PriorHit, Scored, ScoreResult, Status, TermHit
from tutor.subject_map import map_view

view = map_view(small())


def run(marks: list[str], misconception: int | None = None) -> ScoreResult:
    return ScoreResult(marks=marks, misconception=misconception)


def test_record_apply() -> None:
    record = LearnerRecord()
    solid = run(["covered"])
    wrong = run(["missing"])

    record.apply("clip", Scored("solid", True, [solid] * 3), 10.0)
    assert record.ideas["clip"] == IdeaRecord(
        status="solid", misconceptions=[], last_asked=10.0, solid_scenes=[0]
    )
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
        "The probability ratio (ratio): solid; misconceptions seen: none; confident errors: 0\n"
        "Clipping the ratio (clip): partial; misconceptions seen: "
        "The clip applies the same way whatever the sign of the advantage., "
        "Clipping stops the policy from changing at all.; confident errors: 0\n"
        "Last answers: none."
    )


MARKS = {"solid": ["covered"], "partial": ["covered", "missing"], "wrong": ["missing"]}


def scored(
    status: Status,
    agreed: bool = True,
    runs: int = 3,
    misconception: int | None = None,
    prior: PriorHit | None = None,
    misused_term: TermHit | None = None,
    confidence: Confidence | None = None,
) -> Scored:
    result = ScoreResult(
        marks=MARKS[status],
        misconception=misconception,
        prior=prior,
        misused_term=misused_term,
        confidence=confidence,
    )
    if agreed:
        return Scored(status, True, [result] * runs)
    mixed = [ScoreResult(marks=MARKS["solid"]), ScoreResult(marks=MARKS["partial"])]
    return Scored(status, False, (mixed * runs)[:runs])


def answered(code: str) -> Answered:
    status, fast = {
        "n": (None, False),
        "s": ("solid", False),
        "f": ("solid", True),
        "p": ("partial", False),
        "w": ("wrong", False),
        "?": (None, True),
    }[code]
    return Answered(["ratio"], "check", code == "n", fast, status)


def test_solid_twice_a_scene_apart_is_secure() -> None:
    record = LearnerRecord()
    record.apply("clip", scored("solid"), 1.0, scene=1)
    assert record.ideas["clip"].status == "solid"
    record.apply("clip", scored("solid"), 2.0, scene=1)
    assert record.ideas["clip"].status == "solid"
    record.apply("clip", scored("solid"), 3.0, scene=2)
    assert record.ideas["clip"].status == "secure"
    assert record.ideas["clip"].solid_scenes == [1, 1, 2]


def test_secure_falls_and_returns() -> None:
    record = LearnerRecord()
    record.apply("clip", scored("solid"), 1.0, scene=1)
    record.apply("clip", scored("solid"), 2.0, scene=2)
    assert record.ideas["clip"].status == "secure"
    record.apply("clip", scored("partial"), 3.0, scene=2)
    assert record.ideas["clip"].status == "partial"
    assert record.ideas["clip"].solid_scenes == [1, 2]
    record.apply("clip", scored("solid"), 4.0, scene=2)
    assert record.ideas["clip"].status == "secure"


def test_a_disagreement_is_partial() -> None:
    record = LearnerRecord()
    record.apply("clip", scored("solid", agreed=False), 1.0, scene=1)
    assert record.ideas["clip"].status == "partial"
    assert record.ideas["clip"].solid_scenes == []


def test_a_solid_after_a_reveal_is_partial() -> None:
    record = LearnerRecord()
    record.apply("clip", scored("solid"), 1.0, scene=1, after_reveal=True)
    assert record.ideas["clip"].status == "partial"
    assert record.ideas["clip"].solid_scenes == []


def test_confidence_and_confident_errors() -> None:
    record = LearnerRecord()
    record.apply("ratio", scored("wrong", confidence="sure"), 1.0)
    assert record.ideas["ratio"].confidence == "sure"
    assert record.ideas["ratio"].confident_errors == 1
    record.apply("ratio", scored("wrong"), 2.0)
    assert record.ideas["ratio"].confidence == "sure"
    assert record.ideas["ratio"].confident_errors == 1
    record.apply("ratio", scored("wrong", confidence="guess"), 3.0)
    assert record.ideas["ratio"].confidence == "guess"
    assert record.ideas["ratio"].confident_errors == 1
    wrong = ScoreResult(marks=MARKS["wrong"])
    once = Scored("wrong", True, [wrong.model_copy(update={"confidence": "sure"}), wrong, wrong])
    record.apply("ratio", once, 4.0)
    assert record.ideas["ratio"].confidence == "guess"
    assert record.ideas["ratio"].confident_errors == 1
    record.apply("clip", scored("wrong", runs=1, confidence="sure"), 5.0)
    assert record.ideas["clip"].confidence == "sure"
    assert record.ideas["clip"].confident_errors == 1


def test_taught_creates_the_entry() -> None:
    record = LearnerRecord()
    record.taught("ratio", 100.0, 2)
    assert record.ideas["ratio"].status == "unknown"
    assert record.ideas["ratio"].last_taught == 100.0
    assert record.ideas["ratio"].taught_scene == 2
    record.apply("ratio", scored("solid"), 101.0, scene=2)
    record.taught("ratio", 102.0, 3)
    assert record.ideas["ratio"].status == "solid"
    assert record.ideas["ratio"].last_asked == 101.0


def test_weak_is_partial() -> None:
    record = LearnerRecord()
    record.taught("policy", 1.0, 0)
    record.apply("clip", scored("solid"), 1.0, scene=1)
    record.apply("ratio", scored("solid"), 1.0, scene=1)
    record.apply("ratio", scored("solid"), 2.0, scene=2)
    record.apply("ppo", scored("partial"), 1.0)
    assert record.ideas["ratio"].status == "secure"
    assert [record.weak(i) for i in ("policy", "clip", "ratio", "ppo")] == [
        False,
        False,
        False,
        True,
    ]


def test_the_text_lines() -> None:
    record = LearnerRecord()
    assert record.text(view) == "Last answers: none."
    record.apply("ratio", scored("wrong", misconception=0, confidence="sure"), 1.0)
    record.ideas["ratio"].missing = True
    record.answers = [answered(c) for c in "ns?p"]
    assert record.text(view).split("\n") == [
        (
            "The probability ratio (ratio): partial; misconceptions seen: "
            "The ratio compares the rewards of the two policies.; confident errors: 1; missing"
        ),
        "Last answers, oldest first: solid slow, pending fast, partial slow",
    ]
    record.answers = [answered("n")]
    assert record.text(view).split("\n")[-1] == "Last answers, oldest first: not yet slow"
    record.answers = [answered("f")]
    assert record.text(view).split("\n")[-1] == "Last answers, oldest first: solid fast"
    record.answers = []
    assert record.text(view).split("\n")[-1] == "Last answers: none."


def test_apply_without_a_scene_records_scene_zero() -> None:
    record = LearnerRecord()
    record.apply("clip", scored("solid"), 1.0)
    assert record.ideas["clip"].solid_scenes == [0]
    assert record.ideas["clip"].status == "solid"
