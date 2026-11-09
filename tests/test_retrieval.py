from tests.fakes import small
from tests.test_planner import (
    ROUTE_TOOL,
    SCENE_TOOL,
    TRUST,
    commit_args,
    draft,
    routed,
    scened,
    tool_call,
)
from tests.test_record import scored
from tutor import retrieval as retrieval_module
from tutor.lesson import LessonPlan
from tutor.opening import ASK_KINDS, QUESTION_MARK, ask_text
from tutor.prompt import TERM_LINE, Told, cut_line
from tutor.record import IdeaRecord, LearnerRecord
from tutor.reply import live_text
from tutor.retrieval import (
    ASK_NOTHING,
    CATCH_UP_PROMPT,
    REWRITE_PROMPT,
    STEP_PROMPT,
    TEACHING_RULES,
    Aside,
    Retrieval,
    catch_up_text,
    return_aside,
    rewrite_text,
    step_text,
)
from tutor.script import script_prompt
from tutor.subject_map import MapQuestion, Pair, catch_up_scene, map_view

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
    pair = Aside("pair", "ratio", QUESTION, 0)
    back = Aside("return", "ratio", view.idea("ratio").explain, None)
    for aside in (recall("ratio"), pair, back):
        text = ask_text("PPO", view.example, "aside", aside.question, [], told=Told())
        assert ASK_KINDS["aside"] in text.splitlines()
        assert f"Pending question: {aside.question.text}" in text.splitlines()
    for gone in ("aside_text", "RECALL_LEAD", "PAIR_LEAD", "RETURN_LEAD", "CATCH_UP_LEAD"):
        assert not hasattr(retrieval_module, gone)


def test_the_return_aside() -> None:
    assert return_aside(view, "ratio") == Aside("return", "ratio", view.idea("ratio").explain, None)


def test_a_return_aside_whose_question_is_done_with_is_not_put() -> None:
    explain = view.idea("ratio").explain.text
    probed = f"{view.idea('ratio').title}: {explain}"
    reworded = f"So for that same robot, {explain[0].lower()}{explain[1:]}"

    for done in ([explain], [probed], [reworded]):
        assert return_aside(view, "ratio", done) is None, done
    assert return_aside(view, "ratio", [view.idea("clip").explain.text]) is not None


PROBE_PUT = f"Think of the robot again. {view.idea('ratio').explain.text}"


def returned(question: MapQuestion) -> Aside:
    return Aside("return", "ratio", question, None)


def test_a_return_aside_after_its_explain_was_put_plans_a_fresh_recall() -> None:
    explain, recall = view.idea("ratio").explain, view.idea("ratio").recall
    again = f"So, {recall[0].text[0].lower()}{recall[0].text[1:]}"

    assert return_aside(view, "ratio", [], [PROBE_PUT]) == returned(recall[0])
    assert return_aside(view, "ratio", [], [PROBE_PUT, again]) == returned(recall[1])
    assert return_aside(view, "ratio", [], [PROBE_PUT], used=1) == returned(recall[1])
    assert return_aside(view, "ratio", [], [PROBE_PUT], used=2) == returned(explain)
    assert return_aside(view, "ratio", [explain.text], [PROBE_PUT], used=2) is None
    # a recall stands in for the explain question even when the probe left it done
    assert return_aside(view, "ratio", [explain.text], [PROBE_PUT]) == returned(recall[0])


def test_a_recall_without_a_question_mark_that_puts_the_probe_again_is_skipped() -> None:
    bare = PROBE_PUT.removesuffix("?").split(". ", 1)[1]
    ratio = view.idea("ratio")
    first = MapQuestion(text=bare, expects=ratio.explain.expects)
    unmarked = ratio.model_copy(update={"recall": [first, *ratio.recall]})
    ideas = [unmarked if idea.id == "ratio" else idea for idea in view.ideas]
    edited = view.model_copy(update={"ideas": ideas})

    assert return_aside(edited, "ratio", [], [PROBE_PUT]) == returned(ratio.recall[0])


def test_a_return_aside_consumes_the_recall_it_plans() -> None:
    explain, questions = view.idea("ratio").explain, view.idea("ratio").recall
    retrieval = Retrieval(view, started=0.0)
    record = taught("ratio")
    record.apply("ratio", scored("partial"), 0.0, scene=1)

    assert retrieval.back("ratio", [], [PROBE_PUT]) == returned(questions[0])
    assert retrieval.unused("ratio") == questions[1]
    assert retrieval.pick(record, 2, 300.0) == recall("ratio", 1)
    assert retrieval.back("ratio", [], [PROBE_PUT]) == returned(questions[1])
    assert retrieval.unused("ratio") is None
    assert retrieval.pick(record, 2, 300.0) is None
    assert retrieval.back("ratio", [], [PROBE_PUT]) == returned(explain)
    assert retrieval.back("trust", [], []) == Aside(
        "return", "trust", view.idea("trust").explain, None
    )
    assert retrieval.unused("trust") == view.idea("trust").recall[0]


def test_a_map_question_without_a_question_mark_is_done_with_once_put() -> None:
    explain = view.idea("ratio").explain.text
    bare = explain.removesuffix("?")
    ratio = view.idea("ratio")
    unmarked = ratio.model_copy(
        update={"explain": MapQuestion(text=bare, expects=ratio.explain.expects)}
    )
    ideas = [unmarked if idea.id == "ratio" else idea for idea in view.ideas]
    edited = view.model_copy(update={"ideas": ideas})
    reworded = f"So for that same robot, {explain[0].lower()}{explain[1:]}"

    assert return_aside(edited, "ratio", [reworded]) is None
    assert return_aside(view, "ratio", [reworded.removesuffix("?")]) is None
    assert return_aside(edited, "ratio", [view.idea("clip").explain.text]) is not None


def test_pick_skips_an_idea_whose_question_is_done_with() -> None:
    record = taught("advantage", "baseline")
    record.apply("advantage", scored("partial"), 0.0, scene=1)
    record.apply("baseline", scored("partial"), 100.0, scene=1)
    retrieval = Retrieval(view, started=0.0)
    first = recall("advantage").question.text

    assert retrieval.pick(record, 2, 300.0) == recall("advantage")
    assert retrieval.pick(record, 2, 300.0, [first]) == recall("baseline")
    assert retrieval.pick(record, 2, 300.0, [first, recall("baseline").question.text]) is None


def test_pick_skips_a_pair_whose_question_is_done_with() -> None:
    record = taught("ratio", "clip", "advantage", "baseline")
    retrieval = Retrieval(view, started=0.0)

    assert retrieval.pick(record, 2, 600.0) == Aside("pair", "ratio", QUESTION, 0)
    assert retrieval.pick(record, 2, 600.0, [QUESTION.text]).kind == "recall"


async def test_live_and_catch_up_inputs_hold_the_example() -> None:
    line = f"The running example: {view.example}"
    steps = [step.teach for step in catch_up_scene(view, "ratio").steps]

    live = live_text("PPO", view.example, "The ratio", "open", None, [], "one", told=Told())
    caught = catch_up_text("PPO", view.example, steps, told=Told(), answers=[])
    _, route = await routed(tool_call(ROUTE_TOOL, commit_args()))
    _, scene = await scened(tool_call(SCENE_TOOL, {"scene": draft(TRUST)}))
    plan = LessonPlan(profile="", scenes=[catch_up_scene(view, "ratio")])
    catch_up_script = script_prompt(
        "PPO", "", view.example, plan, 1, None, told=Told(), answers=[]
    ).user_text
    plain_script = script_prompt(
        "PPO",
        "",
        view.example,
        LessonPlan(profile="", scenes=[TRUST]),
        1,
        None,
        told=Told(),
        answers=[],
    ).user_text

    for text in (live, caught, route.prompts[0].user_text, scene.prompts[0].user_text):
        assert text.split("\n").count(line) == 1
    assert caught.split("\n") == [
        "Subject: PPO",
        line,
        "Already told this lesson: nothing yet.",
        "What the learner has said: nothing yet.",
        "The catch-up's steps, in order:",
    ] + [f"{n}. {teach}" for n, teach in enumerate(steps, start=1)]
    assert CATCH_UP_PROMPT.isascii() and QUESTION_MARK not in CATCH_UP_PROMPT
    assert "first chunk opens the catch-up" in catch_up_script
    assert "first chunk opens the catch-up" not in plain_script


def test_the_catch_up_reads_the_told_list() -> None:
    told = catch_up_text(
        "PPO", view.example, ["One step."], told=Told(sentences=["Maya orders lunch."]), answers=[]
    )
    fresh = catch_up_text("PPO", view.example, ["One step."], told=Told(), answers=[])
    flat = " ".join(CATCH_UP_PROMPT.split())

    lines = told.splitlines()
    assert "Already told this lesson:" in lines and "- Maya orders lunch." in lines
    assert "Already told this lesson: nothing yet." in fresh.splitlines()
    assert "with its own people, things and numbers" not in flat
    assert "already told" in flat


def test_a_step_taught_ahead_of_its_script_reads_its_teach_line_and_what_was_said() -> None:
    text = step_text(
        "PPO",
        view.example,
        "The ratio is clipped.",
        told=Told(sentences=["Maya orders lunch."]),
        answers=["I dont know"],
        earlier=[],
        points=["The ratio stays near one."],
    )
    flat = " ".join(STEP_PROMPT.split())

    lines = text.splitlines()
    assert lines[:2] == ["Subject: PPO", f"The running example: {view.example}"]
    assert "- Maya orders lunch." in lines and "- I dont know" in lines
    assert lines[-1] == "The step's teach line: The ratio is clipped."
    assert STEP_PROMPT.isascii() and QUESTION_MARK not in STEP_PROMPT
    assert "never describe a picture or the screen" in flat
    assert "catch-up" not in flat


def test_step_text_lists_the_figures_and_the_prompt_binds_the_voice_to_them() -> None:
    text = step_text(
        "PPO",
        view.example,
        "The ratio is clipped.",
        told=Told(figures=view.figures),
        answers=[],
        earlier=[],
        points=["The ratio stays near one."],
    )
    lines = text.splitlines()
    assert lines.count("The lesson's figures, one per quantity:") == 1
    assert "- gamma in the run: 0.5" in lines
    flat = " ".join(STEP_PROMPT.split())
    assert "an amount you state is one of these" in flat
    assert "you never state one a pending question asks for" in flat


def test_the_step_keeps_the_correction_and_the_case_its_line_carries() -> None:
    flat = " ".join(STEP_PROMPT.split())
    kept = flat.index("Keep what the line carries:")
    sentence = flat[kept : flat.index("Teach only this step's idea")]

    assert flat.index("say the idea, and say why it holds") < kept
    assert (
        "a belief or claim the line calls wrong is called wrong in the same sentence that names "
        "it, and is never said alone as if it held" in sentence
    )
    assert (
        "the case the line is set in stays named through the line's own numbers, its price or "
        "amounts, and a told number the line holds is still one your sentence works with, but a "
        "told day or place is never attached to it again." in sentence
    )
    assert "day, place" not in sentence


def test_the_step_gives_a_reason_or_a_result_only_where_its_lines_and_points_hold_one() -> None:
    flat = " ".join(STEP_PROMPT.split())

    assert "say the idea, why it holds and what follows from it" not in flat
    assert (
        "say the idea, and say why it holds and what follows from it only as far as the step's "
        "teach line, the scene's earlier teach lines and the idea's points give them" in flat
    )
    assert "never supply a reason, cause or result those lines and points do not hold" in flat


def test_the_catch_up_gives_a_reason_or_a_result_only_where_a_step_holds_one() -> None:
    flat = " ".join(CATCH_UP_PROMPT.split())

    assert "say the idea, why it holds and what follows from it" not in flat
    assert "set in the running example: say what the step says" in flat
    assert "give a reason or a result only where a step holds it, never one of your own" in flat
    assert "name a result by the step's own word for it, never by a new term for it" in flat
    assert "in the steps' own terms" not in flat


def test_the_catch_up_leaves_out_a_told_detail_or_number_its_steps_hold() -> None:
    flat = " ".join(CATCH_UP_PROMPT.split())
    left_out = (
        "Leave out a told detail or told number a step holds, or say the subject's own word for "
        "that same thing in its place; where the learner has already said a step's point, build "
        "on it without saying their words back."
    )

    assert flat.count(left_out) == 1
    assert (
        flat.index("never by a new term for it.")
        < flat.index(left_out)
        < flat.index(" ".join(TEACHING_RULES.split()))
    )


def test_step_text_holds_earlier_teach_lines_and_the_ideas_points() -> None:
    text = step_text(
        "Demand",
        view.example,
        "Demand needs a price.",
        told=Told(),
        answers=[],
        earlier=["Maya sells lemonade.", "A passerby wants a cup."],
        points=["Demand is wanting backed by paying.", "A price sets how many buy."],
    )

    lines = text.splitlines()
    first = lines.index("The scene's earlier teach lines, in order:")
    assert lines[first + 1 : first + 3] == ["- Maya sells lemonade.", "- A passerby wants a cup."]
    heads = lines.index("The idea's points:")
    assert lines[heads + 1 : heads + 3] == [
        "- Demand is wanting backed by paying.",
        "- A price sets how many buy.",
    ]
    assert lines[-1] == "The step's teach line: Demand needs a price."
    flat = " ".join(STEP_PROMPT.split())
    assert "Explain a term as those lines and points explain it" in flat
    assert "a term they do not explain is not named" in flat
    assert "Define a term" not in flat and "without a definition" not in flat
    assert TERM_LINE in TEACHING_RULES


def test_a_first_step_has_no_earlier_teach_lines() -> None:
    text = step_text(
        "Demand", view.example, "Demand.", told=Told(), answers=[], earlier=[], points=["p"]
    )

    assert "earlier teach lines" not in text


def test_rewrite_text_holds_the_chunk_the_sentence_and_the_cut_line() -> None:
    chunk = "The junction is where Rover turns. Rover then speeds up."
    cut = ("retold", ("junction",))

    text = rewrite_text(
        "PPO",
        view.example,
        chunk,
        "The junction is where Rover turns. ",
        cut,
        told=Told(sentences=["Rover stands at the junction."], details=["junction"]),
    )

    lines = text.splitlines()
    assert lines[:2] == ["Subject: PPO", f"The running example: {view.example}"]
    assert "- Rover stands at the junction." in lines
    assert f"The chunk it sits in: {chunk}" in lines
    assert "The sentence to write again: The junction is where Rover turns." in lines
    assert lines[-1] == cut_line([cut])


def test_the_rewrite_prompt_keeps_the_sentences_job_and_adds_no_number() -> None:
    flat = " ".join(REWRITE_PROMPT.split())

    assert REWRITE_PROMPT.isascii()
    assert "keep its meaning and its job in the chunk" in flat
    assert "a statement stays a statement and a question stays a question" in flat
    assert "Bring no new number" in flat
    assert "no label, no made-up name and no words that point back at it" in flat
    assert QUESTION_MARK in flat
    assert ASK_NOTHING not in flat


def test_an_unscripted_catch_up_sees_the_learner() -> None:
    heard = catch_up_text("PPO", view.example, ["One step."], told=Told(), answers=["I dont know"])

    lines = heard.splitlines()
    start = lines.index("What the learner has said, oldest first:")
    assert lines[start + 1] == "- I dont know"
    assert "without saying them back" in " ".join(CATCH_UP_PROMPT.split())


def test_the_catch_up_and_the_step_share_one_copy_of_their_teaching_rules() -> None:
    shared = " ".join(TEACHING_RULES.split())

    assert "already told this lesson briefly" in shared and "without saying them back" in shared
    for prompt, part in ((CATCH_UP_PROMPT, "The catch-up"), (STEP_PROMPT, "The step")):
        flat = " ".join(prompt.split())
        assert flat.count(shared) == 1
        assert f"{part} may bring numbers of the example not yet told." in flat
        assert "never tells the learner they were right and never echoes their words" in flat
