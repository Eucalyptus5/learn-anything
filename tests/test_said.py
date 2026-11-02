import ast
from pathlib import Path

from tutor.said import (
    FILLERS,
    FORMATS,
    STAND_INS,
    asks,
    detail_terms,
    example_terms,
    fillers,
    first_question_end,
    says_back,
    screen_talk,
    stand_ins,
    told_terms,
)

QUICK_BITE = (
    "Maya in Austin orders a twelve dollar turkey sandwich, order four eight two, from the "
    "QuickBite server in Dallas."
)


def test_patterns_on_the_evidence() -> None:
    heard = (
        "In your own words explain what a probability close to zero means about future cases, "
        "answer in one or two sentences."
    )
    assert stand_ins(heard) == ["future cases", "answer in one"]
    assert stand_ins("has a certain condition") == []
    assert stand_ins("finds almost all true cases") == []
    assert not asks("Why? Because.")
    assert asks('What is it?"')
    assert first_question_end("Is it? Why?") == 6
    assert fillers("Got it, thanks.") == ["got it"]
    learner = "I think the test is wrong most of the time"
    assert says_back("So the test is wrong most of the time, you say.", learner)
    assert says_back("So the test is wrong most often, you say.", learner)
    assert not says_back("Most results it gives are right.", learner)


def test_the_lists_are_the_spec() -> None:
    assert STAND_INS == (
        "the first thing",
        "the second piece",
        "future cases",
        "the group of cases",
        "a condition holds",
    )
    assert FORMATS == ("in one sentence", "answer in one", "answer in two", "say in a sentence")
    assert FILLERS == (
        "that makes sense",
        "thank you for",
        "that is completely okay",
        "it is very natural",
        "I hear you",
        "got it",
        "take your time",
        "here with you",
    )


def test_phrases_sit_on_word_boundaries_and_overlaps_both_count() -> None:
    assert stand_ins("THE FIRST THING you see") == ["the first thing"]
    assert stand_ins("the first things") == []
    assert stand_ins("rather the first thing") == ["the first thing"]
    assert stand_ins("answer in one sentence") == ["answer in one", "in one sentence"]
    assert stand_ins("in one\nsentence") == ["in one sentence"]
    assert fillers("I hear you. That makes sense, i hear you.") == [
        "I hear you",
        "that makes sense",
        "I hear you",
    ]
    assert fillers("forgot it") == []


def test_the_question_marks() -> None:
    assert asks("How many?  ")
    assert asks("Which one?'")
    assert not asks("")
    assert not asks("Is it? No.")
    assert first_question_end("No question.") is None
    assert first_question_end('He asked "why?" then left.') == 15
    assert first_question_end("") is None


def test_a_say_back_drops_punctuation_and_case() -> None:
    learner = "Well, the prior is the base rate - before any test."
    assert says_back("Right: THE PRIOR IS THE BASE RATE before testing.", learner)
    assert not says_back("The prior is the base rate.", "the prior is")
    assert not says_back("", learner)
    assert not says_back("the prior is the base rate before", "")


def test_closing_curly_quotes_end_a_question() -> None:
    assert asks('He said "is it A?\u201d')
    assert asks("is it A?\u2019")
    assert first_question_end("Is it A?\u201d Then B.") == 9


def test_no_fixed_line_is_queued() -> None:
    root = Path(__file__).resolve().parent.parent
    exempt = {Path("tutor/lead_in.py")}

    def fixed(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str)
        if isinstance(node, ast.JoinedStr):
            return all(isinstance(part, ast.Constant) for part in node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return fixed(node.left) and fixed(node.right)
        return False

    trees = {
        path.relative_to(root): ast.parse(path.read_text(), str(path))
        for path in sorted((root / "tutor").rglob("*.py"))
    }
    strs: dict[str, set[str]] = {}
    for rel, tree in trees.items():
        module = ".".join(rel.with_suffix("").parts)
        strs[module] = set()
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and fixed(stmt.value):
                strs[module] |= {t.id for t in stmt.targets if isinstance(t, ast.Name)}
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.value
                and fixed(stmt.value)
            ):
                strs[module].add(stmt.target.id)

    found = []
    for rel, tree in trees.items():
        if rel in exempt:
            continue
        module = ".".join(rel.with_suffix("").parts)
        bound = set(strs[module])
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in strs:
                bound |= {a.asname or a.name for a in node.names if a.name in strs[node.module]}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in ("put", "put_nowait"):
                args = list(node.args)
            elif isinstance(func, ast.Name) and func.id == "Piece":
                args = node.args[1:2] + [k.value for k in node.keywords if k.arg == "text"]
            else:
                continue
            for arg in args:
                if isinstance(arg, ast.Constant):
                    hit = isinstance(arg.value, str) and bool(arg.value.strip())
                elif isinstance(arg, ast.JoinedStr):
                    hit = any(
                        isinstance(part, ast.Constant) and part.value.strip() for part in arg.values
                    )
                else:
                    hit = isinstance(arg, ast.Name) and arg.id in bound
                if hit:
                    found.append((str(rel), arg.lineno, ast.unparse(arg)))
    assert not found, "fixed lines queued as speech:\n" + "\n".join(
        f"{f}:{n}: {src}" for f, n, src in sorted(found)
    )


def test_the_example_terms() -> None:
    terms = [
        "Maya",
        "Austin",
        "twelve dollar turkey sandwich",
        "four eight two",
        "QuickBite",
        "Dallas",
    ]

    assert example_terms(QUICK_BITE) == terms
    assert example_terms(f"{QUICK_BITE} The cashier hands Maya the receipt.") == terms
    assert example_terms("It costs 3.50 now.") == ["3.50"]


def test_a_sentence_opening_name_is_a_term() -> None:
    example = "Maya in Austin orders a twelve dollar sandwich. The order goes to Dallas."
    terms = example_terms(example)

    assert {"Maya", "Austin", "Dallas"} <= set(terms) and "The" not in terms
    assert example_terms("Doctor Patel's clinic sees Maya. Maya's test comes back.") == [
        "Doctor Patel",
        "Maya",
    ]
    assert "Maya" not in detail_terms(example, [], "Maya")
    assert detail_terms("Doctor Patel's clinic sees Maya.", [], "Doctor Patel") == ["Maya"]
    assert detail_terms("Doctor Patel's clinic sees Maya.", [], "Patel") == ["Maya"]


BAYES = (
    "Maya runs a downtown urgent care clinic where 2 in 100 walk-ins carry River flu. Doctor "
    "Patel orders a rapid kit. Patient Sam just got a positive result."
)


def test_the_protagonist_comes_from_the_map() -> None:
    terms = detail_terms(BAYES, ["Maya", "the clinic", "River flu", "2 in 100", "Sam"], "Sam")

    assert told_terms("Sam waits for Patient Sam's result.", terms) == []
    assert told_terms("Maya checks the clinic log.", terms) == ["Maya", "the clinic"]
    assert terms.count("Maya") == 1 and "2 in 100" in terms and "Doctor Patel" in terms
    assert told_terms("Two in a hundred carry it.", terms) == ["2 in 100"]


def test_a_lowercase_map_detail_counts_as_told() -> None:
    example = "Maria keeps a basil plant on the kitchen sill."
    terms = detail_terms(example, ["the kitchen sill", "basil plant"], "Maria")

    assert told_terms("It sits on the kitchen sill.", terms) == ["the kitchen sill"]
    assert "the kitchen sill" not in example_terms(example)


def test_digits_match_spoken_numbers() -> None:
    terms = example_terms("Maya sells 200 lattes at 3.50 each.")

    assert told_terms("She sells two hundred lattes.", terms) == ["200"]
    assert told_terms("Each one costs three fifty.", terms) == ["3.50"]
    assert told_terms("Each one costs three point five zero.", terms) == []
    assert told_terms("She sells two hundred and twenty.", terms) == []
    assert told_terms("Maya", terms) == ["Maya"]
    spoken = example_terms("Maya sells two hundred lattes a day.")
    assert told_terms("Today she sold 200.", spoken) == ["two hundred"]
    assert told_terms("Picture 1 in 100.", example_terms("One in a hundred has it.")) == [
        "One in a hundred"
    ]


def test_small_number_words_do_not_over_match() -> None:
    terms = example_terms("One in a hundred adults has it.")

    assert terms == ["One in a hundred"]
    assert told_terms("One of them came back.", terms) == []
    assert told_terms("Only one in a hundred adults has it.", terms) == ["One in a hundred"]
    priced = example_terms("Maya raises her price to five dollars.")
    assert priced == ["Maya", "five dollars"]
    assert told_terms("Two of them pay five.", priced) == []
    assert told_terms("Now it is 5 dollars.", priced) == ["five dollars"]
    assert told_terms("A five dollar latte.", priced) == ["five dollars"]
    leaves = example_terms("Her plant has twenty broad green leaves and Patient Maya waits.")
    assert leaves == ["twenty broad green leaves", "Patient Maya"]
    assert told_terms("All twenty leaves and Maya.", leaves) == [
        "twenty broad green leaves",
        "Patient Maya",
    ]
    assert told_terms("Twenty of them.", leaves) == []
    assert example_terms("She has one of them.") == []


def test_told_terms_match_phrases() -> None:
    terms = example_terms(QUICK_BITE)

    assert told_terms("Her order, four eight two, went to dallas.", terms) == [
        "four eight two",
        "Dallas",
    ]
    assert told_terms("Her order was four eighty two.", terms) == []
    assert told_terms("She is a Dallasite.", terms) == []


def test_reassurance_is_a_filler() -> None:
    for line in (
        "Guessing is a perfectly fine place to start with this plant.",
        "That hesitation makes sense here in Maria's kitchen.",
        "That guessing feeling is normal here and it is useful.",
        "Those guessy moments are good to notice, and staying with it helps.",
        "That willingness to guess is exactly what helps here.",
        "Staying with this is just fine, and taking a moment with the commuters helps.",
    ):
        assert fillers(line), line
    assert fillers("Sunlight gives the leaf its energy.") == []
    assert fillers("Take a guess at how many, since a rough count helps you see the share.") == []
    assert fillers("Maya feels unsure when the result comes back.") == []
    m7 = "Take your time, I am here with you, and we can shape this around your life and your exam."
    assert fillers(m7) == ["take your time", "here with you"]
    assert fillers("Maria keeps the pot here with your other herbs.") == []


def test_a_paraphrase_is_a_say_back() -> None:
    m18 = "Maybe it depends on how common the thing is to begin with?"
    m64 = "Higher price pushes some to other morning drinks."
    m59 = "Water soaks soil and travels up roots to the twenty leaves, I think."
    instinct = "That instinct about how common it is to begin with is exactly what Bayes builds on"
    assert says_back(instinct, m18)
    assert says_back("You are right that how common it is to begin with matters.", m18)
    assert says_back("That move to other morning drinks fits what happens at her cart.", m64)
    assert says_back("You have the water moving up into the leaves where the work happens.", m59)
    sun = "Sun gives energy while chlorophyll catches it"
    picking = (
        "You are picking out how those two work together, the light coming in and the green "
        "pigment ready to catch it, and one without the other leaves the food making stuck."
    )
    assert says_back(picking, sun)
    assert says_back("you already have the water arriving where the light is at work", m59)
    assert not says_back("You are picturing the stem bending toward the window by noon.", m59)
    assert not says_back("Once the sun is up you already have light on every leaf.", m59)
    assert not says_back("The water is in, and you already see the stem lean.", m59)
    assert not says_back("You can see the water rise up the stem by noon.", m59)
    assert not says_back("At the higher sign, fewer cups sell each morning.", m64)
    assert not says_back("Bayes begins from how common Lyme is among clinic adults.", m18)


def test_the_evidence_say_backs_trip_and_the_details_they_share_do_not() -> None:
    m36 = "I did biology at school and remember plants make food from sunlight."
    assert says_back(
        "You are carrying school biology with you and now you can see it alive in a real kitchen.",
        m36,
    )
    first = (
        "Office workers will buy fewer than one hundred twenty oat lattes from Maya at five "
        "dollars."
    )
    second = (
        "At five dollars office workers stretch morning money less far so fewer buy oat lattes "
        "from Maya."
    )
    assert says_back("So office workers buy fewer than one hundred twenty oat lattes.", first)
    assert says_back(
        "Maya at five dollars stretches morning money less far, so office workers buy fewer "
        "than one hundred twenty oat lattes.",
        second,
    )
    assert not says_back("Will office workers buy more or fewer than one hundred twenty?", first)
    assert not says_back("That is why Maya puts out more than one hundred twenty cups.", first)
    evenings = "I think about nine of the ten evenings were dry"
    assert says_back("So nine of the ten evenings were dry.", evenings)
    b2 = (
        "Light power still splits half a liter water and releases oxygen in six hours of sun. "
        "Sugar building is stuck without carbon dioxide at four hundred parts per million."
    )
    assert not says_back(
        "What would break if Maria kept the air at four hundred parts per million but kept her "
        "twenty leaves dark with no six hours of sun?",
        b2,
    )


def test_screen_talk_is_caught() -> None:
    assert screen_talk("You are waiting on a picture and a picture is coming into view now.")
    assert screen_talk("Look at the screen with me.")
    assert screen_talk("Stay with the cart while it draws.")
    assert screen_talk("Hang with me while it comes into place.")
    assert screen_talk("The next picture is taking a little longer.")
    assert not screen_talk(
        "Picture Maya's plant on the sill: its leaves turn toward the sun, and each leaf catches "
        "the light to make sugar for the stem."
    )
    assert not screen_talk("She draws a red ball, and the screening test comes back positive.")


def test_screen_talk_catches_looking_at_and_side_by_side() -> None:
    assert screen_talk("You are looking at two piles of positive slips sitting side by side.")
    assert screen_talk(
        "Seeing those two counts side by side lets you feel the weight shift toward false alarms."
    )
    assert screen_talk("You're looking at the crowd of healthy people with a positive slip.")
    assert screen_talk("As you can see, the false alarms far outnumber the true ones.")
    assert not screen_talk("Maya sets the two jars side by side on the counter and counts them.")
    assert not screen_talk(
        "When you look at the numbers, a rare condition leaves few true alarms to find."
    )
    assert not screen_talk("You are weighing one tiny source against one enormous source.")
