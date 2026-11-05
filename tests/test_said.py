import ast
from pathlib import Path

import pytest

from tutor.said import (
    FILLERS,
    FORMATS,
    STAND_INS,
    added_numbers,
    asks,
    blanks,
    detail_terms,
    example_terms,
    fillers,
    first_question_end,
    grouped,
    number_term,
    poses,
    possessive,
    puts_again,
    questions,
    retold,
    says_back,
    screen_talk,
    sentences,
    stand_ins,
    states,
    times,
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


# lesson a turn-22 and lesson b2 turn-26 voiced these, each closed with a full stop
STACKED = [
    (
        "What does belonging to that wider group tell you about how likely she is to have it at "
        "the start, before we know more."
    ),
    "Why would that split miss what we already heard about how this spreads in her group.",
    (
        "From what you were told about how common it is around her, how many in that room would "
        "you expect to carry it."
    ),
    "How many hours of strong light does Ruby soak up to load energy for growth.",
    "So what could Ruby make from drink and air if that packed light energy were missing.",
    "Where does all that caught sunshine finally sit once the food is made.",
]
TAUGHT = [
    (
        "She walks in as one person among many others like her, and that crowd matters because "
        "the condition does not spread itself evenly."
    ),
    "It would be one in one hundred, and it stays small because so few around her carry it.",
    "Then you take the share of those rainy mornings with a late bus, which is five out of twenty.",
    "Offside can only happen in the attacking half, which is the half holding the goal.",
    "What is left are days that satisfy both conditions at once.",
    "What would break is you would be counting twelve people who cannot happen.",
    "How often it says positive when Lyme is there and how often it says positive when it is not.",
    "It is a process that takes in how much people want to buy and how much sellers offer.",
    "That shows up in everyday choices about whom to trust and what to do next.",
    "Have a go at it with the same robot.",
    "That link between price and how many will buy is what demand means at her cart.",
    "The gap between what she charges and how much is sold tells the story.",
]


def test_a_question_closed_with_a_full_stop_still_poses() -> None:
    for sentence in STACKED:
        assert poses(sentence) and not asks(sentence), sentence
    for sentence in TAUGHT:
        assert not poses(sentence), sentence
    assert poses("Can you finish why fewer want one?")
    assert poses("Maya moves to six dollars, so will she still brew one hundred twenty.")
    assert poses("Is the share bigger now.")
    assert poses("How many will still buy at six dollars.")
    assert poses("So how many will buy once she drops to four.")
    assert poses("And how many will buy at six dollars.")
    assert poses(
        "It takes a lot of people, how would a positive result still leave room for many "
        "healthy positives to show up too"
    )
    assert not poses("")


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


def test_half_a_reads_as_one_number_with_its_unit() -> None:
    water = ["half a liter of water"]

    assert number_term("half a liter of water")
    assert told_terms("Roma drinks half a liter of morning water.", water) == water
    assert told_terms("a morning half a liter", water) == water
    assert told_terms("Maya pours a half liter.", water) == water
    assert not number_term("half the leaves")
    assert told_terms("Roma drops half the leaves.", water) == []
    assert example_terms("Maya gives Roma half a liter of water.") == [
        "Maya",
        "Roma",
        "half a liter",
    ]


def test_half_collides_with_no_other_number() -> None:
    water = ["half a liter of water"]

    assert told_terms("Roma drinks a half liter.", water) == water
    assert told_terms("Roma drinks one and a half liters.", water) == []
    for other in ("one point two", "1.2", "one in two", "two"):
        assert told_terms(f"Roma drinks {other} liters.", water) == [], other
        assert told_terms("Roma drinks half a liter.", [f"{other} liters", other]) == [], other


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


def test_stock_nudges_are_fillers() -> None:
    for line in (
        "Take a moment with that picture.",
        "Just take a moment to picture that.",
        "Take a moment to hold that choice in mind.",
        "Take a moment to think about the crowd she comes from.",
        "Take a moment to picture her there and hazard a guess, any try is welcome.",
        (
            "Some learners come back to this because they are helping a child with science, and "
            "others because they want their own plants to do better, take a moment if you like."
        ),
        (
            "Quick side step for a moment, take a second to turn this over, why would the "
            "number of people wanting one from Maya be different at another price?"
        ),
        (
            "Just as a quick aside while Maya thinks about tomorrow, picture her regulars "
            "pausing with their wallets in hand and take a second with that image."
        ),
        (
            "Quick aside, Maya is meeting people who differ in what they crave and what they can "
            "spend, so the share who find it worth it shifts with the cost, and you take a moment "
            "with that,"
        ),
        (
            "Her positive result leaves her with an updated chance of about fifteen out of a "
            "hundred, take a moment to hold that gap in mind."
        ),
        (
            "By evening Roma usually keeps new sugar stored in its leaves from the day, and I want "
            "you to take a moment to picture a completely dry morning and make your best guess "
            "about what changes,"
        ),
        (
            "Take a moment with that in mind, why would a new price leave Maya with a different "
            "number of people finding her drink worth it?"
        ),
        "Take a moment to think that through.",
        "Take a moment to think through what holds it down.",
        "Take a moment to make a guess and know any try is welcome.",
        "Take a moment to pick one from your own week.",
        "Take a moment to hold that picture in mind.",
        "Think about Maya for a second.",
        "Take a moment to picture that tradeoff in your mind.",
        "Quick aside on Maya, just take a moment on this.",
        "Think about what Roma drinks for a minute.",
        "That is fine, this takes a moment to picture.",
        "Taking a moment to think it through, if Luis had gotten a negative, what would change?",
        "You took a minute on that, so picture Basil in the shade now.",
        "Once you have taken a second with it, picture Maya at her cart.",
    ):
        assert fillers(line), line
    assert fillers("Quick aside on Maya, just take a moment on this.") == ["take a moment"]
    assert fillers("Think about Maya for a second.") == ["think about maya for a second"]


def test_story_moments_are_not_fillers() -> None:
    for line in (
        "Maya pauses for a moment at the till.",
        "In a moment the price board changes.",
        "Maya thinks about the price for a moment.",
        "Rex takes a second test, so Maya will update again from his new chance.",
        "Take a guess at how many, since a rough count helps you see the share.",
        "Light takes a second to travel that far.",
        "Each pass of the loop takes a second to run.",
        "The kettle takes a minute to boil.",
        "The model took a minute to train on the batch.",
    ):
        assert fillers(line) == [], line


def test_welcoming_any_try_is_a_filler() -> None:
    for line in (
        (
            "Maya is weighing a much higher charge for tomorrow and I want your own guess "
            "before we work it out, any try is welcome."
        ),
        (
            "Take a moment to picture her at that earlier point and have a guess at a number, any "
            "try is welcome."
        ),
        "Every guess you make here is fine.",
        "Each answer is okay with me.",
        "Any idea at all is welcome.",
        "Guesses are all welcome here.",
        "Attempts are welcome.",
        "There is no wrong answer here.",
    ):
        assert fillers(line), line
    assert fillers("Any try at all is welcome, and there are no wrong answers.") == [
        "any try at all is welcome",
        "no wrong answers",
    ]
    assert fillers("Every customer is welcome at Maya's cart.") == []
    assert fillers("Each answer Rex gets moves his chance.") == []
    assert fillers("Any guess Rex makes is fine by the rules of the game.") == []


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


@pytest.mark.parametrize(
    ("line", "found"),
    [
        (
            (
                "I am getting things ready for you, so settle in and get comfortable just for a "
                "moment."
            ),
            ["a moment"],
        ),
        ("We will start in just a moment.", ["a moment"]),
        ("One moment while the lesson comes together.", ["one moment"]),
        ("Back in a sec.", ["a sec"]),
        ("We begin in a second.", ["a second"]),
        ("Hold on for a minute.", ["a minute"]),
        ("The lesson is ready in a jiffy.", ["a jiffy"]),
        ("It takes a few moments.", ["a few moments"]),
        ("Give it a couple of seconds.", ["a couple of seconds"]),
        ("Only a few minutes to go.", ["a few minutes"]),
        ("Hello, we start on PPO shortly.", ["shortly"]),
        ("The lesson starts momentarily.", ["momentarily"]),
        ("We start right away.", ["right away"]),
        ("We dive in straight away.", ["straight away"]),
        ("We get there in no time.", ["in no time"]),
        ("It starts any moment now.", ["any moment now"]),
        ("Any second, the lesson opens.", ["any second"]),
        ("We open any minute now.", ["any minute now"]),
        ("We begin soon.", ["soon"]),
        ("Very soon the robot walks.", ["very soon"]),
        ("We start real soon.", ["real soon"]),
        ("The robot walks before long.", ["before long"]),
        ("It won't be long.", ["won't be long"]),
        ("It won\u2019t take long.", ["won\u2019t take long"]),
        ("It will not be long now.", ["will not be long"]),
        ("This will not take long.", ["will not take long"]),
        ("We start in a bit.", ["in a bit"]),
        ("We start in a little while.", ["in a little while"]),
        ("Soon we start, in just a moment.", ["soon", "a moment"]),
    ],
)
def test_a_time_is_found(line: str, found: list[str]) -> None:
    assert times(line) == found


@pytest.mark.parametrize(
    "line",
    [
        "We go on as soon as the lesson is ready.",
        "Rex takes a second test.",
        "Your lesson is nearly put together.",
        "Picture a robot learning to walk.",
    ],
)
def test_no_time_is_found(line: str) -> None:
    assert times(line) == []


HOLDBACK_HINT = (
    "Maya watches some folks glance over and then hang onto their cash for something later in "
    "their day instead. What does that little holdback tell you about what a cup is worth to them?"
)
RETURN_ASK = (
    "Just as a quick aside, picture Maya noticing the ones who keep walking, take a second to sit "
    "with that, why do you think they pass by without buying?"
)
PUT_AGAIN = {
    "M1": (
        (
            "Right, the starting chance tracks the background share in the group. For Maya that "
            "background pulls her opening chance down low, before that positive is even "
            "considered. What does that low background mean for her chance right before the "
            "result arrives?"
        ),
        "Why does Maya start with such a low chance of illness before she is tested?",
    ),
    "M11": (
        "Cut a thousand into blocks of a hundred, how many blocks would you have?",
        (
            "Maya could wonder how many hundreds can be sliced out of a thousand. How many would that "
            "be?"
        ),
    ),
    "M20": (
        (
            "Let us stay with Ruby a moment in that warm dark, what is still missing for her to make "
            "fresh food?"
        ),
        (
            "Inside Ruby warmth just stirs the tiny working parts to move a bit faster but it does not "
            "supply the building energy that light gives. With all that stirring and still no light "
            "energy coming in, what is still missing for making fresh food?"
        ),
    ),
    "M24": (
        (
            "Ruby is holding that caught light ready to send onward, what loaded food carries it "
            "toward her fruit?"
        ),
        (
            "Inside Ruby the light she catches does not stay as light, it gets locked away inside the "
            "fresh food she sends on toward her fruit. What is that loaded food carrying the power "
            "onward?"
        ),
    ),
    "M38": (
        (
            "That holdback is telling you how they weigh a cup against keeping the money. For Maya, "
            "what does that choice say about what a cup is worth to them?"
        ),
        HOLDBACK_HINT,
    ),
    "M39": (
        "What do you think that choice tells her about what a cup is worth to them?",
        HOLDBACK_HINT,
    ),
    "M41": (
        "When Maya raises the price to six dollars, why would fewer than 200 still want one?",
        (
            "Maya is still watching that split between handing over the money and walking on, and that "
            "split is the clue to demand. When she moves from four dollars to six dollars, why do "
            "fewer than 200 still want one?"
        ),
    ),
    "M45": (
        "What is the drink worth to the ones who keep walking compared with handing it over?",
        RETURN_ASK,
    ),
}
FRESH_HINTS = (
    (
        (
            "With all that stirring and still no light energy coming in, what is still missing for "
            "making fresh food?"
        ),
        (
            "Ruby sits warm from house heat while staying in the dark. Will that warmth alone ripen "
            "fruit?"
        ),
    ),
    (
        "What sets those buyers apart from the ones who keep walking?",
        "Maya moves to six dollars and fewer want one. Can you finish why fewer want one?",
    ),
    (
        (
            "What does holding onto it for lunch say about how she values a cup against keeping those "
            "dollars?"
        ),
        RETURN_ASK,
    ),
    (
        "What would she get if she added that up across all ten lines?",
        (
            "Imagine one thousand people in the same spot as Maya. About how many of them actually "
            "have it, would you say about ten, or about one hundred, or about five hundred?"
        ),
    ),
    (
        "What is one price change you have noticed lately?",
        (
            "What brings you to this idea, and have you ever sold anything yourself or watched a price "
            "change and wondered about it?"
        ),
    ),
)


def test_each_recorded_repeat_puts_the_question_again() -> None:
    for fault, (reply, earlier) in PUT_AGAIN.items():
        (question,) = [part for part in sentences(reply) if asks(part)]
        assert puts_again(question, [earlier]), fault
        assert puts_again(question, ["Why do they pass by?", earlier]), fault


def test_a_recorded_fresh_hint_question_is_no_repeat() -> None:
    for question, pending in FRESH_HINTS:
        assert not puts_again(question, [pending]), question


def test_a_statement_never_puts_a_question_again() -> None:
    for fault, (reply, earlier) in PUT_AGAIN.items():
        assert not puts_again(reply.rstrip("?") + ".", [earlier]), fault
    assert not puts_again("What is that loaded food carrying the power onward?", [])


def test_a_short_question_is_put_with_the_sentence_before_it() -> None:
    hint = PUT_AGAIN["M11"][1]
    alone = hint.split(". ")[1]

    assert puts_again(PUT_AGAIN["M11"][0], [hint])
    assert not puts_again(PUT_AGAIN["M11"][0], [alone])
    assert questions(hint) == [hint]
    assert questions(alone) == [alone]


def test_a_told_number_alone_puts_nothing_again() -> None:
    pending = (
        "When she moves from four dollars to six dollars, why do fewer than 200 still want one?"
    )

    assert not puts_again("What does six dollars ask of each person?", [pending])


def test_a_stated_answer_shares_two_words_with_one_point() -> None:
    points = ["the light is stored in sugar", "sugar carries it to the fruit"]
    ripens = [
        "the energy from light is stored in sugars",
        "sugars carry that energy to the fruit so it ripens",
    ]

    assert states("Ruby packs the caught light into sugar.", points)
    assert not states("What carries the light into the fruit?", points)
    assert not states("Ruby waits on the balcony.", points)
    assert states("It is held between zero point eight and one point two.", ["0.8 and 1.2."])
    assert not states("Think about the fruit for a second.", ripens)
    assert not states("The light hits the fruit.", points)
    assert states("It sits below the line.", ["Below."])
    assert not states("It is there now, under the old shed.", ["it is there now"])


RUBY = (
    "Maya tends a cherry tomato plant named Ruby in a large pot on her sunny Lisbon balcony. "
    "Ruby gets six hours of direct sun each day and Maya gives her half a liter of water each "
    "morning. Ruby's leaves take in carbon dioxide from the balcony air and release oxygen while "
    "making sugars that ripen ten red tomatoes."
)
RUBY_DETAILS = [
    "Maya",
    "cherry tomato plant",
    "Ruby",
    "large pot",
    "sunny Lisbon balcony",
    "six hours of direct sun",
    "each day",
    "half a liter of water",
    "each morning",
    "Ruby's leaves",
    "carbon dioxide",
    "balcony air",
    "oxygen",
    "sugars",
    "ten red tomatoes",
]
RUBY_TECHNICAL = ["photosynthesis", "chlorophyll", "carbon dioxide", "oxygen", "sugar", "leaf"]
RUBY_TOLD = (
    "Picture Maya on her sunny Lisbon balcony with a cherry tomato plant named Ruby in a large "
    "pot. She gives Ruby half a liter of water each morning and Ruby spends six hours in direct "
    "sun each day and holds ten red tomatoes."
)
LATTE = (
    "Maya runs a coffee cart outside Riverside Station selling oat lattes for four dollars. On "
    "rainy Monday mornings about two hundred commuters want an oat latte at that price but she "
    "can brew only one hundred twenty before the eight o clock rush ends."
)
LATTE_DETAILS = [
    "Maya",
    "coffee cart",
    "Riverside Station",
    "oat lattes",
    "an oat latte",
    "four dollars",
    "rainy Monday mornings",
    "two hundred commuters",
    "one hundred twenty",
    "eight o clock rush",
]
LATTE_TOLD = (
    "On rainy Monday mornings about two hundred commuters are hurrying through in the rush "
    "before eight o clock, and Maya can brew only about one hundred twenty drinks before that "
    "rush is over. Picture Maya with her small coffee cart, where she sells oat lattes for four "
    "dollars."
)


def told_in(text: str, terms: list[str]) -> list[str]:
    return [term for term in terms if term in told_terms(text, terms)]


def test_the_recorded_re_attachments_are_retold() -> None:
    told = told_in(RUBY_TOLD, detail_terms(RUBY, RUBY_DETAILS, "Ruby", RUBY_TECHNICAL))
    m23 = "Six hours of light gives Ruby light energy that is stored in what to ripen what?"
    m27 = (
        "Without sun energy Ruby cannot turn half a liter of water and balcony air into sugars, "
        "because the building work needs driving power and water and air alone have no push "
        "behind them, so the process stalls."
    )
    m28 = (
        "Energy from the sun ends up stored in sugars that ripen Ruby ten red tomatoes, which "
        "means each bite of ripe fruit carries sunshine forward in edible form."
    )

    assert retold(m27, told) == ["half a liter of water"]
    assert retold(m28, told) == ["ten red tomatoes"]
    expects = ["Ruby stores the light energy in sugars.", "The sugars ripen her tomatoes."]
    assert retold(m23, told, expects) == ["six hours of direct sun"]
    assert retold("Picture Maya out on the sunny Lisbon balcony again.", told) == [
        "Maya",
        "sunny Lisbon balcony",
        "Lisbon",
    ]


def test_a_common_word_of_a_told_detail_and_the_subject_vocabulary_are_not_retold() -> None:
    terms = detail_terms(RUBY, RUBY_DETAILS, "Ruby", RUBY_TECHNICAL)
    told = told_in(RUBY_TOLD, terms)

    assert {"oxygen", "sugars", "carbon dioxide"}.isdisjoint(terms)
    for sentence in (
        "So what could Ruby make from drink and air if that packed light energy were missing.",
        (
            "Ruby holds water inside leaves to stay firm and to keep tiny openings on the surface "
            "open to the outside air."
        ),
        (
            "Ruby pulls in air through tiny openings and lets out oxygen while building food "
            "inside green leaves."
        ),
        "When supply runs short on hot bright days, leaves lose more than they gain and go limp.",
    ):
        assert retold(sentence, [*told, "balcony air"]) == [], sentence
    assert told_terms("Doctor Patel calls back.", ["Doctor Patel"]) == ["Doctor Patel"]
    assert told_terms("Out on the balcony she waits.", ["sunny Lisbon balcony"]) == []


def test_the_protagonist_is_never_retold() -> None:
    terms = detail_terms(RUBY, RUBY_DETAILS, "Ruby", RUBY_TECHNICAL)

    assert "Ruby" not in terms
    assert retold("Ruby still needs bright light to ripen anything.", terms) == []


def test_a_told_number_in_a_question_stays_only_beside_a_number_of_its_kind() -> None:
    told = told_in(LATTE_TOLD, detail_terms(LATTE, LATTE_DETAILS, "Maya"))
    m46 = "When she moves from four dollars to six dollars, why do fewer than 200 still want one?"
    raised = "When Maya raises the price to six dollars, why would fewer than 200 still want one?"
    rainy = (
        "For Maya on a rainy Monday morning, why would fewer than 200 still want one when it goes "
        "from four dollars to six dollars?"
    )
    pays = ["They do not value an oat latte enough to pay four dollars."]

    assert {"four dollars", "two hundred", "rainy Monday mornings", "Monday"} <= set(told)
    assert retold(m46, told) == ["two hundred"]
    assert retold(raised, told) == ["two hundred"]
    assert retold(rainy, told) == ["rainy Monday mornings", "Monday", "two hundred"]
    assert retold(m46, told, pays) == ["two hundred"]
    assert retold("From four dollars to six dollars, fewer than 200 still want one.", told) == []
    assert retold("Why do fewer than 200 still want one?", told) == ["two hundred"]
    assert retold("It is still four dollars.", told) == ["four dollars"]


def test_a_question_whose_answer_worked_from_its_kind_keeps_the_number() -> None:
    clip = "Rover the warehouse robot learns with PPO, which clips the ratio with epsilon 0.2."
    told = told_in(clip, detail_terms(clip, ["warehouse robot", "0.2"], "Rover", ["PPO"]))
    held = "Between which two numbers is the ratio held when epsilon is 0.2?"
    raised = (
        "If epsilon is raised from 0.2 to 0.5, will each PPO update move the policy more or less?"
    )

    assert "0.2" in told
    assert retold(held, told, ["0.8 and 1.2."]) == []
    assert retold(raised, told) == []
    assert retold("Why is it held near 0.2?", told, ["The cap keeps updates small."]) == ["0.2"]


def test_a_question_whose_answer_needs_the_told_number_keeps_it() -> None:
    told = told_in(LATTE_TOLD, detail_terms(LATTE, LATTE_DETAILS, "Maya"))
    asked = "What is different about the cup for the ones who keep moving at four dollars?"
    needs = ["They do not value an oat latte enough to pay four dollars."]
    fewer = ["Fewer than two hundred still want one", "Higher price is more than many will pay"]

    assert retold(asked, told, needs) == []
    assert retold(asked, told) == ["four dollars"]
    assert retold(asked, told, fewer) == ["four dollars"]
    assert retold("Why do fewer than 200 still want one?", told, fewer) == []
    assert retold("She still charges four dollars.", told, fewer) == ["four dollars"]
    assert retold("She still charges four dollars.", told, needs) == []


PRIOR_ASKED = "Why does Mara's one in a hundred start keep her posterior so low?"
SPLIT_POINT = "Mara's one sick in a hundred means ninety nine healthy for each sick person."


def test_a_question_carries_a_told_ratio_split_in_its_point() -> None:
    assert retold(PRIOR_ASKED, ["one in a hundred"], [SPLIT_POINT]) == []
    assert retold(PRIOR_ASKED, ["one in a hundred"]) == ["one in a hundred"]


def test_a_split_ratio_does_not_carry_three_words_apart() -> None:
    apart = "Mara's one sick person in a hundred means ninety nine healthy for each of them."
    backward = "Of a hundred staff, one is sick."

    assert retold(PRIOR_ASKED, ["one in a hundred"], [apart]) == ["one in a hundred"]
    assert retold(PRIOR_ASKED, ["one in a hundred"], [backward]) == ["one in a hundred"]


def test_a_split_ratio_needs_a_word_between() -> None:
    touching = "Mara is one, a hundred staff share her odds."
    one_word = "Mara's one sick, a hundred means ninety nine healthy for each sick person."

    assert retold(PRIOR_ASKED, ["one in a hundred"], [touching]) == ["one in a hundred"]
    assert retold(PRIOR_ASKED, ["one in a hundred"], [one_word]) == []
    assert retold(PRIOR_ASKED, ["one in a hundred"], [SPLIT_POINT]) == []


def test_a_statement_keeps_a_told_number_only_beside_another_number() -> None:
    alone = "Mara starts from one in a hundred."
    beside = "Mara starts from one in a hundred and ends near fifteen out of a hundred."

    assert retold(alone, ["one in a hundred"], [SPLIT_POINT]) == ["one in a hundred"]
    assert retold(beside, ["one in a hundred"], [SPLIT_POINT]) == []
    assert retold(beside, ["one in a hundred"]) == []


# lesson a's map: its example, details and technical words, and question texts and expects of it
MAYA = (
    "Maya is a 45 year old office manager in Austin who takes a routine screening for a rare "
    "thyroid condition. One in one hundred adults her age have it. The test catches ninety percent "
    "of true cases and clears ninety five percent of healthy people. Maya tests positive and wants "
    "her real chance of being ill."
)
MAYA_DETAILS = [
    "Maya",
    "45 year old office manager",
    "Austin",
    "routine screening",
    "rare thyroid condition",
    "One in one hundred",
    "adults her age",
    "ninety percent",
    "true cases",
    "ninety five percent",
    "healthy people",
    "Maya tests positive",
    "real chance of being ill",
]
MAYA_TECHNICAL = ["Bayes theorem", "prior", "posterior", "base rate", "sensitivity", "specificity"]
MAYA_ASKED = [
    (
        "Why do healthy positives outnumber ill positives for Maya, even though the test catches "
        "ninety percent of true cases?"
    ),
    "Because nine hundred ninety in one thousand are healthy",
    "Because five in one hundred healthy people are still misflagged",
]
MAYA_TOLD = (
    "Around her, only one in one hundred adults her age have this condition. The screening catches "
    "ninety percent of true cases and it clears ninety five percent of healthy people."
)


def test_a_detail_the_maps_questions_use_is_told() -> None:
    example = "Mara takes the lab blood test for Hashimoto."
    asked = "Once the lab blood test is back, what chance does Mara have of Hashimoto?"
    terms = detail_terms(example, ["Mara", "lab blood test", "Hashimoto"], "Mara", ["Hashimoto"])
    told = told_in(MAYA_TOLD, detail_terms(MAYA, MAYA_DETAILS, "Maya", MAYA_TECHNICAL))
    taught = (
        "That is one piece Bayes theorem combines with the starting chance and the result rate in "
        "healthy people."
    )

    assert terms == ["lab blood test"]
    assert retold(asked, told_in(example, terms)) == ["lab blood test"]
    for term in ("true cases", "healthy people"):
        assert any(term in text for text in MAYA_ASKED)
        assert term in told
    assert {"One in one hundred", "ninety percent", "ninety five percent"} <= set(told)
    assert retold(taught, told) == ["healthy people"]


def test_a_told_number_the_sentences_answer_carries_is_kept() -> None:
    told = told_in(MAYA_TOLD, detail_terms(MAYA, MAYA_DETAILS, "Maya", MAYA_TECHNICAL))
    stated = (
        "It would be one in one hundred, and it stays small because so few around her carry it."
    )
    carried = [
        "Because only one in one hundred adults her age in Austin have the thyroid condition"
    ]
    other = ["So Maya starts low before her positive is considered"]

    assert retold(stated, told) == ["One in one hundred"]
    assert retold(stated, told, other) == ["One in one hundred"]
    assert retold(stated, told, carried) == []


def test_added_numbers_names_a_number_the_original_lacks() -> None:
    original = "Suppose each cup pays less than four dollars a cup."

    assert added_numbers("Suppose one cup pays less.", original) == ["one cup"]
    assert added_numbers("One cup pays five dollars, not four dollars.", original) == [
        "One cup",
        "five dollars",
    ]
    assert added_numbers("Each cup pays under four dollars.", original) == []
    assert added_numbers("Each cup pays less.", original) == []
    assert added_numbers("Maya still wants one.", original) == []


@pytest.mark.parametrize(
    "sentence",
    [
        "Catch six hours of bright noon sun to blank.",
        "Part of the light goes on and part of it blank.",
        "Can you fill in that blank?",
        "So the leaf keeps water and ___ can you fill in that last piece about the rest?",
        "Roots take in water, and _______.",
        "What fills that gap?",
        "blank.",
        "It sends green back and blank to keep him fed and growing.",
        "What goes in that blank spot?",
        "Basil needs light, so can you fill in that middle gap?",
        "The third part is blank.",
        "Part of the light stays on and part of it blank.",
        "The mainstays blank.",
    ],
)
def test_a_spoken_blank_is_cut(sentence: str) -> None:
    assert blanks(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Her phone keeps only the full what?",
        "A blank page holds no ink yet.",
        "The screen stays blank until the test runs.",
        "Water fills the gap between the cells.",
        "The screen stays blank.",
        "Her page remains blank, so the test has not run.",
        "The chart stayed blank.",
        "Does the screen stay blank?",
        "The pages remain blank.",
        "The page remained blank; nobody wrote.",
        "THE SCREEN STAYS BLANK.",
    ],
)
def test_a_whole_sentence_is_no_spoken_blank(sentence: str) -> None:
    assert blanks(sentence) == []


@pytest.mark.parametrize(
    ("sentence", "phrase"),
    [
        ("Take one thousand sick adults like Maya.", "adults like Maya"),
        ("So ten sick people like Maya test positive.", "people like Maya"),
        ("One hundred healthy adults like Maya walk in.", "adults like Maya"),
        ("Two hundred adults like Maya wait.", "adults like Maya"),
        ("Children like Maya test the same way.", "Children like Maya"),
    ],
)
def test_a_group_around_the_protagonist_is_found(sentence: str, phrase: str) -> None:
    assert grouped(sentence, "Maya") == [phrase]


@pytest.mark.parametrize(
    "sentence",
    [
        "It looks like Maya tests positive.",
        "It seems like Maya waits.",
        "That sounds like Maya again.",
        "It feels like Maya is sure.",
        "Two hundred people come in just like Maya does.",
        "She reads the results like Maya does.",
        "Adults like her wait.",
        "The results is like Maya had said.",
        "Adults like Maya's sister test the same.",
        "Her class like Maya waits.",
    ],
)
def test_a_comparison_or_another_name_is_no_group(sentence: str) -> None:
    assert grouped(sentence, "Maya") == []


def test_no_protagonist_groups_nothing() -> None:
    assert grouped("Two hundred adults like Maya wait.", "") == []


def test_a_name_of_two_words_groups_whole() -> None:
    assert grouped("Ten adults like Maya  Chen wait.", "Maya Chen") == ["adults like Maya  Chen"]
    assert grouped("Ten adults like Maya wait.", "Maya Chen") == []


@pytest.mark.parametrize(
    ("said", "protagonist", "fixed"),
    [
        ("Think from Mayas side as the seller.", "Maya", "Think from Maya's side as the seller."),
        ("Mayas side.", "Maya", "Maya's side."),
        ("Think from Maya's side.", "Maya", "Think from Maya's side."),
        ("Maya sells.", "Maya", "Maya sells."),
        ("The Mayasphere holds.", "Maya", "The Mayasphere holds."),
        ("Rexs sat.", "Rex", "Rex's sat."),
        ("Maya Chens side.", "Maya Chen", "Maya Chen's side."),
    ],
)
def test_the_protagonists_name_with_a_bare_s_is_a_possessive(
    said: str, protagonist: str, fixed: str
) -> None:
    assert possessive(said, protagonist) == fixed


@pytest.mark.parametrize(
    ("said", "protagonist"),
    [
        ("Two kettles boil.", "kettle"),
        ("Two the kettles boil.", "the kettle"),
        ("Jamess side.", "James"),
        ("Mayas side.", ""),
    ],
)
def test_a_plural_or_a_name_ending_in_s_is_left_alone(said: str, protagonist: str) -> None:
    assert possessive(said, protagonist) == said


def test_a_detail_said_as_a_subject_term_is_not_told() -> None:
    example = "One in a hundred staff have thyroid condition Hashimoto."
    details = ["thyroid condition Hashimoto", "staff"]
    terms = detail_terms(example, details, "Mara", ["prior", "Hashimoto"])

    assert terms == ["staff", "One in a hundred"]
    assert retold("What chance would you give that Mara has Hashimoto?", terms) == []
    told = detail_terms(example, details, "Mara", ["prior"])
    assert retold("What chance that Mara has Hashimoto?", told) == ["thyroid condition Hashimoto"]


FLIP_BELIEF = "I think P of A given B is just the same as P of B given A, you can flip them round."


def test_a_flip_correction_in_new_words_is_no_say_back() -> None:
    said = (
        "The chance of a positive given cancer is not the same as the chance of cancer given a "
        "positive."
    )

    assert not says_back(said, FLIP_BELIEF)


def test_a_flip_correction_in_the_learners_words_is_a_say_back() -> None:
    assert says_back("The chance of A given B is not that.", FLIP_BELIEF)


def test_a_bare_word_out_of_a_subject_term_is_no_told_detail() -> None:
    example = "Maya lives near Lyme."

    terms = detail_terms(example, ["the clinic"], "Maya", ["Lyme disease"])

    assert terms == ["the clinic"]
    assert retold("About one percent prior chance of Lyme disease.", terms) == []
    assert detail_terms(example, ["the clinic"], "Maya", ["prior"]) == ["the clinic", "Lyme"]


def test_a_longer_detail_or_a_number_out_of_a_subject_term_stays_told() -> None:
    details = ["Old Lyme", "Lyme country", "90", "clinic"]

    terms = detail_terms("Maya waits.", details, "Maya", ["Lyme disease", "90 percent rule"])

    assert terms == details
    assert retold("She drove to Old Lyme.", terms) == ["Old Lyme"]


COUNT_TERM = "ninety of the one hundred Lyme cases"


def test_a_count_does_not_block_the_rate_of_the_same_number() -> None:
    rate = "The test catches 90 percent of real cases."

    assert retold(rate, [COUNT_TERM]) == []
    assert told_terms(rate, [COUNT_TERM]) == []
    assert told_terms("Ninety percent of them test positive.", [COUNT_TERM]) == []


def test_a_count_said_as_the_count_stays_told_and_cut() -> None:
    assert told_terms("It catches ninety of the one hundred.", [COUNT_TERM]) == [COUNT_TERM]
    assert retold("It catches ninety of them.", [COUNT_TERM]) == [COUNT_TERM]
    assert retold("Did it catch ninety of the one hundred cases?", [COUNT_TERM]) == [COUNT_TERM]


def test_a_percent_term_said_as_a_percent_stays_told_and_cut() -> None:
    assert told_terms("About 1 percent have it.", ["1 percent"]) == ["1 percent"]
    assert retold("About 1 percent have it.", ["1 percent"]) == ["1 percent"]
