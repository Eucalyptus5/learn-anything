import re
from collections.abc import Iterator, Sequence

from tutor.lesson import Figure, Scene
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.schema import CheckedValue, LiveText, Number, Ref, SceneData, Seq, Text
from tutor.said import NUMBER_WORDS, SCALES, digit_numbers, number_text, word_numbers

_NUMBER = rf"\$?(?:\d[\d,]*(?:\.\d+)?|{'|'.join(sorted(NUMBER_WORDS))})%?"
_SPAN = re.compile(rf"(?<![\w.]){_NUMBER}\s+to\s+{_NUMBER}(?!\w)", re.IGNORECASE)
# A scale word straight after "per" is a unit, as in parts per million, unless a number word
# follows it directly or a hyphen joins it, which says how many; "and" starts another amount.
# "per" stays behind to keep the words either side from joining up.
_SCALE_UNIT = re.compile(
    rf"\bper\s+(?:{'|'.join(SCALES)})\b"
    rf"(?!-|\s+(?:{'|'.join(sorted(NUMBER_WORDS))})\b)",
    re.IGNORECASE,
)
# An algorithm's items are not an example's quantities, so these blocks answer for their label only,
# apart from a table, a layers block and an unlabelled flow's rate.
_LABEL_ONLY = frozenset({"structures", "systems", "control"})
_PANS = frozenset({"left", "right"})
UNSET_FIGURE = "no figure of the lesson and no show line sets that"
# These set a picture up or follow from a name: the dots of a cloud and the bins of a histogram
# write no number, a box's dials run its simulation, and an atom's counts are its element's.
_NOT_AMOUNTS = {
    "atom": frozenset({"protons", "neutrons", "shells"}),
    "histogram": frozenset({"items"}),
    "particle_box": frozenset({"at", "rate", "capacity", "phase", "wall"}),
    "pictogram": frozenset({"by"}),
    "scatter": frozenset({"items"}),
}
# A quoted count in these blocks is an expression of dials, not text.
_QUOTED_COUNTS = frozenset({"particle_box", "pictogram"})


def figure_numbers(text: str) -> frozenset[float]:
    words = (number for number in word_numbers(_SCALE_UNIT.sub("per", text)) if number != 1)
    return frozenset({*digit_numbers(text), *words} - {0.0})


def show_numbers(text: str) -> frozenset[float]:
    return figure_numbers(_SPAN.sub(" ", text))


def allowed_numbers(figures: Sequence[Figure], scene: Scene) -> frozenset[float]:
    shows = [scene.show, *(step.show for step in scene.steps)]
    return frozenset({figure.value for figure in figures}.union(*map(figure_numbers, shows)))


def _stated(value: CheckedValue, numbers: bool, bare: bool, quoted: bool) -> Iterator[float]:
    if isinstance(value, Number):
        if numbers and value.value:
            yield value.value
    elif isinstance(value, Text):
        if quoted:
            yield from figure_numbers(value.text)
    elif isinstance(value, LiveText):
        for part in value.parts:
            if isinstance(part, str):
                yield from figure_numbers(part)
    elif isinstance(value, Ref):
        if bare and value.index is None:
            yield from figure_numbers(value.name)
    elif isinstance(value, Seq):
        for item in value.items:
            yield from _stated(item, numbers, bare, quoted)


# A pan's pile is counted by eye and a named box's weight is hidden; the page writes only a number
# box's own number, and a box of 1 is the picture's unit.
def _written_on_boxes(pan: Seq) -> Iterator[float]:
    for box in pan.items:
        what = box.items[0]
        if isinstance(what, Number) and what.value not in (0, 1):
            yield what.value


def figure_problems(scene: SceneData, allowed: frozenset[float]) -> list[str]:
    problems = []
    for shown in scene.objects:
        card = CATALOGUE.blocks.get(shown.kind)
        if card is None:
            continue
        table = shown.kind == "table"
        # A layer's number is its band's height and its note is written, so layers hold amounts.
        amounts = table or shown.kind == "layers"
        label_only = card.family in _LABEL_ONLY and not amounts
        numbers = amounts or card.family == "data"
        skipped = _NOT_AMOUNTS.get(shown.kind, frozenset())
        found: set[float] = set()
        for key, value in shown.settings.items():
            if shown.kind == "balance" and key in _PANS:
                found.update(_written_on_boxes(value))
            elif shown.kind == "flow" and key == "rate" and "label" not in shown.settings:
                # The page writes an unlabelled flow's rate as its caption.
                found.update(_stated(value, numbers=True, bare=False, quoted=False))
            elif key not in skipped and (key == "label" or not label_only):
                quoted = key != "items" or shown.kind not in _QUOTED_COUNTS
                found.update(_stated(value, numbers, table, quoted))
        outside = sorted(found - allowed)
        if outside:
            listed = ", ".join(map(number_text, outside))
            problems.append(
                f"{UNSET_FIGURE}: {shown.name} shows {listed}; draw only the listed amounts and "
                "those in the show lines. A figure never changes to fit a block: use another "
                "block that can hold it."
            )
    return problems
