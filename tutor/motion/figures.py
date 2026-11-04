import re
from collections.abc import Iterator, Sequence

from tutor.lesson import Figure, Scene
from tutor.motion.catalogue import CATALOGUE
from tutor.motion.schema import CheckedValue, LiveText, Number, Ref, SceneData, Seq, Text
from tutor.said import NUMBER_WORDS, digit_numbers, number_text, word_numbers

_NUMBER = rf"\$?(?:\d[\d,]*(?:\.\d+)?|{'|'.join(sorted(NUMBER_WORDS))})%?"
_SPAN = re.compile(rf"(?<![\w.]){_NUMBER}\s+to\s+{_NUMBER}(?!\w)", re.IGNORECASE)
_OUT_OF_THE_CHECK = frozenset({"structures", "systems", "control"})
# These set a picture up or follow from a name: the dots of a cloud and the bins of a histogram
# write no number, a balance holds box sizes and piles, a box's dials run its simulation, and an
# atom's counts are its element's.
_NOT_AMOUNTS = {
    "atom": frozenset({"protons", "neutrons", "shells"}),
    "balance": frozenset({"left", "right"}),
    "histogram": frozenset({"items"}),
    "particle_box": frozenset({"at", "rate", "capacity", "phase", "wall"}),
    "pictogram": frozenset({"by"}),
    "scatter": frozenset({"items"}),
}
# A quoted count in these blocks is an expression of dials, not text.
_QUOTED_COUNTS = frozenset({"particle_box", "pictogram"})


def figure_numbers(text: str) -> frozenset[float]:
    words = (number for number in word_numbers(text) if number != 1)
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


def figure_problems(scene: SceneData, allowed: frozenset[float]) -> list[str]:
    problems = []
    for shown in scene.objects:
        card = CATALOGUE.blocks.get(shown.kind)
        table = shown.kind == "table"
        if card is None or (card.family in _OUT_OF_THE_CHECK and not table):
            continue
        numbers = table or card.family == "data"
        skipped = _NOT_AMOUNTS.get(shown.kind, frozenset())
        found: set[float] = set()
        for key, value in shown.settings.items():
            if key not in skipped:
                quoted = key != "items" or shown.kind not in _QUOTED_COUNTS
                found.update(_stated(value, numbers, table, quoted))
        outside = sorted(found - allowed)
        if outside:
            listed = ", ".join(map(number_text, outside))
            problems.append(
                f"{shown.name} shows {listed}; no figure of the lesson and no show line sets "
                "that. Draw only the listed amounts and those in the show lines. A figure never "
                "changes to fit a block: use another block that can hold it."
            )
    return problems
