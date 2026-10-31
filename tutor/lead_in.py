import re
from collections.abc import Iterator

from tutor.tools.models import SearchMatch, SearchResult

_DEFINITION = re.compile(r"\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")

LEAD_IN_PROMPT = """
You are the voice of a spoken lesson, talking aloud with one learner about a folder of source
code. A search has just run for the learner's question, and you write the lead-in to the answer,
which is spoken aloud as you write it.

The input lists the search's matches, each with its path, its line and, where the line defines
one, its symbol. In your own words, say briefly where the search found what the learner asked
about. Every path, line number and symbol you speak is one the input lists, said as written
there; never name any other, and never guess at one. Name a file naturally rather than spelling
out its whole path. When the input lists no matches, say plainly that nothing turned up. Do not
explain the code yet and ask nothing; the answer follows.

Write plain spoken English in ASCII only: no symbols beyond ordinary sentence punctuation, no
markdown, no angle brackets, no tags and no labels. End every question you ask with a question
mark.
""".strip()


def _symbol(text: str) -> str | None:
    found = _DEFINITION.match(text)
    return found.group(1) if found else None


def _span(match: SearchMatch) -> tuple[int, int] | None:
    lines = sorted(
        {context.line for context in match.before}
        | {match.line}
        | {context.line for context in match.after}
    )
    if len(lines) < 2 or lines[-1] - lines[0] + 1 != len(lines):
        return None
    return lines[0], lines[-1]


def _paths(results: list[SearchResult]) -> list[str]:
    ordered: dict[str, None] = {}
    for result in results:
        for match in result.matches:
            ordered[match.path] = None
    return list(ordered)


def _match_sentence(match: SearchMatch) -> str:
    span = _span(match)
    where = (
        f"{match.path} lines {span[0]} to {span[1]}" if span else f"{match.path} line {match.line}"
    )
    symbol = _symbol(match.text)
    if symbol:
        return f"The definition of {symbol} is in {where}."
    return f"The match is in {where}."


def lead_in_stages(result: SearchResult) -> Iterator[str]:
    for match in result.matches:
        yield _match_sentence(match)


def lead_in_sentence(results: list[SearchResult]) -> str:
    paths = _paths(results)
    if not paths:
        return "Nothing turned up for that."
    if len(paths) == 1:
        first = next(match for result in results for match in result.matches)
        return _match_sentence(first)
    if len(paths) == 2:
        listed = f"{paths[0]} and {paths[1]}"
    else:
        listed = ", ".join(paths[:-1]) + f", and {paths[-1]}"
    return f"It shows up in {listed}."


def lead_in_text(result: SearchResult) -> str:
    if not result.matches:
        return "Matches: none"
    lines = ["Matches:"]
    for match in result.matches:
        symbol = _symbol(match.text)
        where = f"- path {match.path}, line {match.line}"
        lines.append(where if symbol is None else f"{where}, symbol {symbol}")
    return "\n".join(lines)
