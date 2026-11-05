import itertools
import re
from collections.abc import Sequence

STAND_INS = (
    "the first thing",
    "the second piece",
    "future cases",
    "the group of cases",
    "a condition holds",
)
FORMATS = ("in one sentence", "answer in one", "answer in two", "say in a sentence")
FILLERS = (
    "that makes sense",
    "thank you for",
    "that is completely okay",
    "it is very natural",
    "I hear you",
    "got it",
    "take your time",
    "here with you",
)
SAY_BACK_WORDS = 4
SHARED_WORDS = 2
PUT_RUN = 5
PUT_SHARED = 2
STATED_WORDS = 2
SPLIT_WORDS = 2
EMPTY_WORDS = frozenset({"them", "him", "me", "us", "into", "onto"})
ORDER_WORDS = frozenset({"before", "after"})
DOUBTS = r"guess\w*|hesitat\w*|unsure|not sure|not knowing|uncertain\w*"
COMFORTS = (
    r"fine|okay|alright|normal|natural|makes sense|place to start|useful|helps|good to notice"
)
REASSURANCE = re.compile(
    rf"(?:^|[.!?]\s+)(?:(?:that|this|those|these|your)\s+(?:\w+\s+){{0,2}})?(?:{DOUBTS})\b"
    rf"[^.!?]*?\b(?:{COMFORTS})\b"
    rf"|\b(?:fine|okay|alright|normal|natural)\s+(?:to guess|to be unsure|not to know)\b"
    rf"|\bis\s+(?:just|perfectly|completely|totally)\s+(?:fine|okay|alright)\b"
    r"|\b(?:any|every|each)\s+(?:try|guess|answer|attempt|idea)"
    r"(?:\s+(?:you\s+[\w'-]+|at\s+all|here|now)){0,2}\s+is\s+(?:welcome|fine|okay)\b"
    r"|\b(?:tries|guesses|answers|attempts)\s+are\s+(?:all\s+)?welcome\b"
    r"|\bno\s+wrong\s+answers?\b",
    re.IGNORECASE,
)
# "a second" before a noun is an ordinal in the story, as in "Rex takes a second test"
PAUSE = (
    r"a\s+(?:moment|minute|second(?!\s+(?!"
    r"(?:to|with|and|on|in|for|if|here|now|before|then|over|as|so|while|or)\b)\w))\b"
)
CLAUSE_START = r"^|(?<=[,;:.!?]\s)"
TOLD_WORDS = ("just", "and", "so", "now", "please", "to", "can", "you", "let's")
TOLD_TO = "|".join([CLAUSE_START, *(rf"(?<=\b{word}\s)" for word in TOLD_WORDS)])
# a pause is a nudge only when the learner is told to take it or is the one taking it; the story's
# "the kettle takes a minute to boil" is narration
NUDGES = re.compile(
    rf"(?:{TOLD_TO})take\s+{PAUSE}"
    rf"|(?:{CLAUSE_START})taking\s+{PAUSE}"
    rf"|\byou(?:\s+have|'ve|\s+are|'re)?\s+(?:took|taken|taking)\s+{PAUSE}"
    rf"|\btakes\s+{PAUSE}\s+to\s+(?:picture|think|imagine)\b"
    r"|\bthink\s+about\s+(?:[\w'-]+\s+){0,4}?for\s+a\s+(?:second|moment|minute)\b",
    re.IGNORECASE,
)
# a hold or hello line promises no time; "as soon as" and the story's "a second test" name none
TIMES = re.compile(
    rf"\b(?:{PAUSE}|one\s+(?:moment|minute|second|sec)|a\s+(?:sec|jiffy)"
    r"|a\s+(?:few|couple(?:\s+of)?)\s+(?:moments|seconds|secs|minutes)"
    r"|shortly|momentarily|(?:right|straight)\s+away|in\s+no\s+time"
    r"|any\s+(?:moment|second|minute)(?:\s+now)?|(?<!\bas\s)(?:(?:very|real)\s+)?soon"
    r"|before\s+long|(?:won['\u2019]t|will\s+not)\s+(?:be|take)\s+long"
    r"|in\s+a\s+(?:little\s+while|bit))\b",
    re.IGNORECASE,
)
CREDITS = re.compile(
    r"^\W*(?:so\s+)?you\s+(?:already\s+|just\s+)?"
    r"(?:have|are|picked|said|mean|noticed|spotted|caught)\b",
    re.IGNORECASE,
)
VOUCHES = re.compile(
    r"^\W*(?:so\s+)?you\s+(?:are|'re)\s+"
    r"(?:picking|pointing|putting|tying|linking|connecting|holding|picturing)\b"
    r"|\byou\s+already\s+(?:have|hold|see|said|named)\b",
    re.IGNORECASE,
)
SCREEN_TALK = re.compile(
    r"\b(?:a|the|this|that|next|first|our|your|another)\s+(?:\w+\s+)?"
    r"(?:pictures?|drawings?|diagrams?|animations?|visuals?)\b"
    r"|\b(?:look|looking|see|watch|on|onto|at|across)\s+(?:\w+\s+){0,2}screens?\b"
    r"|\b(?:while|as)\s+(?:it|this|that)\s+(?:draws|loads|is\s+(?:drawing|loading))\b"
    r"|\b(?:still|is|finish(?:es|ed)?)\s+loading\b"
    r"|\b(?:comes?|coming)\s+into\s+(?:view|place)\b"
    r"|\byou\s+(?:are|'re)\s+waiting\b|\bwhile\s+you\s+wait\b"
    r"|\b(?:you|we)(?:\s+are|'re)\s+(?:looking\s+at|seeing|watching)\b|\bas\s+you\s+can\s+see\b"
    r"|\b(?:see|seeing|look\s+at|looking\s+at|watch|watching)\s+(?:\w+\s+){0,4}side\s+by\s+side\b",
    re.IGNORECASE,
)
# a spoken placeholder; a state verb before "blank" makes it the adjective; any other plain "blank"
# before a stop stays a false hit: a scripted line drops it, a live one retries if left empty
BLANKS = re.compile(
    r"_{2,}|(?<!\bstay\s)(?<!\bstays\s)(?<!\bstayed\s)(?<!\bremain\s)(?<!\bremains\s)"
    r"(?<!\bremained\s)\bblank\s*[.?!,;:]|\b(?:and|to|it)\s+blank\b"
    r"|\b(?:fill|fills|goes)\b[^.?!]*\b(?:blank|gap)\b[^.?!]*\?",
    re.IGNORECASE,
)
GROUP_WORDS = "people|men|women|children|folk|everyone|everybody|crowd|group"
NOT_PLURAL = frozenset({"seems", "looks", "sounds", "feels", "is", "was", "has", "does"})
QUOTES = "\"'\u201d\u2019"
SENTENCE_END = re.compile(rf"[.!?][{QUOTES}]*\s+")
NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty "
    "ninety"
)
UNITS, TENS = NUMBERS.split()[:20], NUMBERS.split()[20:]
SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}
VALUES = {word: n for n, word in enumerate(UNITS)} | {
    word: 20 + 10 * n for n, word in enumerate(TENS)
}
NUMBER_WORDS = frozenset(VALUES) | frozenset(SCALES)
JOINERS = frozenset({"in", "of", "out"})
SMALL = 100
UNIT_WORDS = 3
OPENER_WORDS = (
    "a an the this that these those it its he she they we you his her their our my your "
    "there here then now when whenever while after before at in on by for from to with "
    "without of as if but and or so yet because each every all some most many much few both "
    "either neither fewer next last first today tonight tomorrow yesterday later soon once still "
    "also even only just what which who whom whose why how where no not any another other "
    "such since until during over under about around between across through inside outside "
    "behind near along among against toward towards instead meanwhile however suddenly "
    "finally again out up down off is are was were be been has have had do does did can "
    "could will would should may might must let one more less half than very too imagine "
    "picture suppose consider say"
)
OPENERS = frozenset(OPENER_WORDS.split())
DO = r"(?:do|does|did|don't|doesn't|didn't)"
BE = r"(?:is|are|was|were|isn't|aren't|wasn't|weren't)"
MODAL = (
    r"(?:would|will|can|could|should|shall|might|may|must"
    r"|wouldn't|won't|can't|couldn't|shouldn't)"
)
AUX = rf"(?:{BE}|{MODAL}|has|have|had)"
SUBJECT = r"(?:you|she|he|they|we|it|i|there|(?-i:[A-Z][a-z]+))"
NOUN = r"(?:that|this|these|those|the|a|an|her|his|their|our|its|your|both|all|each|any)"
CLAUSE = r"(?:^|[,;:]\s+|\b(?:so|and|but|then|now)\s+)"
# a subject pronoun before the verb makes an embedded clause, as in "how often it says"
LEAD = r"(?:(?!(?:it|she|he|they|we|you|i)\b)[\w'-]+\s+)"
INVERTED = rf"(?!(?:is|was)\s+you\b){AUX}\s+{SUBJECT}\b"
HOW_MUCH = r"how\s+(?:many|much|long|often|far|likely|big|small|fast|high|low|sure)\s+"
QUESTION_FORM = re.compile(
    rf"{CLAUSE}(?:"
    rf"(?:why|how|where)\s+(?:{DO}|{AUX})\b"
    rf"|(?:who|when)\s+(?:{DO}|{AUX})\s+{SUBJECT}\b"
    rf"|what\s+(?:{DO}\b|{AUX}\s+(?:{SUBJECT}|{NOUN})\b)"
    rf"|(?:which|what)\s+{LEAD}{{1,5}}?(?:(?<!\bto\s){DO}\s+\w|{INVERTED})"
    rf"|{HOW_MUCH}{LEAD}{{0,5}}?(?:{DO}\s+\w|{INVERTED})"
    # a bare "and" after a word joins a noun clause, as in "price and how many will buy"
    rf"|(?<!\w\sand\s){HOW_MUCH}(?:{BE}|{MODAL})\b"
    rf"|{DO}\s+(?:you|she|he|they|we|i|(?-i:[A-Z][a-z]+))\b"
    rf"|{INVERTED}"
    rf")"
    rf"|(?:^|\bso\s+)(?:{BE}|{MODAL})\s+{NOUN}\b",
    re.IGNORECASE,
)
# The atomic group keeps a number whole, so 12x or 1.28x never states 1 or 1.2.
STATED = re.compile(r"(?<![\w^{.\u2212-])[-\u2212]?(?>\d+(?:\.\d+)?)(?![^\W\d])")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[A-Za-z]+(?:['-][A-Za-z]+)*")
Token = tuple[str, str]
Key = tuple[int | str, ...]


def _pattern(phrase: str) -> re.Pattern[str]:
    words = r"\s+".join(re.escape(word) for word in phrase.split())
    return re.compile(rf"\b{words}\b", re.IGNORECASE)


STAND_IN_PATTERNS = [(phrase, _pattern(phrase)) for phrase in STAND_INS + FORMATS]
FILLER_PATTERNS = [(phrase, _pattern(phrase)) for phrase in FILLERS]


def _hits(patterns: list[tuple[str, re.Pattern[str]]], text: str) -> list[str]:
    found = [
        (match.start(), phrase) for phrase, pattern in patterns for match in pattern.finditer(text)
    ]
    return [phrase for _, phrase in sorted(found)]


def asks(text: str) -> bool:
    return text.rstrip().rstrip(QUOTES).rstrip().endswith("?")


def closed(text: str) -> str:
    # a map question written without its mark is still a question to puts_again
    return text if asks(text) else f"{text.rstrip()}?"


def poses(sentence: str) -> bool:
    # a question the voice closed with a full stop still asks
    return asks(sentence) or QUESTION_FORM.search(sentence.strip()) is not None


def sentences(text: str) -> list[str]:
    ends = [0, *(found.end() for found in SENTENCE_END.finditer(text)), len(text)]
    return [text[a:b] for a, b in itertools.pairwise(ends) if b > a]


def first_question_end(text: str) -> int | None:
    mark = text.find("?")
    if mark < 0:
        return None
    end = mark + 1
    while end < len(text) and text[end] in QUOTES:
        end += 1
    return end


def stand_ins(text: str) -> list[str]:
    return _hits(STAND_IN_PATTERNS, text)


def fillers(text: str) -> list[str]:
    found = [
        (match.start(), match.group().strip(" .!?").lower())
        for pattern in (REASSURANCE, NUDGES)
        for match in pattern.finditer(text)
    ]
    hits = [
        (match.start(), phrase)
        for phrase, pattern in FILLER_PATTERNS
        for match in pattern.finditer(text)
    ]
    return [phrase for _, phrase in sorted(hits + found)]


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


def screen_talk(text: str) -> list[str]:
    return [match.group().lower() for match in SCREEN_TALK.finditer(text)]


def times(text: str) -> list[str]:
    return [match.group().lower() for match in TIMES.finditer(text)]


def blanks(sentence: str) -> list[str]:
    return [match.group().lower() for match in BLANKS.finditer(sentence)]


def grouped(sentence: str, protagonist: str) -> list[str]:
    name = r"\s+".join(re.escape(word) for word in protagonist.split())
    if not name:
        return []
    # a verb agreeing with the name alone compares what it does, as in "like Maya does"
    found = re.finditer(
        rf"\b(?P<word>{GROUP_WORDS}|\w*[^\Ws]s)\s+like\s+{name}(?!\w)(?!['\u2019]s\b)"
        r"(?!\s+(?:does|did|is|was|has|had)\b)",
        sentence,
        re.IGNORECASE,
    )
    return [match.group() for match in found if match["word"].lower() not in NOT_PLURAL]


def possessive(text: str, protagonist: str) -> str:
    # a common noun's plural is a word of its own, and a name in s has no bare-s form to repair
    if not protagonist or protagonist.endswith("s") or not protagonist.split()[-1][0].isupper():
        return text
    return re.sub(rf"(?<!\w)({re.escape(protagonist)})s(?!\w)", r"\1's", text)


def _content(words: list[str]) -> set[str]:
    return {word.removesuffix("s").removesuffix("e") for word in words if word not in OPENERS}


def _details(words: list[str]) -> set[int]:
    found: set[int] = set()
    for k, word in enumerate(words):
        if not _numeric(word):
            continue
        found.add(k)
        units = 0
        for j in range(k + 1, len(words)):
            if words[j] == "of" and units:
                found.add(j)
            elif units < UNIT_WORDS and words[j] not in OPENERS and not _numeric(words[j]):
                found.add(j)
                units += 1
            else:
                break
    return found


def says_back(text: str, learner: str) -> bool:
    said, heard = _words(text), _words(learner)
    runs = {tuple(heard[k : k + SAY_BACK_WORDS]) for k in range(len(heard) - SAY_BACK_WORDS + 1)}
    # a number with its unit words is an example detail, which both sides share
    details = _details(said)
    if any(
        tuple(said[k : k + SAY_BACK_WORDS]) in runs
        and _content([said[j] for j in range(k, k + SAY_BACK_WORDS) if j not in details])
        for k in range(len(said) - SAY_BACK_WORDS + 1)
    ):
        return True
    vouch = VOUCHES.search(text)
    if vouch and _content(_words(text[vouch.start() :])) & _content(heard):
        return True
    return bool(CREDITS.match(text)) and len(_content(said) & _content(heard)) >= SHARED_WORDS


def _names(text: str) -> set[str]:
    tokens = _tokens(text)
    found = [
        name.lower()
        for k, (word, gap) in enumerate(tokens)
        if (name := _name(word, k == 0 or any(mark in gap for mark in ".?!"))) is not None
    ]
    return _content(found)


def _key_words(text: str) -> set[str]:
    words = _words(text)
    # OPENERS drops "before" and "after", yet in a question they set the moment it asks about
    return (_content(words) | ORDER_WORDS.intersection(words)) - _names(text) - EMPTY_WORDS


def questions(text: str) -> list[str]:
    parts = [part.strip() for part in sentences(text)]
    found: list[str] = []
    for k, part in enumerate(parts):
        if not asks(part):
            continue
        # a question such as "how many would that be?" is put by the sentence before it
        if k and len(_key_words(part)) < PUT_SHARED:
            part = f"{parts[k - 1]} {part}"
        found.append(part)
    return found


def puts_again(sentence: str, asked: Sequence[str]) -> bool:
    if not asks(sentence):
        return False
    said, names = _words(sentence), _names(sentence)
    details = _details(said)
    mine = _key_words(sentence)
    for text in asked:
        for question in questions(text):
            heard = _words(question)
            runs = {tuple(heard[k : k + PUT_RUN]) for k in range(len(heard) - PUT_RUN + 1)}
            if any(
                tuple(said[k : k + PUT_RUN]) in runs
                and _content([said[j] for j in range(k, k + PUT_RUN) if j not in details]) - names
                for k in range(len(said) - PUT_RUN + 1)
            ):
                return True
            theirs = _key_words(question)
            shared = mine & theirs
            if len(shared) >= PUT_SHARED and 2 * len(shared) >= len(theirs):
                return True
    return False


def _numbers(text: str) -> set[Key]:
    return {key for _, _, key in _phrases(_tokens(text))}


def states(sentence: str, points: Sequence[str]) -> bool:
    if asks(sentence):
        return False
    mine = _content(_words(sentence))
    for point in points:
        theirs = _content(_words(point))
        if theirs and len(mine & theirs) >= min(STATED_WORDS, len(theirs)):
            return True
    return bool(_numbers(sentence) & _numbers(" ".join(points)))


def _tokens(text: str) -> list[Token]:
    found: list[Token] = []
    end = 0
    for token in TOKEN.finditer(text):
        found.append((token.group(), text[end : token.start()]))
        end = token.end()
    return found


def _numeric(word: str) -> bool:
    return word[0].isdigit() or all(part in NUMBER_WORDS for part in word.lower().split("-"))


def _starts(tokens: list[Token], k: int) -> bool:
    word = tokens[k][0].lower()
    if _numeric(word):
        return True
    if k + 1 == len(tokens) or tokens[k + 1][1].strip():
        return False
    after = tokens[k + 1][0].lower()
    if word == "half":
        return after == "a"
    # the half of "one and a half" is part of the number before it, not a half of its own
    halves = after == "half" and (k == 0 or tokens[k - 1][0].lower() != "and")
    return word == "a" and (after in SCALES or halves)


def _joins(tokens: list[Token], k: int, last: str) -> bool:
    word, after = tokens[k][0].lower(), tokens[k + 1][0].lower() if k + 1 < len(tokens) else ""
    if word in JOINERS:
        return True
    if word == "and":
        return last in SCALES and after in VALUES
    return word == "point" and _numeric(last) and bool(after) and _numeric(after)


def _key(words: list[str]) -> Key:
    key: list[int | str] = []
    total = chunk = 0
    last: str | None = None

    def close() -> None:
        nonlocal total, chunk, last
        if last is not None:
            key.append(total + chunk)
        total = chunk = 0
        last = None

    for word in (part for whole in words for part in whole.lower().split("-")):
        if word in ("a", "and"):
            continue
        if word == "point":
            close()
        elif word in JOINERS or word == "half":
            close()
            key.append(word)
        elif word[0].isdigit():
            close()
            whole, _, frac = word.replace(",", "").partition(".")
            if frac:
                key += [int(whole), int(frac)]
            else:
                chunk, last = int(whole), "digits"
        elif word == "hundred":
            if last in ("unit", "teen", "tens", "digits") and 0 < chunk < 100:
                chunk *= 100
            else:
                close()
                chunk = 100
            last = "hundred"
        elif word in SCALES:
            if last is not None and chunk > 0:
                total, chunk = total + chunk * SCALES[word], 0
            else:
                close()
                total = SCALES[word]
            last = "big"
        else:
            value = VALUES[word]
            kind = "unit" if value < 10 else "teen" if value < 20 else "tens"
            after_tens = kind == "unit" and last == "tens" and chunk % 10 == 0
            if after_tens or (last in ("hundred", "big") and chunk % 100 == 0):
                chunk += value
            else:
                close()
                chunk = value
            last = kind
    close()
    return tuple(key)


def _phrases(tokens: list[Token]) -> list[tuple[int, int, Key]]:
    found: list[tuple[int, int, Key]] = []
    k = 0
    while k < len(tokens):
        if not _starts(tokens, k):
            k += 1
            continue
        first = end = k
        while True:
            end += 2 if tokens[end][0].lower() in ("a", "half") else 1
            ahead = end
            while (
                ahead < len(tokens)
                and not tokens[ahead][1].strip()
                and _joins(tokens, ahead, tokens[ahead - 1][0].lower())
            ):
                ahead += 1
            if ahead < len(tokens) and not tokens[ahead][1].strip() and _starts(tokens, ahead):
                end = ahead
            else:
                break
        found.append((first, end, _key([word for word, _ in tokens[first:end]])))
        k = end
    return found


def digit_numbers(text: str) -> list[float]:
    plain = THOUSANDS.sub("", text)
    return [float(match.group().replace("\u2212", "-")) for match in STATED.finditer(plain)]


def word_numbers(text: str) -> list[float]:
    tokens = _tokens(text)
    found: list[float] = []
    for first, end, key in _phrases(tokens):
        if not any(word[0].isdigit() for word, _ in tokens[first:end]):
            found += [0.5 if part == "half" else part for part in key if part not in JOINERS]
    return found


def number_text(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def _plain(tokens: list[Token], k: int) -> str | None:
    if k >= len(tokens) or tokens[k][1].strip():
        return None
    word = tokens[k][0]
    if not word.isalpha() or not word.islower() or word in OPENERS or _numeric(word):
        return None
    return word.removesuffix("s")


def _units(tokens: list[Token], end: int) -> list[str]:
    found: list[str] = []
    while len(found) < UNIT_WORDS and (word := _plain(tokens, end + len(found))) is not None:
        found.append(word)
    return found


def _number(tokens: list[Token]) -> tuple[Key, list[str]] | None:
    phrases = _phrases(tokens)
    if not phrases or phrases[0][0] != 0:
        return None
    _, end, key = phrases[0]
    return key, _units(tokens, end)


def _lone(key: Key, words: list[str]) -> bool:
    if key == ("half",):
        return True
    if len(words) != 1 or len(key) != 1:
        return False
    return words[0].lower() in SCALES or (isinstance(key[0], int) and key[0] < SMALL)


def _name(word: str, opens: bool) -> str | None:
    if _numeric(word) or not word[0].isupper() or word.split("'")[0] == "I":
        return None
    if opens and word.lower() in OPENERS:
        return None
    return word.removesuffix("'s")


def example_terms(example: str) -> list[str]:
    tokens = _tokens(example)
    found: list[tuple[int, str, str | tuple[str, Key, list[str]]]] = []
    covered: set[int] = set()
    for first, end, key in _phrases(tokens):
        covered |= set(range(first, end))
        words = [word for word, _ in tokens[first:end]]
        units: list[str] = []
        if _lone(key, words):
            units = _units(tokens, end)
            if not units:
                continue
            words += [word for word, _ in tokens[end : end + len(units)]]
        found.append((first, " ".join(words), ("#", key, units)))
    run: list[str] = []
    for k, (word, gap) in enumerate(tokens):
        opens = k == 0 or any(mark in gap for mark in ".?!")
        name = None if k in covered else _name(word, opens)
        if run and (name is None or gap.strip() or tokens[k - 1][0].endswith("'s")):
            found.append((k - len(run), " ".join(run), " ".join(run).lower()))
            run = []
        if name is not None:
            run.append(name)
    if run:
        found.append((len(tokens) - len(run), " ".join(run), " ".join(run).lower()))
    terms: list[str] = []
    seen: list[str | tuple[str, Key, list[str]]] = []
    for _, term, same in sorted(found, key=lambda entry: entry[0]):
        if same not in seen:
            seen.append(same)
            terms.append(term)
    return terms


def _phrase(text: str) -> list[str]:
    return [word.removesuffix("s") for word in _words(text)]


def _said_as(term: str) -> tuple[str, ...]:
    last = term.split()[-1]
    # a name is told by its last word; a common detail by the whole of it, since its last word
    # alone is often everyday or subject vocabulary, such as air or leaves
    return tuple(_phrase(last if last[0].isupper() else term))


def number_term(term: str) -> bool:
    return _number(_tokens(term)) is not None


def detail_terms(
    example: str,
    details: list[str],
    protagonist: str,
    technical: Sequence[str] = (),
) -> list[str]:
    named = protagonist.split()[-1].lower()
    # a map detail said as one of the subject's technical words is taught, not told
    taught = {tuple(_phrase(term)) for term in technical}
    # one word of a technical term is the subject's own, as Lyme is of Lyme disease
    taught_words = {(word,) for phrase in taught for word in phrase}
    terms: list[str] = []
    seen: list[tuple[str, ...] | tuple[Key, list[str]]] = []
    for term in [*details, *example_terms(example)]:
        number = _number(_tokens(term))
        same = _said_as(term) if number is None else number
        whole = tuple(_phrase(term))
        if number is None and (
            term.split()[-1].lower() == named
            or same in taught
            or whole in taught
            or whole in taught_words
        ):
            continue
        if same not in seen:
            seen.append(same)
            terms.append(term)
    return terms


def _says_number(want: Key, units: list[str], key: Key, after: str | None) -> bool:
    size = len(want)
    if units:
        return key[-size:] == want and after in units
    # a count with no unit of its own, as ninety of the hundred, is not its number as a rate
    if after == "percent":
        return False
    return any(key[k : k + size] == want for k in range(len(key) - size + 1))


def _says_word(term: str, text: str) -> bool:
    want, said = _said_as(term), _phrase(text)
    return any(tuple(said[k : k + len(want)]) == want for k in range(len(said) - len(want) + 1))


def told_terms(text: str, terms: list[str]) -> list[str]:
    tokens = _tokens(text)
    said = [(key, _plain(tokens, end)) for _, end, key in _phrases(tokens)]
    found = []
    for term in terms:
        number = _number(_tokens(term))
        if number is None:
            if _says_word(term, text):
                found.append(term)
        elif any(_says_number(*number, key, after) for key, after in said):
            found.append(term)
    return found


def added_numbers(rewrite: str, original: str) -> list[str]:
    had = _numbers(original)
    tokens = _tokens(rewrite)
    found = []
    for first, end, key in _phrases(tokens):
        unit = _plain(tokens, end) is not None
        # a lone small number with no unit after it is a pronoun, as in "still want one"
        if key not in had and (unit or not _lone(key, [word for word, _ in tokens[first:end]])):
            found.append(" ".join(word for word, _ in tokens[first : end + 1 if unit else end]))
    return found


def retold(sentence: str, told: list[str], expects: Sequence[str] = ()) -> list[str]:
    tokens = _tokens(sentence)
    said: list[tuple[Key, str | None, bool]] = []
    for first, end, key in _phrases(tokens):
        # a lone small number with no unit after it is a pronoun, as in "still want one"
        pronoun = _lone(key, [word for word, _ in tokens[first:end]]) and not _units(tokens, end)
        said.append((key, _plain(tokens, end), not pronoun))
    needed: list[tuple[Key, str | None]] = []
    split: set[tuple[int | str, int | str]] = set()
    for point in expects:
        point_tokens = _tokens(point)
        phrases = _phrases(point_tokens)
        needed += [(key, _plain(point_tokens, end)) for _, end, key in phrases]
        split |= {
            (count[0], base[0])
            for (_, end, count), (first, _, base) in itertools.combinations(phrases, 2)
            if len(count) == len(base) == 1 and 0 < first - end <= SPLIT_WORDS
        }
    question = asks(sentence)
    found = []
    for term in told_terms(sentence, told):
        number = _number(_tokens(term))
        if number is not None:
            hit = [(key, after) for key, after, _ in said if _says_number(*number, key, after)]
            keys, kinds = {key for key, _ in hit}, {after for _, after in hit}
            # a sentence keeps a told number its answer carries, or one beside another number, which
            # in a question must be of its kind (same unit word or none on either), said or answered
            beside = [after for key, after, counts in said if counts and key not in keys]
            carried = any(_says_number(number[0], [], key, None) for key, _ in needed)
            if question:
                beside = [after for after in beside if after in kinds]
                beside += [after for _, after in needed if after in kinds]
                # a point carries a told ratio it splits by a word or two, as one sick in a hundred
                want = number[0]
                ratio = len(want) > 2 and all(part in JOINERS for part in want[1:-1])
                carried = carried or (ratio and (want[0], want[-1]) in split)
            if beside or carried:
                continue
        found.append(term)
    return found
