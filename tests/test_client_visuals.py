import json
import re
import subprocess
from pathlib import Path

from tutor.motion.theme import THEME_PATH
from tutor.signaling import CLIENT_ROOT
from tutor.visuals import YOUR_PREDICTION

CLIENT = CLIENT_ROOT / "client.js"
VISUALS = CLIENT_ROOT / "visuals.js"
FRAME = CLIENT_ROOT / "frame.html"
INDEX = CLIENT_ROOT / "index.html"
VISUAL_CHECK = CLIENT_ROOT / "visual_check.html"
CUES = CLIENT_ROOT / "cues.js"
PANEL = CLIENT_ROOT / "panel.mjs"
LATEST = CLIENT_ROOT / "latest.mjs"
COMPOSE = CLIENT_ROOT / "compose.mjs"
MOTION = sorted((CLIENT_ROOT / "motion").glob("*.mjs"))
HOST = CLIENT_ROOT / "motion" / "host.mjs"
BOARD = CLIENT_ROOT / "motion" / "board.mjs"
SHADOWED = "fetch, XMLHttpRequest, WebSocket, EventSource, importScripts, indexedDB, caches"
GUARDED = [CLIENT, VISUALS, FRAME, CUES, PANEL, LATEST, COMPOSE, *MOTION]
HOST_POLICY = {
    "default-src": ["'none'"],
    "script-src": ["'self'", "'unsafe-inline'"],
    "style-src": ["'self'", "'unsafe-inline'"],
    "connect-src": ["'self'"],
    "img-src": ["'self'", "data:"],
    "font-src": ["'self'"],
    "frame-src": ["'self'"],
    "base-uri": ["'none'"],
    "form-action": ["'none'"],
}
POLICY_META = re.compile(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)">')
HTML_SINKS = [
    re.compile(r"insertAdjacentHTML\s*\("),
    re.compile(r"\.outerHTML\s*="),
    re.compile(r"document\.write\s*\("),
    re.compile(r"\.innerHTML\s*="),
]


def host_policy(text: str) -> dict[str, list[str]]:
    metas = POLICY_META.findall(text)
    assert len(metas) == 1
    directives = [directive.split() for directive in metas[0].split(";") if directive.strip()]
    assert len(directives) == len(HOST_POLICY)
    return {name: sources for name, *sources in directives}


def stylesheet() -> str:
    found = re.search(r"<style>(.*?)</style>", INDEX.read_text(), re.DOTALL)
    assert found is not None
    return found[1]


def css_rule(selector: str) -> str:
    found = re.search(rf"\n  {re.escape(selector)} \{{([^}}]*)\}}", stylesheet())
    assert found is not None, selector
    return found[1]


def caption_handler(client: str) -> str:
    found = re.search(r'onPayload\("caption", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert found is not None
    return found[1]


def test_sandbox_attribute_is_exactly_allow_scripts() -> None:
    texts = {path.name: path.read_text() for path in GUARDED}
    sandboxes = re.findall(r'setAttribute\("sandbox",\s*"([^"]*)"\)', texts["visuals.js"])
    assert sandboxes == ["allow-scripts"]
    assert len(re.findall(r'createElement\("iframe"\)', texts["visuals.js"])) == 1
    assert 'createElement("iframe")' not in texts["client.js"]
    for name, text in texts.items():
        assert ".sandbox.add(" not in text, name
        assert ".sandbox =" not in text, name


def test_the_stage_frame_is_one_sandboxed_frame_with_a_fixed_document() -> None:
    host = HOST.read_text()
    assert len(re.findall(r'createElement\("iframe"\)', host)) == 1
    assert host.count('setAttribute("sandbox", "allow-scripts")') == 1
    assert len(re.findall(r'setAttribute\("sandbox"', host)) == 1
    assert 'setAttribute("allow", "")' in host
    assert 'setAttribute("referrerpolicy", "no-referrer")' in host
    for banned in ("allow-same-origin", ".sandbox.add(", ".sandbox ="):
        assert banned not in host, banned
    stage = re.findall(r"STAGE_DOCUMENT\s*=\s*(.*?);\n", host, re.DOTALL)
    assert len(stage) == 1
    assert re.fullmatch(r"\s*'[^'\n]*'\s*", stage[0]), stage[0]
    assert "${" not in stage[0]
    assert "frame.srcdoc = STAGE_DOCUMENT;" in host
    assert re.findall(r"([\w.]+)\.postMessage\(", host) == ["frame.contentWindow"]


def test_only_the_stage_bootstrap_creates_scripts_and_no_motion_module_fetches() -> None:
    for path in MOTION:
        text = path.read_text()
        if path.name == "custom.mjs":
            assert text.count(SHADOWED) == 1
            text = text.replace(SHADOWED, "")
        for banned in ("import(", "fetch(", "XMLHttpRequest"):
            assert banned not in text, (path.name, banned)
        scripts = re.findall(r"createElement\(\s*[\"'`]script[\"'`]\s*\)", text)
        if path.name != "page.mjs":
            assert scripts == [], path.name
            continue
        beside = re.findall(r'createElement\("script"\),\s*"/vendor/[^"]+"', text)
        assert len(scripts) == len(beside) > 0


def test_no_eval_or_function_constructor_in_client_sources() -> None:
    for path in GUARDED:
        assert not re.search(r"\b(new Function|eval)\s*\(", path.read_text()), path.name


def test_frame_creation_never_sets_allow_same_origin() -> None:
    for path in GUARDED:
        assert "allow-same-origin" not in path.read_text(), path.name


def test_no_innerhtml_assignment() -> None:
    for path in (CLIENT, VISUALS):
        assert not re.search(r"\.innerHTML\s*=", path.read_text()), path.name


def test_the_offer_body_carries_the_session_from_the_card() -> None:
    text = CLIENT.read_text()
    session = re.search(r"session: \{(.*?)\}", text, re.DOTALL)
    assert session is not None
    for key in ("subject", "folder", "starting_from"):
        assert re.search(rf"\b{key}:", session[1]), key


def test_the_theme_is_sent_on_open_and_on_change() -> None:
    text = CLIENT.read_text()
    assert 'matchMedia("(prefers-color-scheme: dark)")' in text
    senders = [
        name
        for name, body in re.findall(r"function (\w+)\(\) \{(.*?)\n\}", text, re.DOTALL)
        if 'sendJson({ type: "theme"' in body
    ]
    assert len(senders) == 1
    assert f"onOpen({senders[0]})" in text
    change = re.search(r'addEventListener\("change",\s*\(\)\s*=>\s*\{(.*?)\n\}\);', text, re.DOTALL)
    assert change is not None
    assert f"{senders[0]}()" in change[1]


def test_captions_and_transcript_use_text_content_only() -> None:
    for path in (CLIENT, VISUALS, CUES):
        for sink in HTML_SINKS:
            assert not sink.search(path.read_text()), (path.name, sink.pattern)
    client = CLIENT.read_text()
    transcript = re.search(
        r'onPayload\("transcript", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL
    )
    assert transcript is not None
    assert "showSentence(payload);" in caption_handler(client)
    writers = {
        "caption": function_body(client, "showSentence(payload)"),
        "transcript": transcript[1],
    }
    for kind, writer in writers.items():
        assert ".textContent = payload.text;" in writer, kind
        for sink in HTML_SINKS:
            assert not sink.search(writer), (kind, sink.pattern)


def test_the_page_reads_say_lines_only_to_validate_them() -> None:
    access = r"[\w)\]?]\.say\b"
    touch = re.compile(rf"""{access}|"say"|'say'|\{{[^}}]*\bsay\b[^}}]*\}}""")
    touched = {
        path.name: {line.strip() for line in path.read_text().splitlines() if touch.search(line)}
        for path in (CLIENT, VISUALS)
    }
    assert touched == {
        "visuals.js": {
            '"lesson.scene": ["type", "seq", "scene_id", "version", "data", "say"],',
            'if (!sayList(payload.say)) return reject("bad say");',
        },
        "client.js": {
            'const say = document.getElementById("say");',
            'sendJson({ type: "say", text });',
        },
    }
    assert not re.search(access, CLIENT.read_text())


def test_history_entries_are_rebuilt_from_stored_payloads() -> None:
    visuals = VISUALS.read_text()
    assert "history.push(" in visuals
    receive = re.search(r"export function receive\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    show = re.search(r"export function show\(i\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert receive is not None and show is not None
    assert "render(payload)" in receive[1]
    assert "render(history[i].payload)" in show[1]


def test_a_clear_and_a_reset_drop_the_live_app_frame() -> None:
    text = VISUALS.read_text()
    unmount = re.search(r"function unmountApp\(\) \{(.*?)\n\}", text, re.DOTALL)
    receive = re.search(r"export function receive\(payload\) \{(.*?)\n\}", text, re.DOTALL)
    reset = re.search(r"export function reset\(\) \{(.*?)\n\}", text, re.DOTALL)
    assert unmount is not None and receive is not None and reset is not None
    clear = re.search(r'case "diagram.clear":(.*?)break;', receive[1], re.DOTALL)
    assert clear is not None
    assert "app = null" in unmount[1]
    assert "frame.hidden = false" in unmount[1]
    for body in (clear[1], reset[1]):
        assert "unmountApp()" in body
        assert "clear: true" in body
        assert "announce(-1)" in body


def test_a_second_connect_reopens_the_channel_for_seq_reset() -> None:
    text = CLIENT.read_text()
    assert "export function onOpen" in text
    open_listener = re.search(
        r'channel\.addEventListener\("open",\s*\(\)\s*=>\s*\{(.*?)\n  \}\);', text, re.DOTALL
    )
    assert open_listener is not None
    assert re.search(r"openHandlers\.forEach\(|for \(const \w+ of openHandlers\)", open_listener[1])


def test_the_host_policy_is_exactly_the_pinned_directive_set() -> None:
    for path in (INDEX, VISUAL_CHECK):
        assert host_policy(path.read_text()) == HOST_POLICY, path.name


def test_the_host_policy_precedes_every_script_and_style() -> None:
    for path in (INDEX, VISUAL_CHECK):
        text = path.read_text()
        at = text.index('http-equiv="Content-Security-Policy"')
        assert at < text.index("<style"), path.name
        assert at < text.index("<script"), path.name


def test_the_validator_names_every_channel_payload_type() -> None:
    text = VISUALS.read_text()
    keys = re.search(r"const KEYS = \{(.*?)\n\};", text, re.DOTALL)
    assert keys is not None
    for kind in ("diagram.push", "diagram.clear", "source.highlight", "app.push"):
        assert re.search(rf'"{re.escape(kind)}": \[', keys[1]), kind
    for kind in ("state", "caption", "transcript"):
        assert re.search(rf'"{kind}": \["type", "seq", ', keys[1]), kind
    assert '"diagram.push": ["type", "seq", "id", "kind", "source", "title"]' in keys[1]
    assert '"app.push": ["type", "seq", "id", "html", "title"]' in keys[1]
    assert '"state": ["type", "seq", "state", "interrupted", "lead_ms"]' in keys[1]
    assert '"caption": ["type", "seq", "turn_id", "text", "lead_ms", "scene_id"]' in keys[1]
    assert '"visual.pending"' not in keys[1]
    assert '"lesson.scene": ["type", "seq", "scene_id", "version", "data", "say"]' in keys[1]
    for gone in ("scene.push", "scene.show", "scene.step"):
        assert f'"{gone}"' not in keys[1], gone


def test_the_validator_checks_the_lead_and_the_interrupted_flag() -> None:
    text = VISUALS.read_text()
    validate = re.search(r"export function validate\(payload\) \{(.*?)\n\}", text, re.DOTALL)
    assert validate is not None
    assert "Number.isInteger(payload.lead_ms)" in validate[1]
    assert "payload.lead_ms < 0" in validate[1]
    assert 'typeof payload.interrupted !== "boolean"' in validate[1]


def test_the_check_page_probes_the_lead_and_the_interrupted_flag() -> None:
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    assert "lead_ms: 1200" in good[1]
    assert "interrupted: false" in good[1] and "interrupted: true" in good[1]
    for name in (
        '"lead_ms -1"',
        '"lead_ms 1.5"',
        '"caption missing lead_ms"',
        '"interrupted yes"',
        '"state missing interrupted"',
    ):
        assert name in hostile[1], name


def test_no_phase_and_no_pending_title_reach_the_page() -> None:
    for path in (CLIENT, VISUALS, INDEX, VISUAL_CHECK):
        text = path.read_text()
        assert "phase" not in text.lower(), path.name
        assert "visual.pending" not in text, path.name
    assert ".canvas.drawing" not in INDEX.read_text()
    assert 'classList.add("drawing")' not in CLIENT.read_text()


def test_the_caption_handler_holds_each_clause_for_its_lead() -> None:
    client = CLIENT.read_text()
    handler = re.search(r'onPayload\("caption", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert handler is not None
    assert "setTimeout(" in handler[1]
    assert "payload.lead_ms)" in handler[1]
    assert "startTurn(payload.turn_id)" in handler[1]


def test_held_captions_drop_only_on_an_interrupted_state() -> None:
    client = CLIENT.read_text()
    state = re.search(r'onPayload\("state", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert state is not None
    assert re.search(r"if \(payload\.interrupted\) \{\n\s*dropHeld\(\);", state[1])
    assert state[1].count("dropHeld()") == 1
    transcript = re.search(
        r'onPayload\("transcript", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL
    )
    assert transcript is not None
    assert "startTurn(payload.turn_id)" in transcript[1]


PANEL_HARNESS = """
import { atFoot, holdsSentence, justTold } from "PANEL_URL";
import { coversPicture } from "HOST_URL";
let now = 0;
const timers = new Map();
let nextTimer = 1;
function setTimeout(run, ms) {
  timers.set(nextTimer, { at: now + ms, run });
  return nextTimer++;
}
function clearTimeout(id) {
  timers.delete(id);
}
function tick(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at);
    if (due.length === 0) break;
    timers.delete(due[0][0]);
    now = due[0][1].at;
    due[0][1].run();
  }
  now = end;
}
function element(tag, className = "") {
  const classes = new Set(className.split(" ").filter(Boolean));
  return {
    tag,
    hidden: false,
    textContent: "",
    dataset: {},
    childNodes: [],
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    },
    get className() {
      return [...classes].join(" ");
    },
    set className(value) {
      classes.clear();
      for (const name of value.split(" ").filter(Boolean)) classes.add(name);
    },
    get children() {
      return this.childNodes.filter((each) => typeof each !== "string");
    },
    get lastElementChild() {
      return this.children.at(-1) ?? null;
    },
    append(...nodes) {
      this.childNodes.push(...nodes);
    },
    replaceChildren(...nodes) {
      this.childNodes = nodes;
    },
    querySelectorAll(selector) {
      const inside = this.children.flatMap((each) => [each, ...each.querySelectorAll("*")]);
      return inside.filter(
        (each) => selector === "*" || each.classList.contains(selector.slice(1)),
      );
    },
    querySelector(selector) {
      return this.querySelectorAll(selector)[0] ?? null;
    },
    setAttribute() {},
  };
}
function scrolling(node, clientHeight, height) {
  let top = 0;
  const foot = () => Math.max(0, height() - node.clientHeight);
  Object.defineProperties(node, {
    clientHeight: { value: clientHeight, configurable: true },
    scrollHeight: { get: height },
    scrollTop: {
      get: () => Math.min(top, foot()),
      set: (value) => {
        top = Math.max(0, Math.min(value, foot()));
      },
    },
  });
  return node;
}
const visible = (nodes) => nodes.filter((each) => !each.hidden);
const texts = (nodes) => nodes.map((each) => each.textContent);
const thread = scrolling(element("div"), 400, () =>
  visible(thread.children).reduce((sum, each) => sum + 60 + 20 * visible(each.children).length, 0),
);
const factsList = element("ul");
const facts = scrolling(element("div"), 100, () => 40 + 23 * factsList.children.length);
facts.hidden = true;
const questionCard = element("div");
questionCard.hidden = true;
questionCard.append(
  ...["hint", "text", "setup", "label"].map((part) => element("p", "question-" + part)),
);
const document = { createElement: (tag) => element(tag) };
const liveText = element("span");
liveText.textContent = "speaking";
const cues = {
  drops: 0,
  drop() {
    this.drops += 1;
  },
};
const canvas = { dataset: {} };
function endWait() {}
function coverPrediction() {}
const [sideSubject, sideFolder, say, lessonList, where, welcome, stage, app, side] = Array.from(
  { length: 9 },
  () => element("div"),
);
const [loading, note, connectButton] = Array.from({ length: 3 }, () => element("div"));
loading.hidden = true;
const drawing = { stop() {} };
const outlines = { drop() {} };
const pictures = { drop() {} };
const partsNav = element("nav");
const directNotice = element("p");
const listeningNotice = element("p");
const stoppedNotice = element("p");
const composing = { input() {} };
const card = { subject: "Bayes' theorem", folder: "" };
const state = {};
let statsTimer = null;
let mic = null;
let pc = null;
let holding = false;
function toggleWhere() {}
function showWhere() {}
function markCurrent() {}
function openWait() {}
function closeWait() {}
function unfold() {}
function render() {}
const ROWS = [
  { id: "prior", title: "Maya's Starting Chance", status: "built" },
  { id: "accuracy", title: "Test accuracy in each group", status: "building" },
  { id: "rule", title: "Bayes rule for updating beliefs", status: "planned" },
];
const at = (scene_id) => ({ scene_id, version: 1, step: 1, revision: 0 });
const caption = (turn_id, text, lead_ms, scene_id = null) => ({ turn_id, text, lead_ms, scene_id });
const listening = (lead_ms, interrupted = false) => ({ state: "listening", interrupted, lead_ms });
const speaking = (lead_ms) => ({ state: "speaking", interrupted: false, lead_ms });
const thinking = { state: "thinking", interrupted: false, lead_ms: 0 };
const list = (seq, facts, lead_ms) => ({ type: "example.facts", seq, facts, lead_ms });
const ask = (turn_id, setup, text, lead_ms, label = "Question 1", hint = true) => ({
  label, setup, text, hint, turn_id, lead_ms,
});
const closed = { label: "", setup: "", text: null, hint: false, turn_id: "", lead_ms: 0 };
const chip = () => liveText.textContent;
const sounding = () => texts(thread.querySelectorAll(".now"));
function entries() {
  return thread.children.map((each) =>
    each.classList.contains("tutor")
      ? [each.dataset.turn, ...texts(visible(each.children))]
      : [each.className, each.textContent],
  );
}
function leftOut() {
  return thread.children.flatMap((line) =>
    texts(line.children.filter((each) => each.hidden)).map((text) => [line.dataset.turn, text]),
  );
}
function seenFacts() {
  return {
    hidden: facts.hidden,
    facts: factsList.children.map((each) => [each.tag, each.textContent, each.className]),
  };
}
function seenCard() {
  const [label, setup, text, hint] = ["label", "setup", "text", "hint"].map((part) =>
    questionCard.querySelector(".question-" + part),
  );
  return {
    hidden: questionCard.hidden,
    label: label.textContent,
    setup: setup.hidden ? null : setup.textContent,
    text: text.textContent,
    hint: !hint.hidden,
  };
}
const report = {};
"""


def run_panel(probe: str) -> dict:
    client = CLIENT.read_text()
    found = {
        name: re.search(rf"\n(?:const|let) {name} = [^\n]*;\n", client)
        for name in (
            "UNPLACED",
            "turns",
            "held",
            "factTimers",
            "divided",
            "replyTurn",
            "pendingState",
            "stateTimer",
            "asked",
            "told",
            "rows",
            "position",
            "opening",
            "questionTimer",
            "bargedIn",
        )
    }
    for signature in (
        "dropHeld()",
        "applyState(payload)",
        "settle(timer)",
        "startTurn(turnId)",
        "release(reason)",
        "begin()",
        "showSentence(payload)",
        "divide(row)",
        "leaveOut(line)",
        "showQuestion(payload)",
        "showFacts(payload)",
        "moved(next)",
    ):
        found[signature] = re.search(
            rf"\nfunction {re.escape(signature)} \{{.*?\n\}}", client, re.DOTALL
        )
    handlers = {
        name: re.search(rf'onPayload\("{name}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL)
        for name in ("state", "caption", "transcript", "question", "facts", "lesson")
    }
    assert [name for name, each in (found | handlers).items() if each is None] == []
    calls = "".join(
        f"\nfunction on{name.title()}(payload) {{{handler[1]}\n}}\n"
        for name, handler in handlers.items()
    )
    harness = PANEL_HARNESS.replace("PANEL_URL", PANEL.as_uri()).replace("HOST_URL", HOST.as_uri())
    body = harness + "".join(each[0] for each in found.values()) + calls + probe
    source = body + "\nconsole.log(JSON.stringify(report));\n"
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_a_natural_listening_state_waits_for_its_lead() -> None:
    out = run_panel("""
onState(listening(4000));
tick(3999);
report.early = chip();
tick(1);
report.due = chip();
""")
    assert out == {"early": "speaking", "due": "listening"}


def test_a_later_state_replaces_a_listening_state_still_waiting_on_its_lead() -> None:
    out = run_panel("""
onState(listening(4000));
tick(2000);
onState(thinking);
report.replaced = chip();
tick(2000);
report.after = chip();
onState(listening(0));
report.next = chip();
""")
    assert out == {"replaced": "thinking", "after": "thinking", "next": "listening"}


def test_a_release_drops_a_listening_state_still_waiting_on_its_lead() -> None:
    out = run_panel("""
onState(listening(4000));
tick(2000);
release("connection closed");
report.released = chip();
tick(3000);
report.after = chip();
""")
    assert out == {"released": "speaking", "after": "speaking"}


def test_listening_waits_for_a_caption_held_past_its_lead() -> None:
    out = run_panel("""
onCaption(caption("turn-1", "the last clause", 6000));
onState(listening(4000));
tick(4000);
report.lead = chip();
tick(1999);
report.early = chip();
tick(1);
report.shown = chip();
""")
    assert out == {"lead": "speaking", "early": "speaking", "shown": "listening"}


def test_an_interrupted_listening_state_shows_at_once() -> None:
    out = run_panel("""
onCaption(caption("turn-1", "cut off", 3000));
onState(listening(4000));
onState(listening(0, true));
report.at = chip();
onState(thinking);
tick(5000);
report.later = chip();
""")
    assert out == {"at": "listening", "later": "thinking"}


def test_every_state_waits_for_its_lead() -> None:
    out = run_panel("""
onState({ ...thinking, lead_ms: 2000 });
tick(1999);
report.early = chip();
tick(1);
report.due = chip();
onState(speaking(300));
onCaption(caption("turn-1", "A.", 300));
tick(299);
report.before = [chip(), entries()];
tick(1);
report.spoken = [chip(), entries()];
onCaption(caption("turn-1", "B.", 1000));
onState(listening(0));
onCaption(caption("turn-1", "C.", 5000));
report.held = chip();
tick(999);
report.waiting = chip();
tick(1);
report.settled = [chip(), entries()];
onState(speaking(0));
report.behind = chip();
tick(4000);
report.caught = [chip(), entries()];
onState({ ...thinking, lead_ms: 9000 });
onState(listening(700));
report.replaced = [chip(), timers.size];
onCaption(caption("turn-1", "D.", 3000));
onState(listening(4000, true));
report.interrupted = [chip(), timers.size];
tick(9000);
report.after = [chip(), entries()];
onState(speaking(4000));
begin();
report.begun = timers.size;
""")
    assert out["early"] == "speaking" and out["due"] == "thinking"
    assert out["before"] == ["thinking", []]
    assert out["spoken"] == ["speaking", [["turn-1", "A."]]]
    assert out["held"] == "speaking" and out["waiting"] == "speaking"
    assert out["settled"] == ["listening", [["turn-1", "A.", "B."]]]
    assert out["behind"] == "listening"
    assert out["caught"] == ["speaking", [["turn-1", "A.", "B.", "C."]]]
    assert out["replaced"] == ["speaking", 1]
    assert out["interrupted"] == ["listening", 0]
    assert out["after"] == ["listening", [["turn-1", "A.", "B.", "C."]]]
    assert out["begun"] == 0


def test_the_validator_takes_a_state_lead_only_as_a_non_negative_integer() -> None:
    out = run_staged("""
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
const state = (extra) => ({
  type: "state", seq: 1, state: "listening", interrupted: false, ...extra,
});
report({
  got: [
    validate(state({ lead_ms: 0 })),
    validate(state({ lead_ms: 4000 })),
    validate(state({ lead_ms: -1 })),
    validate(state({ lead_ms: 1.5 })),
    validate(state({})),
  ],
  reasons,
});
""")
    assert out == {
        "got": [True, True, False, False, False],
        "reasons": ["bad lead_ms", "bad lead_ms", "unexpected keys for state"],
    }


def test_the_conversation_replaces_the_caption_line() -> None:
    index = INDEX.read_text()
    client = CLIENT.read_text()
    assert side_markup().count('<div class="thread"></div>') == 1
    assert index.count('class="thread"') == 1
    assert 'const thread = side.querySelector(".thread");' in client
    assert 'class="caption"' not in index
    assert ".caption" not in index and ".caption" not in client
    assert ".canvas iframe.landing" in index


def test_the_reduced_motion_block_closes_the_stylesheet() -> None:
    index = INDEX.read_text()
    sheet = re.search(r"<style>(.*?)</style>", index, re.DOTALL)
    assert sheet is not None
    reduced = re.search(
        r"@media \(prefers-reduced-motion: reduce\) \{(.*?)\n  \}", sheet[1], re.DOTALL
    )
    assert reduced is not None
    assert ".canvas iframe { transition: none; }" in reduced[1]
    assert ".canvas iframe.landing { opacity: 1; transform: none; }" in reduced[1]
    for line in (
        ".loading { transition: none; }",
        ".keys-pop, .outline-pop { animation: none; }",
        ".side, .expand { transition: none; }",
        ".app.entering .side { animation: none; }",
    ):
        assert line in reduced[1], line
    assert sheet[1][reduced.end() :].strip() == ""
    for selector in (
        ".canvas iframe {",
        ".canvas iframe.landing {",
        ".loading {",
        ".outline-pop {",
        ".app.entering .side {",
        ".sketchbook {",
    ):
        assert sheet[1].index(selector) < reduced.start(), selector


def test_the_canvas_sits_on_the_stage_with_no_card() -> None:
    canvas = css_rule(".canvas")
    for prop in ("background", "box-shadow", "border-radius", "max-width", "padding"):
        assert prop not in canvas, prop


def test_the_stage_is_one_flat_colour_equal_to_the_theme_stage() -> None:
    colors = json.loads(THEME_PATH.read_text())["colors"]
    for selector in (".stage", ".main"):
        assert "gradient" not in css_rule(selector), selector
    dark = re.search(
        r"@media \(prefers-color-scheme: dark\) \{(.*?)\n  \}", stylesheet(), re.DOTALL
    )
    assert dark is not None
    assert f"--stage: {colors['light']['stage']};" in css_rule(":root")
    assert f"--stage: {colors['dark']['stage']};" in dark[1]
    assert f"--stage: {colors['dark']['stage']};" in css_rule(':root[data-theme="dark"]')


def test_there_is_no_title_bar() -> None:
    index = INDEX.read_text()
    client = CLIENT.read_text()
    assert 'class="bar"' not in index
    selectors = [each.strip() for each in re.findall(r"([^{};]+)\{", stylesheet())]
    assert any(".bars" in selector for selector in selectors)
    assert not [selector for selector in selectors if re.search(r"\.bar(?![\w-])", selector)]
    literals = re.findall(r'"([^"\n]*)"', client)
    assert not [text for text in literals if re.search(r"\.bar(?![\w-])", text)]
    assert "const heading" not in client


REPLACED = (
    "band",
    "--cap",
    "--lead",
    ".said",
    ".strip",
    "markStage",
    "loading-card",
    "canvas-card",
    "placeQuestion",
    "glideQuestion",
    "card-inset",
    "drawer",
    "setSceneLine",
    "loading-outline",
    ".canvas .title",
)
REPLACED_WITH_THEM = (".reply", ".you", "STAGES", "loading-reveal", '"history"', "canvasTitle")
LIGHT = {
    "--page": "#e6e7ea",
    "--ground": "#f4f4f5",
    "--stage": "#f7f7f8",
    "--surface": "#ffffff",
    "--raised": "#ffffff",
    "--ink": "#17181b",
    "--ink-2": "#5f6368",
    "--ink-3": "#9a9ea6",
    "--accent": "#0e7c73",
    "--accent-ink": "#ffffff",
    "--hair": "color-mix(in srgb, var(--ink) 9%, transparent)",
    "--hair-strong": "color-mix(in srgb, var(--ink) 16%, transparent)",
    "--tint": "color-mix(in srgb, var(--ink) 5%, transparent)",
    "--lift": "0 1px 2px rgba(23, 24, 27, 0.04), 0 16px 40px -20px rgba(23, 24, 27, 0.18)",
    "--sans": '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif',
    "--serif": 'Charter, "Iowan Old Style", "Palatino Linotype", Georgia, serif',
    "--mono": "ui-monospace, Menlo, Consolas, monospace",
}
DARK = {
    "--page": "#0d0e11",
    "--ground": "#121316",
    "--stage": "#17181c",
    "--surface": "#1a1b1f",
    "--raised": "#212228",
    "--ink": "#ebeae6",
    "--ink-2": "#a6aab2",
    "--ink-3": "#6e737c",
    "--accent": "#63d3c4",
    "--accent-ink": "#0d1a18",
    "--hair": "color-mix(in srgb, var(--ink) 8%, transparent)",
    "--hair-strong": "color-mix(in srgb, var(--ink) 14%, transparent)",
    "--tint": "color-mix(in srgb, var(--ink) 6%, transparent)",
    "--lift": "inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 16px 40px -20px rgba(0, 0, 0, 0.6)",
}
ACCENT_TINT = "color-mix(in srgb, var(--accent) 12%, transparent)"


def test_what_the_panel_replaces_is_gone() -> None:
    for path in (INDEX, CLIENT):
        text = path.read_text()
        for gone in (*REPLACED, *REPLACED_WITH_THEM):
            assert gone not in text, (path.name, gone)
    handler = keydown_handler(CLIENT.read_text())
    assert '"t"' not in handler
    assert re.findall(r'event\.key === "(\w+)"', handler) == ["Escape", "d", "e", "m", "o"]
    popover = re.search(r'<div [^>]*id="keys"[^>]*>(.*?)</div>', side_markup(), re.DOTALL)
    assert popover is not None
    assert re.findall(r"<li><kbd>(\w)</kbd>([^<]*)</li>", popover[1]) == [
        ("d", "debug"),
        ("e", "export json"),
        ("m", "export markdown"),
        ("o", "panel"),
    ]


def test_the_drawing_is_the_largest_box_in_the_stage() -> None:
    stage = css_rule(".stage")
    assert "--u: min(100cqw / 1600, 100cqh / 900);" in stage
    assert re.search(r"(?<![\w-])padding: 14px;", stage)
    assert "container-type: size;" in stage
    assert "--side-w: clamp(280px, 28.7vw, 364px);" in css_rule(":root")
    assert "grid-template-columns: var(--side-w) minmax(0, 1fr);" in css_rule(".app")
    canvas = css_rule(".canvas")
    assert "flex: 1;" in canvas and "min-height: 0;" in canvas
    frame = css_rule(".canvas iframe")
    assert "width: 100%;" in frame and "height: 100%;" in frame
    index = INDEX.read_text()
    start = index.index('<div class="stage"')
    stage_markup = index[start : index.index("</main>", start)]
    assert re.findall(r'\n      <\w+ class="([^"]*)"', stage_markup) == ["canvas", "loading"]
    assert re.findall(r'\n        <\w+ class="([^"]*)"', canvas_markup()) == [
        "canvas-wait",
        "canvas-wait-line",
        "icon-button expand",
    ]


def theme_blocks() -> list[dict[str, str]]:
    system = re.search(
        r"@media \(prefers-color-scheme: dark\) \{\n"
        r'    :root:not\(\[data-theme="light"\]\) \{(.*?)\n    \}',
        stylesheet(),
        re.DOTALL,
    )
    assert system is not None
    bodies = [css_rule(":root"), system[1], css_rule(':root[data-theme="dark"]')]
    return [dict(re.findall(r"(--[\w-]+): ([^;]+);", body)) for body in bodies]


def test_the_tokens_keep_their_values() -> None:
    light, system, chosen = theme_blocks()
    assert {name: value for name, value in light.items() if name in LIGHT} == LIGHT
    assert system == DARK
    assert chosen == DARK
    assert set(light) == {*LIGHT, "--accent-tint", "--side-w"}
    assert light["--accent-tint"] == ACCENT_TINT
    assert stylesheet().count("--accent-tint:") == 1
    assert "background: var(--accent-tint);" in css_rule(".chip.live")
    assert "max-height: 760px" not in stylesheet()


def test_the_board_alignment_is_css_on_container_units() -> None:
    assert "container-type: size;" in css_rule(".stage")
    for selector in (".expand", ".canvas .highlight"):
        body = css_rule(selector)
        assert "cqw" in body or "cqh" in body, selector
        assert "var(--u)" in body, selector
    assert "width: calc(840 * var(--u));" in css_rule(".canvas-wait .sketchbook")
    client = CLIENT.read_text()
    assert "getBoundingClientRect" not in client.replace(
        function_body(client, "toggleOutline()"), ""
    )
    assert "ResizeObserver" not in client


def test_a_new_frame_lands_with_the_landing_class_until_it_loads() -> None:
    text = VISUALS.read_text()
    frame = re.search(r"function sandboxedFrame\(\) \{(.*?)\n\}", text, re.DOTALL)
    assert frame is not None
    assert 'classList.add("landing")' in frame[1]
    assert re.search(
        r'addEventListener\("load", \(\) => element\.classList\.remove\("landing"\)', frame[1]
    )


def test_every_push_on_the_check_page_carries_a_title() -> None:
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    pushes = re.findall(r'\{ type: "(?:diagram|app)\.push"[^}]*\}', good[1])
    receives = re.findall(r'receive\(\{ type: "(?:diagram|app)\.push"[^}]*\}\)', text)
    assert len(pushes) == 2
    assert len(receives) == 4
    for literal in pushes + receives:
        assert "title:" in literal, literal
    for name in ('"title of 81"', '"app.push missing title"', '"diagram.push missing title"'):
        assert name in hostile[1], name


def test_the_check_page_loads_gsap_in_the_sandbox() -> None:
    text = VISUAL_CHECK.read_text()
    libs = re.search(r"const libsHtml = `(.*?)`;", text, re.DOTALL)
    assert libs is not None
    assert '<script src="/vendor/gsap.min.js"><\\/script>' in libs[1]
    assert 'typeof gsap.timeline === "function"' in libs[1]
    assert 'log("gsap: " + gsap)' in text
    assert 'katex && plotly && gsap ? "libs: ok"' in text


def say_handler(text: str) -> str:
    handler = re.search(
        r'say\.addEventListener\("keydown",\s*\(event\)\s*=>\s*\{(.*?)\n\}\);', text, re.DOTALL
    )
    assert handler is not None
    return handler[1]


def test_the_typed_line_is_sent_as_a_say_and_cleared() -> None:
    client = CLIENT.read_text()
    assert 'getElementById("say")' in client
    handler = say_handler(client)
    assert 'sendJson({ type: "say", text' in handler
    assert '.value = ""' in handler
    assert 'readyState === "open"' in handler
    index = INDEX.read_text()
    assert '<input id="say"' in index
    assert 'placeholder="type instead of speaking"' in index
    assert 'maxlength="4000"' in index


def test_the_typed_line_submits_on_enter_only() -> None:
    handler = say_handler(CLIENT.read_text())
    assert 'event.key === "Enter"' in handler
    assert 'sendJson({ type: "say"' not in handler.split('event.key === "Enter"')[0]
    client = CLIENT.read_text()
    assert client.count('say.addEventListener("keydown"') == 1
    assert client.count("say.addEventListener(") == 2
    assert client.count('type: "say"') == 1


def export_body(text: str) -> str:
    body = re.search(r"function exportSession\(format\) \{(.*?)\nfunction ", text, re.DOTALL)
    assert body is not None
    return body[1]


def keydown_handler(text: str) -> str:
    handler = re.search(
        r'document\.addEventListener\("keydown",\s*\(event\)\s*=>\s*\{(.*?)\n\}\);',
        text,
        re.DOTALL,
    )
    assert handler is not None
    return handler[1]


def test_each_export_key_downloads_one_file() -> None:
    client = CLIENT.read_text()
    body = export_body(client)
    assert body.count("download(") == 2
    json_branch, markdown_branch = body.split("} else {")
    assert 'if (format === "json")' in json_branch
    assert json_branch.count("download(") == 1
    assert '"application/json"' in json_branch
    assert '"text/markdown"' not in json_branch
    assert markdown_branch.count("download(") == 1
    assert '"text/markdown"' in markdown_branch
    assert '"application/json"' not in markdown_branch
    assert client.count(".download =") == 1
    assert "URL.createObjectURL(" in client
    assert "URL.revokeObjectURL(" in client
    handler = keydown_handler(client)
    e_branch = re.search(r'event\.key === "e"(.*?)else if', handler, re.DOTALL)
    m_branch = re.search(r'event\.key === "m"(.*?)$', handler, re.DOTALL)
    assert e_branch is not None and m_branch is not None
    assert 'exportSession("json")' in e_branch[1]
    assert 'exportSession("markdown")' not in e_branch[1]
    assert 'exportSession("markdown")' in m_branch[1]
    assert 'exportSession("json")' not in m_branch[1]
    assert handler.count("exportSession(") == 2
    assert 'const open = channel !== null && channel.readyState === "open";' in handler
    assert 'event.key === "e" && open' in handler
    assert 'event.key === "m" && open' in handler
    begin = re.search(r"function begin\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert begin is not None
    assert "turns.length = 0" in begin[1]


def test_export_never_renders_a_visual() -> None:
    client = CLIENT.read_text()
    span = re.search(
        r"function download\(.*?function exportSession\(format\) \{.*?\n\}", client, re.DOTALL
    )
    assert span is not None
    assert "function markdown()" in span[0]
    assert "srcdoc" not in span[0]
    assert 'createElement("iframe")' not in span[0]
    assert "innerHTML" not in span[0]
    assert "entries()" in export_body(client)
    assert "export function entries()" in VISUALS.read_text()


def test_the_markdown_lists_visuals_by_seq_after_the_turns_not_by_caption_range() -> None:
    client = CLIENT.read_text()
    builder = re.search(r"function markdown\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert builder is not None
    assert "caption" not in builder[1]
    assert "seq" not in builder[1]
    assert builder[1].index("turns") < builder[1].index("## visuals")
    assert builder[1].index("## visuals") < builder[1].index("entries()")
    assert "_visual: ${" in builder[1]


def test_the_frame_answers_before_the_staged_reveal_and_restarts_it_per_render() -> None:
    text = FRAME.read_text()
    render = re.search(r"async function render\(m\) \{(.*?)\n\}", text, re.DOTALL)
    clear = re.search(r"async function clear\(\) \{(.*?)\n\}", text, re.DOTALL)
    stage = re.search(r"function stage\(svg, kind, token\) \{(.*?)\n\}", text, re.DOTALL)
    assert render is not None and clear is not None and stage is not None
    assert "reveal += 1" in render[1] and "reveal += 1" in clear[1]
    assert "postMessage" not in render[1] and "postMessage" not in stage[1]
    assert "setTimeout(" in stage[1] and "token !== reveal" in stage[1]
    assert "source.postMessage({ seq: m.seq, ok }, origin)" in text
    assert "prefers-reduced-motion" in text
    assert "transform" not in text


def test_edge_ends_resolve_under_the_render_id_prefix_mermaid_writes() -> None:
    text = FRAME.read_text()
    functions = re.findall(
        r"^function (?:nodeName|edgeId|edgeEnds)\(.*?\n\}", text, re.MULTILINE | re.DOTALL
    )
    assert len(functions) == 3
    probe = (
        "\n".join(functions)
        + """
const ids = ["flowchart-a-0", "flowchart-b-1", "flowchart-x_1-2", "flowchart-y_2-3"];
const names = new Set(ids.map(nodeName));
process.stdout.write(JSON.stringify({
  a_b: edgeEnds(edgeId("m1-L_a_b_0"), names),
  a_b_10: edgeEnds(edgeId("m12-L_a_b_10"), names),
  underscored: edgeEnds(edgeId("m1-L_x_1_y_2_0"), names),
  bare: edgeEnds(edgeId("L_b_a_0"), names),
  label: edgeId("m1-L_a_b_0"),
}));
"""
    )
    run = subprocess.run(["node", "-e", probe], capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == {
        "a_b": ["a", "b"],
        "a_b_10": ["a", "b"],
        "underscored": ["x_1", "y_2"],
        "bare": ["b", "a"],
        "label": "L_a_b_0",
    }
    flowchart = re.search(r"function flowchartSteps\(svg\) \{(.*?)\n\}", text, re.DOTALL)
    assert flowchart is not None
    assert "edgeEnds(edgeId(path.id), names)" in flowchart[1]
    assert "labels.get(edgeId(path.id))" in flowchart[1]


def test_the_page_runs_scene_data_in_the_runtime_with_no_checking_frame() -> None:
    visuals = VISUALS.read_text()
    assert visuals.startswith(HOST_IMPORT + "\n")
    calls = re.findall(r"mountRuntime\((.*?)\);", visuals)
    assert len(calls) == 1
    assert 'clock: "live"' in calls[0]
    mount = re.search(r"export function mount\(root\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert mount is not None
    assert 'fetch("/motion/theme.json")' in mount[1]
    assert visuals.count("fetch(") == 1
    assert len(re.findall(r'createElement\("iframe"\)', visuals)) == 1
    assert "checking" not in visuals
    assert "scene.ready" not in visuals
    assert 'addEventListener("message"' not in visuals
    for gone in ("blank", "land", "stepScene"):
        assert not re.search(rf"export function {gone}\(", visuals), gone
    index = INDEX.read_text()
    assert "checking" not in index
    assert ".canvas iframe.leaving" in index
    assert "grid-template: minmax(0, 1fr) / minmax(0, 1fr);" in css_rule(".canvas")
    assert "grid-area: 1 / 1;" in css_rule(".canvas iframe")
    for gone in ("lesson.js", "scene_review.html"):
        assert not (CLIENT_ROOT / gone).exists(), gone


def test_lesson_scene_is_registered_and_the_scene_relays_are_gone() -> None:
    client = CLIENT.read_text()
    visuals = VISUALS.read_text()
    assert 'onJson("lesson.scene", receive)' in client
    for kind in ("scene.push", "scene.show", "scene.step", "scene.ready"):
        assert kind not in client, kind
        assert kind not in visuals, kind
    for name in ("ready", "step"):
        assert f'onPayload("{name}"' not in client, name
    assert "postMessage" not in client
    assert "postMessage" not in CUES.read_text()
    assert visuals.count("postMessage(") == 1
    assert 'frame.contentWindow.postMessage(message, "*")' in visuals
    receive = re.search(r"export function receive\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert receive is not None
    assert re.search(
        r'case "lesson\.scene":\s*listeners\.get\("scene"\)\?\.\(payload\);', receive[1]
    )


def test_the_lesson_scene_validator_checks_the_id_version_say_and_data() -> None:
    visuals = VISUALS.read_text()
    validate = re.search(r"export function validate\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert validate is not None
    case = re.search(r'case "lesson\.scene":(.*?)return true;', validate[1], re.DOTALL)
    assert case is not None
    for check in (
        "sceneId(payload.scene_id)",
        "positiveInteger(payload.version)",
        "sayList(payload.say)",
        "plainObject(payload.data)",
        'payload.data.format !== "motion/1"',
        "JSON.stringify(payload.data).length > SCENE_DATA_CAP",
    ):
        assert check in case[1], check
    assert "const SCENE_DATA_CAP = 120000;" in visuals
    assert "const STEP_CAP = 120;" in visuals
    assert "const SAY_MIN = 3;" in visuals and "const STEP_MAX = 5;" in visuals
    for gone in ("SCENE_HTML_CAP", "STEPS_MAX", "ERROR_CAP", "stepList"):
        assert gone not in visuals, gone


def test_the_check_page_probes_the_lesson_scene_rules() -> None:
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    assert '"lesson.scene"' in good[1]
    for name in (
        '"lesson.scene scene_id Bad"',
        '"lesson.scene version 0"',
        '"lesson.scene version 1.5"',
        '"lesson.scene two lines"',
        '"lesson.scene six lines"',
        '"lesson.scene line of 121"',
        '"lesson.scene empty line"',
        '"lesson.scene format motion/2"',
        '"lesson.scene data array"',
        '"lesson.scene data of 120001"',
        '"lesson.scene missing say"',
    ):
        assert name in hostile[1], name
    for gone in (
        "/lesson.js",
        "scene.push",
        "scene.show",
        "scene.step",
        "stepScene",
        "sceneHtml",
        "brokenHtml",
        "checking",
        'onPayload("ready"',
    ):
        assert gone not in text, gone
    assert re.search(r"#log \{[^}]*max-height: 10rem; overflow: auto; \}", text)
    out = run_visuals(
        f"const good = [{good[1]}\n];\nconst hostile = [{hostile[1]}\n];\n"
        "report({ good: good.filter(([, p]) => !validate(p)).map(([n]) => n), "
        "hostile: hostile.filter(([, p]) => validate(p)).map(([n]) => n) });"
    )
    assert out == {"good": [], "hostile": []}


HOST_IMPORT = 'import { mountRuntime } from "./motion/host.mjs";'
VISUALS_HARNESS = """
const fetched = [];
const mounts = [];
const commands = [];
console.warn = () => {};
function fakeElement() {
  return {
    classList: { add() {}, remove() {} },
    contentWindow: { postMessage() {} },
    setAttribute() {},
    addEventListener() {},
    append() {},
    remove() {},
    querySelectorAll: () => [],
  };
}
globalThis.document = { createElement: fakeElement };
globalThis.matchMedia = () => ({ matches: false });
globalThis.fetch = async (url) => {
  fetched.push(url);
  return { json: async () => ({ table: url }) };
};
const runtimes = [];
function mountRuntime(container, { clock, theme, scheme }) {
  const at = mounts.length;
  mounts.push({ clock, theme, scheme });
  const runtime = {
    command: async (name, args) => {
      commands.push([at, name, args]);
      return {};
    },
    scheme: async (name) => {
      commands.push([at, "scheme", name]);
      return null;
    },
    dispose: async () => {
      commands.push([at, "dispose", null]);
    },
  };
  runtimes.push(runtime);
  return runtime;
}
const flush = () => new Promise((resolve) => setImmediate(resolve));
const report = (value) => console.log(JSON.stringify(value));
"""


def from_disk(visuals: str) -> str:
    return visuals.replace('"./motion/board.mjs"', f'"{BOARD.as_uri()}"', 1)


def run_visuals(probe: str) -> object:
    text = VISUALS.read_text()
    assert text.startswith(HOST_IMPORT)
    source = VISUALS_HARNESS + from_disk(text.removeprefix(HOST_IMPORT)) + probe
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


CUE_HARNESS = """
const timers = new Map();
let nextTimer = 0;
const fired = [];
const dropped = [];
const notes = [];
const cues = createCues({
  setTimer: (run, ms) => {
    nextTimer += 1;
    timers.set(nextTimer, { run, ms });
    return nextTimer;
  },
  clearTimer: (id) => timers.delete(id),
  fire: (cue) => fired.push(cue.cue_id),
  drop: (cue, reason) => dropped.push([cue.cue_id, reason]),
});
function elapse(id) {
  const timer = timers.get(id);
  timers.delete(id);
  timer.run();
}
function cue(fields) {
  return {
    type: "lesson.cue", seq: 1, epoch: 1, barrier: 0, chunk_id: 1, scene_id: null,
    revision: 0, lead_ms: 400, audio_ms: 900, ...fields,
  };
}
const OPEN = { kind: "scene", n: 1, scene_id: "ratio" };
"""


def run_cues(probe: str) -> dict[str, object]:
    report = (
        "\nconsole.log(JSON.stringify({ fired, dropped, held: cues.held(), "
        "timers: [...timers.keys()], notes, api: Object.keys(cues).sort() }));"
    )
    source = CUES.read_text() + CUE_HARNESS + probe + report
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_a_cue_goes_to_fire_at_its_lead_and_the_scheduler_sends_nothing() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
cues.hold(cue({ cue_id: 2, chunk_id: 2, lead_ms: 900, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
notes.push([...timers.values()].map((timer) => timer.ms), [...fired]);
elapse(1);
notes.push([...fired]);
elapse(2);
""")
    assert out["notes"] == [[400, 900], [], [1]]
    assert out["fired"] == [1, 2]
    assert out["dropped"] == []
    assert out["held"] == [] and out["timers"] == []
    assert out["api"] == ["attach", "drop", "held", "hold", "sync"]


def test_a_later_timer_fires_the_earlier_held_cue_first() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, lead_ms: 900, tag: OPEN }));
cues.hold(cue({ cue_id: 2, lead_ms: 300, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(2);
""")
    assert out["fired"] == [1, 2]
    assert out["dropped"] == []
    assert out["timers"] == []


def test_a_cue_from_an_earlier_barrier_is_dropped_stale_barrier_and_never_fired() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, barrier: 1, tag: OPEN }));
cues.hold(cue({ cue_id: 2, epoch: 2, tag: OPEN }));
cues.hold(cue({ cue_id: 3, revision: 4, tag: OPEN }));
elapse(3);
""")
    assert out["dropped"] == [[1, "stale_barrier"]]
    assert out["fired"] == [2, 3]
    assert out["held"] == [] and out["timers"] == []


def test_a_sync_drops_every_held_cue_and_adopts_the_barrier() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
elapse(1);
cues.hold(cue({ cue_id: 2, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 3, scene_id: "ratio", revision: 2, tag: { kind: "step", n: 3 } }));
notes.push(cues.sync({ epoch: 2, barrier: 1 }), [...dropped], cues.held());
notes.push(cues.sync({ epoch: 1, barrier: 1 }));
cues.hold(cue({ cue_id: 4, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 5, barrier: 1, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(5);
""")
    assert out["notes"] == [False, [], [2, 3], True]
    assert out["dropped"] == [[2, "barrier"], [3, "barrier"], [4, "stale_barrier"]]
    assert out["fired"] == [1, 5]
    assert out["held"] == [] and out["timers"] == []


def test_a_drop_acks_every_held_cue_and_an_attach_starts_the_page_clean() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
elapse(1);
cues.sync({ epoch: 1, barrier: 1 });
cues.hold(cue({ cue_id: 2, barrier: 1, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 3, barrier: 1, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 3 } }));
cues.drop("barrier");
cues.hold(cue({ cue_id: 4, barrier: 1, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.attach(2);
notes.push(cues.sync({ epoch: 1, barrier: 2 }));
cues.hold(cue({ cue_id: 5, epoch: 2, tag: OPEN }));
elapse(5);
""")
    assert out["dropped"] == [[2, "barrier"], [3, "barrier"], [4, "barrier"]]
    assert out["fired"] == [1, 5]
    assert out["notes"] == [False]
    assert out["held"] == [] and out["timers"] == []


def test_every_lesson_payload_reaches_its_listener_through_all_three_layers() -> None:
    visuals = VISUALS.read_text()
    client = CLIENT.read_text()
    keys = re.search(r"const KEYS = \{(.*?)\n\};", visuals, re.DOTALL)
    validate = re.search(r"export function validate\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    receive = re.search(r"export function receive\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert keys is not None and validate is not None and receive is not None
    assert '"lesson.attach": ["type", "seq", "epoch"]' in keys[1]
    assert (
        '"lesson.cue": ["type", "seq", "epoch", "barrier", "cue_id", "chunk_id", "scene_id", '
        '"revision", "lead_ms", "audio_ms", "tag"]'
    ) in keys[1]
    assert '"lesson.sync": ["type", "seq", "epoch", "barrier"]' in keys[1]
    assert '"lesson.state": ["type", "seq", "scenes", "current", "wait"]' in keys[1]
    for kind, listener in (
        ("lesson.attach", "attach"),
        ("lesson.cue", "cue"),
        ("lesson.sync", "sync"),
        ("lesson.state", "lesson"),
    ):
        assert f'case "{kind}":' in validate[1], kind
        assert re.search(
            rf'case "{re.escape(kind)}":\s*listeners\.get\("{listener}"\)\?\.\(payload\);',
            receive[1],
        ), kind
        assert f'onJson("{kind}", receive)' in client, kind
    cue_case = re.search(r'case "lesson\.cue":(.*?)return true;', validate[1], re.DOTALL)
    assert cue_case is not None
    for check in (
        "cueTag(payload.tag)",
        "nonNegative(payload.barrier)",
        "nonNegative(payload.chunk_id)",
        "nonNegative(payload.lead_ms)",
        "nonNegative(payload.audio_ms)",
    ):
        assert check in cue_case[1], check


def test_the_page_holds_cues_in_the_scheduler_and_every_drop_trigger_acks() -> None:
    client = CLIENT.read_text()
    assert client.startswith(
        "import { entries, mount, onPayload, receive, reset, staged, theme, transitionMs } "
        'from "/visuals.js";\n'
        'import { createCues } from "/cues.js";\n'
        "import {\n  ackFor,\n  checkpointFor,\n  coversPicture,\n  createScenes,\n  cueCommand,\n"
        '  landing,\n} from "/motion/host.mjs";\n'
    )
    drop = re.search(r"function dropHeld\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert drop is not None and 'cues.drop("barrier")' in drop[1]
    for name, call in (
        ("attach", "cues.attach(payload.epoch)"),
        ("cue", "cues.hold(payload)"),
        ("sync", "cues.sync(payload)"),
    ):
        handler = re.search(
            rf'onPayload\("{name}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL
        )
        assert handler is not None and call in handler[1], name
    fire = re.search(r"\n  fire: \(cue\) => \{(.*?)\n  \},", client, re.DOTALL)
    assert fire is not None
    for call in ("cueCommand(cue, scenes)", "runtime.cue(", "ackFor(cue, result, position)"):
        assert call in fire[1], call
    drop_cue = re.search(r"\n  drop: \(cue, reason\) => \{(.*?)\n  \},", client, re.DOTALL)
    assert drop_cue is not None
    assert "ackFor(cue, " in drop_cue[1]
    assert 'outcome: "dropped", reason, position: null, report: null' in drop_cue[1]
    send = re.search(r"function sendLesson\(message\) \{(.*?)\n\}", client, re.DOTALL)
    assert send is not None and 'channel.readyState === "open"' in send[1]
    cues = CUES.read_text()
    for banned in ("document", "window", "setTimeout", "postMessage", "innerHTML", "send"):
        assert banned not in cues, banned
    for gone in ("restore", "revision", "lesson.checkpoint", "lesson.synced", "lesson.ack"):
        assert gone not in cues, gone


def test_every_lesson_message_leaves_on_one_chain_in_the_order_of_its_cause() -> None:
    client = CLIENT.read_text()
    after = re.search(r"function after\(run\) \{(.*?)\n\}", client, re.DOTALL)
    assert after is not None and "chain = chain.then(run)" in after[1]
    fire = re.search(r"\n  fire: \(cue\) => \{(.*?)\n  \},", client, re.DOTALL)
    assert fire is not None
    body = fire[1]
    assert body.index("runtime.cue(") < body.index("after(") < body.index("ackFor(")
    assert body.index("ackFor(") < body.index(
        "if (result.position !== null) moved(result.position)"
    )
    assert re.search(r'if \(result\.outcome === "fired"\) \{\s*lastCue = cue\.cue_id;', body)
    drop = re.search(r"\n  drop: \(cue, reason\) => \{(.*?)\n  \},", client, re.DOTALL)
    assert drop is not None and drop[1].index("after(") < drop[1].index("sendLesson(")
    sync = re.search(r'onPayload\("sync", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert sync is not None
    body = sync[1]
    assert "if (!cues.sync(payload)) return;" in body
    assert body.index('.cue("sync", {}, null)') < body.index("after(")
    assert body.index("after(") < body.index('type: "lesson.synced"')
    assert "last_cue: lastCue" in body
    checkpoint = re.search(
        r"runtime\.onCheckpoint\(\(checkpoint\) =>(.*?)\n  \);", client, re.DOTALL
    )
    assert checkpoint is not None
    body = checkpoint[1]
    assert body.index("after(") < body.index("moved(checkpoint)")
    assert body.index("moved(checkpoint)") < body.index("checkpointFor(epoch, checkpoint)")
    scene = re.search(r'onPayload\("scene", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert scene is not None
    body = scene[1]
    assert body.index("scenes.put(payload)") < body.index("after(")
    assert body.index("after(") < body.index("landing(payload, position)")
    attach = re.search(r'onPayload\("attach", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert attach is not None
    body = attach[1]
    assert body.index("cues.attach(payload.epoch)") < body.index(
        '.cue("attach", { epoch: payload.epoch }, null)'
    )
    for reset in ("epoch = payload.epoch", "moved(UNPLACED)", "lastCue = 0"):
        assert reset in body, reset
    assert body.index("after(") < body.index("moved(UNPLACED)")
    assert "position = UNPLACED" not in body
    assert "const UNPLACED = { scene_id: null, version: 0, step: 0, revision: 0 };" in client
    assert client.count("sendLesson(") == 6
    for gone in ("showPosition", "shownVersion", "apply: (", "version: (", "send: ("):
        assert gone not in client, gone
    assert not re.search(r"\bplace\(", client)


def test_a_new_scene_sets_the_where_line_and_marks_the_lesson_list() -> None:
    client = CLIENT.read_text()
    moved = re.search(r"function moved\(next\) \{(.*?)\n\}", client, re.DOTALL)
    assert moved is not None
    body = moved[1]
    assert "next.scene_id !== position.scene_id" in body
    assert body.index("position = ") < body.index("if (!entered) return;")
    assert body.index("if (!entered) return;") < body.index("showWhere()")
    assert "markCurrent()" in body
    mark = re.search(r"function markCurrent\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert mark is not None and "position.scene_id" in mark[1]


def test_the_stage_mounts_once_and_a_scheme_switch_never_remounts() -> None:
    visuals = VISUALS.read_text()
    assert len(re.findall(r"mountRuntime\(", visuals)) == 1
    theme = re.search(r"export function theme\(name\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert theme is not None and "runtime?.scheme(name)" in theme[1]
    for gone in ("dispose(", "drive(", "shown", '"show"', '"transition"'):
        assert gone not in visuals, gone
    assert not re.search(r"^(const|let) (scenes|at)\b", visuals, re.MULTILINE)
    assert not re.search(r"export function place\(", visuals)
    out = run_visuals("""
mount(fakeElement());
theme("dark");
await flush();
const resolved = await staged;
theme("light");
reset();
report({ fetched, mounts, commands, same: resolved === runtimes[0] });
""")
    assert out == {
        "fetched": ["/motion/theme.json"],
        "mounts": [{"clock": "live", "theme": {"table": "/motion/theme.json"}, "scheme": "dark"}],
        "commands": [[0, "scheme", "light"]],
        "same": True,
    }


STAGE_HARNESS = """
import { STAGE_DOCUMENT } from "HOST_URL";
console.warn = () => {};
globalThis.setTimeout = (run) => run();
const view = { addEventListener() {}, removeEventListener() {} };
globalThis.document = { defaultView: view };
function connected(element) {
  let at = element;
  while (at.parent !== null) at = at.parent;
  return at === document.body;
}
function fakeElement(tag) {
  const sent = [];
  const element = {
    tagName: tag.toUpperCase(),
    ownerDocument: document,
    parent: null,
    children: [],
    listeners: [],
    sent,
    style: {},
    classList: { add() {}, remove() {} },
    setAttribute() {},
    get contentWindow() {
      return connected(element) ? { postMessage: (message) => sent.push(message) } : null;
    },
    addEventListener(type, listener, options) {
      element.listeners.push({ type, listener, once: options?.once === true });
    },
    append(...kids) {
      for (const kid of kids) {
        kid.remove();
        kid.parent = element;
        element.children.push(kid);
      }
    },
    remove() {
      if (element.parent === null) return;
      const siblings = element.parent.children;
      siblings.splice(siblings.indexOf(element), 1);
      element.parent = null;
    },
    querySelectorAll(selector) {
      if (selector !== "iframe") throw new Error("unexpected selector " + selector);
      return element.children.flatMap((kid) => [
        ...(kid.tagName === "IFRAME" ? [kid] : []),
        ...kid.querySelectorAll(selector),
      ]);
    },
  };
  return element;
}
document.createElement = fakeElement;
document.body = fakeElement("body");
globalThis.matchMedia = () => ({ matches: false });
globalThis.fetch = async () => ({ json: async () => ({ roles: ["primary"] }) });
function fire(element, type) {
  const due = element.listeners.filter((each) => each.type === type);
  element.listeners = element.listeners.filter((each) => each.type !== type || !each.once);
  for (const each of due) each.listener({ type });
}
const board = fakeElement("div");
document.body.append(board);
const frames = () => board.querySelectorAll("iframe");
function named(element) {
  if (element.src === "/frame.html") return "diagram";
  return element.srcdoc === STAGE_DOCUMENT ? "stage" : "app";
}
const names = () => frames().map(named);
async function staging() {
  mount(board);
  const runtime = await staged;
  const stage = frames().find((element) => named(element) === "stage");
  fire(stage, "load");
  return { runtime, stage };
}
const appPush = (seq, id, html) => ({ type: "app.push", seq, id, html, title: "t" });
const flush = () => new Promise((resolve) => setImmediate(resolve));
const report = (value) => console.log(JSON.stringify(value));
"""


def run_staged(probe: str) -> object:
    text = VISUALS.read_text()
    assert text.startswith(HOST_IMPORT)
    url = HOST.as_uri()
    harness = STAGE_HARNESS.replace("HOST_URL", url)
    visuals = from_disk(text.replace(HOST_IMPORT, f'import {{ mountRuntime }} from "{url}";', 1))
    run = subprocess.run(
        ["node", "--input-type=module", "-e", harness + visuals + probe],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout)


def test_a_reset_keeps_the_diagram_and_stage_frames() -> None:
    out = run_staged("""
const { stage } = await staging();
receive(appPush(1, "a", "<p>x</p>"));
reset();
report({ frames: names(), same: frames()[1] === stage });
""")
    assert out == {"frames": ["diagram", "stage"], "same": True}


def test_a_diagram_clear_keeps_the_stage_frame() -> None:
    out = run_staged("""
await staging();
receive(appPush(1, "a", "<p>x</p>"));
receive({ type: "diagram.clear", seq: 2 });
report({ frames: names() });
""")
    assert out == {"frames": ["diagram", "stage"]}


def test_a_command_after_a_reset_reaches_the_stage() -> None:
    out = run_staged("""
const { runtime: live, stage } = await staging();
reset();
let error = null;
try {
  live.cue("attach", { epoch: 1 }, null);
} catch (thrown) {
  error = String(thrown);
}
const last = stage.sent.at(-1);
report({ error, type: last.type, op: last.op });
""")
    assert out == {"error": None, "type": "motion.command", "op": "attach"}


def test_a_second_app_push_still_replaces_the_first() -> None:
    out = run_staged("""
await staging();
receive(appPush(1, "a", "<p>x</p>"));
receive(appPush(2, "b", "<p>y</p>"));
const second = frames()[3];
fire(second, "load");
await flush();
report({ frames: names(), second: frames()[2] === second });
""")
    assert out == {"frames": ["diagram", "stage", "app"], "second": True}


def test_a_cue_may_name_scene_24() -> None:
    out = run_staged("""
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
const cue = (n) => ({
  type: "lesson.cue", seq: 1, epoch: 1, barrier: 0, cue_id: 1, chunk_id: 0, scene_id: null,
  revision: 0, lead_ms: 0, audio_ms: 900, tag: { kind: "scene", n, scene_id: "ratio-catch-up" },
});
const rows = (count) => ({
  type: "lesson.state", seq: 1, current: "ratio", wait: null,
  scenes: Array(count).fill({ id: "ratio", title: "The ratio", status: "built" }),
});
report({
  cues: [validate(cue(24)), validate(cue(25))],
  rows: [validate(rows(12)), validate(rows(13))],
  reasons,
});
""")
    assert out == {
        "cues": [True, False],
        "rows": [True, False],
        "reasons": ["bad tag", "bad scenes"],
    }


def test_lesson_state_takes_only_a_known_wait_or_none() -> None:
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("lesson", (payload) => got.push(payload.wait));
const scenes = [{ id: "ratio", title: "The ratio", status: "built" }];
const state = (seq, extra) => ({ type: "lesson.state", seq, scenes, current: "ratio", ...extra });
receive(state(1, { wait: null }));
receive(state(2, { wait: "map" }));
receive(state(3, { wait: "start" }));
receive(state(4, { wait: "picture" }));
receive(state(5, { wait: "planning" }));
receive(state(6, { wait: 1 }));
receive(state(7, {}));
report({ got, reasons });
""")
    assert out == {
        "got": [None, "map", "start", "picture"],
        "reasons": ["bad wait", "bad wait", "unexpected keys for lesson.state"],
    }


def test_lesson_state_refuses_a_failed_scene_row() -> None:
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("lesson", (payload) => got.push(payload.scenes[0].status));
const state = (seq, status) => ({
  type: "lesson.state", seq, scenes: [{ id: "ratio", title: "The ratio", status }],
  current: "ratio", wait: null,
});
receive(state(1, "building"));
receive(state(2, "failed"));
report({ got, reasons });
""")
    assert out == {"got": ["building"], "reasons": ["bad scene row"]}


def test_the_lesson_list_is_written_as_text() -> None:
    index = INDEX.read_text()
    client = CLIENT.read_text()
    lesson = re.search(r'onPayload\("lesson", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert lesson is not None
    assert "item.textContent = scene.title" in lesson[1]
    assert "item.dataset.status = scene.status" in lesson[1]
    assert "position.scene_id" in lesson[1]
    assert "cues.position(" not in client
    sheet = re.search(r"<style>(.*?)</style>", index, re.DOTALL)
    assert sheet is not None
    reduced = re.search(
        r"@media \(prefers-reduced-motion: reduce\) \{(.*?)\n  \}", sheet[1], re.DOTALL
    )
    assert reduced is not None
    assert '.lesson li[data-status="building"]::before { animation: none; }' in reduced[1]


def side_markup() -> str:
    index = INDEX.read_text()
    start = index.index('<aside class="side"')
    return index[start : index.index("</aside>", start)]


def reduced_motion() -> str:
    reduced = re.search(
        r"@media \(prefers-reduced-motion: reduce\) \{(.*?)\n  \}", stylesheet(), re.DOTALL
    )
    assert reduced is not None
    return reduced[1]


def test_the_panel_holds_its_parts_in_order() -> None:
    side = side_markup()
    order = [
        '<div class="wordmark">Learn anything</div>',
        '<button class="keys-button"',
        '<button class="icon-button collapse"',
        '<h2 class="side-subject">',
        '<p class="side-folder"',
        '<button class="where"',
        '<div class="facts"',
        '<div class="thread">',
        '<div class="question-card"',
        '<span class="chip live">',
        '<input id="say"',
    ]
    for each in [*order, 'id="keys"', 'id="outline"']:
        assert side.count(each) == 1, each
    assert [side.index(each) for each in order] == sorted(side.index(each) for each in order)
    index = INDEX.read_text()
    markup = index[index.index("</style>") :]
    for once in ("question-card", 'class="chip live"', 'id="say"', 'class="where"'):
        assert markup.count(once) == 1, once
    card = re.search(
        r'<div class="question-card" role="status" hidden>\s*<p class="question-label"></p>\s*'
        r'<p class="question-setup"></p>\s*<p class="question-text"></p>\s*'
        r"<p class=\"question-hint\">Not met it yet\? Just say 'not yet'\.</p>\s*</div>",
        side,
    )
    assert card is not None
    where = re.search(r'<button class="where"([^>]*)>(.*?)</button>', side, re.DOTALL)
    assert where is not None
    assert re.findall(r'<span class="([\w-]+)"></span>', where[2]) == ["where-place", "where-count"]
    popover = re.search(
        r'<div class="outline-pop" id="outline" hidden>\s*<ol class="lesson"></ol>\s*</div>', side
    )
    assert popover is not None
    assert where.end() < popover.start() < side.index('<div class="facts"')
    collapse = re.search(r'<button class="[^"]*(?<![\w-])collapse(?![\w-])[^"]*"[^>]*>', side)
    assert collapse is not None
    assert 'aria-label="Hide the panel"' in collapse[0]
    assert 'aria-expanded="true"' in collapse[0]
    say = re.search(r'<input id="say"[^>]*>', side)
    assert say is not None
    for attribute in (
        'maxlength="4000"',
        'placeholder="type instead of speaking"',
        'aria-label="Type a line to the tutor"',
        'autocomplete="off"',
    ):
        assert attribute in say[0], attribute
    client = CLIENT.read_text()
    assert 'const liveText = side.querySelector(".chip.live").lastElementChild;' in client
    assert 'const questionCard = side.querySelector(".question-card");' in client
    assert "flex: none;" in css_rule(".side-head")
    assert "flex: none;" in css_rule(".side-foot")
    thread = css_rule(".thread")
    for prop in ("flex: 1 1 0;", "min-height: 0;", "overflow-y: auto;"):
        assert prop in thread, prop
    shown = css_rule(".question-card")
    for prop in ("flex: 0 1 auto;", "min-height: 0;", "max-height: 50%;", "overflow-y: auto;"):
        assert prop in shown, prop
    told = css_rule(".facts")
    for prop in ("flex: 0 1 auto;", "min-height: 0;"):
        assert prop in told, prop
    for gone in (
        'class="history"',
        'class="empty"',
        "<h3>Visuals</h3>",
        'class="session"',
        'class="keys"',
        "lesson-head",
    ):
        assert gone not in side, gone
    selectors = " ".join(re.findall(r"([^{};]+)\{", stylesheet()))
    for gone in ("history", "empty", "session", "keys", "lesson-head"):
        assert not re.search(rf"\.{gone}(?![\w-])", selectors), gone
    for gone in ("historyList", "lessonHead", "sessionLine", "sessionSubject", "sessionFolder"):
        assert gone not in client, gone
    imports = re.search(r'^import \{([^}]*)\} from "/visuals\.js";', client)
    assert imports is not None
    assert "show" not in [name.strip() for name in imports[1].split(",")]


def test_the_panel_shows_every_text_as_text() -> None:
    for path in (CLIENT, PANEL):
        for sink in HTML_SINKS:
            assert not sink.search(path.read_text()), (path.name, sink.pattern)
    index = INDEX.read_text()
    markup = index[index.index('<div class="app">') :]
    assert not re.search(r"\son\w+\s*=", markup)
    assert "javascript:" not in index
    client = CLIENT.read_text()
    writes = re.findall(r"\n\s*(\w+)\.textContent \+?= ", client)
    for part in ("wherePlace", "whereCount", "label", "text", "item", "line", "sideSubject"):
        assert part in writes, part


def test_begin_writes_the_subject_and_the_folder_as_text() -> None:
    client = CLIENT.read_text()
    assert re.search(r'const sideSubject = side\.querySelector\("\.side-subject"\);', client)
    assert re.search(r'const sideFolder = side\.querySelector\("\.side-folder"\);', client)
    begin = re.search(r"function begin\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert begin is not None
    assert "sideSubject.textContent = card.subject;" in begin[1]
    assert "sideFolder.textContent = card.folder;" in begin[1]
    assert 'sideFolder.hidden = card.folder === "";' in begin[1]
    assert "innerHTML" not in begin[1]


def test_the_keys_popover_lists_every_key() -> None:
    side = side_markup()
    popover = re.search(r'(<div [^>]*id="keys"[^>]*>)(.*?)</div>', side, re.DOTALL)
    assert popover is not None
    assert re.search(r"\shidden[\s>]", popover[1])
    rows = re.findall(r"<li><kbd>(\w)</kbd>([^<]*)</li>", popover[2])
    assert rows == [
        ("d", "debug"),
        ("e", "export json"),
        ("m", "export markdown"),
        ("o", "panel"),
    ]
    assert len(re.findall(r"<li>", popover[2])) == len(rows)
    client = CLIENT.read_text()
    assert re.findall(r'event\.key === "(\w)"', keydown_handler(client)) == [key for key, _ in rows]
    button = re.search(r'<button class="keys-button"[^>]*>', side)
    assert button is not None
    assert 'aria-controls="keys"' in button[0]
    assert 'aria-expanded="false"' in button[0]
    toggle = re.search(r"function toggleKeys\(open = keys\.hidden\) \{(.*?)\n\}", client, re.DOTALL)
    assert toggle is not None
    assert "keys.hidden = !open;" in toggle[1]
    assert 'keysButton.setAttribute("aria-expanded", String(open));' in toggle[1]
    assert 'keysButton.addEventListener("click", () => toggleKeys());' in client
    assert "top: calc(100% + 6px);" in css_rule(".keys-pop")


def test_o_folds_the_panel_and_escape_closes_the_popovers() -> None:
    out = run_where("""
const both = () => [
  [!keys.hidden, keysButton.attributes["aria-expanded"]],
  [!outline.hidden, where.attributes["aria-expanded"]],
];
side.hidden = false;
toggleKeys(true);
toggleWhere(true);
report.opened = both();
key("o", "INPUT");
report.typed = { folds, popovers: both() };
key("Escape", "INPUT");
report.escaped = both();
key("o");
report.pressed = folds;
""")
    assert out["opened"] == [[True, "true"], [True, "true"]]
    assert out["typed"] == {"folds": 0, "popovers": out["opened"]}
    assert out["escaped"] == [[False, "false"], [False, "false"]]
    assert out["pressed"] == 1
    handler = keydown_handler(CLIENT.read_text())
    held = "if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;"
    typing = 'if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;'
    assert held in handler and typing in handler
    outline = re.search(
        r'event\.key === "o" && !side\.hidden && app\.dataset\.path !== "direct"\) \{\s*'
        r"toggleOutline\(\);",
        handler,
    )
    escape = re.search(
        r'event\.key === "Escape"\) \{\s*toggleKeys\(false\);\s*toggleWhere\(false\);', handler
    )
    assert outline is not None and escape is not None
    guarded = min(handler.index(f'event.key === "{key}"') for key in ("d", "e", "m", "o"))
    assert handler.index(held) < escape.start() < handler.index(typing) < guarded
    assert handler.count("toggleOutline(") == 1
    assert handler.count("toggleKeys(") == 1
    assert handler.count("toggleWhere(") == 1


OUTLINE_HARNESS = """
const EASE = "cubic-bezier(0.2, 0.7, 0.2, 1)";
const log = [];
const running = new Set();
const classes = new Set(COLLAPSED ? ["collapsed"] : []);
let styled = COLLAPSED;
function animation(target, keyframes, timing) {
  const made = {
    target,
    keyframes,
    timing,
    effect: { getTiming: () => timing },
    finish() {
      log.push(["finish", target.name]);
      running.delete(made);
    },
    cancel() {
      log.push(["cancel", target.name]);
      running.delete(made);
    },
  };
  running.add(made);
  return made;
}
function flush() {
  if (classes.has("collapsed") === styled) return;
  styled = classes.has("collapsed");
  if (REDUCED) return;
  if ([...running].some((each) => each.target === side)) log.push(["interrupted"]);
  animation(side, [], { delay: 0, duration: 460, easing: EASE, fill: "backwards" });
}
function place(name) {
  const x = styled ? 14 : 378;
  const width = styled ? 1242 : 878;
  const u = Math.min(width / 1600, 608 / 900);
  const none = { x: 0, y: 0, width: 0, height: 0 };
  const centred = (wide, y, height) =>
    loading.hidden ? none : { x: x + (width - wide) / 2, y, width: wide, height };
  return {
    stage: { x, y: 14, width, height: 608 },
    cover: { x, y: 14, width, height: 608 },
    hidden: none,
    expand: { x: x + 12, y: 14 + Math.max(4, 304 - 418 * u - 16), width: 32, height: 32 },
    loading: centred(width + 28, 0, 636),
    subject: centred(480, 129, 88),
    book: centred(420, 249, 220),
    line: centred(180, 487, 20),
  }[name];
}
function element(name, tagName) {
  const made = {
    name,
    tagName,
    style: {},
    getBoundingClientRect() {
      flush();
      log.push(["measure", name, styled, [...running].some((each) => each.target === made)]);
      return place(name);
    },
    animate: (keyframes, timing) => animation(made, keyframes, timing),
    getAnimations() {
      flush();
      return [...running].filter((each) => each.target === made);
    },
  };
  return made;
}
const app = {
  dataset: {},
  classList: {
    contains: (name) => classes.has(name),
    add: (...names) => names.forEach((name) => classes.add(name)),
    remove: (...names) => names.forEach((name) => classes.delete(name)),
  },
};
const side = element("side", "ASIDE");
side.inert = COLLAPSED;
side.hidden = false;
const canvas = {
  children: [element("expand", "BUTTON"), element("hidden", "IFRAME"), element("stage", "IFRAME")],
};
const cover = element("cover", "DIV");
const loading = element("loading", "SECTION");
loading.hidden = true;
loading.children = [element("subject", "H1"), element("book", "svg"), element("line", "P")];
const everything = [side, ...canvas.children, loading, ...loading.children];
const keys = { hidden: false };
const keysButton = { setAttribute() {} };
const outline = { hidden: false };
const where = { setAttribute() {} };
const collapseButton = {
  attributes: {},
  setAttribute(name, value) {
    this.attributes[name] = value;
  },
};
const debug = { hidden: true };
let channel = null;
let glides = [];
function exportSession() {}
function press(key) {
  const target = { tagName: "BODY" };
  onKey({ key, repeat: false, metaKey: false, ctrlKey: false, altKey: false, target });
}
"""

OUTLINE_REPORT = """
console.log(JSON.stringify({
  log,
  classes: [...classes],
  inert: side.inert,
  expanded: collapseButton.attributes["aria-expanded"] ?? null,
  keys: keys.hidden,
  outline: outline.hidden,
  running: [...running].map((each) => each.target.name),
  glides: glides.map((each) => ({
    target: each.target.name,
    keyframes: each.keyframes,
    timing: each.timing,
  })),
  styled: everything.filter((each) => Object.keys(each.style).length > 0).map((each) => each.name),
}));
"""

GLIDE = re.compile(r"translate\((-?[\d.e+-]+)px, (-?[\d.e+-]+)px\) scale\(([\d.e+-]+)\)")
EASE = "cubic-bezier(0.2, 0.7, 0.2, 1)"
OPEN_FIT = 878 / 1600
FOLDED_FIT = 608 / 900
COVER_UP = "loading.hidden = false;\n"
COVER_CONTENT = ["subject", "book", "line"]


def run_outline(probe: str, *, collapsed: bool = False, reduced: bool = False) -> dict:
    client = CLIENT.read_text()
    functions = [
        re.search(rf"\nfunction {re.escape(signature)} \{{.*?\n\}}", client, re.DOTALL)
        for signature in (
            "toggleKeys(open = keys.hidden)",
            "toggleWhere(open = outline.hidden)",
            "unfold()",
            "fold()",
            "toggleOutline()",
        )
    ]
    assert all(found is not None for found in functions)
    harness = OUTLINE_HARNESS.replace("COLLAPSED", str(collapsed).lower()).replace(
        "REDUCED", str(reduced).lower()
    )
    keys = f"\nfunction onKey(event) {{{keydown_handler(client)}\n}}\n"
    source = harness + "\n".join(found[0] for found in functions) + keys + probe + OUTLINE_REPORT
    run = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def glide_of(out: dict, target: str) -> tuple[float, float, float]:
    found = [each for each in out["glides"] if each["target"] == target]
    assert len(found) == 1, target
    start, end = found[0]["keyframes"]
    assert end == {"transform": "none"}
    assert start.keys() == {"transform"}
    move = GLIDE.fullmatch(start["transform"])
    assert move is not None, start
    return float(move[1]), float(move[2]), float(move[3])


def test_the_fold_glides_the_drawing_to_the_whole_window() -> None:
    out = run_outline("toggleOutline();")
    assert out["classes"] == ["collapsed"]
    x, y, scale = glide_of(out, "stage")
    assert (x, y) == (182, 0)
    assert abs(scale - OPEN_FIT / FOLDED_FIT) < 1e-9
    assert abs(scale - 0.54875 / 0.67556) < 1e-5
    back = run_outline("toggleOutline();", collapsed=True)
    assert back["classes"] == [] and back["inert"] is False and back["expanded"] == "true"
    assert back["keys"] is False
    x, y, scale = glide_of(back, "stage")
    assert (x, y) == (-182, 0)
    assert abs(scale - FOLDED_FIT / OPEN_FIT) < 1e-9
    x, y, _ = glide_of(back, "expand")
    assert x == -364 and abs(y + 418 * (FOLDED_FIT - OPEN_FIT)) < 1e-9
    for each in (out, back):
        assert [glide["target"] for glide in each["glides"]] == ["expand", "stage"]
        for glide in each["glides"]:
            assert glide["timing"] == {"duration": 460, "easing": EASE}, glide
    reduced = run_outline("toggleOutline();", collapsed=True, reduced=True)
    assert reduced["classes"] == [] and reduced["glides"] == [] and reduced["running"] == []
    hidden = run_outline('side.hidden = true;\npress("o");')
    assert hidden["classes"] == [] and hidden["log"] == [] and hidden["glides"] == []
    pressed = run_outline('press("o");')
    assert pressed["classes"] == ["collapsed"]
    assert [glide["target"] for glide in pressed["glides"]] == ["expand", "stage"]
    body = function_body(CLIENT.read_text(), "toggleOutline()")
    assert "const moving = [...canvas.children].filter((each) => each !== cover);" in body
    assert "if (!loading.hidden) moving.push(...loading.children);" in body
    assert body.count(".children") == 2


def test_the_panel_folds_with_one_stage_resize() -> None:
    client = CLIENT.read_text()
    toggle = re.search(r"function toggleOutline\(\) \{(.*?)\n\}", client, re.DOTALL)
    release = re.search(r"function release\(reason\) \{(.*?)\n\}", client, re.DOTALL)
    assert toggle is not None and release is not None
    assert re.search(
        r'if \(app\.classList\.contains\("collapsed"\)\) unfold\(\);\s*else fold\(\);', toggle[1]
    )
    assert "unfold();" in release[1]
    assert "transitionend" not in client
    assert "requestAnimationFrame" not in client
    assert "folding" not in client and "folding" not in INDEX.read_text()
    for button in ("collapseButton", "expandButton"):
        assert f'{button}.addEventListener("click", toggleOutline);' in client, button
    out = run_outline("toggleOutline();")
    assert out["classes"] == ["collapsed"]
    assert out["inert"] is True and out["expanded"] == "false"
    assert out["keys"] is True and out["outline"] is True
    switched = out["log"].index(["measure", "expand", True, False])
    assert all(entry[2] is False for entry in out["log"][:switched] if entry[0] == "measure")
    assert all(entry[2] is True for entry in out["log"][switched:] if entry[0] == "measure")
    assert sorted(out["running"]) == ["expand", "side", "stage"]
    x, y, scale = glide_of(out, "expand")
    assert x == 364 and abs(y - 418 * (FOLDED_FIT - OPEN_FIT)) < 1e-9
    assert scale == 1
    reduced = run_outline("toggleOutline();", reduced=True)
    assert reduced["classes"] == ["collapsed"] and reduced["inert"] is True
    assert reduced["glides"] == [] and reduced["running"] == []
    sheet = stylesheet()
    transitions = re.findall(r"(?<![\w-])transition(?:-property)?:\s*([^;]*);", sheet)
    assert transitions
    for value in transitions:
        for banned in ("grid-template-columns", "all", "width"):
            assert not re.search(rf"(?<![\w-]){banned}(?![\w-])", value), value
    assert not re.search(r"\b(width|left|gridTemplateColumns)\s*:", client)
    side = css_rule(".side")
    assert re.search(r"(?<![\w-])width: var\(--side-w\);", side)
    assert re.search(r"(?<![\w-])transition: transform 460ms cubic-bezier\(\.2,\.7,\.2,1\);", side)
    assert "position: relative;" in side and "z-index: 1;" in side
    assert "overflow: hidden;" in side
    stage = css_rule(".stage")
    assert "position: relative;" in stage and "isolation: isolate;" in stage
    assert "z-index" not in stage
    assert "transform: translateX(-100%);" in css_rule(".app.collapsed .side")
    assert "grid-template-columns: 0 minmax(0, 1fr);" in css_rule(".app.collapsed")
    shown = css_rule(".app.collapsed .expand")
    assert "visibility: visible;" in shown and "transition-delay: 460ms;" in shown
    assert "top: max(4px, 50cqh - 418 * var(--u) - 16px);" in css_rule(".expand")
    assert ".side, .expand { transition: none; }" in reduced_motion()
    expand = re.search(
        r'<button class="[^"]*(?<![\w-])expand(?![\w-])[^"]*"[^>]*>', canvas_markup()
    )
    assert expand is not None and 'aria-label="Show the panel"' in expand[0]


def test_a_fold_then_an_unfold_mid_glide_leaves_nothing_stuck() -> None:
    out = run_outline(
        """
toggleOutline();
log.push(["again"]);
toggleOutline();
log.push(["landed", [...running].map((each) => each.target.name)]);
for (const each of [...running]) each.finish();
"""
    )
    assert ["interrupted"] not in out["log"]
    again = out["log"].index(["again"])
    second = out["log"][again:]
    measured = next(i for i, entry in enumerate(second) if entry[0] == "measure")
    finished = sorted(entry[1] for entry in second[:measured] if entry[0] == "finish")
    assert finished == ["expand", "side", "stage"]
    assert all(entry[3] is False for entry in second if entry[0] == "measure")
    landed = next(entry for entry in second if entry[0] == "landed")
    assert sorted(landed[1]) == ["expand", "side", "stage"]
    x, y, scale = glide_of(out, "stage")
    assert (x, y) == (-182, 0)
    assert abs(scale - FOLDED_FIT / OPEN_FIT) < 1e-9
    assert out["classes"] == [] and out["inert"] is False and out["expanded"] == "true"
    assert out["running"] == [] and out["styled"] == []


def test_the_fold_glides_the_loading_cover_with_the_stage() -> None:
    out = run_outline(COVER_UP + "toggleOutline();")
    back = run_outline(COVER_UP + "toggleOutline();", collapsed=True)
    for each, x in ((out, 182), (back, -182)):
        assert [glide["target"] for glide in each["glides"]] == ["expand", "stage", *COVER_CONTENT]
        for name in COVER_CONTENT:
            assert glide_of(each, name) == (x, 0, 1), name
        for glide in each["glides"]:
            assert glide["timing"] == {"duration": 460, "easing": EASE}, glide
        assert sorted(each["running"]) == sorted(["expand", "side", "stage", *COVER_CONTENT])
        assert each["styled"] == []
    x, y, scale = glide_of(out, "stage")
    assert (x, y) == (182, 0)
    assert abs(scale - OPEN_FIT / FOLDED_FIT) < 1e-9
    x, y, scale = glide_of(out, "expand")
    assert x == 364 and abs(y - 418 * (FOLDED_FIT - OPEN_FIT)) < 1e-9
    assert scale == 1
    x, y, scale = glide_of(back, "stage")
    assert (x, y) == (-182, 0)
    assert abs(scale - FOLDED_FIT / OPEN_FIT) < 1e-9
    x, y, _ = glide_of(back, "expand")
    assert x == -364 and abs(y + 418 * (FOLDED_FIT - OPEN_FIT)) < 1e-9
    for collapsed in (False, True):
        reduced = run_outline(COVER_UP + "toggleOutline();", collapsed=collapsed, reduced=True)
        assert reduced["classes"] == ([] if collapsed else ["collapsed"])
        assert reduced["glides"] == [] and reduced["running"] == [] and reduced["styled"] == []


def test_a_hidden_loading_cover_stays_out_of_the_fold_glide() -> None:
    cover = {"loading", *COVER_CONTENT}
    for collapsed in (False, True):
        out = run_outline("toggleOutline();", collapsed=collapsed)
        assert [glide["target"] for glide in out["glides"]] == ["expand", "stage"], collapsed
        assert sorted(out["running"]) == ["expand", "side", "stage"]
        assert cover.isdisjoint(entry[1] for entry in out["log"] if len(entry) > 1)
        assert out["styled"] == []


def test_a_fold_then_an_unfold_mid_glide_leaves_the_loading_cover_at_rest() -> None:
    out = run_outline(
        COVER_UP
        + """
toggleOutline();
log.push(["again"]);
toggleOutline();
log.push(["landed", [...running].map((each) => each.target.name)]);
for (const each of [...running]) each.finish();
"""
    )
    gliding = sorted(["expand", "side", "stage", *COVER_CONTENT])
    assert ["interrupted"] not in out["log"]
    again = out["log"].index(["again"])
    second = out["log"][again:]
    measured = next(i for i, entry in enumerate(second) if entry[0] == "measure")
    finished = sorted(entry[1] for entry in second[:measured] if entry[0] == "finish")
    assert finished == gliding
    measures = [entry for entry in second if entry[0] == "measure"]
    assert all(entry[3] is False for entry in measures)
    for name in COVER_CONTENT:
        assert [entry[2] for entry in measures if entry[1] == name] == [True, False], name
    landed = next(entry for entry in second if entry[0] == "landed")
    assert sorted(landed[1]) == gliding
    for name in COVER_CONTENT:
        assert glide_of(out, name) == (-182, 0, 1), name
    x, y, scale = glide_of(out, "stage")
    assert (x, y) == (-182, 0)
    assert abs(scale - FOLDED_FIT / OPEN_FIT) < 1e-9
    assert out["classes"] == [] and out["inert"] is False and out["expanded"] == "true"
    assert out["running"] == [] and out["styled"] == []


def test_a_toggle_mid_slide_finishes_the_running_slide_first() -> None:
    client = CLIENT.read_text()
    toggle = re.search(r"function toggleOutline\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert toggle is not None
    body = toggle[1]
    finish = body.index(
        "for (const running of [...side.getAnimations(), ...glides]) running.finish();"
    )
    measured = body.index("getBoundingClientRect()")
    assert finish < measured < body.index('app.classList.contains("collapsed")')
    assert body.count(".finish()") == 1
    switched = body.index("else fold();")
    listed = body.index("const [slide] = side.getAnimations();")
    assert switched < body.index("glides = [];") < listed
    tail = body[listed:]
    assert re.search(r"if \(slide === undefined\) return;", tail)
    assert "const { duration, easing } = slide.effect.getTiming();" in tail
    assert "{ duration, easing }" in tail[tail.index(".animate(") :]
    assert "prefers-reduced-motion" not in body
    assert ".side, .expand { transition: none; }" in reduced_motion()


def test_the_check_page_probes_the_lesson_payloads() -> None:
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    for name in (
        '"lesson.attach"',
        '"lesson.cue step"',
        '"lesson.cue scene"',
        '"lesson.sync"',
        '"lesson.state"',
        '"lesson.state wait start"',
    ):
        assert name in good[1], name
    assert re.search(r'\["lesson\.state wait start", \{[^\n]*, wait: "start" \}\]', good[1])
    assert re.search(
        r'\["lesson\.state wait planning", \{[^\n]*, wait: "planning" \}\]', hostile[1]
    )
    for name in (
        '"lesson.cue extra key"',
        '"lesson.cue tag kind set"',
        '"lesson.cue step n 6"',
        '"lesson.cue scene n 25"',
        '"lesson.cue scene_id Bad"',
        '"lesson.cue barrier -1"',
        '"lesson.cue epoch 0"',
        '"lesson.cue chunk_id -1"',
        '"lesson.cue audio_ms 1.5"',
        '"lesson.sync barrier 0"',
        '"lesson.state thirteen scenes"',
        '"lesson.state status drawn"',
        '"lesson.state current Bad"',
        '"lesson.state wait planning"',
    ):
        assert name in hostile[1], name


def test_a_caption_for_a_turn_with_no_learner_line_keeps_its_record() -> None:
    client = CLIENT.read_text()
    caption = re.search(r'onPayload\("caption", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert caption is not None
    body = caption[1]
    assert 'turn = { turn_id: payload.turn_id, learner: "", tutor: [] };' in body
    assert body.index("if (turn === undefined) {") < body.index("turn.tutor.push(payload.text);")


def function_body(client: str, signature: str) -> str:
    found = re.search(rf"\nfunction {re.escape(signature)} \{{(.*?)\n\}}", client, re.DOTALL)
    assert found is not None, signature
    return found[1]


def loading_markup() -> str:
    index = INDEX.read_text()
    start = index.index('<section class="loading"')
    return index[start : index.index("</section>", start)]


def keyframes(name: str) -> str:
    found = re.search(rf"\n  @keyframes {name} \{{(.*?)\n  \}}", stylesheet(), re.DOTALL)
    assert found is not None, name
    return found[1]


def test_the_welcome_has_no_sidebar_and_a_flat_ground() -> None:
    index = INDEX.read_text()
    side = re.search(r'<aside class="side"[^>]*>', index)
    assert side is not None and re.search(r"\shidden[\s>]", side[0])
    welcome = index[index.index('<div class="welcome">') : index.index('<div class="card">')]
    assert '<div class="wordmark">Learn anything</div>' in welcome
    assert "gradient" not in css_rule(".welcome")
    assert "position: absolute;" in css_rule(".welcome .wordmark")
    assert "grid-column: 1 / span 2;" in css_rule(".side[hidden] + .main")
    client = CLIENT.read_text()
    assert "side.hidden = false;" in function_body(client, "begin()")
    assert "side.hidden = true;" in function_body(client, "release(reason)")


def test_open_loading_shows_the_loading_screen_at_the_map_wait() -> None:
    index = INDEX.read_text()
    tag = re.search(r'<section class="loading"[^>]*>', index)
    assert tag is not None and re.search(r"\shidden[\s>]", tag[0])
    loading = loading_markup()
    order = [
        '<h1 class="loading-subject">',
        '<svg class="sketchbook"',
        '<p class="stage-line"',
    ]
    assert [loading.index(each) for each in order] == sorted(loading.index(each) for each in order)
    cover = css_rule(".loading")
    for prop in ("inset: 0;", "background: var(--stage);"):
        assert prop in cover, prop
    client = CLIENT.read_text()
    for binding in (
        r'const side = document\.querySelector\("\.side"\);',
        r'const loading = document\.querySelector\("\.loading"\);',
        r'const loadingSubject = loading\.querySelector\("\.loading-subject"\);',
    ):
        assert re.search(binding, client), binding
    assert re.search(r"\nonOpen\(begin\);\nonOpen\(openLoading\);\n", client)
    assert client.count("onOpen(openLoading)") == 1
    body = function_body(client, "openLoading()")
    for line in (
        "loading.hidden = false;",
        'loading.dataset.wait = "map";',
        "loadingSubject.textContent = card.subject;",
    ):
        assert line in body, line
    assert "loading" not in function_body(client, "begin()")


def test_the_loading_cover_covers_the_stage_alone() -> None:
    cover = css_rule(".loading")
    assert "position: fixed" not in cover
    assert "position: absolute;" in cover and "inset: 0;" in cover
    assert "position: relative;" in css_rule(".stage")
    assert "position: fixed" not in stylesheet()
    index = INDEX.read_text()
    start = index.index('<div class="stage"')
    stage = index[start : index.index("</main>", start)]
    assert stage.index('<div class="canvas">') < stage.index('\n      <section class="loading"')
    assert index.count('<section class="loading"') == 1
    loading = loading_markup()
    assert re.findall(r"\n        <(\w+) class=\"([\w-]+)\"", loading) == [
        ("h1", "loading-subject"),
        ("svg", "sketchbook"),
        ("p", "stage-line"),
    ]
    for gone in ("<ol", "<ul", "<li", "question-card"):
        assert gone not in loading, gone
    layers = stage_layers()
    assert layers[".canvas-wait"] < layers[".loading"] < layers[".expand"]
    assert "padding: 72px 32px;" in cover


def test_the_loading_screen_follows_the_wait() -> None:
    client = CLIENT.read_text()
    lesson = re.search(r'onPayload\("lesson", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert lesson is not None
    body = lesson[1]
    listed = """
  lessonList.replaceChildren(
    ...rows.map((scene) => {
      const item = document.createElement("li");
      item.textContent = scene.title;
      item.dataset.id = scene.id;
      item.dataset.status = scene.status;
      if (scene.id === current) item.setAttribute("aria-current", "step");
      return item;
    }),
  );
"""
    assert listed in body
    assert body.endswith(
        "\n  if (!loading.hidden && payload.wait !== null) loading.dataset.wait = payload.wait;"
    )
    assert body.count('document.createElement("li")') == 1
    assert client.count("item.textContent = scene.title") == 1
    assert client.count("loading.dataset.wait =") == 2
    assert "dataset.wait" not in function_body(client, "release(reason)").replace(
        "delete loading.dataset.wait;", ""
    )
    sheet = stylesheet()
    for dot in (
        ".lesson li::before {",
        '.lesson li[data-status="building"]::before {',
        '.lesson li[data-status="done"]::before {',
    ):
        assert dot in sheet, dot
    for gone in ("@keyframes rise", ".rise", ":is(.lesson"):
        assert gone not in sheet, gone
    assert "ResizeObserver" not in client


def test_the_sketchbook_gives_way_before_the_heading_and_the_line() -> None:
    assert "overflow: auto;" in css_rule(".loading")
    book = css_rule(".sketchbook")
    for prop in ("flex: 1 1 0;", "max-height: 220px;", "min-height: 0;"):
        assert prop in book, prop
    assert "max-height: none;" in css_rule(".canvas-wait .sketchbook")
    for fixed in (".loading-subject", ".stage-line"):
        rule = css_rule(fixed)
        for prop in ("flex", "min-height", "max-height", "overflow"):
            assert not re.search(rf"(?<![\w-]){prop}: ", rule), (fixed, prop)


def test_the_stage_line_is_static_markup() -> None:
    line = re.search(r'<p class="stage-line"([^>]*)>(.*?)</p>', loading_markup(), re.DOTALL)
    assert line is not None
    assert 'role="status"' in line[1]
    spans = re.findall(r'<span data-wait="(\w+)">([^<]*)</span>', line[2])
    assert spans == [
        ("map", "Mapping the subject"),
        ("start", "Finding your starting point"),
        ("picture", "Drawing the first picture"),
    ]
    assert line[2].count("<span") == 3
    assert "stage-line" not in CLIENT.read_text()
    assert "visibility: hidden;" in css_rule(".stage-line span")
    for gone in ("planning", "preparing"):
        assert f'[data-wait="{gone}"]' not in stylesheet(), gone
    for wait in ("map", "start", "picture"):
        rule = css_rule(f'.loading[data-wait="{wait}"] .stage-line [data-wait="{wait}"]')
        assert "visibility: visible;" in rule, wait


def test_the_first_fired_or_dropped_cue_ends_the_loading_screen() -> None:
    client = CLIENT.read_text()
    timer = re.search(
        r"const timer = setTimeout\(\(\) => \{(.*?)\n  \}, payload\.lead_ms\);",
        caption_handler(client),
        re.DOTALL,
    )
    assert timer is not None
    assert "endLoading" not in caption_handler(client)
    assert '    if (bargedIn && canvas.dataset.wait === "picture") endWait(0);\n' in timer[1]
    callbacks = re.search(
        r"\n  fire: \(cue\) => \{\n(.*?)\n  drop: \(cue, reason\) => \{\n(.*?)\n  \},\n\}\);",
        client,
        re.DOTALL,
    )
    assert callbacks is not None
    assert callbacks[1].startswith("    endLoading();\n")
    assert callbacks[2].startswith("    endLoading();\n")
    outline = re.search(r'onPayload\("outline", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert outline is not None and outline[1].count("endLoading();") == 1
    assert len(re.findall(r"(?<!function )endLoading\(\)", client)) == 3
    body = function_body(client, "endLoading()")
    assert body.strip().startswith(
        'if (loading.hidden || loading.classList.contains("leaving")) return;'
    )
    leaving = body.index('loading.classList.add("leaving");')
    fades = body.index("const fades = loading.getAnimations();")
    assert leaving < fades
    assert "entering" not in body
    assert 'app.classList.add("entering");' in function_body(client, "begin()")
    close = re.search(r"const close = \(\) => \{(.*?)\n  \};", body, re.DOTALL)
    assert close is not None and "loading.hidden = true;" in close[1]
    tail = body[fades:]
    assert re.search(r"if \(fades\.length === 0\) close\(\);", tail)
    assert "Promise.all(fades.map((fade) => fade.finished)).then(close, close);" in tail
    assert "transitionend" not in client
    assert "transition: opacity 700ms ease;" in css_rule(".loading")
    assert "opacity: 0;" in css_rule(".loading.leaving")
    assert ".loading { transition: none; }" in reduced_motion()
    side = css_rule(".app.entering .side")
    assert "animation: side-in 620ms cubic-bezier(.2,.7,.2,1) 160ms backwards;" in side
    assert "from { transform: translateX(-100%); }" in keyframes("side-in")
    transcript = re.search(
        r'onPayload\("transcript", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL
    )
    assert transcript is not None and "loading" not in transcript[1]


def test_release_closes_the_loading_screen() -> None:
    client = CLIENT.read_text()
    body = function_body(client, "release(reason)")
    for line in (
        "loading.hidden = true;",
        "delete loading.dataset.wait;",
        'loading.classList.remove("leaving");',
        'app.classList.remove("entering");',
        "unfold();",
    ):
        assert line in body, line
    assert 'app.classList.remove("collapsed");' in function_body(client, "unfold()")


def test_the_sketchbook_replaces_the_pen_line() -> None:
    svg = re.search(r'<svg class="sketchbook"([^>]*)>(.*?)</svg>', loading_markup(), re.DOTALL)
    assert svg is not None
    assert 'aria-hidden="true"' in svg[1] and 'viewBox="0 0 420 220"' in svg[1]
    book = re.search(r'<g class="book">(.*?)</g>', svg[2], re.DOTALL)
    assert book is not None
    assert book[1].count('<path pathLength="1"') == 3
    assert book[1].count('<path class="edge" pathLength="1"') == 4
    assert re.findall(r'<g class="(\w+)"></g>', svg[2]) == ["loops", "points"]
    client = CLIENT.read_text()
    index = INDEX.read_text()
    for gone in ('class="pen"', "pen-line", "pen-dot", "pen-halo", "@keyframes pen"):
        assert gone not in index, gone
    assert '".pen' not in client and "pen-" not in client
    assert 'const drawing = sketchbook(loading.querySelector(".sketchbook"));' in client
    assert "requestAnimationFrame" not in client
    assert client.count("setInterval(") == 1
    for stroke in (".sketchbook .ink", ".sketchbook .ink.note", ".sketchbook .ink.title"):
        assert "stroke: var(--ink" in css_rule(stroke), stroke
    rules = re.findall(r"\n  (\.sketchbook[^{]*) \{([^}]*)\}", stylesheet())
    accented = [selector for selector, body in rules if "--accent" in body]
    assert accented == [".sketchbook :is(.dot, .halo, .tip)"]
    book = css_rule(".sketchbook")
    assert "aspect-ratio: 420 / 220;" in book
    assert "transition" not in book and '"preparing"] .sketchbook' not in stylesheet()
    assert "stroke-dashoffset: 0;" in css_rule(".sketchbook.still .ink")
    assert "opacity: 1;" in css_rule(".sketchbook.still .loop")


SKETCH_HARNESS = """
let now = 1000;
let made = 0;
const timers = new Map();
let nextTimer = 1;
function setTimeout(run, ms) {
  timers.set(nextTimer, { at: now + ms, run });
  return nextTimer++;
}
function clearTimeout(id) {
  timers.delete(id);
}
function tick(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at);
    if (due.length === 0) break;
    timers.delete(due[0][0]);
    now = due[0][1].at;
    due[0][1].run();
  }
  now = end;
}
const animations = [];
function classList(owner, start = []) {
  const names = new Set(start);
  return {
    names,
    contains: (name) => names.has(name),
    add(...each) {
      each.forEach((name) => names.add(name));
      owner.styled?.();
    },
    remove(...each) {
      each.forEach((name) => names.delete(name));
      owner.styled?.();
    },
    toggle(name, on) {
      if (on) names.add(name);
      else names.delete(name);
    },
  };
}
function animation(target, keyframes, timing) {
  let settle;
  const anim = {
    target,
    keyframes,
    timing,
    startTime: null,
    cancelled: false,
    finished: new Promise((resolve, reject) => (settle = { resolve, reject })),
    get running() {
      if (this.cancelled) return false;
      return this.startTime === null || now < this.startTime + this.timing.duration;
    },
    cancel() {
      this.cancelled = true;
      settle.reject(new Error("cancelled"));
    },
    finish() {
      this.startTime = now - this.timing.duration;
      settle.resolve();
    },
  };
  anim.finished.catch(() => {});
  animations.push(anim);
  return anim;
}
function element(tag, attrs = {}) {
  const node = {
    tag,
    attrs: { ...attrs },
    children: [],
    parent: null,
    setAttribute(key, value) {
      this.attrs[key] = String(value);
    },
    getAttribute(key) {
      return this.attrs[key] ?? null;
    },
    append(...kids) {
      for (const kid of kids) {
        kid.remove();
        kid.parent = this;
        this.children.push(kid);
      }
    },
    remove() {
      if (this.parent === null) return;
      this.parent.children = this.parent.children.filter((each) => each !== this);
      this.parent = null;
    },
    replaceChildren(...kids) {
      for (const kid of this.children) kid.parent = null;
      this.children = [];
      this.append(...kids);
    },
    getTotalLength: () => 100,
    getPointAtLength: (at) => ({ x: at, y: 50 }),
    animate(keyframes, timing) {
      return animation(this, keyframes, timing);
    },
    getAnimations({ subtree = false } = {}) {
      const inside = (each) => each === this || (subtree && each.parent !== null && inside(each.parent));
      return animations.filter((each) => each.running && inside(each.target));
    },
    all() {
      return [this, ...this.children.flatMap((kid) => kid.all())];
    },
  };
  node.classList = classList(node, (attrs.class ?? "").split(" ").filter(Boolean));
  return node;
}
const document = {
  timeline: {
    get currentTime() {
      return now;
    },
  },
  createElementNS(ns, tag) {
    made += 1;
    return element(tag);
  },
  createElement: (tag) => element(tag),
};
function matchMedia() {
  return { matches: REDUCED };
}
function sketchSvg() {
  const svg = element("svg", { class: "sketchbook" });
  const book = element("g", { class: "book" });
  const bookPaths = Array.from({ length: 7 }, (_, i) =>
    element("path", { pathLength: "1", class: i < 3 ? "" : "edge" }),
  );
  book.append(...bookPaths);
  const loops = element("g", { class: "loops" });
  const points = element("g", { class: "points" });
  svg.append(book, loops, points);
  svg.querySelectorAll = (selector) => (selector === ".book path" ? bookPaths : []);
  svg.querySelector = (selector) => ({ ".loops": loops, ".points": points })[selector] ?? null;
  return { svg, bookPaths, loops, points };
}
const { svg, bookPaths, loops, points } = sketchSvg();
const board = sketchSvg();
const canvas = element("div", { class: "canvas" });
canvas.dataset = {};
const cover = element("div", { class: "canvas-wait" });
cover.append(board.svg);
canvas.append(cover);
canvas.querySelector = (selector) =>
  ({ ".canvas-wait .sketchbook": board.svg, ".canvas-wait": cover })[selector] ?? null;
cover.styled = () => {
  if (REDUCED || !cover.classList.contains("leaving")) return;
  cover.animate([], { duration: 450 });
};
let holding = false;
let leaving = null;
let bargedIn = false;
let pendingState = null;
let stateTimer = null;
const held = new Set();
function applyState() {}
function settle() {}
function showSentence() {}
const loading = element("section", { class: "loading" });
loading.hidden = true;
loading.dataset = {};
loading.append(svg);
loading.querySelector = (selector) => (selector === ".sketchbook" ? svg : null);
loading.styled = () => {
  if (REDUCED || !loading.classList.contains("leaving")) return;
  loading.animate([], { duration: 700 });
};
const app = element("div", { class: "app" });
app.dataset = {};
const outlines = { drop() {} };
const pictures = { drop() {} };
const partsNav = { replaceChildren() {} };
const directNotice = {};
const listeningNotice = {};
const stoppedNotice = {};
const say = {};
const composing = { input() {} };
const loadingSubject = {};
const side = {};
const note = {};
const welcome = {};
const stage = {};
const connectButton = {};
const state = {};
let statsTimer = null;
let mic = null;
let pc = null;
let card = { subject: "Bayes" };
function dropHeld() {}
function unfold() {}
function render() {}
let questionTimer = null;
function showQuestion() {}
function owned() {
  return {
    timers: timers.size,
    running: animations.filter((each) => each.running && svg.all().includes(each.target)).length,
    detached: animations.filter((each) => each.running && !svg.all().includes(each.target)).length,
  };
}
function fade() {
  return animations.find((each) => each.target === loading && each.running);
}
function boardOwned() {
  return {
    wait: canvas.dataset.wait ?? null,
    running: animations.filter((each) => each.running && board.svg.all().includes(each.target))
      .length,
    children: board.loops.children.length + board.points.children.length,
    still: board.svg.classList.contains("still"),
  };
}
function coverFade() {
  return animations.find((each) => each.target === cover && each.running);
}
function coverOwned() {
  return { ...boardOwned(), leaving: cover.classList.contains("leaving"), timers: timers.size };
}
const settled = () => new Promise((resolve) => setImmediate(resolve));
const report = {};
const { ackFor, createScenes, cueCommand } = await import("HOST_URL");
const scenes = createScenes();
let position = { scene_id: "intro", version: 1, step: 1, revision: 0 };
let lastCue = 0;
const staged = Promise.resolve({
  cue: async () => ({ outcome: "fired", position: null, report: null }),
});
function sendLesson() {}
function moved() {}
const transitionMs = () => 1200;
"""


def run_sketch(probe: str, *, reduced: bool = False) -> dict:
    client = CLIENT.read_text()
    functions = [
        re.search(rf"\nfunction {name}\([^)]*\) \{{.*?\n\}}", client, re.DOTALL)
        for name in (
            "sketchbook",
            "openLoading",
            "endLoading",
            "openWait",
            "endWait",
            "closeWait",
            "release",
            "after",
        )
    ]
    bindings = [
        re.search(rf"\n(?:const|let) {name} = [^\n]*;\n", client)
        for name in ("drawing", "waiting", "chain")
    ]
    fire = re.search(r"\n  fire: \(cue\) => \{(.*?)\n  \},\n  drop:", client, re.DOTALL)
    drop = re.search(r"\n  drop: \(cue, reason\) => \{(.*?)\n  \},\n\}\);", client, re.DOTALL)
    state = re.search(r'onPayload\("state", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    shown = re.search(
        r"const timer = setTimeout\(\(\) => \{(.*?)\n  \}, payload\.lead_ms\);",
        caption_handler(client),
        re.DOTALL,
    )
    assert all(found is not None for found in [*functions, *bindings, fire, drop, state, shown])
    handlers = (
        f"\nfunction fire(cue) {{{fire[1]}\n}}\n"
        f"function drop(cue, reason) {{{drop[1]}\n}}\n"
        f"function onState(payload) {{{state[1]}\n}}\n"
        f"function showCaption(text) {{\nconst payload = {{ text }};\nconst timer = null;"
        f"{shown[1]}\n}}\n"
    )
    harness = SKETCH_HARNESS.replace("REDUCED", str(reduced).lower()).replace(
        "HOST_URL", HOST.as_uri()
    )
    body = harness + "".join(found[0] for found in [*functions, *bindings]) + handlers + probe
    source = f"(async () => {{\n{body}\nconsole.log(JSON.stringify(report));\n}})();"
    run = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_the_sketchbook_draws_while_the_loading_screen_shows() -> None:
    out = run_sketch(
        """
report.before = owned();
openLoading();
report.opened = owned();
report.book = bookPaths.map((path) => path.getAnimations().length);
tick(4000);
report.early = owned();
report.groups = [];
for (let i = 0; i < 12; i++) {
  tick(10000);
  report.groups.push(loops.children.length);
}
report.later = owned();
report.made = made;
report.still = svg.classList.contains("still");
"""
    )
    assert out["before"] == {"timers": 0, "running": 0, "detached": 0}
    assert out["opened"]["timers"] == 1 and out["opened"]["running"] > 0
    assert all(count == 1 for count in out["book"])
    assert out["early"]["timers"] == 1 and out["early"]["running"] > 0
    assert out["later"]["timers"] == 1 and out["later"]["running"] > 0
    assert out["later"]["detached"] == 0
    assert max(out["groups"]) <= 3
    assert out["still"] is False


def test_the_dissolve_stops_the_sketchbook_and_waits_only_on_the_fade() -> None:
    out = run_sketch(
        """
openLoading();
tick(20000);
endLoading();
report.fading = { hidden: loading.hidden, owned: owned(), fade: fade() !== undefined };
await Promise.resolve();
report.waiting = loading.hidden;
fade().finish();
await new Promise((resolve) => process.nextTick(resolve));
report.closed = { hidden: loading.hidden, owned: owned(), all: animations.filter((each) => each.running).length };
const before = made;
tick(60000);
report.quiet = { made: made - before, owned: owned(), children: loops.children.length + points.children.length };
"""
    )
    fading = out["fading"]
    assert fading["hidden"] is False and fading["fade"] is True
    assert fading["owned"]["running"] > 0 and fading["owned"]["timers"] == 1
    assert out["waiting"] is False
    assert out["closed"]["hidden"] is True
    assert out["closed"]["owned"] == {"timers": 0, "running": 0, "detached": 0}
    assert out["closed"]["all"] == 0
    assert out["quiet"] == {
        "made": 0,
        "owned": {"timers": 0, "running": 0, "detached": 0},
        "children": 0,
    }


def test_captions_leave_the_loading_screen_up_until_a_cue_lands() -> None:
    probe = """
const cue = { cue_id: 1, epoch: 1, barrier: 0, scene_id: "intro", revision: 0, audio_ms: 0,
  tag: { kind: "scene", scene_id: "next" } };
openLoading();
showCaption("the hold line");
showCaption("the greeting");
await settled();
report.captioned = { hidden: loading.hidden, leaving: loading.classList.contains("leaving") };
LAND;
await settled();
report.landed = { leaving: loading.classList.contains("leaving"), fade: fade() !== undefined };
"""
    for land in ("fire(cue)", 'drop(cue, "stale")'):
        out = run_sketch(probe.replace("LAND", land))
        assert out["captioned"] == {"hidden": False, "leaving": False}, land
        assert out["landed"] == {"leaving": True, "fade": True}, land


def test_release_stops_the_sketchbook() -> None:
    out = run_sketch(
        """
openLoading();
tick(9000);
release("connection failed");
report.released = { hidden: loading.hidden, owned: owned() };
const before = made;
tick(60000);
report.made = made - before;
"""
    )
    assert out["released"] == {
        "hidden": True,
        "owned": {"timers": 0, "running": 0, "detached": 0},
    }
    assert out["made"] == 0


def test_a_second_loading_screen_starts_the_sketchbook_fresh() -> None:
    out = run_sketch(
        """
openLoading();
tick(30000);
endLoading();
fade().finish();
await new Promise((resolve) => process.nextTick(resolve));
tick(5000);
const reopened = now;
const before = animations.length;
openLoading();
const fresh = animations.slice(before);
report.owned = owned();
report.book = bookPaths.map((path) =>
  path.getAnimations().map((each) => each.startTime >= reopened),
);
report.starts = Math.min(...fresh.map((each) => each.startTime));
report.reopened = reopened;
report.stale = animations.slice(0, before).filter((each) => each.running).length;
"""
    )
    assert out["owned"]["timers"] == 1 and out["owned"]["running"] > 0
    assert out["book"] == [[True]] * 7
    assert out["starts"] >= out["reopened"]
    assert out["stale"] == 0


def test_reduced_motion_shows_one_finished_spread_and_starts_nothing() -> None:
    out = run_sketch(
        """
openLoading();
report.opened = owned();
report.animations = animations.length;
report.still = svg.classList.contains("still");
report.loops = loops.children.map((group) => group.all().filter((each) => each.tag === "path").length);
report.points = points.all().filter((each) => each.tag === "path").length;
endLoading();
report.hidden = loading.hidden;
report.closed = owned();
""",
        reduced=True,
    )
    assert out["opened"] == {"timers": 0, "running": 0, "detached": 0}
    assert out["animations"] == 0
    assert out["still"] is True
    assert len(out["loops"]) == 1 and out["loops"][0] > 8
    assert out["points"] == 0
    assert out["hidden"] is True
    assert out["closed"] == {"timers": 0, "running": 0, "detached": 0}


def canvas_markup() -> str:
    index = INDEX.read_text()
    return index[index.index('<div class="canvas">') : index.index('<section class="loading"')]


def lesson_handler(client: str) -> str:
    found = re.search(r'onPayload\("lesson", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert found is not None
    return found[1]


def test_the_canvas_sketchbook_covers_the_board_with_a_live_label() -> None:
    canvas = canvas_markup()
    wait = re.search(
        r'<div class="canvas-wait">\s*<svg class="sketchbook"([^>]*)>(.*?)</svg>\s*</div>',
        canvas,
        re.DOTALL,
    )
    assert wait is not None
    assert 'aria-hidden="true"' in wait[1] and 'viewBox="0 0 420 220"' in wait[1]
    book = re.search(r'<svg class="sketchbook"[^>]*>(.*?)</svg>', loading_markup(), re.DOTALL)
    assert book is not None
    assert re.sub(r"\s+", " ", wait[2]).strip() == re.sub(r"\s+", " ", book[1]).strip()
    label = re.search(r'<p class="canvas-wait-line" role="status"><span>([^<]*)</span></p>', canvas)
    assert label is not None and label[1] == "Drawing the next scene"
    cover = css_rule(".canvas-wait")
    for prop in (
        "position: absolute;",
        "inset: 0;",
        "z-index: 2;",
        "display: none;",
        "background: var(--stage);",
    ):
        assert prop in cover, prop
    assert "display: grid;" in css_rule('.canvas[data-wait="picture"] .canvas-wait')
    assert "clip-path: inset(50%);" in css_rule(".canvas-wait-line")
    assert "visibility: hidden;" in css_rule(".canvas-wait-line span")
    shown = css_rule('.canvas[data-wait="picture"] .canvas-wait-line span')
    assert "visibility: visible;" in shown
    client = CLIENT.read_text()
    assert 'const waiting = sketchbook(canvas.querySelector(".canvas-wait .sketchbook"));' in client
    assert "canvas-wait-line" not in client


def test_a_picture_wait_opens_the_canvas_sketchbook() -> None:
    client = CLIENT.read_text()
    handler = lesson_handler(client)
    assert 'holding = payload.wait === "picture";' in handler
    opens = "if (holding && loading.hidden) openWait();"
    assert opens in handler
    assert len(re.findall(r"(?<!function )openWait\(\)", client)) == 1
    body = function_body(client, "openWait()")
    assert 'canvas.dataset.wait = "picture";' in body
    assert 'waiting.start(matchMedia("(prefers-reduced-motion: reduce)").matches);' in body
    out = run_sketch(
        """
report.before = boardOwned();
openWait();
report.opened = boardOwned();
tick(20000);
report.later = boardOwned();
report.loader = owned().running;
report.timers = timers.size;
"""
    )
    assert out["before"] == {"wait": None, "running": 0, "children": 0, "still": False}
    assert out["opened"]["wait"] == "picture" and out["opened"]["running"] > 0
    assert out["later"]["wait"] == "picture" and out["later"]["running"] > 0
    assert out["later"]["still"] is False
    assert out["loader"] == 0 and out["timers"] == 1
    still = run_sketch(
        "openWait();\nreport.opened = boardOwned();\nreport.timers = timers.size;", reduced=True
    )
    assert still["opened"]["wait"] == "picture" and still["opened"]["still"] is True
    assert still["opened"]["running"] == 0 and still["opened"]["children"] > 0
    assert still["timers"] == 0


def test_the_canvas_sketchbook_leaves_at_the_next_cue_or_caption() -> None:
    client = CLIENT.read_text()
    fired = re.search(r'if \(result\.outcome === "fired"\) \{(.*?)\n      \}', client, re.DOTALL)
    assert fired is not None
    assert "lastCue = cue.cue_id;" in fired[1] and "endWait(" in fired[1]
    timer = re.search(
        r"const timer = setTimeout\(\(\) => \{(.*?)\n  \}, payload\.lead_ms\);",
        caption_handler(client),
        re.DOTALL,
    )
    assert timer is not None
    assert 'if (bargedIn && canvas.dataset.wait === "picture") endWait(0);' in timer[1]
    assert len(re.findall(r"(?<!function )endWait\(", client)) == 3
    body = function_body(client, "endWait(settle_ms)")
    assert "if (holding || canvas.dataset.wait === undefined || leaving !== null) return;" in body
    out = run_sketch(
        """
holding = true;
openWait();
tick(5000);
endWait(0);
report.held = boardOwned();
holding = false;
tick(5000);
report.cleared = boardOwned();
endWait(0);
tick(0);
coverFade().finish();
await settled();
report.closed = boardOwned();
report.timers = timers.size;
const before = made;
tick(60000);
report.made = made - before;
"""
    )
    assert out["held"]["wait"] == "picture" and out["held"]["running"] > 0
    assert out["cleared"]["wait"] == "picture" and out["cleared"]["running"] > 0
    assert out["closed"] == {"wait": None, "running": 0, "children": 0, "still": False}
    assert out["timers"] == 0 and out["made"] == 0


def test_release_closes_the_canvas_sketchbook() -> None:
    body = function_body(CLIENT.read_text(), "release(reason)")
    assert body.index("holding = false;") < body.index("closeWait();")
    out = run_sketch(
        """
holding = true;
openWait();
tick(9000);
holding = false;
endWait(1200);
release("connection failed");
report.released = boardOwned();
report.holding = holding;
report.timers = timers.size;
"""
    )
    assert out["released"] == {"wait": None, "running": 0, "children": 0, "still": False}
    assert out["holding"] is False and out["timers"] == 0


def test_no_failed_status_rule_remains() -> None:
    assert 'data-status="failed"' not in INDEX.read_text()
    statuses = re.search(r"\nconst STATUSES = new Set\((\[[^\]]*\])\);", VISUALS.read_text())
    assert statuses is not None
    assert json.loads(statuses[1]) == ["planned", "building", "built", "done"]


def test_the_fold_glide_leaves_the_canvas_cover_out() -> None:
    probe = "canvas.children.unshift(cover);\ntoggleOutline();"
    for collapsed in (False, True):
        out = run_outline(probe, collapsed=collapsed)
        assert [each["target"] for each in out["glides"]] == ["expand", "stage"], collapsed
        assert "cover" not in out["running"] and "cover" not in out["styled"]
    assert 'const cover = canvas.querySelector(".canvas-wait");' in CLIENT.read_text()


def stage_layers() -> dict[str, int]:
    layers = {}
    rules = re.findall(
        r"\n  ([^\n{}]*\.(?:canvas|loading|expand)[^\n{}]*) \{([^}]*)\}", stylesheet()
    )
    for selector, body in rules:
        found = re.search(r"(?<![\w-])z-index: (\d+);", body)
        if found is not None:
            layers[selector] = int(found[1])
    return layers


def test_the_canvas_cover_paints_above_the_highlight_and_below_the_expand_button() -> None:
    layers = stage_layers()
    cover = layers.pop(".canvas-wait")
    assert layers.pop(".canvas .highlight") < cover
    assert cover < layers.pop(".loading") < layers.pop(".expand")
    assert layers == {}
    assert "z-index" not in css_rule(".canvas iframe")
    assert "isolation" not in css_rule(".canvas")
    assert "isolation: isolate;" in css_rule(".stage")


def test_the_cover_stays_until_the_old_scene_has_faded() -> None:
    client = CLIENT.read_text()
    fired = re.search(r'if \(result\.outcome === "fired"\) \{(.*?)\n      \}', client, re.DOTALL)
    assert fired is not None
    assert 'if (op === "transition") endWait(transitionMs());' in fired[1]
    assert 'if (bargedIn && canvas.dataset.wait === "picture") endWait(0);' in caption_handler(
        client
    )
    visuals = run_staged("""
globalThis.fetch = async () => ({ json: async () => ({ durations: { change: 1.2 } }) });
await staging();
report({ ms: transitionMs() });
""")
    assert visuals == {"ms": 1200}
    assert "transition: opacity 450ms" in css_rule(".canvas-wait")
    assert "opacity: 0;" in css_rule(".canvas-wait.leaving")
    assert ".canvas-wait { transition: none; }" in reduced_motion()
    out = run_sketch(
        """
holding = true;
openWait();
holding = false;
endWait(1200);
endWait(0);
tick(1199);
report.covering = coverOwned();
tick(1);
report.leaving = { ...coverOwned(), fading: coverFade() !== undefined };
await settled();
report.still = coverOwned();
coverFade().finish();
await settled();
report.closed = coverOwned();
openWait();
endWait(1200);
tick(1200);
const stale = coverFade();
holding = true;
openWait();
report.reopened = coverOwned();
stale.finish();
await settled();
report.kept = coverOwned();
"""
    )
    assert out["covering"]["wait"] == "picture" and out["covering"]["leaving"] is False
    assert out["covering"]["running"] > 0
    assert out["leaving"]["wait"] == "picture" and out["leaving"]["leaving"] is True
    assert out["leaving"]["fading"] is True
    assert out["still"]["wait"] == "picture"
    assert out["closed"] == {
        "wait": None,
        "running": 0,
        "children": 0,
        "still": False,
        "leaving": False,
        "timers": 0,
    }
    assert out["reopened"]["wait"] == "picture" and out["reopened"]["leaving"] is False
    assert out["kept"]["wait"] == "picture" and out["kept"]["running"] > 0
    reduced = run_sketch(
        """
openWait();
endWait(1200);
tick(1199);
report.covering = coverOwned();
tick(1);
report.closed = { ...coverOwned(), fading: coverFade() !== undefined };
""",
        reduced=True,
    )
    assert reduced["covering"]["wait"] == "picture"
    assert reduced["closed"]["wait"] is None and reduced["closed"]["fading"] is False
    assert reduced["closed"]["timers"] == 0


def test_a_fired_step_cue_leaves_the_cover_up() -> None:
    out = run_sketch(
        """
const cue = (cue_id, tag) => ({ cue_id, epoch: 1, scene_id: "intro", revision: 0, audio_ms: 0, tag });
holding = true;
openWait();
holding = false;
fire(cue(7, { kind: "step", n: 2 }));
await settled();
report.stepped = { ...coverOwned(), cue: lastCue };
tick(5000);
await settled();
report.later = coverOwned();
fire(cue(8, { kind: "scene", scene_id: "next" }));
await settled();
tick(1199);
report.settling = { ...coverOwned(), cue: lastCue };
tick(1);
report.leaving = { ...coverOwned(), fading: coverFade() !== undefined };
coverFade().finish();
await settled();
report.closed = coverOwned();
"""
    )
    assert out["stepped"]["cue"] == 7 and out["stepped"]["wait"] == "picture"
    assert out["stepped"]["leaving"] is False and out["stepped"]["timers"] == 1
    assert out["later"]["wait"] == "picture" and out["later"]["leaving"] is False
    assert out["later"]["running"] > 0
    assert out["settling"]["cue"] == 8 and out["settling"]["wait"] == "picture"
    assert out["settling"]["leaving"] is False
    assert out["leaving"]["leaving"] is True and out["leaving"]["fading"] is True
    assert out["closed"]["wait"] is None and out["closed"]["timers"] == 0


def test_a_caption_beside_the_scene_cue_leaves_the_cover_to_the_transition() -> None:
    out = run_sketch(
        """
holding = true;
openWait();
holding = false;
showCaption("the held scene opens");
tick(0);
await settled();
report.captioned = coverOwned();
endWait(1200);
tick(1199);
report.settling = coverOwned();
tick(1);
report.leaving = { ...coverOwned(), fading: coverFade() !== undefined };
coverFade().finish();
await settled();
report.closed = coverOwned();
"""
    )
    assert out["captioned"]["wait"] == "picture" and out["captioned"]["leaving"] is False
    assert out["captioned"]["running"] > 0
    assert out["settling"]["wait"] == "picture" and out["settling"]["leaving"] is False
    assert out["leaving"]["leaving"] is True and out["leaving"]["fading"] is True
    assert out["closed"]["wait"] is None and out["closed"]["timers"] == 0


def test_after_an_interruption_the_next_caption_closes_the_cover() -> None:
    out = run_sketch(
        """
holding = true;
openWait();
onState({ state: "listening", interrupted: true });
holding = false;
showCaption("the reply to the learner");
tick(0);
report.fading = coverFade() !== undefined;
coverFade().finish();
await settled();
report.closed = coverOwned();
holding = true;
openWait();
holding = false;
showCaption("the next held scene opens");
tick(0);
await settled();
report.reopened = coverOwned();
"""
    )
    assert out["fading"] is True
    assert out["closed"]["wait"] is None and out["closed"]["timers"] == 0
    assert out["reopened"]["wait"] == "picture" and out["reopened"]["leaving"] is False


def test_the_validator_takes_the_card_and_the_stage() -> None:
    keys = re.search(r"const KEYS = \{(.*?)\n\};", VISUALS.read_text(), re.DOTALL)
    assert keys is not None
    assert (
        '"question.card": ["type", "seq", "label", "setup", "text", "hint", "turn_id", "lead_ms"]'
        in keys[1]
    )
    assert '"opening.stage": ["type", "seq", "stage", "filled"]' in keys[1]
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    for name in ('"question.card open"', '"question.card close"', '"opening.stage check"'):
        assert name in good[1], name
    for name in (
        '"question.card text number"',
        '"question.card extra key"',
        '"question.card lead negative"',
        '"question.card setup of 301"',
        '"opening.stage filled 6"',
        '"opening.stage stage probing"',
    ):
        assert name in hostile[1], name
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("question", (payload) => {
  got.push([payload.label, payload.setup, payload.text, payload.turn_id]);
});
onPayload("stage", (payload) => got.push([payload.stage, payload.filled]));
const card = (seq, extra) => ({
  type: "question.card", seq, label: "Question 2", setup: "Suppose it is one in two.", text: "Why?",
  hint: true, turn_id: "turn-4", lead_ms: 1800, ...extra,
});
const stage = (seq, extra) => ({ type: "opening.stage", seq, stage: "check", filled: 2, ...extra });
receive(card(1, {}));
receive(card(2, { label: "", setup: "", text: null, hint: false, turn_id: "", lead_ms: 0 }));
receive(card(3, {
  label: "x".repeat(40), setup: "s".repeat(300), text: "y".repeat(300), turn_id: "t".repeat(32),
}));
receive(stage(4, {}));
receive(stage(5, { stage: null, filled: 0 }));
receive(stage(6, { stage: "picture", filled: 5 }));
receive(card(7, { label: "x".repeat(41) }));
receive(card(8, { setup: "s".repeat(301) }));
receive(card(9, { setup: 7 }));
receive(card(10, { text: "" }));
receive(card(11, { text: "y".repeat(301) }));
receive(card(12, { text: 7 }));
receive(card(13, { hint: "yes" }));
receive(card(14, { turn_id: "t".repeat(33) }));
receive(card(15, { lead_ms: -1 }));
receive(card(16, { lead_ms: 1.5 }));
receive(card(17, { extra: true }));
receive({
  type: "question.card", seq: 18, label: "Question 2", text: "Why?", hint: true, lead_ms: 1800,
});
receive(stage(19, { filled: 6 }));
receive(stage(20, { filled: 1.5 }));
receive(stage(21, { stage: "probing" }));
receive({ type: "opening.stage", seq: 22, stage: "check" });
report({ got, reasons });
""")
    assert out == {
        "got": [
            ["Question 2", "Suppose it is one in two.", "Why?", "turn-4"],
            ["", "", None, ""],
            ["x" * 40, "s" * 300, "y" * 300, "t" * 32],
            ["check", 2],
            [None, 0],
            ["picture", 5],
        ],
        "reasons": [
            "bad label",
            "bad setup",
            "bad setup",
            "bad text",
            "bad text",
            "bad text",
            "bad hint",
            "bad turn_id",
            "bad lead_ms",
            "bad lead_ms",
            "unexpected keys for question.card",
            "unexpected keys for question.card",
            "bad filled",
            "bad filled",
            "bad stage",
            "unexpected keys for opening.stage",
        ],
    }


def test_the_story_stage_crosses_the_channel() -> None:
    good = re.search(r"const good = \[(.*?)\n\];", VISUAL_CHECK.read_text(), re.DOTALL)
    assert good is not None
    assert '"opening.stage story"' in good[1]
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("stage", (payload) => got.push([payload.stage, payload.filled]));
receive({ type: "opening.stage", seq: 1, stage: "story", filled: 0 });
receive({ type: "opening.stage", seq: 2, stage: "stories", filled: 0 });
report({ got, reasons });
""")
    assert out == {"got": [["story", 0]], "reasons": ["bad stage"]}


def test_the_validator_takes_the_facts() -> None:
    keys = re.search(r"const KEYS = \{(.*?)\n\};", VISUALS.read_text(), re.DOTALL)
    assert keys is not None
    assert '"example.facts": ["type", "seq", "facts", "lead_ms"]' in keys[1]
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    for name in ('["example.facts", {', '["example.facts empty", {'):
        assert name in good[1], name
    assert '["example.facts 31 facts", {' in hostile[1]
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("facts", (payload) => got.push(payload));
const facts = (seq, extra) => ({
  type: "example.facts", seq, facts: ["Riverside Clinic", "past year"], lead_ms: 2400, ...extra,
});
receive(facts(1, {}));
receive(facts(2, { facts: [], lead_ms: 0 }));
receive(facts(3, { facts: Array(30).fill("x".repeat(60)) }));
receive(facts(4, { facts: Array(31).fill("x") }));
receive(facts(5, { facts: ["x".repeat(61)] }));
receive(facts(6, { facts: [""] }));
receive(facts(7, { facts: ["past year", 7] }));
receive(facts(8, { facts: "Riverside Clinic" }));
receive(facts(9, { facts: [""], lead_ms: -1 }));
receive(facts(10, { lead_ms: -1 }));
receive(facts(11, { lead_ms: 1.5 }));
receive(facts(12, { extra: true }));
report({ got, reasons });
""")
    assert out == {
        "got": [
            {
                "type": "example.facts",
                "seq": 1,
                "facts": ["Riverside Clinic", "past year"],
                "lead_ms": 2400,
            },
            {"type": "example.facts", "seq": 2, "facts": [], "lead_ms": 0},
            {"type": "example.facts", "seq": 3, "facts": ["x" * 60] * 30, "lead_ms": 2400},
        ],
        "reasons": [
            "bad facts",
            "bad facts",
            "bad facts",
            "bad facts",
            "bad facts",
            "bad facts",
            "bad lead_ms",
            "bad lead_ms",
            "unexpected keys for example.facts",
        ],
    }


def test_the_validator_takes_a_captions_scene() -> None:
    keys = re.search(r"const KEYS = \{(.*?)\n\};", VISUALS.read_text(), re.DOTALL)
    assert keys is not None
    assert '"caption": ["type", "seq", "turn_id", "text", "lead_ms", "scene_id"]' in keys[1]
    text = VISUAL_CHECK.read_text()
    good = re.search(r"const good = \[(.*?)\n\];", text, re.DOTALL)
    hostile = re.search(r"const hostile = \[(.*?)\n\];", text, re.DOTALL)
    assert good is not None and hostile is not None
    assert '"caption opening a scene"' in good[1]
    assert '"caption scene_id number"' in hostile[1]
    out = run_staged("""
const got = [];
const reasons = [];
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
onPayload("caption", (payload) => got.push([payload.text, payload.scene_id]));
const caption = (seq, extra) => ({
  type: "caption", seq, turn_id: "turn-1", text: "PPO clips.", lead_ms: 1200, scene_id: null,
  ...extra,
});
receive(caption(1, {}));
receive(caption(2, { scene_id: "prior-rates" }));
receive(caption(3, { scene_id: "Bad Id" }));
receive(caption(4, { scene_id: 7 }));
receive({ type: "caption", seq: 5, turn_id: "turn-1", text: "PPO clips.", lead_ms: 1200 });
report({ got, reasons });
""")
    assert out == {
        "got": [["PPO clips.", None], ["PPO clips.", "prior-rates"]],
        "reasons": ["bad scene_id", "bad scene_id", "unexpected keys for caption"],
    }


QUESTION_HARNESS = """
let now = 0;
const timers = new Map();
let nextTimer = 1;
function setTimeout(run, ms) {
  timers.set(nextTimer, { at: now + ms, run });
  return nextTimer++;
}
function clearTimeout(id) {
  timers.delete(id);
}
function tick(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at);
    if (due.length === 0) break;
    timers.delete(due[0][0]);
    now = due[0][1].at;
    due[0][1].run();
  }
  now = end;
}
function part(name) {
  return { name, hidden: false, textContent: "" };
}
const parts = Object.fromEntries(
  ["label", "setup", "text", "hint"].map((name) => [".question-" + name, part(name)]),
);
const questionCard = { hidden: true, querySelector: (selector) => parts[selector] };
const thread = { querySelectorAll: () => [] };
let asked = null;
function leaveOut() {}
function atFoot() {
  return false;
}
const canvas = { dataset: {} };
const coverClasses = new Set();
const cover = {
  classList: {
    add: (name) => coverClasses.add(name),
    remove: (name) => coverClasses.delete(name),
  },
  getAnimations: () => [],
};
const waiting = {
  starts: 0,
  start() {
    this.starts += 1;
  },
  stop() {},
};
let holding = false;
let leaving = null;
let lastCue = 0;
function transitionMs() {
  return 1200;
}
const names = new Set();
const loading = {
  hidden: true,
  classList: {
    contains: (name) => names.has(name),
    add: (name) => names.add(name),
  },
  getAnimations: () => [],
};
const drawing = { stop() {} };
let bargedIn = false;
let pendingState = null;
let stateTimer = null;
const held = new Set();
function dropHeld() {}
function applyState() {}
function matchMedia() {
  return { matches: false };
}
const open = (label, text, lead_ms, hint = false) => ({
  label, setup: "", text, hint, turn_id: "turn-1", lead_ms,
});
const closed = { label: "", setup: "", text: null, hint: false, turn_id: "", lead_ms: 0 };
const interrupted = { state: "listening", interrupted: true, lead_ms: 0 };
function seen() {
  const [label, text, hint] = ["label", "text", "hint"].map((name) => parts[".question-" + name]);
  return {
    hidden: questionCard.hidden,
    label: label.textContent,
    text: text.textContent,
    hint: !hint.hidden,
  };
}
const report = {};
"""


def run_question(probe: str) -> dict:
    client = CLIENT.read_text()
    functions = [
        re.search(rf"\nfunction {re.escape(signature)} \{{.*?\n\}}", client, re.DOTALL)
        for signature in (
            "showQuestion(payload)",
            "endLoading()",
            "openWait()",
            "coverPrediction()",
            "endWait(settle_ms)",
            "closeWait()",
        )
    ]
    timer = re.search(r"\nlet questionTimer = [^\n]*;\n", client)
    fired = re.search(r'if \(result\.outcome === "fired"\) \{(.*?)\n      \}', client, re.DOTALL)
    caption = re.search(r"\n *(if \(bargedIn[^\n]*)\n", caption_handler(client))
    covers = re.search(
        r"const PREDICTION = [^\n]*\n.*?export (function coversPicture.*?\n\})",
        HOST.read_text(),
        re.DOTALL,
    )
    assert fired is not None and caption is not None and covers is not None
    handlers = {
        name: re.search(rf'onPayload\("{name}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL)
        for name in ("question", "state")
    }
    assert all(found is not None for found in [*functions, timer, *handlers.values()])
    calls = "".join(
        f"\nfunction on{name.title()}(payload) {{{found[1]}\n}}\n"
        for name, found in handlers.items()
    )
    cues = (
        f"\n{covers[0].replace('export ', '')}\n"
        f"function onFired(op, cue = {{ cue_id: 1 }}) {{{fired[1]}\n}}\n"
        f"function captionShown() {{ {caption[1]} }}\n"
    )
    declared = "".join(found[0] for found in [*functions, timer])
    body = QUESTION_HARNESS + declared + calls + cues + probe
    source = body + "\nconsole.log(JSON.stringify(report));\n"
    run = subprocess.run(["node", "-e", source], capture_output=True, text=True, check=True)
    return json.loads(run.stdout)


def test_a_card_opens_after_its_lead() -> None:
    out = run_question("""
onQuestion(open("Question", "Why?", 1000));
tick(999);
report.early = seen();
tick(1);
report.shown = seen();
onQuestion(open("Question", "And then?", 1000));
tick(500);
onQuestion(closed);
tick(1000);
report.closed = seen();
onQuestion(open("Question", "And then?", 1000));
tick(500);
onState(interrupted);
tick(1000);
report.dropped = seen();
onQuestion(open("Your prediction", "What next?", 1000));
tick(1000);
onState(interrupted);
tick(1000);
report.kept = seen();
""")
    assert out["early"] == {"hidden": True, "label": "", "text": "", "hint": True}
    assert out["shown"] == {"hidden": False, "label": "Question", "text": "Why?", "hint": False}
    assert out["closed"]["hidden"] is True
    assert out["dropped"]["hidden"] is True
    assert out["kept"] == {
        "hidden": False,
        "label": "Your prediction",
        "text": "What next?",
        "hint": False,
    }
    body = function_body(CLIENT.read_text(), "showQuestion(payload)")
    assert "label.textContent = payload.label;" in body
    assert "text.textContent = payload.text;" in body
    assert "hint.hidden = !payload.hint;" in body


def test_the_card_stays_in_the_panel_as_the_loading_screen_ends() -> None:
    out = run_question("""
loading.hidden = false;
onQuestion(open("Question 2", "Why?", 0, true));
tick(0);
report.loading = seen();
endLoading();
report.ended = { card: seen(), leaving: names.has("leaving") };
onQuestion(closed);
report.closed = seen().hidden;
onQuestion(open("Your prediction", "What next?", 0));
tick(0);
report.opened = seen();
""")
    shown = {"hidden": False, "label": "Question 2", "text": "Why?", "hint": True}
    assert out["loading"] == shown
    assert out["ended"] == {"card": shown, "leaving": True}
    assert out["closed"] is True
    assert out["opened"] == {
        "hidden": False,
        "label": "Your prediction",
        "text": "What next?",
        "hint": False,
    }
    client = CLIENT.read_text()
    assert "uestion" not in function_body(client, "endLoading()")
    release = function_body(client, "release(reason)")
    assert "clearTimeout(questionTimer);" in release and "showQuestion(null);" in release
    card = css_rule(".question-card")
    assert "border-left: 3px solid var(--accent);" in card
    for prop in ("position", "transform", "z-index", "width"):
        assert not re.search(rf"(?<![\w-]){prop}: ", card), prop


WHERE_HARNESS = """
import { whereLine } from "PANEL_URL";
const pressed = {};
function control(name) {
  const attributes = {};
  return {
    name,
    hidden: true,
    disabled: true,
    textContent: "",
    dataset: {},
    attributes,
    setAttribute(key, value) {
      attributes[key] = value;
    },
    removeAttribute(key) {
      delete attributes[key];
    },
    contains(target) {
      return target === this;
    },
    addEventListener(type, run) {
      pressed[name + " " + type] = run;
    },
  };
}
const where = control("where");
const wherePlace = control("place");
const whereCount = control("count");
const outline = control("outline");
const keys = control("keys");
const keysButton = control("keys-button");
const sideSubject = control("subject");
const sideFolder = control("folder");
const liveText = control("live");
const welcome = control("welcome");
const stage = control("stage");
const side = control("side");
const lessonList = {
  children: [],
  replaceChildren(...items) {
    this.children = items;
  },
};
const document = control("document");
document.createElement = (tag) => control(tag);
const window = control("window");
const card = { subject: "Bayes' theorem", folder: "" };
const say = { value: "" };
const thread = { replaceChildren() {} };
const turns = [];
const divided = new Set();
const app = { dataset: {}, classList: { add() {} } };
const debug = { hidden: true };
const loading = { hidden: true, dataset: {} };
let channel = null;
let holding = false;
let replyTurn = "";
let questionTimer = null;
let told = null;
function dropHeld() {}
function showFacts() {}
function showQuestion() {}
function divide() {}
function exportSession() {}
let folds = 0;
function toggleOutline() {
  folds += 1;
}
function openWait() {}
const ROWS = [
  { id: "prior", title: "Maya's Starting Chance", status: "built" },
  { id: "accuracy", title: "Test accuracy in each group", status: "building" },
  { id: "rule", title: "Bayes rule for updating beliefs", status: "planned" },
];
const at = (scene_id) => ({ scene_id, version: 1, step: 1, revision: 0 });
const line = () => ({ place: wherePlace.textContent, count: whereCount.textContent });
const popover = () => ({
  open: !outline.hidden,
  expanded: where.attributes["aria-expanded"] ?? null,
});
const marked = (each) => each.attributes["aria-current"] === "step";
const listed = () =>
  lessonList.children.map((each) => [
    each.name,
    each.textContent,
    each.dataset.id,
    each.dataset.status,
    marked(each),
  ]);
const current = () => lessonList.children.filter(marked).map((each) => each.dataset.id);
function key(name, tagName = "BODY") {
  const target = { tagName };
  onKey({ key: name, repeat: false, metaKey: false, ctrlKey: false, altKey: false, target });
}
function press(target) {
  pressed["document pointerdown"]({ target });
  if (target === where && !where.disabled) pressed["where click"]();
}
const report = {};
"""


def run_where(probe: str) -> dict:
    client = CLIENT.read_text()
    bindings = [
        re.search(rf"\n(?:const|let) {name} = [^\n]*;\n", client)
        for name in ("UNPLACED", "rows", "position", "opening")
    ]
    functions = [
        re.search(rf"\nfunction {re.escape(signature)} \{{.*?\n\}}", client, re.DOTALL)
        for signature in (
            "begin()",
            "toggleKeys(open = keys.hidden)",
            "toggleWhere(open = outline.hidden)",
            "showWhere()",
            "markCurrent()",
            "moved(next)",
        )
    ]
    listeners = [
        re.search(r'\nwhere\.addEventListener\("click", [^\n]*\);\n', client),
        re.search(
            r'\ndocument\.addEventListener\("pointerdown", \(event\) => \{.*?\n\}\);\n',
            client,
            re.DOTALL,
        ),
        re.search(r'\nwindow\.addEventListener\("blur", [^\n]*\);\n', client),
    ]
    handlers = {
        name: re.search(rf'onPayload\("{name}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL)
        for name in ("lesson", "stage")
    }
    found = [*bindings, *functions, *listeners]
    assert all(each is not None for each in [*found, *handlers.values()])
    calls = "".join(
        f"\nfunction on{name.title()}(payload) {{{handler[1]}\n}}\n"
        for name, handler in handlers.items()
    )
    keys = f"\nfunction onKey(event) {{{keydown_handler(client)}\n}}\n"
    harness = WHERE_HARNESS.replace("PANEL_URL", PANEL.as_uri())
    body = harness + "".join(each[0] for each in found) + calls + keys + probe
    source = body + "\nconsole.log(JSON.stringify(report));\n"
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_the_where_line_opens_the_outline() -> None:
    out = run_where("""
begin();
report.start = { disabled: where.disabled, ...popover() };
onLesson({ scenes: [], current: null, wait: "map" });
press(where);
report.empty = { disabled: where.disabled, ...popover() };
onLesson({ scenes: ROWS, current: "prior", wait: null });
report.listed = listed();
report.enabled = !where.disabled;
press(where);
report.opened = popover();
keys.hidden = false;
key("Escape");
report.escaped = { ...popover(), keys: keys.hidden };
press(where);
press(where);
report.again = popover();
press(where);
press(outline);
report.inside = popover();
press(side);
report.outside = popover();
press(where);
pressed["window blur"]();
report.blurred = popover();
press(where);
onLesson({ scenes: [], current: null, wait: null });
report.emptied = { disabled: where.disabled, ...popover() };
""")
    shut = {"open": False, "expanded": "false"}
    assert out["start"] == {"disabled": True, **shut}
    assert out["empty"] == {"disabled": True, **shut}
    assert out["listed"] == [
        ["li", "Maya's Starting Chance", "prior", "built", True],
        ["li", "Test accuracy in each group", "accuracy", "building", False],
        ["li", "Bayes rule for updating beliefs", "rule", "planned", False],
    ]
    assert out["enabled"] is True
    assert out["opened"] == {"open": True, "expanded": "true"}
    assert out["escaped"] == {**shut, "keys": True}
    assert out["again"] == shut
    assert out["inside"] == {"open": True, "expanded": "true"}
    assert out["outside"] == shut
    assert out["blurred"] == shut
    assert out["emptied"] == {"disabled": True, **shut}
    client = CLIENT.read_text()
    panel = 'import { atFoot, holdsSentence, justTold, partGroups, whereLine } from "/panel.mjs";'
    assert panel in client
    body = function_body(client, "showWhere()")
    assert "whereLine(opening.stage, opening.filled, rows, position.scene_id)" in body
    assert client.count("whereLine(") == 1
    for part in ("wherePlace", "whereCount"):
        assert client.count(f"{part}.textContent") == 1, part
        assert f"{part}.textContent = " in body, part
    for name in ("stage", "lesson"):
        handler = re.search(
            rf'onPayload\("{name}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL
        )
        assert handler is not None and "showWhere();" in handler[1], name
    assert "showWhere();" in function_body(client, "moved(next)")
    button = re.search(r'<button class="where"([^>]*)>', side_markup())
    assert button is not None
    for attribute in ('aria-controls="outline"', 'aria-expanded="false"', " disabled"):
        assert attribute in button[1], attribute
    assert 'content: "\\25BE";' in css_rule(".where:enabled::after")
    assert "Preparing a lesson on" not in client
    assert not re.search(r'classList\.\w+\("preparing"', client)


def test_the_where_line_follows_the_stage_and_the_scene() -> None:
    out = run_where("""
begin();
report.start = line();
onStage({ stage: "about", filled: 0 });
report.about = line();
onStage({ stage: "check", filled: 2 });
report.check = line();
onLesson({ scenes: ROWS, current: "prior", wait: "start" });
report.mapped = { ...line(), current: current() };
onStage({ stage: "predict", filled: 5 });
report.predict = line();
onStage({ stage: "picture", filled: 5 });
report.picture = line();
moved(at("prior"));
report.scene = { ...line(), current: current() };
onStage({ stage: null, filled: 0 });
report.cleared = line();
moved(at("rule"));
report.last = { ...line(), current: current() };
onLesson({ scenes: ROWS.slice(0, 2), current: null, wait: null });
report.dropped = line();
onStage({ stage: "check", filled: 5 });
moved(at("accuracy"));
begin();
report.again = line();
""")
    started = {"place": "Getting started", "count": ""}
    assert out["start"] == started
    assert out["about"] == {"place": "About you", "count": ""}
    assert out["check"] == {"place": "Quick check", "count": "question 3 of 5"}
    assert out["mapped"] == {**out["check"], "current": ["prior"]}
    assert out["predict"] == {"place": "Your prediction", "count": ""}
    assert out["picture"] == {"place": "First picture", "count": ""}
    scene = {"place": "Maya's Starting Chance", "count": "1 of 3"}
    assert out["scene"] == {**scene, "current": ["prior"]}
    assert out["cleared"] == scene
    assert out["last"] == {
        "place": "Bayes rule for updating beliefs",
        "count": "3 of 3",
        "current": ["rule"],
    }
    assert out["dropped"] == started
    assert out["again"] == started


def test_the_panel_shows_beside_the_loading_cover() -> None:
    client = CLIENT.read_text()
    begin = function_body(client, "begin()")
    for line in ("stage.hidden = false;", "side.hidden = false;", 'app.classList.add("entering");'):
        assert line in begin, line
    opened = function_body(client, "openLoading()")
    for part in ("stage", "side", "app", "thread", "say"):
        assert not re.search(rf"\b{part}\b", opened), part
    assert "fade-in" not in stylesheet()
    assert "isolation" not in css_rule(".main")
    assert 'app.classList.remove("entering");' in function_body(client, "release(reason)")


def test_a_prediction_card_covers_the_picture_as_it_opens() -> None:
    out = run_question("""
onQuestion(open("Your prediction", "Will she?", 1000));
tick(999);
report.early = canvas.dataset.wait ?? null;
tick(1);
report.opened = canvas.dataset.wait ?? null;
report.card = seen();
report.starts = waiting.starts;
""")
    assert out["early"] is None
    assert out["opened"] == "prediction"
    assert out["card"]["hidden"] is False and out["card"]["text"] == "Will she?"
    assert out["starts"] == 0


def test_a_question_card_leaves_the_picture_up() -> None:
    out = run_question("""
onQuestion(open("Question", "Why?", 0));
tick(0);
report.plain = canvas.dataset.wait ?? null;
onQuestion(open("Question 2", "Why?", 0, true));
tick(0);
report.numbered = canvas.dataset.wait ?? null;
onQuestion(open("About you", "Have you?", 0));
tick(0);
report.about = canvas.dataset.wait ?? null;
""")
    assert out == {"plain": None, "numbered": None, "about": None}


def test_a_prediction_on_the_loading_screen_sets_no_cover() -> None:
    out = run_question("""
loading.hidden = false;
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
report.loading = { wait: canvas.dataset.wait ?? null, card: seen() };
endLoading();
report.ended = { wait: canvas.dataset.wait ?? null, card: seen() };
""")
    assert out["loading"]["wait"] is None and out["loading"]["card"]["hidden"] is False
    assert out["ended"]["wait"] is None and out["ended"]["card"]["hidden"] is False


def test_a_prediction_opening_as_the_loading_screen_dissolves_covers_the_first_scene() -> None:
    out = run_question("""
loading.hidden = false;
loading.getAnimations = () => [{ finished: new Promise(() => {}) }];
endLoading();
report.dissolving = { hidden: loading.hidden, leaving: names.has("leaving") };
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
report.wait = canvas.dataset.wait ?? null;
report.card = seen();
""")
    assert out["dissolving"] == {"hidden": False, "leaving": True}
    assert out["wait"] == "prediction" and out["card"]["hidden"] is False


def test_the_cover_outlasts_the_card_until_the_next_scene_fires() -> None:
    out = run_question("""
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
onQuestion(closed);
tick(60000);
report.closed = { wait: canvas.dataset.wait ?? null, card: seen() };
onFired("transition");
tick(1199);
report.settling = canvas.dataset.wait ?? null;
tick(1);
report.lifted = canvas.dataset.wait ?? null;
""")
    assert out["closed"]["wait"] == "prediction" and out["closed"]["card"]["hidden"] is True
    assert out["settling"] == "prediction"
    assert out["lifted"] is None


def test_a_step_play_lifts_only_a_prediction_cover() -> None:
    out = run_question("""
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
onQuestion(closed);
onFired("play");
tick(0);
report.prediction = canvas.dataset.wait ?? null;
openWait();
onFired("play");
tick(5000);
report.picture = canvas.dataset.wait ?? null;
""")
    assert out["prediction"] is None
    assert out["picture"] == "picture"


def test_a_picture_wait_takes_over_the_prediction_cover() -> None:
    out = run_question("""
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
report.before = waiting.starts;
openWait();
report.after = { wait: canvas.dataset.wait, starts: waiting.starts };
openWait();
report.again = waiting.starts;
""")
    assert out["before"] == 0
    assert out["after"] == {"wait": "picture", "starts": 1}
    assert out["again"] == 1


def test_a_prediction_leaves_a_scene_still_being_drawn_its_wait() -> None:
    out = run_question("""
holding = true;
openWait();
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
report.wait = canvas.dataset.wait;
report.starts = waiting.starts;
""")
    assert out == {"wait": "picture", "starts": 1}


def test_a_prediction_keeps_a_cover_already_on_its_way_out() -> None:
    out = run_question("""
openWait();
onFired("transition");
tick(600);
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
report.taken = { wait: canvas.dataset.wait, leaving: coverClasses.has("leaving") };
tick(60000);
report.later = canvas.dataset.wait ?? null;
""")
    assert out["taken"] == {"wait": "prediction", "leaving": False}
    assert out["later"] == "prediction"


def test_a_barge_in_caption_keeps_the_prediction_cover() -> None:
    out = run_question("""
onQuestion(open("Your prediction", "Will she?", 0));
tick(0);
onState(interrupted);
captionShown();
tick(5000);
report.prediction = canvas.dataset.wait ?? null;
report.barged = bargedIn;
openWait();
onState(interrupted);
captionShown();
tick(0);
report.picture = canvas.dataset.wait ?? null;
""")
    assert out["prediction"] == "prediction" and out["barged"] is True
    assert out["picture"] is None


def test_the_prediction_cover_shows_no_sketchbook() -> None:
    assert "display: grid;" in css_rule('.canvas[data-wait="prediction"] .canvas-wait')
    hidden = css_rule('.canvas[data-wait="prediction"] .canvas-wait .sketchbook')
    assert "display: none;" in hidden
    assert '.canvas[data-wait="prediction"] .canvas-wait-line' not in stylesheet()


def test_the_page_reads_the_servers_prediction_label() -> None:
    assert f'const PREDICTION = "{YOUR_PREDICTION}";' in HOST.read_text()


def test_a_caption_joins_the_conversation_at_its_lead() -> None:
    out = run_panel("""
const read = (line) =>
  line.childNodes.map((each) => (typeof each === "string" ? each : each.textContent)).join("");
const made = () =>
  thread.children.map((line) => [line.tag, line.className, line.children.map((each) => each.tag)]);
onCaption(caption("turn-1", "A.", 400));
tick(399);
report.early = entries();
tick(1);
report.first = { thread: entries(), now: sounding(), made: made() };
onCaption(caption("turn-1", "B.", 0));
tick(0);
report.second = { thread: entries(), now: sounding(), made: made() };
report.read = read(thread.children[0]);
onState(speaking(0));
report.speaking = sounding();
onState(listening(500));
report.waiting = sounding();
tick(500);
report.quiet = sounding();
""")
    assert out["early"] == []
    assert out["first"] == {
        "thread": [["turn-1", "A."]],
        "now": ["A."],
        "made": [["p", "tutor", ["span"]]],
    }
    assert out["second"] == {
        "thread": [["turn-1", "A.", "B."]],
        "now": ["B."],
        "made": [["p", "tutor", ["span", "span"]]],
    }
    assert out["read"].strip() == "A. B."
    assert out["speaking"] == ["B."] and out["waiting"] == ["B."]
    assert out["quiet"] == []


def test_a_new_turn_empties_nothing() -> None:
    out = run_panel("""
onCaption(caption("turn-1", "A.", 0));
onCaption(caption("turn-1", "B.", 0));
tick(0);
const before = cues.drops;
onTranscript({ turn_id: "turn-2", text: "Why?" });
report.cues = cues.drops - before;
onCaption(caption("turn-2", "C.", 700));
report.record = structuredClone(turns);
report.waiting = entries();
tick(700);
report.thread = entries();
""")
    assert out["cues"] == 1
    assert out["record"] == [
        {"turn_id": "turn-1", "learner": "", "tutor": ["A.", "B."]},
        {"turn_id": "turn-2", "learner": "Why?", "tutor": ["C."]},
    ]
    assert out["waiting"] == [["turn-1", "A.", "B."], ["learner", "Why?"]]
    assert out["thread"] == [["turn-1", "A.", "B."], ["learner", "Why?"], ["turn-2", "C."]]
    probe = """
onCaption(caption("turn-1", "A.", 0));
tick(0);
onCaption(caption("turn-1", "B.", 2000));
BETWEEN;
onCaption(caption("turn-2", "C.", 2500));
tick(1999);
report.early = entries();
tick(1);
report.first = entries();
tick(499);
report.held = entries();
tick(1);
report.second = entries();
"""
    held = run_panel(probe.replace("BETWEEN", ""))
    assert held["early"] == [["turn-1", "A."]]
    assert held["first"] == [["turn-1", "A.", "B."]] == held["held"]
    assert held["second"] == [["turn-1", "A.", "B."], ["turn-2", "C."]]
    cut = run_panel(probe.replace("BETWEEN", "onState(listening(0, true))"))
    assert cut["early"] == [["turn-1", "A."]] == cut["first"] == cut["held"]
    assert cut["second"] == [["turn-1", "A."], ["turn-2", "C."]]
    ended = run_panel("""
onCaption(caption("turn-1", "A.", 0));
tick(0);
onCaption(caption("turn-1", "B.", 1000));
release("connection closed");
tick(1000);
report.released = entries();
onCaption(caption("turn-1", "C.", 1000));
begin();
report.begun = entries();
tick(1000);
report.later = entries();
report.record = turns.length;
""")
    assert ended["released"] == [["turn-1", "A."]]
    assert ended["begun"] == [] and ended["later"] == [] and ended["record"] == 0
    turn = function_body(CLIENT.read_text(), "startTurn(turnId)")
    assert "dropHeld()" not in turn and 'cues.drop("barrier");' in turn


def test_a_divider_precedes_the_sentence_that_opens_its_scene() -> None:
    out = run_panel("""
onLesson({ scenes: ROWS, current: null, wait: null });
onCaption(caption("turn-1", "A.", 300, "prior"));
tick(299);
report.early = entries();
tick(1);
report.opened = entries();
onCaption(caption("turn-1", "B.", 0));
tick(0);
report.joined = entries();
onCaption(caption("turn-1", "C.", 0, "gone"));
tick(0);
moved(at("gone"));
report.unknown = entries();
moved(at("accuracy"));
report.entered = entries();
moved(at("prior"));
report.divided = entries();
onCaption(caption("turn-1", "D.", 0, "accuracy"));
tick(0);
report.after = entries();
onCaption(caption("turn-1", "E.", 0, "prior"));
tick(0);
report.again = entries();
begin();
onLesson({ scenes: ROWS, current: null, wait: null });
moved(at("accuracy"));
report.begun = entries();
""")
    prior = ["scene", "Maya's Starting Chance"]
    accuracy = ["scene", "Test accuracy in each group"]
    assert out["early"] == []
    assert out["opened"] == [prior, ["turn-1", "A."]]
    assert out["joined"] == [prior, ["turn-1", "A.", "B."]]
    assert out["unknown"] == [prior, ["turn-1", "A.", "B.", "C."]]
    assert out["entered"] == [*out["unknown"], accuracy] == out["divided"]
    assert out["after"] == [*out["entered"], ["turn-1", "D."]]
    assert out["again"] == [*out["after"], prior, ["turn-1", "E."]]
    assert out["begun"] == [accuracy]


def test_the_thread_follows_the_foot_only_when_it_was_there() -> None:
    out = run_panel("""
const foot = () => thread.scrollHeight - thread.clientHeight;
const place = () => [thread.scrollTop, foot()];
onLesson({ scenes: ROWS, current: null, wait: null });
for (let n = 0; n < 12; n += 1) onTranscript({ turn_id: "turn-" + n, text: "line " + n });
report.start = place();
onCaption(caption("turn-12", "A.", 0));
tick(0);
report.followed = place();
thread.scrollTop = foot() - 24;
onCaption(caption("turn-12", "B.", 0));
tick(0);
report.near = place();
thread.scrollTop = foot() - 200;
report.above = place();
onCaption(caption("turn-12", "C.", 0, "prior"));
tick(0);
report.left = place();
moved(at("accuracy"));
report.entered = place();
onTranscript({ turn_id: "turn-13", text: "Why?" });
report.returned = place();
moved(at("rule"));
report.divided = place();
""")
    for there in ("start", "followed", "near", "returned", "divided"):
        top, foot = out[there]
        assert top == foot > 0, there
    assert out["start"][1] < out["followed"][1] < out["near"][1]
    above = out["above"][0]
    assert above == out["above"][1] - 200
    assert out["left"][0] == above and out["left"][1] > out["above"][1]
    assert out["entered"][0] == above and out["entered"][1] > out["left"][1]
    assert out["returned"][1] < out["divided"][1]


def test_the_thread_keeps_its_foot_when_a_card_takes_its_room() -> None:
    probe = """
Object.defineProperty(thread, "clientHeight", {
  get: () => 400 - (facts.hidden ? 0 : facts.clientHeight) - (questionCard.hidden ? 0 : 40),
});
const foot = () => thread.scrollHeight - thread.clientHeight;
const place = () => [thread.scrollTop, foot()];
function through(change) {
  thread.scrollTop = foot() - ABOVE;
  const from = place();
  change();
  return { from, to: place() };
}
for (let n = 0; n < 12; n += 1) onTranscript({ turn_id: "turn-" + n, text: "line " + n });
report.listed = through(() => onFacts(list(1, ["Riverside Clinic"], 0)));
report.opened = through(() => {
  onQuestion(ask("turn-12", "", "Why is it smaller?", 0));
  tick(0);
});
onCaption(caption("turn-12", "Why is it smaller?", 0));
tick(0);
report.out = leftOut();
report.closed = through(() => onQuestion(closed));
"""
    there = run_panel(probe.replace("ABOVE", "0"))
    above = run_panel(probe.replace("ABOVE", "200"))
    assert there["out"] == [["turn-12", "Why is it smaller?"]] == above["out"]
    for change in ("listed", "opened", "closed"):
        top, foot = there[change]["from"]
        assert top == foot > 0, change
        kept, lower = there[change]["to"]
        assert lower > foot + 24, change
        assert kept == lower, change
        top, foot = above[change]["from"]
        assert top == foot - 200 > 0, change
        kept, lower = above[change]["to"]
        assert lower > foot + 24, change
        assert kept == top, change


def test_facts_show_at_their_lead_with_the_new_ones_marked() -> None:
    out = run_panel("""
report.start = seenFacts();
onFacts(list(1, ["Riverside Clinic", "past year"], 900));
tick(899);
report.early = seenFacts();
tick(1);
report.told = seenFacts();
onFacts(list(2, ["Riverside Clinic", "past year", "one in a hundred"], 0));
report.third = seenFacts();
report.end = [facts.scrollTop, facts.scrollHeight - facts.clientHeight];
onFacts(list(3, ["Riverside Clinic"], 0));
report.one = seenFacts();
onFacts(list(4, [], 0));
report.none = seenFacts();
""")
    nothing = {"hidden": True, "facts": []}
    assert out["start"] == nothing and out["early"] == nothing
    assert out["told"] == {
        "hidden": False,
        "facts": [["li", "Riverside Clinic", "new"], ["li", "past year", "new"]],
    }
    assert out["third"] == {
        "hidden": False,
        "facts": [
            ["li", "Riverside Clinic", ""],
            ["li", "past year", ""],
            ["li", "one in a hundred", "new"],
        ],
    }
    assert out["end"][0] == out["end"][1] > 0
    assert out["one"] == {"hidden": False, "facts": [["li", "Riverside Clinic", ""]]}
    assert out["none"] == nothing
    side = side_markup()
    card = re.search(
        r'<div class="facts" hidden>\s*<p class="facts-label">The example</p>\s*<ul></ul>\s*</div>',
        side,
    )
    assert card is not None
    assert side.index('<button class="where"') < card.start()
    assert side[: card.start()].rstrip().endswith("</div>")
    assert side[card.end() :].lstrip().startswith('<nav class="parts"')
    rule = css_rule(".facts")
    for prop in ("max-height: calc(100% / 3);", "overflow-y: auto;"):
        assert prop in rule, prop
    assert 'content: "just told";' in css_rule(".facts li.new::after")
    client = CLIENT.read_text()
    routes = re.search(r'(?:\nonJson\("[\w.]+", receive\);)+', client)
    assert routes is not None
    assert '\nonJson("example.facts", receive);' in routes[0]
    assert routes[0].count("onJson(") == len(re.findall(r"\nonJson\(", client))


def test_a_stale_or_interrupted_facts_list_is_never_applied() -> None:
    out = run_panel("""
const names = () => seenFacts().facts.map((each) => each[1]);
onFacts(list(5, ["a"], 2000));
onFacts(list(6, ["a", "b"], 0));
report.now = names();
tick(2000);
report.later = names();
onFacts(list(7, ["a", "b", "c"], 2000));
onState(listening(0, true));
tick(2000);
report.interrupted = names();
onFacts(list(8, ["a"], 0));
onState(listening(0, true));
report.kept = names();
onFacts(list(9, ["a", "d"], 500));
release("connection closed");
tick(500);
report.released = names();
onFacts(list(10, ["a", "e"], 500));
begin();
report.begun = seenFacts();
tick(500);
report.dropped = seenFacts();
onFacts(list(1, ["f"], 0));
report.fresh = names();
""")
    assert out["now"] == ["a", "b"] and out["later"] == ["a", "b"]
    assert out["interrupted"] == ["a", "b"]
    assert out["kept"] == ["a"] and out["released"] == ["a"]
    assert out["begun"] == {"hidden": True, "facts": []} == out["dropped"]
    assert out["fresh"] == ["f"]


def test_the_card_opens_with_its_setup() -> None:
    out = run_panel("""
onQuestion(ask("turn-2", "Suppose it is one in two.", "Why is it smaller?", 500));
tick(499);
report.early = seenCard().hidden;
tick(1);
report.shown = seenCard();
onQuestion(ask("turn-3", "", "And now?", 0, "Question 2", false));
tick(0);
report.bare = seenCard();
onQuestion(closed);
report.closed = seenCard().hidden;
onQuestion(ask("turn-4", "", "Why?", 500));
tick(200);
onState(listening(0, true));
tick(500);
report.dropped = seenCard().hidden;
onQuestion(ask("turn-4", "", "Why?", 0));
tick(0);
onState(listening(0, true));
tick(1000);
report.kept = seenCard().hidden;
onQuestion(ask("turn-5", "", "And then?", 500));
begin();
report.begun = seenCard().hidden;
tick(500);
report.later = seenCard().hidden;
""")
    assert out["early"] is True
    assert out["shown"] == {
        "hidden": False,
        "label": "Question 1",
        "setup": "Suppose it is one in two.",
        "text": "Why is it smaller?",
        "hint": True,
    }
    assert out["bare"] == {
        "hidden": False,
        "label": "Question 2",
        "setup": None,
        "text": "And now?",
        "hint": False,
    }
    assert out["closed"] is True and out["dropped"] is True
    assert out["kept"] is False
    assert out["begun"] is True and out["later"] is True
    setup = css_rule(".question-setup")
    assert "var(--serif)" in setup and "color: var(--ink-2);" in setup


def test_the_cards_question_is_left_out_of_the_conversation() -> None:
    earlier = """
const view = () => ({ thread: entries(), out: leftOut() });
onCaption(caption("turn-1", "Why is it smaller?", 0));
tick(0);
onTranscript({ turn_id: "turn-2", text: "Go on." });
"""
    first = ["turn-1", "Why is it smaller?"]
    setup = "Suppose it is one in two."
    out = run_panel(
        earlier
        + """
onCaption(caption("turn-2", "Suppose it is one in two.", 0));
onQuestion(ask("turn-2", "Suppose it is one in two.", "Why is it smaller?", 300));
onCaption(caption("turn-2", "Why is it smaller?", 300));
tick(300);
report.open = view();
onQuestion(closed);
report.closed = view();
"""
    )
    assert out["open"] == {
        "thread": [first, ["learner", "Go on."], ["turn-2", setup]],
        "out": [["turn-2", "Why is it smaller?"]],
    }
    assert out["closed"] == {
        "thread": [first, ["learner", "Go on."], ["turn-2", setup, "Why is it smaller?"]],
        "out": [],
    }
    late = run_panel(
        earlier
        + """
const gone = () => thread.children.map((each) => each.hidden);
onCaption(caption("turn-2", "Suppose it is one in two.", 0));
onCaption(caption("turn-2", "Why is it smaller?", 0));
tick(0);
onQuestion(ask("turn-2", "", "Why is it smaller?", 200));
tick(199);
report.waiting = leftOut();
tick(1);
report.open = view();
onTranscript({ turn_id: "turn-3", text: "Because." });
onCaption(caption("turn-3", "Why is it smaller?", 0));
tick(0);
report.other = leftOut();
onQuestion(ask("turn-3", "", "Why is it smaller?", 0));
tick(0);
report.next = { ...view(), gone: gone() };
onCaption(caption("turn-3", "Take your time.", 0));
tick(0);
report.joined = { ...view(), gone: gone() };
report.kept = thread.children.map((each) => each.children.length);
"""
    )
    asked = ["turn-2", setup, "Why is it smaller?"]
    assert late["waiting"] == []
    assert late["open"] == {
        "thread": [first, ["learner", "Go on."], ["turn-2", setup]],
        "out": [["turn-2", "Why is it smaller?"]],
    }
    assert late["other"] == [["turn-2", "Why is it smaller?"]]
    assert late["next"] == {
        "thread": [first, ["learner", "Go on."], asked, ["learner", "Because."], ["turn-3"]],
        "out": [["turn-3", "Why is it smaller?"]],
        "gone": [False, False, False, False, True],
    }
    assert late["joined"] == {
        "thread": [
            first,
            ["learner", "Go on."],
            asked,
            ["learner", "Because."],
            ["turn-3", "Take your time."],
        ],
        "out": [["turn-3", "Why is it smaller?"]],
        "gone": [False, False, False, False, False],
    }
    assert late["kept"] == [1, 0, 2, 0, 2]
    spread = run_panel("""
onCaption(caption("turn-2", "Ten came last year.", 0));
onCaption(caption("turn-2", "If a thousand more came,", 0));
onCaption(caption("turn-2", "would ten follow or five hundred?", 0));
onQuestion(ask("turn-2", "", "If a thousand more came, would ten follow or five hundred?", 0));
tick(0);
report.thread = entries();
""")
    assert spread["thread"] == [["turn-2", "Ten came last year."]]


DIRECT_WIRE = """[
{"type":"direct.outline","seq":7,"lead_ms":0,"settle":false,
 "parts":[{"n":1,"name":"which moves","group":"Opposite","state":"here"}]},
{"type":"direct.picture","seq":8,"lead_ms":640,"settle":false,
 "picture":{"kind":"array","cells":["1","3"],"arrows":[{"label":"left","cell":1}],"mark":null}},
{"type":"direct.picture","seq":9,"lead_ms":0,"settle":true,"picture":null},
{"type":"direct.notice","seq":10,"kind":"waiting"}
]"""


def test_page_validates_direct_payloads() -> None:
    out = run_visuals(
        """
const wire = WIRE;
const got = [];
const reasons = [];
for (const name of ["outline", "picture", "notice"]) {
  onPayload(name, (payload) => got.push([name, payload.seq]));
}
const passed = wire.map(validate);
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
for (const payload of wire) receive(payload);
const [outline, picture, , notice] = wire;
const cells = Array(17).fill("7");
const part = outline.parts[0];
const thirteen = Array.from({ length: 13 }, (_, i) => ({ ...part, n: i + 1 }));
receive({ ...picture, seq: 11, extra: true });
receive({ ...picture, seq: 12, lead_ms: "640" });
receive({ ...notice, seq: 13, kind: "late" });
receive({ ...picture, seq: 14, picture: { ...picture.picture, cells } });
receive({ ...picture, seq: 15, settle: 1 });
receive({ ...outline, seq: 16, parts: thirteen });
receive({ ...outline, seq: 17, parts: [{ ...part, name: "which\\tmoves" }] });
receive({ ...outline, seq: 18, lead_ms: -1 });
receive({ type: "direct.outline", seq: 19, parts: outline.parts });
receive({ ...notice, seq: 20, kind: null });
report({ passed, got, reasons });
""".replace("WIRE", DIRECT_WIRE)
    )
    assert out == {
        "passed": [True, True, True, True],
        "got": [["outline", 7], ["picture", 8], ["picture", 9], ["notice", 10], ["notice", 20]],
        "reasons": [
            "unexpected keys for direct.picture",
            "bad lead_ms",
            "bad kind",
            "bad picture",
            "bad settle",
            "bad parts",
            "bad parts",
            "bad lead_ms",
            "unexpected keys for direct.outline",
        ],
    }


def test_direct_scene_is_validated() -> None:
    out = run_visuals("""
const scene = {
  type: "direct.scene", seq: 1, scene_id: "scene-1", version: 3,
  data: { format: "motion/1", steps: [] }, play: 2, lead_ms: 640, settle: false,
};
const got = [];
const reasons = [];
onPayload("direct.scene", (payload) => got.push([payload.seq, payload.scene_id.length]));
console.warn = (line) => reasons.push(line.replace("visual payload rejected: ", ""));
let seq = 0;
const sent = (fields) => receive({ ...scene, ...fields, seq: ++seq });
sent({});
sent({ play: null, lead_ms: 0, settle: true });
sent({ scene_id: "x".repeat(64), version: 1, play: 5 });
const { play, ...unplayed } = scene;
sent({ ...unplayed, play: undefined });
receive({ ...unplayed, seq: ++seq });
sent({ extra: true });
sent({ version: 0 });
sent({ version: 1.5 });
sent({ play: 6 });
sent({ play: 0 });
sent({ play: "2" });
sent({ scene_id: "x".repeat(65) });
sent({ scene_id: "" });
sent({ scene_id: ["scene-1"] });
sent({ data: { format: "motion/2", steps: [] } });
sent({ data: [] });
sent({ data: { format: "motion/1", pad: "x".repeat(120000) } });
sent({ lead_ms: -1 });
sent({ settle: 0 });
report({ got, reasons });
""")
    assert out == {
        "got": [[1, 7], [2, 7], [3, 64]],
        "reasons": [
            "bad play",
            "unexpected keys for direct.scene",
            "unexpected keys for direct.scene",
            "bad version",
            "bad version",
            "bad play",
            "bad play",
            "bad play",
            "bad scene_id",
            "bad scene_id",
            "bad scene_id",
            "bad data",
            "bad data",
            "data too long",
            "bad lead_ms",
            "bad settle",
        ],
    }
    visuals = VISUALS.read_text()
    validate = re.search(r"export function validate\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert validate is not None
    scenes = {
        kind: re.search(rf'case "{kind}\.scene":(.*?)return true;', validate[1], re.DOTALL)[1]
        for kind in ("lesson", "direct")
    }
    data_check = scenes["lesson"][scenes["lesson"].index("if (!plainObject(payload.data)") :]
    assert "JSON.stringify(payload.data).length > SCENE_DATA_CAP" in data_check
    assert data_check.strip() in scenes["direct"]


DIRECT_HARNESS = """
import { createLatest } from "LATEST_URL";
import { createComposing } from "COMPOSE_URL";
import { atFoot, holdsSentence, partGroups } from "PANEL_URL";
import { checkpointFor } from "HOST_URL";
function mountRuntime() {}
const refused = [];
console.warn = (line) => refused.push(line);
VISUALS_SOURCE
{
let now = 0;
const timers = new Map();
let nextTimer = 1;
function setTimeout(run, ms) {
  timers.set(nextTimer, { at: now + ms, run });
  return nextTimer++;
}
function clearTimeout(id) {
  timers.delete(id);
}
function tick(ms) {
  const end = now + ms;
  for (;;) {
    const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at);
    if (due.length === 0) break;
    timers.delete(due[0][0]);
    now = due[0][1].at;
    due[0][1].run();
  }
  now = end;
}
const markup = [];
const scrolled = [];
function element(tag) {
  const classes = new Set();
  const attributes = {};
  let own = "";
  return {
    tag,
    hidden: false,
    dataset: {},
    attributes,
    childNodes: [],
    classList: {
      add: (name) => classes.add(name),
      remove: (name) => classes.delete(name),
      contains: (name) => classes.has(name),
    },
    get className() {
      return [...classes].join(" ");
    },
    set className(value) {
      classes.clear();
      for (const name of value.split(" ").filter(Boolean)) classes.add(name);
    },
    get textContent() {
      const inside = this.childNodes.map((each) =>
        typeof each === "string" ? each : each.textContent,
      );
      return own + inside.join("");
    },
    set textContent(value) {
      own = String(value);
      this.childNodes = [];
    },
    set innerHTML(value) {
      markup.push(["innerHTML", value]);
    },
    set outerHTML(value) {
      markup.push(["outerHTML", value]);
    },
    insertAdjacentHTML(place, value) {
      markup.push(["insertAdjacentHTML", value]);
    },
    get children() {
      return this.childNodes.filter((each) => typeof each !== "string");
    },
    append(...nodes) {
      this.childNodes.push(...nodes);
    },
    replaceChildren(...nodes) {
      own = "";
      this.childNodes = nodes;
    },
    setAttribute(name, value) {
      attributes[name] = value;
    },
    removeAttribute(name) {
      delete attributes[name];
    },
    all() {
      return this.children.flatMap((each) => [each, ...each.all()]);
    },
    querySelector(selector) {
      if (selector !== '[aria-current="step"]') throw new Error("unknown selector " + selector);
      return this.all().find((each) => each.attributes["aria-current"] === "step") ?? null;
    },
    scrollIntoView(options) {
      scrolled.push([this.textContent, options]);
    },
    getAnimations: () => [],
  };
}
const document = { createElement: element, createTextNode: (value) => String(value) };
const ROW = { roomy: 28, snug: 24, dense: 20 };
const measured = [];
let room = 400;
const partsNav = element("nav");
Object.defineProperties(partsNav, {
  clientHeight: { get: () => room },
  scrollHeight: {
    get() {
      measured.push(partsNav.dataset.tier);
      const lines = partsNav.all().filter((each) => each.tag === "li" || each.tag === "p");
      return lines.length * ROW[partsNav.dataset.tier];
    },
  },
});
const directNotice = element("p");
directNotice.hidden = true;
const listeningNotice = element("p");
listeningNotice.hidden = true;
const stoppedNotice = element("p");
stoppedNotice.hidden = true;
const say = element("input");
say.disabled = false;
const liveText = element("span");
liveText.textContent = "speaking";
const [app, side, loading, note, welcome, stage, connectButton] = Array.from({ length: 7 }, () =>
  element("div"),
);
const [keys, keysButton, outline, where] = Array.from({ length: 4 }, () => element("div"));
keys.hidden = true;
outline.hidden = true;
const thread = element("div");
thread.querySelector = (selector) =>
  thread.all().find((each) => each.classList.contains(selector.slice(1))) ?? null;
Object.defineProperty(thread, "lastElementChild", { get: () => thread.children.at(-1) ?? null });
const debug = { hidden: true };
const drawing = {
  stops: 0,
  stop() {
    this.stops += 1;
  },
};
const cues = { drop() {} };
const state = {};
let statsTimer = null;
let mic = null;
let pc = null;
let channel = null;
let holding = false;
let folds = 0;
const sent = [];
function sendJson(message) {
  sent.push(message);
}
const boards = [];
const scenes = [];
let answers = (picture) => ({ ok: true, kind: picture === null ? null : picture.kind, size: 44 });
let plays = () => true;
let settles = null;
let epoch = 0;
const placed = [];
function moved(next) {
  placed.push(next.scene_id);
}
const staged = Promise.resolve({
  onCheckpoint(callback) {
    settles = callback;
  },
  board: async (picture) => {
    boards.push([now, picture === null ? null : picture.kind]);
    return answers(picture);
  },
  scene: async (scene) => {
    scenes.push([now, scene]);
    return plays(scene);
  },
});
const flush = () => new Promise((resolve) => setImmediate(resolve));
function toggleOutline() {
  folds += 1;
}
function unfold() {}
function closeWait() {}
function showQuestion() {}
function exportSession() {}
function render() {}
const FIXTURE = STATES_JSON;
const parts = (name) => FIXTURE.find((each) => each.name === name).parts;
const outlineOf = (seq, list, lead_ms = 0, settle = false) => ({
  type: "direct.outline", seq, parts: list, lead_ms, settle,
});
const noticeOf = (seq, kind) => ({ type: "direct.notice", seq, kind });
const picture = (name) => FIXTURE.find((each) => each.name === name).picture;
const pictureOf = (seq, shown, lead_ms = 0, settle = false) => ({
  type: "direct.picture", seq, picture: shown, lead_ms, settle,
});
const SCENE_DATA = { format: "motion/1", steps: [{ n: 1 }, { n: 2 }, { n: 3 }] };
const sceneOf = (seq, play, lead_ms = 0, settle = false) => ({
  type: "direct.scene", seq, scene_id: "scene-1", version: seq, data: SCENE_DATA, play, lead_ms,
  settle,
});
const lines = (tag) => partsNav.all().filter((each) => each.tag === tag);
function drawn() {
  return {
    tier: partsNav.dataset.tier ?? null,
    groups: partsNav.children.map((wrap) => [
      wrap.tag,
      wrap.className,
      wrap.children.map((each) => [each.tag, each.className]),
    ]),
    labels: lines("p").map((each) => [each.textContent, each.children.length]),
    items: lines("li").map((each) => ({
      text: each.textContent,
      state: each.dataset.state,
      status: each.dataset.status ?? null,
      current: each.attributes["aria-current"] ?? null,
      inside: each.children.length,
    })),
  };
}
const mode = () => app.dataset.path ?? null;
function key(name) {
  const target = { tagName: "BODY" };
  onKey({ key: name, repeat: false, metaKey: false, ctrlKey: false, altKey: false, target });
}
const report = {};
PAGE_SOURCE
PROBE
console.log(JSON.stringify({ ...report, markup, refused }));
}
"""
DIRECT_STATES = json.loads(
    (Path(__file__).parent / "js" / "fixtures" / "direct_states.json").read_text()
)
DIRECT_NOTICE = "No reply yet. Still trying."
LISTENING_NOTICE = "Still listening. You can type your answer instead."
STOPPED_NOTICE = "The lesson cannot go on. The model refused its key."
DIRECT_HIDES = (".where", ".outline-pop", ".facts", ".question-card", ".loading", ".canvas-wait")


def run_direct(probe: str) -> dict:
    client = CLIENT.read_text()
    visuals = VISUALS.read_text()
    assert visuals.startswith(HOST_IMPORT)
    found = {
        name: re.search(rf"\n(?:const|let) {name} = [^\n]*;\n", client)
        for name in (
            "held",
            "factTimers",
            "pendingState",
            "stateTimer",
            "questionTimer",
            "bargedIn",
            "chain",
            "turns",
            "replyTurn",
            "asked",
            "rows",
        )
    }
    for name in ("outlines", "pictures"):
        found[name] = re.search(
            rf"\nconst {name} = createLatest\(\{{.*?\n\}}\);\n", client, re.DOTALL
        )
    found["composing"] = re.search(
        r"\nconst composing = createComposing\(\{.*?\n\}\);\n", client, re.DOTALL
    )
    for signature in (
        "after(run)",
        "sendLesson(message)",
        "showPicture(payload)",
        "dropHeld()",
        "applyState(payload)",
        "settle(timer)",
        "startTurn(turnId)",
        "leaveOut(line)",
        "showSentence(payload)",
        "release(reason)",
        "endLoading()",
        "showParts(payload)",
        "typed(text)",
        "toggleKeys(open = keys.hidden)",
        "toggleWhere(open = outline.hidden)",
    ):
        found[signature] = re.search(
            rf"\nfunction {re.escape(signature)} \{{.*?\n\}}", client, re.DOTALL
        )
    for name in ("state", "caption", "outline", "picture", "direct.scene", "notice"):
        found[name] = re.search(
            rf'\nonPayload\("{re.escape(name)}", \(payload\) => \{{.*?\n\}}\);',
            client,
            re.DOTALL,
        )
    found["checkpoint"] = re.search(
        r"\nstaged\.then\(\(runtime\) =>\n  runtime\.onCheckpoint\(.*?\n\);\n", client, re.DOTALL
    )
    assert [name for name, each in found.items() if each is None] == []
    page = "".join(each[0] for each in found.values())
    page += f"\nfunction onKey(event) {{{keydown_handler(client)}\n}}\n"
    slots = {
        "LATEST_URL": LATEST.as_uri(),
        "COMPOSE_URL": COMPOSE.as_uri(),
        "PANEL_URL": PANEL.as_uri(),
        "HOST_URL": HOST.as_uri(),
        "STATES_JSON": json.dumps(DIRECT_STATES),
        "VISUALS_SOURCE": from_disk(visuals.removeprefix(HOST_IMPORT)),
        "PAGE_SOURCE": page,
        "PROBE": probe,
    }
    source = re.sub("|".join(slots), lambda slot: slots[slot[0]], DIRECT_HARNESS)
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_outline_panel_draws_the_parts() -> None:
    hostile = [
        {"n": 1, "name": "<img src=x onerror=alert(1)>", "group": "<b>\"&'</b>", "state": "here"},
        {"n": 2, "name": "a < b && b > c", "group": None, "state": "left"},
    ]
    out = run_direct(
        """
receive(outlineOf(1, parts("climbed")));
report.climbed = drawn();
receive(outlineOf(2, HOSTILE));
report.hostile = drawn();
""".replace("HOSTILE", json.dumps(hostile))
    )
    assert out["refused"] == [] and out["markup"] == []
    climbed = next(each for each in DIRECT_STATES if each["name"] == "climbed")["parts"]
    drawn = out["climbed"]
    group = ["div", "parts-group", [["p", "parts-label"], ["ol", "lesson"]]]
    assert drawn["groups"] == [group, group, group]
    names = list(dict.fromkeys(part["group"] for part in climbed))
    assert drawn["labels"] == [[name, 0] for name in names]
    assert len(drawn["labels"]) == 3 and len(drawn["items"]) == 7
    assert [item["text"] for item in drawn["items"]] == [part["name"] for part in climbed]
    states = [part["state"] for part in climbed]
    assert [item["state"] for item in drawn["items"]] == states
    assert sorted(set(states)) == ["here", "left", "passed"]
    assert [item["status"] for item in drawn["items"]] == [
        "done" if each == "passed" else None for each in states
    ]
    assert [item["current"] for item in drawn["items"]] == [
        "step" if each == "here" else None for each in states
    ]
    assert states.count("here") == 1
    assert all(item["inside"] == 0 for item in drawn["items"])
    loose = ["div", "parts-group", [["ol", "lesson"]]]
    assert out["hostile"]["groups"] == [group, loose]
    assert out["hostile"]["labels"] == [[hostile[0]["group"], 0]]
    assert [[item["text"], item["inside"]] for item in out["hostile"]["items"]] == [
        [part["name"], 0] for part in hostile
    ]
    client = CLIENT.read_text()
    body = function_body(client, "showParts(payload)")
    for sink in HTML_SINKS:
        assert not sink.search(body), sink.pattern
    assert 'const partsNav = side.querySelector(".parts");' in client
    assert 'onJson("direct.outline", receive);' in client
    side = side_markup()
    nav = '<nav class="parts" aria-label="Parts of the subject"></nav>'
    assert side.count(nav) == 1 and side.count('class="parts"') == 1
    assert (
        side.index('<div class="outline-pop"')
        < side.index(nav)
        < side.index('<div class="thread">')
    )


def test_outline_takes_the_first_tier_that_fits() -> None:
    out = run_direct("""
const fit = (seq, height) => {
  room = height;
  measured.length = 0;
  scrolled.length = 0;
  receive(outlineOf(seq, parts("climbed")));
  return { tier: partsNav.dataset.tier, measured: [...new Set(measured)], scrolled: [...scrolled] };
};
report.roomy = fit(1, 280);
report.snug = fit(2, 279);
report.dense = fit(3, 200);
report.over = fit(4, 199);
room = 400;
receive(outlineOf(5, parts("climbed")));
report.again = partsNav.dataset.tier;
""")
    assert out["refused"] == []
    assert out["roomy"] == {"tier": "roomy", "measured": ["roomy"], "scrolled": []}
    assert out["snug"] == {"tier": "snug", "measured": ["roomy", "snug"], "scrolled": []}
    assert out["dense"] == {"tier": "dense", "measured": ["roomy", "snug", "dense"], "scrolled": []}
    climbed = next(each for each in DIRECT_STATES if each["name"] == "climbed")["parts"]
    here = next(part["name"] for part in climbed if part["state"] == "here")
    assert out["over"] == {
        "tier": "dense",
        "measured": ["roomy", "snug", "dense"],
        "scrolled": [[here, {"block": "center"}]],
    }
    assert out["again"] == "roomy"
    sheet = stylesheet()
    for tier in ("snug", "dense"):
        assert f'.parts[data-tier="{tier}"] {{' in sheet, tier
    shrinking = css_rule(".parts")
    for prop in ("flex: 0 1 auto;", "min-height: 0;", "overflow-y: auto;"):
        assert prop in shrinking, prop
    assert "flex: 1 0 96px;" in css_rule('.app[data-path="direct"] .thread')


def test_first_direct_outline_enters_direct_mode() -> None:
    out = run_direct("""
report.before = { mode: mode(), loading: loading.hidden };
receive(outlineOf(1, []));
report.entered = { mode: mode(), loading: loading.hidden, stops: drawing.stops, drawn: drawn() };
receive(outlineOf(2, parts("open")));
receive(outlineOf(3, parts("climbed"), 900));
receive(noticeOf(4, "waiting"));
report.shown = { mode: mode(), items: drawn().items.length, stops: drawing.stops };
release("connection closed");
tick(900);
report.left = {
  mode: mode(),
  children: partsNav.children.length,
  notice: directNotice.hidden,
  timers: timers.size,
};
receive(outlineOf(5, parts("open")));
report.again = { mode: mode(), items: drawn().items.length };
""")
    assert out["refused"] == []
    assert out["before"] == {"mode": None, "loading": False}
    empty = {"tier": "roomy", "groups": [], "labels": [], "items": []}
    assert out["entered"] == {"mode": "direct", "loading": True, "stops": 1, "drawn": empty}
    assert out["shown"] == {"mode": "direct", "items": 7, "stops": 1}
    assert out["left"] == {"mode": None, "children": 0, "notice": True, "timers": 0}
    assert out["again"] == {"mode": "direct", "items": 7}
    sheet = stylesheet()
    rules = re.findall(
        r'\n  ((?:\.app\[data-path="direct"\] :is\([^)]*\),?\s*)+) \{([^}]*)\}', sheet
    )
    assert len(rules) == 1
    selectors, body = rules[0]
    assert body.strip() == "display: none;"
    hidden = [
        each.strip()
        for group in re.findall(r":is\(([^)]*)\)", selectors)
        for each in group.split(",")
    ]
    assert sorted(hidden) == sorted(DIRECT_HIDES)
    shown = [
        found.end()
        for found in re.finditer(r"\.canvas\[data-wait=[^{]*\{ display: grid; \}", sheet)
    ]
    assert shown and max(shown) < sheet.index(selectors)
    assert "display: none;" in css_rule('.app:not([data-path="direct"]) .parts')
    index = INDEX.read_text()
    assert "data-path" not in index[index.index("</style>") :]


def test_outline_key_is_quiet_in_direct_mode() -> None:
    out = run_direct("""
const seen = () => ({ folds, open: !outline.hidden, expanded: where.attributes["aria-expanded"] });
side.hidden = false;
toggleWhere(false);
key("o");
report.planned = seen();
receive(outlineOf(1, []));
key("o");
report.direct = seen();
release("connection closed");
side.hidden = false;
key("o");
report.left = seen();
""")
    shut = {"open": False, "expanded": "false"}
    assert out["planned"] == {"folds": 1, **shut}
    assert out["direct"] == {"folds": 1, **shut}
    assert out["left"] == {"folds": 2, **shut}


def test_notice_kinds() -> None:
    out = run_direct("""
const seen = () => ({ line: !directNotice.hidden, chip: liveText.textContent });
report.start = seen();
receive(noticeOf(1, "waiting"));
report.waiting = seen();
receive(noticeOf(2, null));
report.cleared = seen();
receive(noticeOf(3, "waiting"));
receive({ type: "state", seq: 4, state: "listening", interrupted: false, lead_ms: 4000 });
receive(noticeOf(5, "over"));
report.over = seen();
tick(4000);
report.later = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["start"] == {"line": False, "chip": "speaking"}
    assert out["waiting"] == {"line": True, "chip": "speaking"}
    assert out["cleared"] == {"line": False, "chip": "speaking"}
    assert out["over"] == {"line": False, "chip": "lesson over"}
    assert out["later"] == out["over"]
    side = side_markup()
    line = re.search(r'<p class="direct-notice" role="status" hidden>([^<]*)</p>', side)
    assert line is not None and line[1] == DIRECT_NOTICE
    assert side.count("direct-notice") == 1
    assert (
        side.index('<div class="question-card"')
        < line.start()
        < side.index('<div class="side-foot">')
    )
    client = CLIENT.read_text()
    assert 'const directNotice = side.querySelector(".direct-notice");' in client
    assert 'onJson("direct.notice", receive);' in client
    assert DIRECT_NOTICE not in client
    notice, folder = css_rule(".direct-notice"), css_rule(".side-folder")
    for prop in ("font-size: 12.5px;", "color: var(--ink-3);"):
        assert prop in notice and prop in folder, prop


def test_a_notice_leaves_the_thread_where_it_was() -> None:
    probe = """
const notices = [directNotice, listeningNotice, stoppedNotice];
const foot = () => thread.scrollHeight - thread.clientHeight;
let top = 0;
Object.defineProperties(thread, {
  clientHeight: { get: () => (notices.every((each) => each.hidden) ? 400 : 340) },
  scrollHeight: { value: 1200 },
  scrollTop: {
    get: () => Math.min(top, foot()),
    set: (value) => {
      top = Math.max(0, Math.min(value, foot()));
    },
  },
});
const place = () => [thread.scrollTop, foot()];
thread.scrollTop = foot() - ABOVE;
report.start = place();
receive(noticeOf(1, "waiting"));
report.waiting = place();
receive(noticeOf(2, null));
report.cleared = place();
receive(noticeOf(3, "listening"));
report.listening = place();
receive(noticeOf(4, "over"));
report.over = place();
receive(noticeOf(5, "stopped"));
report.stopped = place();
"""
    there = run_direct(probe.replace("ABOVE", "0"))
    above = run_direct(probe.replace("ABOVE", "200"))
    for out in (there, above):
        assert out["refused"] == [] and out["markup"] == []
        for shown in ("waiting", "listening", "stopped"):
            assert out[shown][1] == 860, shown
        for hidden in ("start", "cleared", "over"):
            assert out[hidden][1] == 800, hidden
    for step in ("start", "waiting", "cleared", "listening", "over", "stopped"):
        assert there[step][0] == there[step][1], step
        assert above[step][0] == 600, step


def test_the_listening_notice_has_its_words() -> None:
    out = run_direct("""
const seen = () => ({ listening: !listeningNotice.hidden, waiting: !directNotice.hidden });
report.start = seen();
receive(noticeOf(1, "listening"));
report.up = seen();
receive(noticeOf(2, null));
report.cleared = seen();
receive(noticeOf(3, "waiting"));
receive(noticeOf(4, "listening"));
report.swapped = seen();
receive(noticeOf(5, "waiting"));
report.back = seen();
receive(noticeOf(6, "listening"));
receive(noticeOf(7, "late"));
report.unknown = seen();
release("connection closed");
report.left = seen();
receive(noticeOf(8, "listening"));
receive(noticeOf(9, "over"));
report.over = { ...seen(), chip: liveText.textContent };
""")
    assert out["markup"] == []
    assert out["refused"] == ["visual payload rejected: bad kind"]
    hidden = {"listening": False, "waiting": False}
    assert out["start"] == hidden
    assert out["up"] == {"listening": True, "waiting": False}
    assert out["cleared"] == hidden
    assert out["swapped"] == {"listening": True, "waiting": False}
    assert out["back"] == {"listening": False, "waiting": True}
    assert out["unknown"] == {"listening": True, "waiting": False}
    assert out["left"] == hidden
    assert out["over"] == {**hidden, "chip": "lesson over"}
    side = side_markup()
    line = re.search(r'<p class="listening-notice" role="status" hidden>([^<]*)</p>', side)
    assert line is not None and line[1] == LISTENING_NOTICE
    assert "listening" in line[1].lower() and "type" in line[1].lower()
    assert side.count("listening-notice") == 1
    assert (
        side.index('<p class="direct-notice"')
        < line.start()
        < side.index('<div class="side-foot">')
    )
    client = CLIENT.read_text()
    assert 'const listeningNotice = side.querySelector(".listening-notice");' in client
    assert LISTENING_NOTICE not in client
    assert "\n  .listening-notice,\n  .direct-notice {" in stylesheet()


def test_composing_is_sent_only_on_the_direct_path() -> None:
    out = run_direct("""
channel = { readyState: "open" };
typed("the");
tick(60000);
report.planned = { sent: sent.splice(0), on: composing.sent(), timers: timers.size };
receive(outlineOf(1, []));
typed("the l");
typed("the le");
report.direct = sent.splice(0);
typed("");
report.emptied = sent.splice(0);
typed("the left one");
tick(59999);
report.waiting = sent.splice(0);
tick(1);
report.stale = sent.splice(0);
typed("the left one, I think");
channel = { readyState: "closed" };
release("connection closed");
channel = { readyState: "open" };
tick(60000);
report.left = { sent: sent.splice(0), on: composing.sent(), timers: timers.size };
typed("the right one");
report.after = sent.splice(0);
receive(outlineOf(2, []));
typed("the right one, then");
report.again = sent.splice(0);
""")
    assert out["refused"] == [] and out["markup"] == []
    on, off = ({"type": "composing", "on": flag} for flag in (True, False))
    assert out["planned"] == {"sent": [], "on": False, "timers": 0}
    assert out["direct"] == [on]
    assert out["emptied"] == [off]
    assert out["waiting"] == [on]
    assert out["stale"] == [off]
    assert out["left"] == {"sent": [on], "on": False, "timers": 0}
    assert out["after"] == []
    assert out["again"] == [on]
    client = CLIENT.read_text()
    assert 'say.addEventListener("input", () => typed(say.value));' in client
    submit = say_handler(client)
    assert submit.index('sendJson({ type: "say", text })') < submit.index('typed("")')
    assert submit.index('say.value = ""') < submit.index('typed("")')
    assert client.count("composing.input(") == 2
    assert "\n  send: sendLesson,\n" in client


def test_a_state_after_the_lesson_is_over_leaves_the_chip() -> None:
    out = run_direct("""
const dimmed = [];
thread.querySelector = (selector) => ({
  classList: { remove: (name) => dimmed.push([selector, name]) },
});
const seen = () => [liveText.textContent, dimmed.length, timers.size];
const stateOf = (seq, word, lead_ms) => ({
  type: "state", seq, state: word, interrupted: false, lead_ms,
});
receive(stateOf(1, "listening", 4000));
receive(noticeOf(2, "over"));
report.over = seen();
tick(4000);
report.waited = seen();
receive(stateOf(3, "listening", 0));
report.at_once = seen();
receive(stateOf(4, "speaking", 4000));
tick(4000);
report.after_its_lead = seen();
receive({ ...stateOf(5, "listening", 0), interrupted: true });
report.interrupted = seen();
report.dimmed = dimmed[0];
""")
    assert out["refused"] == [] and out["markup"] == []
    moments = ("over", "waited", "at_once", "after_its_lead", "interrupted")
    assert [out[each][0] for each in moments] == ["lesson over"] * 5
    assert out["over"][1:] == [1, 1]
    assert out["waited"][1:] == [2, 0]
    assert out["at_once"][1:] == [3, 0]
    assert out["after_its_lead"][1:] == [3, 0]
    assert out["interrupted"][1:] == [4, 0]
    assert out["dimmed"] == [".now", "now"]


def test_the_over_notice_dims_the_last_sentence() -> None:
    out = run_direct("""
const seen = () => ({
  bright: thread.all().filter((each) => each.classList.contains("now")).map((each) => each.textContent),
  chip: liveText.textContent,
});
receive({ type: "state", seq: 1, state: "speaking", interrupted: false, lead_ms: 0 });
receive({
  type: "caption", seq: 2, turn_id: "turn-1", text: "That is the whole idea.", lead_ms: 0,
  scene_id: null,
});
tick(0);
report.spoken = seen();
receive(noticeOf(3, "waiting"));
report.waiting = seen();
receive(noticeOf(4, "over"));
report.over = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["spoken"] == {"bright": ["That is the whole idea."], "chip": "speaking"}
    assert out["waiting"] == out["spoken"]
    assert out["over"] == {"bright": [], "chip": "lesson over"}


def test_the_over_notice_disables_the_say_box() -> None:
    out = run_direct("""
const seen = () => ({ off: say.disabled, mark: app.dataset.lesson ?? null });
report.start = seen();
receive(noticeOf(1, "waiting"));
receive(noticeOf(2, "listening"));
receive(noticeOf(3, null));
report.live = seen();
receive(noticeOf(4, "over"));
report.over = seen();
receive({ type: "state", seq: 5, state: "listening", interrupted: false, lead_ms: 0 });
receive(noticeOf(6, null));
report.later = seen();
release("connection closed");
report.left = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    live = {"off": False, "mark": None}
    assert out["start"] == live and out["live"] == live
    assert out["over"] == {"off": True, "mark": "over"}
    assert out["later"] == out["over"]
    assert out["left"] == live
    say = re.search(r'<input id="say"[^>]*>', side_markup())
    assert say is not None and "disabled" not in say[0]
    assert "opacity: 0.5;" in css_rule("#say:disabled")


def test_the_stopped_notice_disables_the_say_box() -> None:
    out = run_direct("""
const seen = () => ({
  off: say.disabled,
  stopped: !stoppedNotice.hidden,
  waiting: !directNotice.hidden,
  listening: !listeningNotice.hidden,
  chip: liveText.textContent,
  mark: app.dataset.lesson ?? null,
});
report.start = seen();
receive(noticeOf(1, "waiting"));
receive(noticeOf(2, "stopped"));
report.stopped = seen();
receive({ type: "state", seq: 3, state: "thinking", interrupted: false, lead_ms: 0 });
report.later = seen();
release("connection closed");
report.left = seen();
receive(noticeOf(4, "listening"));
report.next = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    live = {"off": False, "stopped": False, "waiting": False, "listening": False}
    assert out["start"] == {**live, "chip": "speaking", "mark": None}
    assert out["stopped"] == {
        **live,
        "off": True,
        "stopped": True,
        "chip": "lesson over",
        "mark": "over",
    }
    assert out["later"] == out["stopped"]
    assert out["left"] == {**live, "chip": "listening", "mark": None}
    assert out["next"] == {**live, "listening": True, "chip": "listening", "mark": None}
    side = side_markup()
    line = re.search(r'<p class="stopped-notice" role="status" hidden>([^<]*)</p>', side)
    assert line is not None and line[1] == STOPPED_NOTICE
    assert side.count("stopped-notice") == 1
    assert (
        side.index('<p class="listening-notice"')
        < line.start()
        < side.index('<div class="side-foot">')
    )
    client = CLIENT.read_text()
    assert 'const stoppedNotice = side.querySelector(".stopped-notice");' in client
    assert STOPPED_NOTICE not in client
    assert "\n  .stopped-notice,\n  .listening-notice,\n  .direct-notice {" in stylesheet()


def test_the_over_chip_shows_no_moving_bars() -> None:
    out = run_direct("""
const mark = () => app.dataset.lesson ?? null;
report.start = mark();
receive(noticeOf(1, "waiting"));
report.waiting = mark();
receive(noticeOf(2, null));
report.cleared = mark();
receive(noticeOf(3, "over"));
report.over = mark();
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["start"] is None and out["waiting"] is None and out["cleared"] is None
    assert out["over"] == "over"
    assert css_rule('.app[data-lesson="over"] .bars').strip() == "display: none;"
    sheet = stylesheet()
    assert sheet.count("data-lesson") == 1
    assert "animation: bar 0.9s ease-in-out infinite;" in css_rule(".bars i")
    index = INDEX.read_text()
    markup = index[index.index('<div class="app">') :]
    assert "data-lesson" not in markup
    assert markup.count('class="bars"') == 1
    assert '<span class="chip live"><span class="bars">' in side_markup()
    assert 'const app = document.querySelector(".app");' in CLIENT.read_text()


def test_leaving_the_lesson_gives_the_chip_back() -> None:
    out = run_direct("""
const seen = () => ({ chip: liveText.textContent, mark: app.dataset.lesson ?? null });
receive(noticeOf(1, "over"));
report.over = seen();
release("connection closed");
report.left = seen();
receive({ type: "state", seq: 2, state: "thinking", interrupted: false, lead_ms: 0 });
report.next = seen();
receive({ type: "state", seq: 3, state: "speaking", interrupted: false, lead_ms: 4000 });
tick(4000);
report.led = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["left"] == {"chip": "listening", "mark": None}
    assert out["over"] == {"chip": "lesson over", "mark": "over"}
    assert out["next"] == {"chip": "thinking", "mark": None}
    assert out["led"] == {"chip": "speaking", "mark": None}


def test_picture_waits_for_its_lead_then_reports() -> None:
    hostile = {"kind": "chain", "steps": ["<img src=x onerror=alert(1)>", "a < b && b > c"]}
    out = run_direct(
        """
channel = { readyState: "open" };
const seen = () => ({ boards: [...boards], sent: [...sent] });
receive(pictureOf(3, picture("open"), 500));
tick(499);
await flush();
report.early = seen();
tick(1);
await flush();
report.due = seen();
receive(pictureOf(4, picture("climbed"), 800));
receive(pictureOf(5, null, 0, true));
await flush();
report.settled = seen();
tick(800);
await flush();
report.later = seen();
receive(pictureOf(2, picture("chain")));
await flush();
report.stale = seen();
answers = () => ({ ok: false, reason: "surface" });
receive(pictureOf(6, picture("chain")));
answers = () => ({ outcome: "dropped", reason: "invalid", position: null, report: null });
receive(pictureOf(7, HOSTILE));
answers = () => ({ error: "disposed" });
receive(pictureOf(8, picture("open")));
await flush();
report.failed = seen();
boards.length = 0;
sent.length = 0;
answers = (shown) => ({ ok: true, kind: shown.kind, size: 44 });
receive(pictureOf(9, picture("climbed"), 300));
release("connection closed");
tick(300);
await flush();
report.left = { ...seen(), timers: timers.size };
receive(pictureOf(10, picture("open")));
await flush();
report.again = seen();
channel = { readyState: "closed" };
receive(pictureOf(11, picture("open")));
await flush();
report.shut = seen();
""".replace("HOSTILE", json.dumps({**hostile, "mark": None}))
    )
    assert out["refused"] == [] and out["markup"] == []
    drawn = [{"type": "direct.drawn", "seq": 3, "ok": True}]
    assert out["early"] == {"boards": [], "sent": []}
    assert out["due"] == {"boards": [[500, "array"]], "sent": drawn}
    drawn.append({"type": "direct.drawn", "seq": 5, "ok": True})
    cleared = {"boards": [[500, "array"], [500, None]], "sent": drawn}
    assert out["settled"] == cleared
    assert out["later"] == cleared
    assert out["stale"] == cleared
    assert out["failed"]["boards"][2:] == [[1300, "chain"], [1300, "chain"], [1300, "array"]]
    assert out["failed"]["sent"][2:] == [
        {"type": "direct.drawn", "seq": seq, "ok": False} for seq in (6, 7, 8)
    ]
    assert out["left"] == {"boards": [], "sent": [], "timers": 0}
    again = {"boards": [[1600, "array"]], "sent": [{"type": "direct.drawn", "seq": 10, "ok": True}]}
    assert out["again"] == again
    assert out["shut"] == {"boards": [*again["boards"], [1600, "array"]], "sent": again["sent"]}
    client = CLIENT.read_text()
    assert 'onJson("direct.picture", receive);' in client
    assert "pictures.drop();" in function_body(client, "release(reason)")
    body = function_body(client, "showPicture(payload)")
    assert body.index("runtime.board(payload.picture, payload.settle)") < body.index("after(")
    assert body.index("after(") < body.index("sendLesson(")
    for sink in HTML_SINKS:
        assert not sink.search(body), sink.pattern


def test_a_scene_is_held_by_its_lead() -> None:
    out = run_direct("""
channel = { readyState: "open" };
const seen = () => ({
  scenes: scenes.map(([at, scene]) => [at, scene.version, scene.play]),
  boards: [...boards],
});
receive(sceneOf(3, 1, 300));
tick(299);
await flush();
report.early = seen();
tick(1);
await flush();
report.due = seen();
report.handed = scenes[0][1];
receive(sceneOf(4, 2, 400));
receive(pictureOf(5, picture("open")));
await flush();
tick(400);
await flush();
report.pictured = seen();
receive(pictureOf(6, picture("climbed"), 400));
receive(sceneOf(7, 2));
await flush();
tick(400);
await flush();
report.scened = seen();
receive(sceneOf(8, 3, 500));
receive(pictureOf(9, picture("chain"), 500));
receive(sceneOf(10, null, 0, true));
await flush();
report.settled = { ...seen(), timers: timers.size };
tick(500);
await flush();
report.later = seen();
receive(sceneOf(11, 2, 300));
release("connection closed");
tick(300);
await flush();
report.left = { ...seen(), timers: timers.size };
receive(sceneOf(12, 1));
await flush();
report.again = seen();
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["early"] == {"scenes": [], "boards": []}
    assert out["due"] == {"scenes": [[300, 3, 1]], "boards": []}
    assert out["handed"] == {
        "scene_id": "scene-1",
        "version": 3,
        "data": {"format": "motion/1", "steps": [{"n": 1}, {"n": 2}, {"n": 3}]},
        "play": 1,
    }
    pictured = {"scenes": [[300, 3, 1]], "boards": [[300, "array"]]}
    assert out["pictured"] == pictured
    scened = {"scenes": [[300, 3, 1], [700, 7, 2]], "boards": pictured["boards"]}
    assert out["scened"] == scened
    settled = {"scenes": [*scened["scenes"], [1100, 10, None]], "boards": pictured["boards"]}
    assert out["settled"] == {**settled, "timers": 0}
    assert out["later"] == settled
    assert out["left"] == {**settled, "timers": 0}
    assert out["again"] == {**settled, "scenes": [*settled["scenes"], [1900, 12, 1]]}
    client = CLIENT.read_text()
    assert 'onJson("direct.scene", receive);' in client


def test_the_page_acks_a_scene() -> None:
    out = run_direct("""
channel = { readyState: "open" };
const framed = [];
plays = () => new Promise((resolve) => framed.push(resolve));
receive(sceneOf(3, 1));
receive(pictureOf(4, picture("open")));
await flush();
report.waiting = { asked: scenes.length, boards: boards.length, sent: [...sent] };
framed[0](true);
await flush();
report.acked = [...sent];
receive(sceneOf(5, 2));
receive(sceneOf(6, null, 0, true));
await flush();
framed[2](true);
await flush();
report.held = sent.length;
framed[1](false);
await flush();
report.failed = sent.slice(2);
plays = () => false;
receive(sceneOf(7, 3));
await flush();
report.dropped = sent.slice(4);
channel = { readyState: "closed" };
plays = () => true;
receive(sceneOf(8, 1));
await flush();
report.shut = { asked: scenes.length, sent: sent.length };
""")
    assert out["refused"] == [] and out["markup"] == []
    assert out["waiting"] == {"asked": 1, "boards": 1, "sent": []}
    assert out["acked"] == [
        {"type": "direct.drawn", "seq": 3, "ok": True},
        {"type": "direct.drawn", "seq": 4, "ok": True},
    ]
    assert out["held"] == 2
    assert out["failed"] == [
        {"type": "direct.drawn", "seq": 5, "ok": False},
        {"type": "direct.drawn", "seq": 6, "ok": True},
    ]
    assert out["dropped"] == [{"type": "direct.drawn", "seq": 7, "ok": False}]
    assert out["shut"] == {"asked": 5, "sent": 5}
    body = function_body(CLIENT.read_text(), "showPicture(payload)")
    assert body.index("runtime.scene(") < body.index("after(")


def test_the_direct_path_sends_no_checkpoint() -> None:
    out = run_direct("""
channel = { readyState: "open" };
const settled = (scene_id) => ({
  scene_id, version: 3, step: 1, revision: 2, dials: {}, live: {}, handed: null, owner_rev: 0,
});
await flush();
settles(settled("planned"));
await flush();
report.planned = sent.splice(0);
receive(outlineOf(1, parts("climbed")));
receive(sceneOf(3, 1));
await flush();
settles(settled("scene-1"));
settles(settled(null));
await flush();
report.direct = sent.splice(0);
release("connection closed");
channel = { readyState: "open" };
settles(settled("again"));
await flush();
report.left = sent.splice(0);
report.placed = placed;
""")
    assert out["refused"] == [] and out["markup"] == []
    checkpoint = {"type": "lesson.checkpoint", "epoch": 0, "version": 3, "step": 1, "revision": 2}
    assert out["planned"] == [{**checkpoint, "scene_id": "planned"}]
    assert out["direct"] == [{"type": "direct.drawn", "seq": 3, "ok": True}]
    assert out["left"] == [{**checkpoint, "scene_id": "again"}]
    assert out["placed"] == ["planned", "scene-1", None, "again"]


STAGE_BOARD_HARNESS = """
import { createEntry, layoutPicture } from "BOARD_URL";
import { createGlyphCache } from "GLYPHS_URL";
import { createSurface } from "SURFACE_URL";
import { fixedTypeset, manualClock } from "DOUBLES_URL";
const THEME = THEME_JSON;
const FIXTURE = STATES_JSON;
const picture = (name) => FIXTURE.find((each) => each.name === name).picture;
const frames = [];
const painter = {
  begin() {
    frames.push(0);
  },
  path() {
    frames[frames.length - 1] += 1;
  },
  end() {},
};
const typeset = fixedTypeset();
const report = {};
const createBoard = (stage) => {
  const entry = createEntry({ ...stage, clock: manualClock() });
  return (picture) => entry(picture, true);
};
PROBE
console.log(JSON.stringify(report));
"""


def run_stage_board(probe: str) -> dict:
    page = (CLIENT_ROOT / "motion" / "page.mjs").read_text()
    assert 'if (op === "board") return board(args.picture, args.settle);' in page
    assert "const board = createEntry({ surface, theme, typeset, clock: ticker });" in page
    motion = CLIENT_ROOT / "motion"
    slots = {
        "BOARD_URL": BOARD.as_uri(),
        "GLYPHS_URL": (motion / "glyphs.mjs").as_uri(),
        "SURFACE_URL": (motion / "surface.mjs").as_uri(),
        "DOUBLES_URL": (Path(__file__).parent / "js" / "doubles.mjs").as_uri(),
        "THEME_JSON": THEME_PATH.read_text(),
        "STATES_JSON": json.dumps(DIRECT_STATES),
        "PROBE": probe,
    }
    source = re.sub("|".join(slots), lambda slot: slots[slot[0]], STAGE_BOARD_HARNESS)
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_stage_page_puts_a_picture_on_the_surface_and_takes_it_off() -> None:
    out = run_stage_board("""
const surface = createSurface({ painter, theme: THEME });
const board = createBoard({ surface, theme: THEME, typeset });
const dot = { kind: "dot", at: [0, 0], size: "thin", role: "primary", opacity: 1 };
surface.put("scene:1", dot);
const seen = () => ({
  held: surface.held().filter((id) => id.startsWith("board:")).length,
  other: surface.held().filter((id) => !id.startsWith("board:")),
  presents: frames.length,
  paths: frames.at(-1),
});
const laid = (name) => layoutPicture(picture(name), { theme: THEME, glyphs: createGlyphCache(typeset) });
report.sizes = [laid("open").size, laid("climbed").size];
report.records = [laid("open").records.length, laid("climbed").records.length];
report.array = [board(picture("open")), seen()];
report.table = [board(picture("climbed")), seen()];
report.cleared = [board(null), seen()];
report.again = [board(null), seen()];
""")
    array, table = out["records"]
    assert array > 0 and table > array
    assert out["array"] == [
        {"ok": True, "kind": "array", "size": out["sizes"][0]},
        {"held": array, "other": ["scene:1"], "presents": 1, "paths": array + 2},
    ]
    assert out["table"] == [
        {"ok": True, "kind": "table", "size": out["sizes"][1]},
        {"held": table, "other": ["scene:1"], "presents": 2, "paths": table + 2},
    ]
    assert out["cleared"] == [
        {"ok": True, "kind": None, "size": None},
        {"held": 0, "other": ["scene:1"], "presents": 3, "paths": 2},
    ]
    assert out["again"] == [out["cleared"][0], {**out["cleared"][1], "presents": 4}]


def test_stage_page_answers_a_refused_put_and_leaves_the_stage_empty() -> None:
    out = run_stage_board("""
const plain = { ...THEME, roles: ["primary", "muted"] };
const surface = createSurface({ painter, theme: plain });
const board = createBoard({ surface, theme: plain, typeset });
const climbed = picture("climbed");
const seen = () => ({ held: surface.held().length, presents: frames.length, paths: frames.at(-1) });
report.unmarked = [board({ ...climbed, mark: null }).ok, seen().held > 0];
report.refused = [board(climbed), seen()];
report.after = [board({ ...climbed, mark: null }).ok, seen().held > 0];
const broken = createBoard({
  surface: { ...surface, put() { throw new TypeError("not a surface failure"); } },
  theme: plain,
  typeset,
});
try {
  broken(climbed);
} catch (error) {
  report.thrown = error.name;
}
""")
    assert out["unmarked"] == [True, True]
    assert out["refused"] == [
        {"ok": False, "reason": "surface"},
        {"held": 0, "presents": 2, "paths": 0},
    ]
    assert out["after"] == [True, True]
    assert out["thrown"] == "TypeError"


def test_stage_page_keeps_the_picture_that_is_up_when_a_layout_throws() -> None:
    out = run_stage_board("""
const surface = createSurface({ painter, theme: THEME });
let torn = false;
const board = createBoard({
  surface,
  theme: THEME,
  typeset(input) {
    if (torn) throw new RangeError("typeset tore");
    return typeset(input);
  },
});
report.drawn = board(picture("open")).ok;
report.up = surface.held();
torn = true;
try {
  report.answered = board(picture("climbed"));
} catch (error) {
  report.thrown = error.name;
}
report.kept = surface.held();
""")
    assert out["drawn"] is True
    assert len(out["up"]) > 0
    assert "answered" not in out
    assert out["thrown"] == "RangeError"
    assert out["kept"] == out["up"]
