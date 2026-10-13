import json
import re
import subprocess

from tutor.signaling import CLIENT_ROOT

CLIENT = CLIENT_ROOT / "client.js"
VISUALS = CLIENT_ROOT / "visuals.js"
FRAME = CLIENT_ROOT / "frame.html"
INDEX = CLIENT_ROOT / "index.html"
VISUAL_CHECK = CLIENT_ROOT / "visual_check.html"
CUES = CLIENT_ROOT / "cues.js"
MOTION = sorted((CLIENT_ROOT / "motion").glob("*.mjs"))
HOST = CLIENT_ROOT / "motion" / "host.mjs"
GUARDED = [CLIENT, VISUALS, FRAME, CUES, *MOTION]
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
    for kind in ("caption", "transcript"):
        handler = re.search(
            rf'onPayload\("{kind}", \(payload\) => \{{(.*?)\n\}}\);', client, re.DOTALL
        )
        assert handler is not None, kind
        assert "textContent" in handler[1], kind
        for sink in HTML_SINKS:
            assert not sink.search(handler[1]), (kind, sink.pattern)


def test_history_entries_are_rebuilt_from_stored_payloads() -> None:
    visuals = VISUALS.read_text()
    assert "history.push(" in visuals
    receive = re.search(r"export function receive\(payload\) \{(.*?)\n\}", visuals, re.DOTALL)
    show = re.search(r"export function show\(i\) \{(.*?)\n\}", visuals, re.DOTALL)
    assert receive is not None and show is not None
    assert "render(payload)" in receive[1]
    assert "render(history[i].payload)" in show[1]
    client = CLIENT.read_text()
    assert re.search(r'addEventListener\("click",\s*\(\)\s*=>\s*show\(\w+\)\)', client)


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
    assert '"state": ["type", "seq", "state", "interrupted"]' in keys[1]
    assert '"caption": ["type", "seq", "turn_id", "text", "lead_ms"]' in keys[1]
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
    assert "said.scrollTop = said.scrollHeight" in handler[1]


def test_held_captions_drop_only_on_an_interrupted_state() -> None:
    client = CLIENT.read_text()
    state = re.search(r'onPayload\("state", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert state is not None
    assert re.search(r"if \(payload\.interrupted\) dropHeld\(\);", state[1])
    assert state[1].count("dropHeld()") == 1
    transcript = re.search(
        r'onPayload\("transcript", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL
    )
    assert transcript is not None
    assert "startTurn(payload.turn_id)" in transcript[1]


def test_a_natural_listening_state_waits_for_the_held_captions() -> None:
    client = CLIENT.read_text()
    state = re.search(r'onPayload\("state", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    caption = re.search(r'onPayload\("caption", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    drop = re.search(r"function dropHeld\(\) \{(.*?)\n\}", client, re.DOTALL)
    assert state is not None and caption is not None and drop is not None
    assert 'payload.state === "listening" && !payload.interrupted && held.size > 0' in state[1]
    assert "pendingState = payload" in state[1]
    stash = state[1].index("pendingState = payload")
    assert state[1].index("if (payload.interrupted) dropHeld();") < stash
    assert state[1].count("applyState(payload)") == 1
    assert "liveText.textContent" not in state[1]
    assert "held.size === 0 && pendingState !== null" in caption[1]
    assert "applyState(pendingState)" in caption[1]
    assert "pendingState = null" in drop[1]


def test_the_reply_card_replaces_the_caption_line() -> None:
    index = INDEX.read_text()
    client = CLIENT.read_text()
    assert 'class="reply"' in index and 'class="you"' in index and 'class="said"' in index
    assert 'class="caption"' not in index
    assert ".caption" not in index and ".caption" not in client
    assert "max-height: 4.5em" in index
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
    assert sheet[1][reduced.end() :].strip() == ""
    for selector in (".canvas iframe {", ".canvas iframe.landing {"):
        assert sheet[1].index(selector) < reduced.start(), selector


def test_the_canvas_and_the_caption_sit_on_the_stage_with_no_card() -> None:
    sheet = re.search(r"<style>(.*?)</style>", INDEX.read_text(), re.DOTALL)
    assert sheet is not None
    canvas = re.search(r"\n  \.canvas \{(.*?)\n  \}", sheet[1], re.DOTALL)
    reply = re.search(r"\n  \.reply \{(.*?)\n  \}", sheet[1], re.DOTALL)
    assert canvas is not None and reply is not None
    for prop in ("background", "box-shadow", "border-radius", "max-width"):
        assert prop not in canvas[1], prop
    for prop in ("background", "box-shadow", "border-radius"):
        assert prop not in reply[1], prop
    assert ".reply.speaking" not in sheet[1]


def test_the_caption_sits_between_the_drawing_and_the_typed_line() -> None:
    index = INDEX.read_text()
    stage = index[index.index('class="stage"') :]
    canvas = stage.index('class="canvas"')
    reply = stage.index('class="reply"')
    say = stage.index('id="say"')
    assert canvas < reply < say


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
    assert CLIENT.read_text().count("say.addEventListener(") == 1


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
    index = INDEX.read_text()
    keys = re.search(r'<p class="keys">(.*?)</p>', index)
    assert keys is not None
    for key in ("t", "d", "e", "m"):
        assert f"<span><kbd>{key}</kbd>" in keys[1], key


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
    assert "grid-template-rows: auto minmax(0, 1fr) auto" in index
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
    assert re.search(r'case "lesson\.scene":\s*store\(payload\);', receive[1])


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
function mountRuntime(container, { clock, theme, scheme }) {
  const at = mounts.length;
  mounts.push({ clock, theme, scheme });
  return {
    command: async (name, args) => {
      commands.push([at, name, args]);
      return {};
    },
    dispose: async () => {
      commands.push([at, "dispose", null]);
    },
  };
}
const flush = () => new Promise((resolve) => setImmediate(resolve));
const report = (value) => console.log(JSON.stringify(value));
function scene(scene_id, version, seq) {
  return {
    type: "lesson.scene", seq, scene_id, version,
    data: { format: "motion/1", board: "single", version }, say: ["one", "two", "three"],
  };
}
"""


def run_visuals(probe: str) -> object:
    text = VISUALS.read_text()
    assert text.startswith(HOST_IMPORT)
    source = VISUALS_HARNESS + text.removeprefix(HOST_IMPORT) + probe
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def held(scene_id: str, version: int) -> dict[str, object]:
    return {
        "scene_id": scene_id,
        "version": version,
        "data": {"format": "motion/1", "board": "single", "version": version},
    }


CUE_HARNESS = """
const timers = new Map();
let nextTimer = 0;
const sent = [];
const applied = [];
const cues = createCues({
  setTimer: (run, ms) => {
    nextTimer += 1;
    timers.set(nextTimer, { run, ms });
    return nextTimer;
  },
  clearTimer: (id) => timers.delete(id),
  send: (message) => sent.push(message),
  apply: (position) => applied.push(position),
  version: () => 0,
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
        "\nconsole.log(JSON.stringify({ sent, applied, held: cues.held(), "
        "timers: [...timers.keys()], position: cues.position() }));"
    )
    source = CUES.read_text() + CUE_HARNESS + probe + report
    run = subprocess.run(
        ["node", "--input-type=module", "-e", source], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def ack(
    cue_id: int,
    outcome: str,
    reason: str | None,
    scene: str | None,
    step: int,
    revision: int,
    barrier: int = 0,
) -> dict[str, object]:
    return {
        "type": "lesson.ack",
        "epoch": 1,
        "barrier": barrier,
        "cue_id": cue_id,
        "outcome": outcome,
        "reason": reason,
        "scene_id": scene,
        "step": step,
        "revision": revision,
    }


def test_a_cue_fires_at_its_lead_acks_its_position_and_the_settled_page_checkpoints() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
cues.hold(cue({ cue_id: 2, chunk_id: 2, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(1);
elapse(2);
""")
    assert out["sent"] == [
        ack(1, "fired", None, "ratio", 1, 1),
        ack(2, "fired", None, "ratio", 2, 2),
        {
            "type": "lesson.checkpoint",
            "epoch": 1,
            "scene_id": "ratio",
            "version": 0,
            "step": 2,
            "revision": 2,
        },
    ]
    assert [(p["scene_id"], p["step"]) for p in out["applied"]] == [("ratio", 1), ("ratio", 2)]
    assert out["held"] == [] and out["timers"] == []


def test_a_later_timer_fires_the_earlier_held_cue_first() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, lead_ms: 900, tag: OPEN }));
cues.hold(cue({ cue_id: 2, lead_ms: 300, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(2);
""")
    assert [(m["cue_id"], m["outcome"]) for m in out["sent"] if m["type"] == "lesson.ack"] == [
        (1, "fired"),
        (2, "fired"),
    ]
    assert out["timers"] == []


def test_a_cue_the_page_cannot_take_is_dropped_with_its_reason() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, epoch: 2, tag: OPEN }));
cues.hold(cue({ cue_id: 2, barrier: 1, tag: OPEN }));
cues.hold(cue({ cue_id: 3, revision: 4, tag: OPEN }));
cues.hold(cue({ cue_id: 4, tag: OPEN }));
cues.hold(cue({ cue_id: 5, scene_id: "clip", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 6, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 1 } }));
elapse(6);
""")
    acks = [
        (m["cue_id"], m["outcome"], m["reason"]) for m in out["sent"] if m["type"] == "lesson.ack"
    ]
    assert acks == [
        (1, "dropped", "stale_epoch"),
        (2, "dropped", "stale_barrier"),
        (3, "dropped", "stale_revision"),
        (4, "fired", None),
        (5, "dropped", "stale_revision"),
        (6, "dropped", "range"),
    ]
    assert out["position"] == {"scene_id": "ratio", "step": 1, "revision": 1}


def test_a_sync_drops_every_held_cue_then_reports_the_page_and_adopts_the_barrier() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
elapse(1);
cues.hold(cue({ cue_id: 2, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 3, scene_id: "ratio", revision: 2, tag: { kind: "step", n: 3 } }));
cues.sync({ epoch: 2, barrier: 1 });
cues.sync({ epoch: 1, barrier: 1 });
cues.hold(cue({ cue_id: 4, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.hold(cue({ cue_id: 5, barrier: 1, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(5);
""")
    assert [m["type"] for m in out["sent"]] == [
        "lesson.ack",
        "lesson.checkpoint",
        "lesson.ack",
        "lesson.ack",
        "lesson.synced",
        "lesson.ack",
        "lesson.ack",
        "lesson.checkpoint",
    ]
    assert out["sent"][2] == ack(2, "dropped", "barrier", "ratio", 1, 1)
    assert out["sent"][3] == ack(3, "dropped", "barrier", "ratio", 1, 1)
    assert out["sent"][4] == {
        "type": "lesson.synced",
        "epoch": 1,
        "barrier": 1,
        "scene_id": "ratio",
        "step": 1,
        "revision": 1,
        "last_cue": 1,
    }
    assert out["sent"][5] == ack(4, "dropped", "stale_barrier", "ratio", 1, 1)
    assert out["sent"][6] == ack(5, "fired", None, "ratio", 2, 2, barrier=1)
    assert out["timers"] == []


def test_a_drop_acks_every_held_cue_and_an_attach_starts_the_page_clean() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
elapse(1);
cues.hold(cue({ cue_id: 2, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
cues.drop("barrier");
cues.attach(2);
""")
    assert out["sent"][-1] == ack(2, "dropped", "barrier", "ratio", 1, 1)
    assert out["held"] == [] and out["timers"] == []
    assert out["position"] == {"scene_id": None, "step": 0, "revision": 0}


def test_after_a_restore_every_cue_is_refused_until_the_next_sync() -> None:
    out = run_cues("""
cues.attach(1);
cues.hold(cue({ cue_id: 1, tag: OPEN }));
elapse(1);
cues.hold(cue({ cue_id: 2, scene_id: "ratio", revision: 1, tag: { kind: "step", n: 2 } }));
elapse(2);
cues.restore({ scene_id: "ratio", step: 1, revision: 2 });
cues.hold(cue({ cue_id: 3, scene_id: "ratio", revision: 2, tag: { kind: "step", n: 2 } }));
elapse(3);
cues.sync({ epoch: 1, barrier: 1 });
cues.hold(cue({ cue_id: 4, barrier: 1, scene_id: "ratio", revision: 2, tag: { kind: "step", n: 2 } }));
elapse(4);
""")
    assert [m["type"] for m in out["sent"]] == [
        "lesson.ack",
        "lesson.checkpoint",
        "lesson.ack",
        "lesson.checkpoint",
        "lesson.checkpoint",
        "lesson.ack",
        "lesson.synced",
        "lesson.ack",
        "lesson.checkpoint",
    ]
    assert out["sent"][4] == {
        "type": "lesson.checkpoint",
        "epoch": 1,
        "scene_id": "ratio",
        "version": 0,
        "step": 1,
        "revision": 2,
    }
    assert out["sent"][5] == ack(3, "dropped", "stale_revision", "ratio", 1, 2)
    assert out["sent"][6] == {
        "type": "lesson.synced",
        "epoch": 1,
        "barrier": 1,
        "scene_id": "ratio",
        "step": 1,
        "revision": 2,
        "last_cue": 2,
    }
    assert out["sent"][7] == ack(4, "fired", None, "ratio", 2, 3, barrier=1)
    assert out["timers"] == []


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
    assert '"lesson.state": ["type", "seq", "scenes", "current"]' in keys[1]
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
        "import { entries, mount, onPayload, place, receive, reset, show, shownVersion, theme } "
        'from "/visuals.js";\n'
        'import { createCues } from "/cues.js";'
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
    send = re.search(r"send: \(message\) => \{(.*?)\},", client, re.DOTALL)
    assert send is not None and 'channel.readyState === "open"' in send[1]
    cues = CUES.read_text()
    for banned in ("document", "window", "setTimeout", "postMessage", "innerHTML"):
        assert banned not in cues, banned


def test_a_checked_scene_lands_when_its_cue_fires_or_late_at_the_pages_step() -> None:
    client = CLIENT.read_text()
    show = re.search(
        r"function showPosition\(\{ scene_id, step, tag \}\) \{(.*?)\n\}", client, re.DOTALL
    )
    assert show is not None
    assert 'place(scene_id, step, tag.kind === "scene")' in show[1]
    assert "version: (sceneId) => shownVersion(sceneId)" in client
    out = run_visuals("""
mount(fakeElement());
await flush();
receive(scene("ratio", 1, 1));
place("ratio", 1, true);
place("ratio", 2, false);
place("clip", 1, true);
place("clip", 2, false);
const blankVersion = shownVersion("clip");
receive(scene("clip", 1, 2));
report({ fetched, mounts, commands, versions: [blankVersion, shownVersion("clip"), shownVersion("ratio")] });
""")
    assert out == {
        "fetched": ["/motion/theme.json"],
        "mounts": [{"clock": "live", "theme": {"table": "/motion/theme.json"}, "scheme": "light"}],
        "commands": [
            [0, "transition", {"scene": held("ratio", 1), "keep": []}],
            [0, "show", {"step": 1}],
            [0, "show", {"step": 2}],
            [0, "transition", {"scene": None, "keep": []}],
            [0, "transition", {"scene": held("clip", 1), "keep": []}],
            [0, "show", {"step": 2}],
        ],
        "versions": [0, 1, 0],
    }


def test_a_newer_version_loads_in_place_and_a_theme_change_remounts_at_the_step() -> None:
    out = run_visuals("""
mount(fakeElement());
receive(scene("ratio", 1, 1));
place("ratio", 2, true);
const unmounted = commands.length;
await flush();
receive(scene("ratio", 2, 2));
receive(scene("ratio", 1, 3));
receive(scene("ratio", 2, 4));
const newer = shownVersion("ratio");
theme("dark");
reset();
const cleared = shownVersion("ratio");
place("ratio", 1, true);
report({ unmounted, schemes: mounts.map((m) => m.scheme), commands, versions: [newer, cleared] });
""")
    assert out == {
        "unmounted": 0,
        "schemes": ["light", "dark"],
        "commands": [
            [0, "load", {"scene": held("ratio", 1)}],
            [0, "show", {"step": 2}],
            [0, "load", {"scene": held("ratio", 2)}],
            [0, "dispose", None],
            [1, "load", {"scene": held("ratio", 2)}],
            [1, "show", {"step": 2}],
            [1, "transition", {"scene": None, "keep": []}],
            [1, "transition", {"scene": None, "keep": []}],
        ],
        "versions": [2, 0],
    }


def test_the_lesson_list_sits_above_the_visuals_strip_and_is_written_as_text() -> None:
    index = INDEX.read_text()
    client = CLIENT.read_text()
    assert index.index('<ol class="lesson">') < index.index("<h3>Visuals</h3>")
    lesson = re.search(r'onPayload\("lesson", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert lesson is not None
    assert "item.textContent = scene.title" in lesson[1]
    assert "item.dataset.status = scene.status" in lesson[1]
    assert "cues.position().scene_id" in lesson[1]
    assert '"Preparing a lesson on " + card.subject' in client
    sheet = re.search(r"<style>(.*?)</style>", index, re.DOTALL)
    assert sheet is not None
    reduced = re.search(
        r"@media \(prefers-reduced-motion: reduce\) \{(.*?)\n  \}", sheet[1], re.DOTALL
    )
    assert reduced is not None
    assert '.lesson li[data-status="building"]::before { animation: none; }' in reduced[1]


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
    ):
        assert name in good[1], name
    for name in (
        '"lesson.cue extra key"',
        '"lesson.cue tag kind set"',
        '"lesson.cue step n 6"',
        '"lesson.cue scene n 13"',
        '"lesson.cue scene_id Bad"',
        '"lesson.cue barrier -1"',
        '"lesson.cue epoch 0"',
        '"lesson.cue chunk_id -1"',
        '"lesson.cue audio_ms 1.5"',
        '"lesson.sync barrier 0"',
        '"lesson.state thirteen scenes"',
        '"lesson.state status drawn"',
        '"lesson.state current Bad"',
    ):
        assert name in hostile[1], name


def test_a_caption_for_a_turn_with_no_learner_line_keeps_its_record() -> None:
    client = CLIENT.read_text()
    caption = re.search(r'onPayload\("caption", \(payload\) => \{(.*?)\n\}\);', client, re.DOTALL)
    assert caption is not None
    body = caption[1]
    assert 'turn = { turn_id: payload.turn_id, learner: "", tutor: [] };' in body
    assert body.index("if (turn === undefined) {") < body.index("turn.tutor.push(payload.text);")
