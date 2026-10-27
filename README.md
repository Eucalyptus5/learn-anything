# Learn Anything

A voice-first tutor for any subject: a concept like PPO, a paper, an algorithm, or a folder of
source code. It holds a spoken, full-duplex conversation, explains the thing aloud, and puts
diagrams and small interactive apps on a browser canvas alongside the speech. When the subject is
a codebase, it walks through the real files, and every path or line it speaks has to come from a
search it ran in that turn.

Speech recognition, synthesis, voice activity detection, media transport and code search all run
on the machine. The only network call is the reasoning model, and today it receives text. It may
also be shown stills of the scenes it draws to judge how they look, but nothing in the tutor sends
them yet.

## What runs today

`uv run tutor` boots one process:

- an aiohttp signaling server on `127.0.0.1:8080` serving the page and answering WebRTC offers;
- aiortc carrying microphone audio in and synthesized speech out, with a data channel for
  captions, the state chip, the transcript and visual payloads;
- Silero VAD over raw onnxruntime on 32 ms frames, with a trailing-silence endpointer;
- Moonshine Small streaming for recognition, one stream per utterance fed every frame from one
  worker thread, so partial transcripts arrive while the learner is still speaking;
- Pocket TTS for synthesis, each clause streamed in 80 ms chunks from one worker thread into the
  playout as it is generated, so the event loop never blocks on a native call;
- ripgrep as the grounding tool when a folder is given;
- an OpenAI-compatible reasoning endpoint, Meta's `muse-spark-1.3-contributor` by default,
  configured from `.env`.

A session starts from a map of the subject. When the page connects, the session looks the map up in
a cache under the state directory, and only a map whose check passed is read back; on a hit no hold
line plays and the greeting follows at once. On a miss the tutor speaks a fixed hold line, "Please
hold tight while I prepare the lesson.", before any model call has returned, and two calls write
the map: a core of six to twelve ideas, each with its prerequisites, expectations, misconceptions
and three diagnostic questions, and then the rest, the recall questions, catch-ups, pairs and
transfer questions, written from the core. Each call is tried again until code finds its part
valid, straight away with the reason when code refuses it and after a backoff when it times out
or fails. Once the whole map is in, a map check call reviews the rest against the core in the
background, and the map is cached with its verdict. Until the core is in, a learner turn gets one
short reply and nothing else.

Once the core is in, the tutor greets with a fixed line that asks what brings the learner to the
subject and whether they have built or used anything like it. The reply gets a short spoken answer,
and a background call reads it for the learner's goal without the conversation waiting on it. A
short probe follows, asking the map's questions along its main chain, the line of ideas up to the
subject as a whole, from near its middle. The voice labels each answer as it streams, right, partly,
wrong or not yet among others, and code picks the next question from the label; in the background a
scorer marks the answer against the question's expectations in three runs, and its status replaces
the label, as partly right when the runs disagree. The probe stops by rule, once scored answers
place the learner on the chain and settle its open side branches, or at a cap of five questions or
240 s, and the scores decide where the lesson starts: the idea just above the highest one answered
right, the chain's first idea when none is, or the top idea when it is answered right.

Route calls start before the probe ends. Once the labelled answers bracket the chain, meaning the
idea just above the highest right answer, or the first idea when none is right, was answered weakly
or the top was answered right, and the whole map is in, code starts a route call for the idea the
lesson would start on and, while the bracket is still unscored, one for the idea below it. A route
call writes the learner profile, the route, every map idea once in teaching order as full, brief or
skip, and scene one, which teaches the start idea; a route or scene code finds at fault is asked for
again with the reason until one passes. When the start is decided, the tutor announces that the
lesson is about to start and asks a prediction question on the start idea from the map, and code
keeps the route call whose start matches, drops the others and checks the kept one against the final
probe; a fresh route call replaces it when none matches or it fails. Each later scene is written by
its own call, one after another in route order from the moment the route is adopted, from the route,
the scenes so far and the learner record, and that call may revise the route. While the probe waits
on its scores or the lesson waits on scene one's narration, the tutor may fill the wait once with an
orientation, a short spoken piece on what problem the subject solves, cut at the next sentence end
once the wait is over; a later wait gets a fixed line saying what is still being prepared. The page
shows what the session is waiting on: mapping the subject, finding your starting point or drawing
the first picture.

Each scene has three to five steps. Each step carries a teach line, what the voice teaches while the
step is drawn, and a drawing line, the one change the step makes to the picture; a scene with a
blank teach line is refused. A script writer writes each scene's narration ahead of the page, one
chunk per step and a question chunk before each step that asks, and once the prediction is answered
and scene one's narration is written, the tutor opens scene one unasked from its chunks. Each chunk
teaches its step's teach line and never says what is drawn: code refuses a draft in which a chunk or
a question describes the screen, with phrases such as "you see", "look at" or "on the screen", and
asks once more with the reason; a scene whose second draft is refused too is written again from the
start. Every later turn makes one short live call, which sees the subject, the scene's title, the
question waiting for an answer and the last six messages, and streams a label for what the learner
did: answered right, wrong or partly, asked a side question, asked to go on or to be told, or
something else. On go on, a right answer or tell me, code ends the call at the label; a right answer
and tell me also get a fixed short bridge such as "Yes, that's right." On a wrong or partial answer
the call's short reaction is spoken first; on a side question or anything else the reaction is all
that is spoken, and the lesson waits. After any other label, code then plays the prepared chunks
that follow. When the next scene's narration is still being written, code waits for it. A script or
scene build that fails is tried again until it lands, and the voice waits for it with a sketchbook
drawing on the canvas meanwhile. Code, not the voice, puts each picture cue at the start of its
chunk; the page fires it on that chunk's timer and acknowledges it, so a barge-in resumes from what
the page actually showed, and a cue left unacknowledged past its lead time and a grace period is
logged as a warning. Scenes build one ahead of the page from their drawing lines alone: the builder
gets the scene's title, its show line and each step's drawing line but never a teach line. A builder
call writes each scene as typed blocks in a small checked language, with one say line per step,
checked for count and source positions and never spoken or captioned, and code compiles the script
into scene data. Admission then lays the scene out in a separate headless Chrome and checks that
every step restores to where playing it ends and that the geometry holds; only an admitted scene
reaches the page. The page runs that checked scene data in the motion runtime and never runs model
code. The catalogue holds 27 approved pieces: 12 blocks, 12 motions and 3 patterns. Gate 2, the
adoption test for scenes built from them, passed on its third run on 2026-10-16: 14 of 15 planned
scenes were usable (admitted with at most one repair and no custom piece, then passing an
independent check), 14 of the 14 scored 4 or above in every scored dimension (interaction is not
scored), the owner preferred the library scene in 14 of 14 pairs, and the 15 admitted scenes took a
median 44.8 s and a 90th percentile of 61.2 s to build (n=15). The scores and pair choices are the
owner's one overall verdict, entered as a 4 in every dimension and the library in every pair. Two
earlier runs under earlier criteria each stopped with 2 of 15 usable. Once scene one's narration is
written, the opening waits for scene one to build before it speaks, with no limit. No scene's
narration starts before its picture is built: the voice falls silent and waits, and the canvas shows
the sketchbook drawing until the new scene's cue fires. The motion runtime draws in a sandboxed
stage frame, which receives only checked scene data and never runs model code. The look check alone
may evaluate a custom piece, in a blob worker inside its own sandboxed stage frame; such a scene is
experimental and never reaches a learner. Diagrams and small apps render only inside a sandboxed
iframe with no network and no bridge to the host page. Once the last scene is done, a turn is one
streamed voice call built from the last ten turns.

In folder mode, when a turn takes the voice call, the model gets a `search_code` tool. A gate
between the model's text and the synthesizer withholds any clause that names a file path, symbol
or line that did not come back from a tool result in the current turn. That rule lives in code,
not in the prompt.

Barge-in is real: speaking while the tutor is talking cancels the in-flight reasoning stream,
drops queued playout, and starts the next turn.

## Measured

Every number below comes from a harness under `scripts/` on one M2 laptop, most of them taken
with the machine deep in swap. The sample count is stated with each figure.

- Transport loopback, Opus encode through the jitter buffer, decode and the inbound reframer:
  median 75 ms, p95 78 ms, n=30, two runs agreeing within 1 ms. Peer connect: median 31 ms,
  n=30. Excludes browser capture and playout.
- Barge-in, injected while a clause is being synthesized: from the injection to the last frame of
  the interrupted turn, 0 ms in every sample; to the next turn's first frame on the wire, median
  19 ms, p95 28 ms, n=29. Measured on an earlier shape of the turn loop that led each turn with a
  cached opener; the flush path is unchanged since. On Kokoro, the synthesizer before Pocket TTS,
  the abandoned call kept running on its thread and overlapped the next turn's first synthesis
  by a median of 1.4 s; Pocket TTS stops a cancelled clause's generation and is not yet measured.
- Concept turn, end of speech to first synthesized sound: median 4.4 s and 4.5 s, n=30 each.
  Folder turn with a search round, first model-authored sound: median 8.4 s, n=30. Both were
  measured on Kokoro, the synthesizer before Pocket TTS, and on the voice call, which a turn
  takes only after the last scene; Pocket TTS is not yet measured on either.
- Plan following on the split reply: a 30-case scenario test through the real turn loop on one
  fixed plan, scenes stubbed, run three times. On the cues the page receives 30, 30 and 30 of 30
  passed; on the strict tag check 30, 30 and 30; read by hand 30, 30 and 28, median 30. No
  control text reached the synthesizer in any of the 90 replies.
- One live voice session (n=1 session, a breadth-first search lesson, five scenes opened, the
  first four taught through, the session ending just after the fifth opened): every scene was
  built before its narration opened. Scene one's opening waited 16.5 s for its drawing, which
  was built 1.0 s before its first scene cue. Scenes two to five were built 70.2, 5.6, 37.8 and
  52.2 s before they opened.
- One typed session through `scripts/live_session.py` on 2026-10-24 (n=1), subject Bayes'
  theorem, a fresh map, every model call on `muse-spark-1.3-contributor`, each timed from the
  `session.started` log line: first sound, the hold line, at 4.0 s; the map ready at 66.5 s and
  the greeting at 66.7 s; the probe stopped at its cap after 5 questions; the start decided at
  301.8 s and the route adopted 51.6 s after that; scene one's first cue fired at 444.9 s. One
  session, not a typical figure.
- Silero per 512-sample frame: median 98 us, n=269. Whisper, the recognizer before Moonshine,
  took a median 405 ms on 2.9 s of speech, n=30; Moonshine is not yet measured here. Kokoro, the
  synthesizer before Pocket TTS, ran at RTF 0.75 to 0.91 here; Pocket TTS is not yet measured.
- Thirty-minute soak, 95 turns: first sound did not degrade between the first and last five
  minutes. Thermal pressure was Heavy for 43 percent of 180 powermetrics samples.

## Known limits

- A planned folder session answers side questions without searching the code. The short live
  call carries no tools, so a file path, symbol or line it speaks has no tool result behind it
  and the grounding gate withholds it.
- Four to eight seconds from end of speech to the first substantive word on the voice call,
  which a turn takes only after the last scene. The design accepted about six; folder mode
  misses it at the median.
- Tested only on arm64 macOS with Chrome. The browser's echo cancellation is relied on and has
  not been checked by a listener with the real page.
- The visual history in the page is unbounded, and a theme flip does not re-render a diagram
  already on screen.

## Setup

```
uv sync
cp .env.example .env
```

Fill `REASONING_API_BASE` and `REASONING_API_KEY`. The other keys in `.env.example` have
defaults.

Model weights live under `models/` and are not committed:

```
uv run python scripts/fetch_models.py
```

fetches the Silero VAD graph into `models/silero/`, the Pocket TTS weights, tokenizer and alba
voice into `models/pocket/`, and the Moonshine Small streaming English files into
`models/moonshine/`, each against a pinned sha256.

The browser libraries are vendored the same way:

```
uv run python scripts/fetch_client_assets.py
```

downloads sha256-pinned tarballs and files from the npm registry and jsdelivr into
`client/vendor/`. ripgrep and node have to be on `PATH`, and Google Chrome has to be installed:
admission runs it headless to lay out each scene, from `LOOK_CHROME` in `.env`, by default the
standard path under `/Applications`. Then:

```
uv run tutor
```

and open `http://127.0.0.1:8080` in Chrome. Type a subject, optionally a folder and a starting
point, and talk.

## Tests

```
uv run pytest -q
uv run ruff format && uv run ruff check
```

3823 tests. Every model is a fake in the suite; ripgrep is real and runs against
`tests/data/fixture_repo`, and node, run through `tests/test_js.py`, runs the motion runtime's
JavaScript tests, the page's cue scheduler, its scene driving and the diagram frame's id parsing. No
test sleeps or asserts a wall-clock latency. Timing lives in `scripts/bench_*.py`, run on purpose,
and each prints its sample count.

## Layout

`tutor/` is the package and `tests/` mirrors it. `client/` holds the page, the diagram frame, the
motion runtime and the vendored libraries. `scripts/` holds the fetchers and the benchmark
harnesses. `models/`, `captures/` and `.env` stay local.

## Credits

Speech synthesis uses Pocket TTS by Kyutai (Manu Orsini, Simon Rouard, Gabriel De Marmiesse, Vaclav
Volhejn, Neil Zeghidour, Alexandre Defossez): code under the MIT licence,
https://github.com/kyutai-labs/pocket-tts; weights and the alba voice embedding from
https://huggingface.co/kyutai/pocket-tts-without-voice-cloning, licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/), used unmodified and provided as is, without
warranties. The alba voice is derived from recordings by Alba MacKenna
(https://huggingface.co/kyutai/tts-voices), CC BY 4.0.
