# Chat Interaction Checks

## Collection lifecycle

With the preview server below, run `node tests/ui/collections-check.mjs` (set
`PRACTICE_UI_URL` to the server's `/tests/ui/practice.html` URL). This exercises
Create/Open/Close, folder-or-file selection, restart state, saved topics, closing
during Chat and Practice, rejection of late replies, and desktop/narrow layouts.
The fixture never uses real model calls or personal app data.

After `npm run build`, `node tests/ui/collection-native-check.mjs` exercises the
built Electron app and its real preload/IPC with disposable app data and real
empty indexes. It verifies legacy study-data reset while retaining settings and
models, creation, unload, restart, and reload. `ELECTRON_PATH` can override the
default macOS development executable. Both checks accept `PLAYWRIGHT_MODULE`;
the browser check also accepts `CHROME_PATH`.

`npm run test:integration` includes real document indexing and retrieval across
two collection databases with overlapping IDs. Embedding responses come from a
local deterministic server. It checks moved folders, source relocation, saved
topics, byte-preserving load/unload, repeated reload, and cancellation of real
Python search/indexing workers. Registry/format edge cases also run in the
TypeScript and Python unit suites.

## Chat fixture

Run `npx vite --config tests/ui/vite.config.mjs --host 127.0.0.1 --port 5186`, then open
`http://127.0.0.1:5186/tests/ui/chat-interactions.html`.

This renders the real app with a disposable, in-memory bridge and deterministic replies.
It does not contact a model or read/write the user's app data. Reload resets all test chats.

- Highlight part of a question or answer, including text across inline formatting. Click Ask about this; confirm a separate passage preview appears, the existing draft is unchanged, and the question field receives focus. Selection alone must not enable Send.
- Remove the passage; confirm the draft remains. Select a different passage; confirm it replaces the preview. Switch chats and back; drafts and selections must stay with their own chat.
- Send a question with a passage. The test reply must report the exact passage, original question, and source message ID separately from the question. Edit that question; keep or remove the passage, cancel once, then resend. Cancel must leave the saved selection unchanged.
- Select across two messages or inside a source/suggestion/editor. The selection action should not appear.
- Jump to each question using the rail; verify the preview, active tick, and return-to-latest button. Scroll up while a reply arrives; the view should not jump down.
- Open an older question's editor, modify it, then Cancel or Escape. The original question, later turns, and composer draft must remain intact.
- Save an older question. Cancel the confirmation once, then accept. Only the earlier history and replacement question should reach the test bridge; verify the message IDs in its reply.
- Edit the first and final questions. Neither should be duplicated. Test blank edits, multiline text, and switching chats while editing.
- Use `?long=1` for 80 questions.
- Open `chat-interactions-frame.html` to check 1280px, 866px and 390px layouts. Select the populated chat at 1280px, then change Preview width. The long-chat parameter works with the frame too.

The selection/edit transformations and edited-history pipeline contracts also run in
`npm run test:unit:ts` via `chat-interactions.test.mjs`.

For the clipped-selection regression, open `/tests/ui/selection-regression.html` with
the same preview server. “Check final selection” changes the browser range immediately
before clicking Ask about this, before the pending selection-change frame. “Check unfinished
drag” verifies the action stays hidden while the pointer is down. Both must show PASS
and attach the complete highlighted sentence while preserving the draft. The production
component failed both checks before the fix.

## Cloud generator setup

Run `node tests/ui/chat-model-selection-check.mjs` against the preview server (set
`PRACTICE_UI_URL` when using a port other than 5188). It checks per-chat model
memory, restart persistence, default changes, deleted/disconnected models,
Practice model isolation and discussion handoff, model/settings capture during
an in-flight request, cloud setup, first-run selection, and desktop/mobile layouts.
The bridge is simulated; no real cloud requests or credentials are used. Set
`PLAYWRIGHT_MODULE` and `CHROME_PATH` when Playwright/Chrome are installed externally.

With the same preview server, open `/tests/ui/cloud-generators.html`. This uses the production App, picker, and connection sheet with a disposable fake bridge. Use demo strings only; no real key or network request is needed.

- Open the chat model picker, choose “Connect a cloud model,” select a provider, enter `demo-key`, choose a model, and use it. Verify the draft, previous messages, and selected book remain, with focus returning to the composer. Nomic must stay out of the chat picker.
- Reopen the provider to reuse its connection. Change its key to `bad-key` to check invalid-key recovery. A saved disconnected model must remain available through “Reconnect.”
- Add `?error=quota` or `?error=offline` for failure recovery; the existing model must remain selected. Add `?manual` for an empty catalog, `?session` for unavailable secure storage, or `?empty` for no generator.
- Use `slow-key`, then Back or Escape while discovery is pending; the delayed result must not reopen setup or select a model.
- Check keyboard focus, Escape and narrow-window layout. These fixtures do not verify OS storage or real provider compatibility; the cloud service unit tests and opt-in native checks cover those separately.

## Navigation while an answer is pending

Open `/tests/ui/chat-navigation.html` with the same preview server. This runs the production App with a fake engine; the test toolbar completes or rejects a request manually. No model or user files are used. The fixture keeps its own state in session storage, starting with the legacy `medium` font preference.

- Send a question, open Settings, change the font size, and return to Chat. The toolbar must still show exactly one call and one pending request, with **Stop** visible in the bottom status strip. Before the fix, the Stop button disappeared after navigation while the engine still had a pending request.
- Open Settings again and use **Finish pending answer**. Settings must stay visible; returning to Chat must show exactly one completed answer and no pending indicator.
- Repeat, stop the response after returning to Chat, then finish the pending test request. The late answer must be ignored. Use **Fail pending answer** while in Settings to verify the error is shown on return.
- Type an unsent draft and switch tabs; the draft must survive. Chat-only selection/hover overlays must not appear over Settings.
- Font size must list Extra small, Small, Normal, Large, Extra large. Chat text sizes are 12, 14, 16, 18, 20 px. The legacy Medium value becomes Normal. Change the size and reload; the selection must persist. There is no sample-text preview block.

## Generation status and learned estimates

Open `/tests/ui/generation-progress.html`. This uses the real App with manually controlled answer and follow-up phases, and fixture-only session data. The toolbar shows request, cancellation and timing-sample counts. Timing history is stored on the test origin, separate from desktop data.

- Send a question, open Settings or Library, and confirm one bottom status strip remains visible. Stop from Settings must cancel the fake request and add no timing sample.
- Use **Deliver answer** while in Settings. The strip switches to Preparing follow-ups without navigating away. Click its label to return to the conversation: the answer must already be readable while the request is still pending.
- **Finish suggestions** must update that same answer once, show its follow-ups, and briefly show Answer ready. Timing samples increase once for the answer and once for suggestions.
- Deliver an answer, then submit another question before completing its follow-ups. The old follow-up request must be canceled, the completed answer kept, and exactly one new request left pending. Stopping or failing the new request must not train the estimator.
- Reload and send another question using the same configuration; the estimate tooltip should say it uses recent runs. Choose another model or change thinking/output settings to verify a separate profile.
- Use `?starter`, then **Reset fixture**, to test automatic starter questions. They share the strip, cancel when leaving Chat, and train only after successful completion. Sending a question takes priority.
- Let a request exceed its displayed estimate: the bar must become indeterminate, show elapsed time, and never claim 100% or zero seconds remaining. Use `?fast-estimate` for a short seeded estimate.
- Check 866px and 390px widths, Extra large text, and reduced motion. The strip must stay below the workspace without covering the composer. A failed inference must clear it; stale completion must not replace a newer request's status.

These checks verify behavior, not prediction accuracy. Predictions improve through actual completed runs; no additional model calls are made to obtain estimates.

## Shared source pane in Chat and Practice

Run `node tests/ui/shared-source-pane-check.mjs` with `SOURCE_PANE_UI_URL` set to
 the preview server origin (default `http://127.0.0.1:5198`). Set
`PLAYWRIGHT_MODULE` and `CHROME_PATH` for an external browser installation.
The fixtures use the real App with deterministic replies, without model calls
or desktop data. Screenshots go to `/tmp/tokensmith-shared-source-pane`.

- Read while waiting shows a passage beside the conversation. Completion keeps
  its reading position and does not steal typing focus. No Keep open control is needed.
- Source navigation and closing are explicit. Dismissed previews stay dismissed;
  switching mode, conversation or Practice question clears stale evidence.
- Open document launches the full Markdown/PDF reader. Back to passage / Back to
  cited page returns to the citation. Closing the reader leaves the passage pane.
- Tests cover document-load errors/retry, late responses, desktop/narrow layout,
  historical question association, source preferences and independent mastery.
  Reading a source does not count as help; receiving a Chat explanation does.

For manual testing use `/tests/ui/generation-progress.html?preview=markdown&mixed&long-source`.
Send a question, scroll the passage, then Deliver answer and Finish suggestions.
With `&slow-source`, Open document waits for Finish source load: moving to another
passage or closing the pane must invalidate that pending document load.

## Shared cloud connections

Run `node tests/ui/cloud-connections-check.mjs` with `CLOUD_UI_URL` pointing to the preview's `/tests/ui/cloud-generators.html`. Set `PLAYWRIGHT_MODULE` and `CHROME_PATH` when using an external Playwright installation.

This drives the production UI with fake credentials: two chat models and one embedder share a connection; key replacement preserves IDs; forgetting requires confirmation and disconnects all three even if the sheet closes; reload and Library do not substitute another embedder; reconnect repairs the connection. Desktop and mobile screenshots are saved under `/tmp/tokensmith-cloud-connections-ui`.

Service tests separately cover encrypted restart persistence, endpoint isolation, invalid embedding responses, concurrent connection changes, and main-process credential injection into indexing/search requests. No real cloud account is contacted.

## Contents and mixed source navigation

Use `/tests/ui/generation-progress.html?preview=markdown&mixed`. This supplies two Markdown files and two PDFs, both as retrieved sources and as a Library collection.

- Click Open document, expand Contents, click the second Details entry, and verify that it jumps to the second matching section. Summary uses Setext syntax and must appear; `# Not a heading` inside the code fence must not. Back to passage returns to the highlighted passage. Collapse Contents, reopen another Markdown source, and confirm the preference is remembered.
- Next source visits PDF, Markdown, then PDF, showing Source 1–4 of 4. Previous visits the reverse order. Boundary buttons are disabled. PDF page navigation remains independent.
- Navigate to a different source while generation is pending, then Deliver answer. The chosen reader must stay open.
- In Library, open Course book, select slides.pdf, and open Page 1. It starts at Source 2 of 4; Next opens exercises.md and then appendix.pdf, regardless of which document's chunks are selected behind the reader.
- Add `&fail-source`: Next from the first Markdown source must keep that document visible and show the PDF load error. Add `&slow-source`: finish the first load, click Next, close the reader, then Finish source load. The late destination must not reopen the reader.
- Check 866px and 390px widths. The header controls remain visible; Contents becomes a panel above the text in narrow windows.

Parsed heading targets and mixed-source ordering also run in the TypeScript unit suite.

## Query plans

`query-plan-check.mjs` checks the Show query plan action after Explain more simply,
keyboard access, optional/late/malformed traces, per-answer-version plans, reload
persistence, and desktop/mobile layout. It uses `query-plan.html` and the full-app
`reasoning-retry.html?plan-test` fixture. See [query-plan.md](../../docs/query-plan.md)
for commands. Set `QUERY_PLAN_UI_URL` to the fixture server origin (default
`http://127.0.0.1:5196`) and optionally `QUERY_PLAN_OUTPUT` for screenshots.

## Topic practice progress

Run `node tests/ui/topic-progress-check.mjs` against the fixture server, with
`TOPIC_PROGRESS_UI_URL` pointing to `/tests/ui/topic-progress.html` (default port
5197). Set `PLAYWRIGHT_MODULE` and `CHROME_PATH` for an external browser installation.

This uses the production topic picker and saved-state normalization with disposable
books and practice records. It checks chapter/topic mastery bars, help, recent mistakes,
collection isolation, preserved topic/source identity, filters, session deletion,
reload, keyboard access, collapsible details, and compact desktop/mobile layouts. It makes no model calls and
does not touch the desktop app's data. Screenshots go to `/tmp/tokensmith-mastery-ui`.

Run `node tests/ui/practice-history-check.mjs` with `PRACTICE_UI_URL` pointing to
`/tests/ui/practice.html` (default port 5198) to test the real Practice screen's
compact action row, View mastery, export download, cancelled/confirmed history clearing, and
saved mastery after reload. It uses disposable browser data and fake model replies.
Desktop/mobile screenshots go to `/tmp/tokensmith-practice-history`.

Run `node tests/ui/practice-limits-check.mjs` against the same fixture to check
passage-based session limits, same-passage prompt history, completion without an
extra model call, reload, reviewing old feedback, and switching topics. It uses
disposable one- and six-passage topics on desktop and mobile; unit tests also
cover ten passages and failed/cancelled requests. Screenshots go to
`/tmp/tokensmith-practice-limits`.

## First-run and library regression gate

Run `npm run test:setup` after `npm ci` and `npx playwright install chromium`.
The command builds the app, starts its own temporary Vite server for the browser
checks, and then exercises the real Electron preload/IPC in a disposable profile.
On Linux use `xvfb-run -a npm run test:setup`; CI runs both UI suites automatically.
`CHROME_PATH` can select an installed browser, and `PLAYWRIGHT_MODULE` can select
an externally managed Playwright module.

The setup fixture uses the production renderer with controlled OS/network replies:
missing/stopped Ollama, install/start/recheck errors, device recommendations,
download progress, pause/resume, errors, unverified completion, persistence,
model deletion recovery, and catalog revision races. It downloads no model weights.
The native check covers folder cancel/import, pre-model setup, preparation controls,
close/reopen, delete confirmation/cancel, deleting closed libraries, restart state,
and preservation of original files. The temporary profile is removed on exit.

Unit and Python tests additionally cover bounded/cancelled catalog retries,
registry persistence failures, truncated OCR rejection and page-cache resume.
These deterministic checks do not measure live model accuracy or download speed.

The native gate also runs `library-archive-check.mjs`: `.tokensmith` import/export
round trips through the real dialogs and IPC, cancellation, malformed-file cleanup,
independent copy IDs, preserved original documents, and imported Details rendering.
The fixture uses real SQLite indexes with deterministic embedding vectors.


## Cloud-only first library and answer

After building, run `node tests/ui/cloud-onboarding-check.mjs`. This is included in
`test:setup:native`. It exercises both first-run Add documents and Libraries →
Create New Library with no installed local models, real Markdown/PDF parsing,
cloud embeddings, AI chunking, topics, and the first source-backed answer.
The local provider fixture rejects a bad key, fails topic extraction once, and
fails an answer once to verify recovery. It uses disposable profiles and fixtures;
see [testing.md](../../docs/testing.md#cloud-onboarding-regressions) for details.

`node tests/ui/pdf-recovery-check.mjs` extends the native gate with existing-library
imports: corrupt, empty, encrypted, blank, and scanned PDFs; replacement/OCR retry;
embedding failures; partial folders and failed updates; shared cloud-key removal
and reconnection. Generated fixtures and the profile are removed after each run.
It never downloads OCR models, installs Ollama, or calls a live cloud provider.

For source-mapped desktop coverage, run `npm run test:coverage:ts` followed by
`npm run test:coverage:desktop`. The report retains the unit/renderer subtotal and
adds Electron main and cloud-journey renderer execution without counting
overlapping source lines twice.
