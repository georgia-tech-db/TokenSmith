# Cloud answer evaluation

Run `npm run test:eval:cloud` to evaluate six questions against five [public PDF excerpts](../fixtures/cross-domain/README.md). This command always uses the Gemini API. It requires one secret, `GEMINI_API_KEY`. A missing key stops the command with a nonzero exit code.

## Set up a live run

1. Create a key in [Google AI Studio](https://aistudio.google.com/api-keys). To stay on the free tier, choose a project without billing enabled. Check the project's [model quotas](https://aistudio.google.com/rate-limit) and [pricing](https://ai.google.dev/gemini-api/docs/pricing). A billed project can incur charges. Google may use free-tier inputs and outputs to improve its products. Keep the benchmark limited to the checked-in public data.
2. Set `GEMINI_API_KEY` in your shell using a secret manager. Keep the key out of source files and command arguments.
3. With Node dependencies installed, run the following from the repository root.

```sh
npm run setup:python-runtime
npm run test:eval:cloud
```

## GitHub Actions

Add `GEMINI_API_KEY` as a repository Actions secret. **Cloud answer evaluation** runs automatically after each pull request merges into `main`, including contributions from forks. It evaluates the commit that landed on `main`. You can also run it manually on `main` from the Actions tab. Live runs queue up and run one at a time to limit bursts of Gemini requests.

Only the live evaluation step receives the key. Opening or updating a pull request, closing it without merging, and pushing directly to `main` do not trigger live calls. Regular CI runs `node --test tests/experiments/cloud-eval.test.mjs` to verify configuration, grading rules and PDF extraction without sending requests to Google. Those checks produce no benchmark score.

## What runs

| Role | Default model | Local override |
| --- | --- | --- |
| Index excerpts and embed queries | `gemini-embedding-2` | `--embedder-model` |
| Rewrite questions and generate answers | `gemini-3.1-flash-lite` | `--generator-model` |
| Grade answers | `gemini-3.5-flash-lite` | `--judge-model` |

Use distinct generator and judge models. Pass overrides after `npm run test:eval:cloud --`. Calls are sequential, with at least 12.1 seconds between chat requests to the same model and 2.1 seconds between embedding requests. These intervals reduce bursts. The project can still hit its quota.

1. Gemini grades five [calibration examples](../fixtures/buzzdb/regression/judge-controls.json) without seeing the expected verdicts. Any mismatch stops the run before indexing. These examples catch obvious grading errors but cannot establish accuracy.
2. The bundled worker indexes the PDFs into a fresh temporary profile. The evaluator requests the app’s question rewrite schema with a 1,024-token output budget. The app parses that result, runs hybrid retrieval within its collection and sends the question and selected evidence to the generator. Reference answers and criteria stay out of the generator prompt. The profile is removed at exit.
3. Gemini assesses each required criterion, checks for material errors in additional claims and gives a short rationale. An answer passes only if every criterion is satisfied and the additional claims check is clear. The per-answer score measures the fraction of criteria satisfied. An incorrect extra claim can fail an answer even with full coverage.

## Interpret results

The default `--pass-rate 0.85` requires six correct answers because five of six is 83.3%. Clarifications, keyword-only retrieval, out-of-scope sources, incomplete answers, provider errors and unresolved judgments fail the run regardless of the pass rate. No substitute model or saved answer is used.

Inspect `tmp/cross-domain/evaluation-report.json` for controls, sources, model output and rubric judgments. The workflow publishes `evaluation-summary.md` and keeps both reports for seven days. The separate retrieval benchmark measures evidence coverage on frozen OCR chunks. For custom documents, see [local evaluation](local-evaluation.md).
