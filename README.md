<p align="center">
  <img src="src/renderer/src/assets/tokensmith-mark.png" alt="TokenSmith icon" width="120" />
</p>

# TokenSmith

**TokenSmith helps students learn from their course materials using local language models running on their laptop.**

- **Practice Mode:** Test your understanding with quizzes. Reinforce what topics you’ve mastered and identify topics to revisit.
- **Chat Mode:** Add textbooks, lecture notes, and papers. Explore concepts through explanations, examples, and suggested questions.

Local models run through Ollama. You can also connect a cloud model with an API key.

**[Download](#download)** | **[Watch the demo](#demo)** | **[Get started](#get-started)**

## Download

[Latest release](https://github.com/georgia-tech-db/TokenSmith/releases/latest) | [Release notes for v0.2.0](https://github.com/georgia-tech-db/TokenSmith/releases/tag/v0.2.0)

| Platform | Download v0.2.0 |
| --- | --- |
| macOS (Apple Silicon) | [DMG](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/TokenSmith-0.2.0-mac-arm64.dmg) |
| macOS (Intel, macOS 15+) | [DMG](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/TokenSmith-0.2.0-mac-x64.dmg) |
| Windows (x64) | [Portable ZIP](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/TokenSmith-0.2.0-win-x64.zip) |
| Linux (x64) | [AppImage](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/TokenSmith-0.2.0-linux-x64.AppImage) · [Debian package](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/tokensmith_0.2.0_amd64.deb) · [Tarball](https://github.com/georgia-tech-db/TokenSmith/releases/download/v0.2.0/TokenSmith-0.2.0-linux-x64.tar.gz) |

## Demo

https://github.com/user-attachments/assets/933908db-2117-4e90-9628-74e2038bbbfa

## Get Started

1. Select **Add documents**, or open **Libraries → Create New Library**, and choose a PDF, Markdown file, or folder.
2. Choose Basic or LLM-Based Chunking. In **Models for this library**, connect a cloud chat model and a cloud search (embedding) model with your provider’s API key. This route needs no Ollama installation or large local model download. API usage may cost money, and document text is sent to the selected provider. You can also use local models through [Ollama](https://ollama.com/download), or combine cloud chat with local search.
3. Create the library and let preparation finish. The first prepared library is selected for your initial conversation. Basic chunking with topic extraction off needs only a search model; connect a chat model before asking a question. Scanned PDFs need OCR. If setup is incomplete, documents are saved so you can connect models and resume from **Details**.
4. Choose your learning mode:
   - **Chat Mode:** Ask your own question or explore a suggested one, follow up on explanations, and open source passages.
   - **Practice Mode:** Choose a library, test your understanding with quizzes, and identify concepts to revisit.

If a step fails, look up the code and the available actions in the [student recovery guide](docs/student-recovery.md).

## Project Health

[![CI](https://github.com/georgia-tech-db/TokenSmith/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/georgia-tech-db/TokenSmith/actions/workflows/ci.yml)
[![Accuracy benchmark (retrieval)](https://github.com/georgia-tech-db/TokenSmith/actions/workflows/accuracy.yml/badge.svg?branch=main&event=push)](https://github.com/georgia-tech-db/TokenSmith/actions/workflows/accuracy.yml)
[![Frontend TypeScript coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fgeorgia-tech-db%2FTokenSmith%2Fcodex%2Fcoverage-badge%2Ftypescript-coverage.json)](https://github.com/georgia-tech-db/TokenSmith/blob/codex/coverage-badge/coverage.md)
[![Backend Python coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fgeorgia-tech-db%2FTokenSmith%2Fcodex%2Fcoverage-badge%2Fpython-coverage.json)](https://github.com/georgia-tech-db/TokenSmith/blob/codex/coverage-badge/coverage.md)

The benchmark checks whether search retrieves the expected evidence.

See [testing and benchmarks](docs/testing.md) for what the checks measure and how to run them.

## Code signing policy

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org). See our [code signing policy](docs/code-signing.md) for signing scope, release status, and team responsibilities.

## Contributing

[Report a problem](https://github.com/georgia-tech-db/TokenSmith/issues) or see the [development guide](docs/development.md) to run, build, and package the app.
