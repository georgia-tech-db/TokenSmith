## Automated-Test Line Coverage

| Scope | Covered / total lines | Coverage |
| --- | ---: | ---: |
| Frontend / Electron (TypeScript / TSX) | 16554/21235 | 78.0% |
| Renderer only (included above) | 7015/10399 | 67.5% |
| TypeScript unit + renderer suites alone | 14332/21235 | 67.5% |
| Backend (Python) | 3006/3320 | 90.5% |

Includes untested runtime files in `src/` and `python_engine/`; excludes TypeScript declaration files. Type-only modules remain in the inventory with zero executable lines.
TypeScript coverage includes the UI, Electron main/preload, and shared modules, not only the renderer.
TypeScript combines source-mapped c8 unit tests and Vitest renderer tests, plus Electron main and cloud-journey renderer execution from the desktop suite; Python uses coverage.py.
Desktop execution is merged by source location, never by adding percentages. Browser-only setup checks remain outside this report. This is not an answer-accuracy score.

<details><summary>Per-file coverage</summary>

| File | Covered / total lines | Coverage |
| --- | ---: | ---: |
| `python_engine/tokensmith_cleaning.py` | 145/159 | 91.2% |
| `python_engine/tokensmith_collections.py` | 33/37 | 89.2% |
| `python_engine/tokensmith_embedding_limits.py` | 39/40 | 97.5% |
| `python_engine/tokensmith_engine.py` | 1025/1123 | 91.3% |
| `python_engine/tokensmith_errors.py` | 31/44 | 70.5% |
| `python_engine/tokensmith_file_access.py` | 23/49 | 46.9% |
| `python_engine/tokensmith_library_archive.py` | 174/190 | 91.6% |
| `python_engine/tokensmith_ocr.py` | 131/153 | 85.6% |
| `python_engine/tokensmith_pdf_preparation.py` | 81/86 | 94.2% |
| `python_engine/tokensmith_preparation_job.py` | 182/193 | 94.3% |
| `python_engine/tokensmith_preparation.py` | 239/262 | 91.2% |
| `python_engine/tokensmith_store.py` | 903/984 | 91.8% |
| `src/main/atomic-state.ts` | 17/17 | 100.0% |
| `src/main/collections/book-preparation.ts` | 67/67 | 100.0% |
| `src/main/collections/collection-read.ts` | 12/12 | 100.0% |
| `src/main/collections/collection-registry.ts` | 227/231 | 98.3% |
| `src/main/collections/collection-routing.ts` | 39/39 | 100.0% |
| `src/main/distribution.ts` | 10/10 | 100.0% |
| `src/main/engine/answer-review.ts` | 441/451 | 97.8% |
| `src/main/engine/calculator.ts` | 114/114 | 100.0% |
| `src/main/engine/cloud-generator-service.ts` | 263/263 | 100.0% |
| `src/main/engine/embedding-device.ts` | 41/41 | 100.0% |
| `src/main/engine/engine-service.ts` | 132/196 | 67.3% |
| `src/main/engine/model-context-metadata.ts` | 108/108 | 100.0% |
| `src/main/engine/model-loading.ts` | 70/70 | 100.0% |
| `src/main/engine/ollama-library-search.ts` | 211/223 | 94.6% |
| `src/main/engine/ollama-service.ts` | 976/1468 | 66.5% |
| `src/main/engine/question-rewrite.ts` | 79/79 | 100.0% |
| `src/main/engine/remote-chat-parameters.ts` | 9/9 | 100.0% |
| `src/main/engine/remote-chat-service.ts` | 351/403 | 87.1% |
| `src/main/engine/remote-generator-network.ts` | 7/7 | 100.0% |
| `src/main/engine/remote-model-secrets.ts` | 67/67 | 100.0% |
| `src/main/engine/study-chat-format.ts` | 927/948 | 97.8% |
| `src/main/engine/study-engine-core.ts` | 86/93 | 92.5% |
| `src/main/engine/study-engine-latency.ts` | 65/65 | 100.0% |
| `src/main/index.ts` | 526/761 | 69.1% |
| `src/main/python/file-access.ts` | 13/13 | 100.0% |
| `src/main/python/python-engine-service.ts` | 775/904 | 85.7% |
| `src/main/security-scoped-files.ts` | 88/88 | 100.0% |
| `src/main/selected-file-export.ts` | 12/12 | 100.0% |
| `src/main/system/detect-device-capabilities.ts` | 59/73 | 80.8% |
| `src/main/system/detectors/command.ts` | 23/23 | 100.0% |
| `src/main/system/detectors/electron-gpu.ts` | 32/34 | 94.1% |
| `src/main/system/detectors/linux-gpu-detector.ts` | 74/85 | 87.1% |
| `src/main/system/detectors/macos-gpu-detector.ts` | 99/118 | 83.9% |
| `src/main/system/detectors/nvidia-gpu.ts` | 44/46 | 95.7% |
| `src/main/system/detectors/portable-detector.ts` | 47/50 | 94.0% |
| `src/main/system/detectors/windows-gpu-detector.ts` | 17/37 | 45.9% |
| `src/preload/index.ts` | 0/185 | 0.0% |
| `src/renderer/src/answer-source-preview.ts` | 53/53 | 100.0% |
| `src/renderer/src/AnswerExplanation.tsx` | 74/88 | 84.1% |
| `src/renderer/src/AnswerReview.tsx` | 101/112 | 90.2% |
| `src/renderer/src/App.tsx` | 2815/5644 | 49.9% |
| `src/renderer/src/chat-interactions.ts` | 158/158 | 100.0% |
| `src/renderer/src/ChatDepthPicker.tsx` | 8/49 | 16.3% |
| `src/renderer/src/ChatModelPicker.tsx` | 58/66 | 87.9% |
| `src/renderer/src/CloudGeneratorDialog.tsx` | 261/265 | 98.5% |
| `src/renderer/src/CollectionLibrary.tsx` | 102/103 | 99.0% |
| `src/renderer/src/components/DeviceRecommendationPanel.tsx` | 3/72 | 4.2% |
| `src/renderer/src/ConversationViewport.tsx` | 162/219 | 74.0% |
| `src/renderer/src/DocumentFolderPreparation.tsx` | 113/113 | 100.0% |
| `src/renderer/src/ErrorMessageLine.tsx` | 3/3 | 100.0% |
| `src/renderer/src/GenerationStatus.tsx` | 40/40 | 100.0% |
| `src/renderer/src/hooks/useDeviceCapabilities.ts` | 37/41 | 90.2% |
| `src/renderer/src/hooks/useGenerationProgress.ts` | 25/25 | 100.0% |
| `src/renderer/src/hooks/usePracticeClock.ts` | 38/38 | 100.0% |
| `src/renderer/src/hooks/useSourcePane.ts` | 7/7 | 100.0% |
| `src/renderer/src/hooks/useSourceReader.ts` | 44/48 | 91.7% |
| `src/renderer/src/hooks/useStudyDocuments.ts` | 28/28 | 100.0% |
| `src/renderer/src/ImportedSearchModels.tsx` | 77/85 | 90.6% |
| `src/renderer/src/latency-plan.ts` | 245/247 | 99.2% |
| `src/renderer/src/library-documents.ts` | 53/53 | 100.0% |
| `src/renderer/src/LibraryPreparationStatus.tsx` | 35/35 | 100.0% |
| `src/renderer/src/LibraryWorkspace.tsx` | 299/308 | 97.1% |
| `src/renderer/src/main.tsx` | 12/12 | 100.0% |
| `src/renderer/src/markdown-source.ts` | 107/107 | 100.0% |
| `src/renderer/src/MarkdownSourceViewer.tsx` | 94/148 | 63.5% |
| `src/renderer/src/MasteryMeter.tsx` | 21/21 | 100.0% |
| `src/renderer/src/MessageAvatar.tsx` | 7/7 | 100.0% |
| `src/renderer/src/MessageComposer.tsx` | 25/25 | 100.0% |
| `src/renderer/src/MessageText.tsx` | 72/75 | 96.0% |
| `src/renderer/src/practice-client.ts` | 170/170 | 100.0% |
| `src/renderer/src/PracticeChatSuggestions.tsx` | 4/51 | 7.8% |
| `src/renderer/src/PracticeComposer.tsx` | 48/48 | 100.0% |
| `src/renderer/src/PracticeFeedbackView.tsx` | 16/28 | 57.1% |
| `src/renderer/src/PracticePacks.tsx` | 4/13 | 30.8% |
| `src/renderer/src/PracticeQuestionView.tsx` | 38/47 | 80.9% |
| `src/renderer/src/PracticeScreen.tsx` | 528/585 | 90.3% |
| `src/renderer/src/PracticeTopicPicker.tsx` | 163/172 | 94.8% |
| `src/renderer/src/PreparationModels.tsx` | 73/73 | 100.0% |
| `src/renderer/src/PreparationProgressText.tsx` | 14/14 | 100.0% |
| `src/renderer/src/QueryPlanPanel.tsx` | 195/229 | 85.2% |
| `src/renderer/src/QuestionEditor.tsx` | 4/53 | 7.5% |
| `src/renderer/src/RecoveryNotice.tsx` | 34/34 | 100.0% |
| `src/renderer/src/rehype-source-citations.ts` | 45/45 | 100.0% |
| `src/renderer/src/remark-model-math.ts` | 128/128 | 100.0% |
| `src/renderer/src/save-practice-file.ts` | 1/14 | 7.1% |
| `src/renderer/src/SelectedPassagePreview.tsx` | 2/15 | 13.3% |
| `src/renderer/src/source-display.ts` | 18/18 | 100.0% |
| `src/renderer/src/source-navigation.ts` | 30/30 | 100.0% |
| `src/renderer/src/SourceNavigation.tsx` | 23/23 | 100.0% |
| `src/renderer/src/SourcePane.tsx` | 29/29 | 100.0% |
| `src/renderer/src/SourceRecovery.tsx` | 13/13 | 100.0% |
| `src/renderer/src/SourceTray.tsx` | 69/74 | 93.2% |
| `src/renderer/src/StudyDocumentPicker.tsx` | 41/41 | 100.0% |
| `src/renderer/src/StudyHeader.tsx` | 21/21 | 100.0% |
| `src/renderer/src/StudyMaterialsPane.tsx` | 29/29 | 100.0% |
| `src/renderer/src/StudySidebar.tsx` | 37/46 | 80.4% |
| `src/renderer/src/ThemePicker.tsx` | 46/46 | 100.0% |
| `src/renderer/src/useRetryDelay.ts` | 15/15 | 100.0% |
| `src/shared/app-errors.ts` | 176/176 | 100.0% |
| `src/shared/app-state.ts` | 0/0 | — |
| `src/shared/bridge.ts` | 0/0 | — |
| `src/shared/chat-model-selection.ts` | 41/41 | 100.0% |
| `src/shared/chat-selection.ts` | 21/21 | 100.0% |
| `src/shared/cleaning.ts` | 89/92 | 96.7% |
| `src/shared/cloud-generators.ts` | 104/104 | 100.0% |
| `src/shared/collections.ts` | 31/31 | 100.0% |
| `src/shared/device-capabilities.ts` | 50/50 | 100.0% |
| `src/shared/device-tier-policy.ts` | 69/69 | 100.0% |
| `src/shared/device-tier.ts` | 256/258 | 99.2% |
| `src/shared/embedding-settings.ts` | 7/7 | 100.0% |
| `src/shared/engine.ts` | 0/0 | — |
| `src/shared/generation-estimate.ts` | 102/102 | 100.0% |
| `src/shared/generation-progress.ts` | 93/95 | 97.9% |
| `src/shared/latency-trace.ts` | 367/369 | 99.5% |
| `src/shared/library-name.ts` | 9/9 | 100.0% |
| `src/shared/model-catalog.ts` | 42/42 | 100.0% |
| `src/shared/model-context.ts` | 66/66 | 100.0% |
| `src/shared/model-defaults.ts` | 100/100 | 100.0% |
| `src/shared/model-loading.ts` | 0/0 | — |
| `src/shared/model-providers.ts` | 52/52 | 100.0% |
| `src/shared/model-recommendation.ts` | 58/60 | 96.7% |
| `src/shared/ollama.ts` | 72/72 | 100.0% |
| `src/shared/practice-errors.ts` | 15/15 | 100.0% |
| `src/shared/practice-evidence.ts` | 29/29 | 100.0% |
| `src/shared/practice-file.ts` | 125/125 | 100.0% |
| `src/shared/practice-mastery.ts` | 94/94 | 100.0% |
| `src/shared/practice-question-plan.ts` | 79/80 | 98.8% |
| `src/shared/practice-saved-session.ts` | 34/34 | 100.0% |
| `src/shared/practice-study.ts` | 70/70 | 100.0% |
| `src/shared/practice.ts` | 240/240 | 100.0% |
| `src/shared/preparation-progress.ts` | 54/54 | 100.0% |
| `src/shared/preparation.ts` | 82/82 | 100.0% |
| `src/shared/quiz.ts` | 206/206 | 100.0% |
| `src/shared/reasoning.ts` | 20/20 | 100.0% |
| `src/shared/retired-model-state.ts` | 31/31 | 100.0% |
| `src/shared/retrieval-budget.ts` | 23/23 | 100.0% |
| `src/shared/saved-topics.ts` | 19/19 | 100.0% |
| `src/shared/study-chat-pipeline.ts` | 96/96 | 100.0% |
| `src/shared/study-document-loading.ts` | 26/27 | 96.3% |
| `src/shared/study-scope.ts` | 84/84 | 100.0% |
| `src/shared/topic-inventory-generation.ts` | 101/101 | 100.0% |
| `src/shared/topic-inventory.ts` | 110/110 | 100.0% |
| `src/shared/topic-response.ts` | 41/41 | 100.0% |
| `src/shared/true-false-statement.ts` | 12/14 | 85.7% |
| `src/shared/typography.ts` | 15/15 | 100.0% |

</details>

Measured commit: 3a06dc8415e8a5e96d89e510608dde0ec6d63c14

[CI run](https://github.com/georgia-tech-db/TokenSmith/actions/runs/49448500701)
