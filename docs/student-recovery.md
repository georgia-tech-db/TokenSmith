# Recovering from a TokenSmith error

Look for the error code in the error message on the screen where the problem occurred. For a background job, open **Libraries**, then **Review settings** or **Review documents** on the affected library.

| Codes | What happened | What you can do |
| --- | --- | --- |
| TS-FILE-001 through 003 | Unsupported file, missing original, or denied access | Choose a PDF, Markdown or text file you can open. For a missing citation, locate its original folder so other citations keep working. |
| TS-FILE-004 and 005 | Locked or damaged PDF | Save an unlocked copy or download a fresh copy. Choose the replacement in the failed upload. For a file in a folder, replace it in that folder and retry. |
| TS-FILE-006 and 007, TS-PREP-001 | The PDF needs OCR, the source has no readable text, or OCR failed | Enable OCR for a scanned PDF, adjust the OCR settings and resume, or choose a legible copy. |
| TS-MODEL-001 through 004 | Ollama is offline, the model is missing, the request timed out, or the model needs more memory | Open Ollama, retry, or choose an available smaller or cloud model. In Chat and Practice you can switch models in the current conversation. |
| TS-MODEL-005 through 008 | Input is too long, the reply is unusable or incomplete, or the model lacks a required capability | Edit the question, retry an unusable reply, or choose a model with the needed capacity or capability. |
| TS-CLOUD-001 through 003 | Invalid key, access denied, or depleted quota | Update the key, select a model the account can use, or choose another provider. To stay with an account that has run out of credit, restore quota there and retry. |
| TS-CLOUD-004 and 005 | Rate limit or provider connection failure | Wait and retry, or switch providers. Cloud setup and chat show a countdown when the service supplies a retry time. |
| TS-CLOUD-006 and 007 | Secure key storage is unavailable or connection settings are invalid | Use the key for this session or correct the custom API address. Enter the key for the corrected address. |
| TS-PREP-004 | An imported document needs its original search model for meaning-based search | Connect the named cloud model or install the named Ollama model. To use a different one, choose **Reindex with another model**, select a search model and confirm. TokenSmith uses the documents in the archive. |
| TS-PREP-002, 003 and 005 | AI chunking failed, a passage still exceeds the embedding limit, or some files failed | Switch to Basic Chunking, change the search model, prepare the index again, or review the failed file. A failed update to a previously indexed folder keeps its published passages available. |
| TS-PREP-006 | Preparation stopped before the chapter topics were ready | Resume preparation for that document. |
| TS-LIB-001 through 003 | A library closed, a selection became unavailable, or the library changed | Reopen the library, adjust the selection, or reload. An existing practice session keeps its original document references. |
| TS-LIB-004 through 006 | Damaged index, incompatible library version, or invalid archive | Import a compatible backup, get the current TokenSmith release, or create a separate library from the original documents. |
| TS-LIB-008 | A required library field needs attention | Follow the message to select a source, enter a unique name, or choose a chunking mode. |
| TS-LIB-007 | The library has no prepared documents to export | Open the document list, add a file or finish preparation, then export again. |
| TS-PRACTICE-001 through 003 | Missing passages, missing topics, or a topic that changed | Choose different documents or current topics. For a library without topics, extract them or enter your own topic. |
| TS-PRACTICE-004 | Practice file could not be read or exceeds 2 MB | Choose a readable local copy within the size limit. |
| TS-PRACTICE-005 | Invalid JSON, unsupported practice format, or invalid questions | Read the validation detail and choose another practice file. For a student response record, open the original questions file. |
| TS-PRACTICE-006 | The model repeated a question from this session | Select **Retry question** or choose another topic. Your previous answer is saved. |
| TS-APP-001 and 002 | The document worker stopped or a required component is missing | Retry to start the worker again, or open TokenSmith downloads to reinstall the app. |
| TS-APP-003 and 004 | Out of disk space or a save failed | Keep the window open, free space if needed, then retry the save. |
| TS-APP-999 | Unrecognized failure | Retry when the screen offers it. **Copy error details** copies the app version, error code, and recognized operation when available. You decide whether to share them. |
