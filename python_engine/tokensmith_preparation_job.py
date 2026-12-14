"""Resumable preparation and embedding; publish only after a complete replacement exists."""
from __future__ import annotations

from datetime import datetime
from time import monotonic
from pathlib import Path
from typing import Any

try:
    from tokensmith_preparation import completion_client, digest, plain_language_terms, prepare_blocks, read_json, source_blocks, write_json
    from tokensmith_ocr import read_pdf, shared_rapid_model_dir
except ImportError:
    from python_engine.tokensmith_preparation import completion_client, digest, plain_language_terms, prepare_blocks, read_json, source_blocks, write_json
    from python_engine.tokensmith_ocr import read_pdf, shared_rapid_model_dir


try:
    from tokensmith_errors import coded_error, document_error
except ImportError:
    from python_engine.tokensmith_errors import coded_error, document_error

PDF_NEEDS_OCR = str(coded_error('TS-FILE-006', 'This PDF needs OCR. Set OCR to Yes, choose Rapid OCR or Gemma OCR, then resume preparation.'))

def job_directory(user_data_path: str, path: str) -> Path:
    return Path(user_data_path) / 'preparation' / digest(str(Path(path).expanduser().resolve()))


def report(payload: dict) -> dict:
    saved = read_json(job_directory(payload['userDataPath'], payload['path']) / 'report.json', {'documents': []})
    selected = payload.get('documentPath')
    # The outline is cheap; load one document's chunks only when selected.
    result = {**saved, 'documents': []}
    for document in saved.get('documents', []):
        result['documents'].append({**document, 'chunks': (
            read_json(job_directory(payload['userDataPath'], payload['path']) / document['chunksFile'], [])
            if selected == document['path'] and document.get('chunksFile') else []
        )})
    return result


def prepare_document(file_path: Path, material_id: str, payload: dict, engine: Any,
                     complete: Any, cache: Path, progress: Any) -> tuple[dict, list[dict]]:
    """Dispatch each file independently; a mixed folder has no shared input format."""
    settings = payload['preparation']
    suffix = file_path.suffix.lower()
    if suffix not in engine.SUPPORTED_EXTENSIONS:
        raise coded_error('TS-FILE-001', 'Only PDF, Markdown, and text documents are supported.')
    ocr = settings.get('ocr', 'none')
    if settings.get('mode') not in ('basic', 'ai') or ocr not in ('none', 'rapid', 'gemma'):
        raise ValueError('Choose a valid OCR and chunking mode.')
    if settings['mode'] == 'basic' and (suffix != '.pdf' or ocr == 'none'):
        progress(0, 1, 'Basic Chunking', stage='Chunking', stageCompleted=0, stageTotal=1)
        document, chunks = engine.prepare_index_file(material_id, file_path, None,
            payload.get('cleaningProfileId') or engine.DEFAULT_CLEANING_PROFILE_ID, payload.get('cleaningRuleIds'))
    else:
        instructions = settings.get('documentInstructions', {}).get(str(file_path), settings.get('instructions') or '')
        if suffix == '.pdf':
            if ocr == 'none':
                pages, page_count = engine.extract_pdf_pages_pdfium(file_path,
                    payload.get('cleaningProfileId') or engine.DEFAULT_CLEANING_PROFILE_ID, payload.get('cleaningRuleIds'))
            else:
                try:
                    pages, page_count = read_pdf(file_path, ocr, complete, cache / 'ocr',
                        lambda done, total, message: progress(done, total * 2, message,
                            stage='Model setup' if message.startswith(('Loading ', 'Downloading ')) else 'OCR',
                            stageCompleted=done, stageTotal=total),
                        model_dir=shared_rapid_model_dir(payload, lambda message: progress(0, 1, message, stage='Model setup')) if ocr == 'rapid' else None)
                except Exception as error:
                    classified = document_error(error)
                    if 'TOKENSMITH_ERROR:' in str(classified):
                        raise classified
                    raise coded_error('TS-PREP-001', f'OCR could not finish reading this PDF. {error}') from error
        else:
            # Markdown and plain text never enter an OCR engine, even when enabled for PDFs.
            with file_path.open(encoding='utf-8', newline='') as source:
                pages = [{'text': source.read()}]
            page_count = None
        if not any(page['text'].strip() for page in pages):
            raise ValueError(PDF_NEEDS_OCR if suffix == '.pdf' and ocr == 'none' else 'No readable text was found.')
        if settings['mode'] == 'basic':
            progress(1, 2, 'Basic Chunking', stage='Chunking', stageCompleted=0, stageTotal=1)
            chunks = engine.chunk_pdf_pages(pages, payload.get('cleaningRuleIds'))
        else:
            model = payload.get('preparationModel') or {}
            chunks = prepare_blocks(source_blocks(pages), complete, cache / 'text-boundaries',
                instructions, lambda done, total, message: progress(total + done, total * 2, message,
                    stage='Chunking', stageCompleted=done, stageTotal=total),
                window_chars=max(2000, min(6000, (int(model.get('contextLength') or 8192) - 3000) * 2)))
        document = {'id': engine.create_id('document'), 'materialId': material_id, 'title': file_path.stem,
                    'path': str(file_path), 'kind': engine.material_kind(file_path), 'pageCount': page_count,
                    'wordCount': sum(c['wordCount'] for c in chunks), 'chunkCount': len(chunks), 'status': 'ready'}
    if not chunks:
        if suffix == '.pdf' and ocr == 'none' and document.get('wordCount') == 0 and document.get('error') == 'No readable study text was found.':
            raise ValueError(PDF_NEEDS_OCR)
        raise ValueError(document.get('error') or 'No readable text was found.')
    progress(1, 1, 'Chunking complete', stage='Chunking', stageCompleted=1, stageTotal=1)
    document['thumbnails'] = []
    return document, chunks


def stage_timing(clock: dict, stage: dict) -> dict:
    name = stage.get('stage')
    completed = stage.get('stageCompleted', 0)
    size = stage.get('stageTotal', 0)
    now = monotonic()
    if name != clock['name'] or completed < clock.get('last_completed', completed):
        clock.update(name=name, started=now, last_time=now, last_completed=completed, unit_ms=None)
    elapsed = (now - clock['started']) * 1000
    if not name or name == 'Model setup':
        return {}
    advanced = completed - clock['last_completed']
    if advanced > 0:
        interval = (now - clock['last_time']) * 1000
        if interval > 0:
            observed = interval / advanced
            # Recent pages/windows matter more as processing speed changes.
            clock['unit_ms'] = observed if clock['unit_ms'] is None else .4 * observed + .6 * clock['unit_ms']
        clock.update(last_completed=completed, last_time=now)
    result = {'stagePercent': min(100, max(0, completed / max(size, 1) * 100)), 'stageElapsedMs': elapsed}
    if completed >= size and size > 0:
        result['estimatedRemainingMs'] = 0
    elif clock['unit_ms'] is not None:
        result['estimatedRemainingMs'] = max(0, clock['unit_ms'] * (size - completed) - (now - clock['last_time']) * 1000)
    return result


def index(payload: dict, engine: Any) -> dict:
    try:
        from tokensmith_store import upsert_material
    except ImportError:
        from python_engine.tokensmith_store import upsert_material
    path = Path(payload['path']).expanduser().resolve()
    if not path.exists():
        raise coded_error('TS-FILE-002', 'The selected collection no longer exists.')
    user_data = payload['userDataPath']
    settings = payload['preparation']
    if settings.get('mode') not in ('basic', 'ai'):
        raise ValueError('Choose Basic or AI preparation.')
    model = payload.get('preparationModel') or {}
    files = engine.supported_files(path)
    if not files:
        raise coded_error('TS-FILE-001', 'No PDF, Markdown, or text documents were found.')
    directory = job_directory(user_data, str(path))
    material_id = str(payload.get('materialId') or engine.find_material_id_by_import_path(user_data, str(path)) or engine.create_id('material'))
    previous = next((m for m in engine.list_materials(user_data) if m['id'] == material_id or m.get('path') == str(path)), None)
    title = payload.get('title') or (previous or {}).get('title') or path.name
    if previous:
        material_id = previous['id']

    search_clock = {'name': None, 'started': monotonic(), 'initial': 0}
    def progress(phase: str, percent: int, message: str, **extra: Any) -> None:
        if phase == 'embedding':
            extra.update(stage='Preparing search', stageCompleted=extra.get('processedEmbeddings', 0), stageTotal=extra.get('totalEmbeddings', 0))
            if extra['stageTotal']:
                extra.update(stage_timing(search_clock, extra))
        engine.send_progress(payload.get('_requestId'), {'materialId': payload.get('materialId') or material_id,
                             'phase': phase, 'percent': percent, 'totalFiles': len(files), 'message': message, **extra})

    progress('parsing', 1, 'Reading documents')
    wants_terms = settings.get('plainLanguageTerms') is True
    needs_ocr_model = settings.get('ocr') == 'gemma' and any(f.suffix.lower() == '.pdf' for f in files)
    complete = completion_client(model) if settings['mode'] == 'ai' or needs_ocr_model or wants_terms else None
    # Cache keys contain model identity and policy, never credentials.
    identity = {key: model.get(key) for key in ('engine', 'id', 'name', 'remoteModelName', 'baseUrl', 'ollamaModelName', 'ollamaBaseUrl', 'contextLength')}
    model_cache = directory / 'models' / digest(identity)
    documents, prepared, report_documents = [], [], []
    for file_index, file_path in enumerate(files):
        entry = {'title': file_path.stem, 'path': str(file_path), 'status': 'preparing', 'chunkCount': 0}
        progress('parsing', 1 + round(file_index / len(files) * 49), f'Reading {file_path.name}', processedFiles=file_index)
        try:
            stage_clock = {'name': None, 'started': monotonic(), 'initial': 0}
            def document_progress(done, total, message, **stage):
                stage.update(stage_timing(stage_clock, stage))
                fraction = done / max(total, 1)
                if wants_terms:
                    fraction = (fraction + int(stage.get('stage') == 'Search terms')) / 2
                progress('chunking', 1 + round((file_index + fraction) / len(files) * 49),
                         f'{message}: {file_path.name}', processedFiles=file_index, **stage)
            document, chunks = prepare_document(file_path, material_id, payload, engine, complete, model_cache, document_progress)
            if wants_terms:
                def terms_progress(done, total):
                    document_progress(done, total, 'Writing plain-language search terms',
                                      stage='Search terms', stageCompleted=done, stageTotal=total)
                written, skipped = plain_language_terms(chunks, complete, model_cache / 'terms', terms_progress)
                if skipped:
                    entry['warning'] = (f'Added search terms to {written} of {written + skipped} eligible passages. '
                                        'Prepare again to retry the skipped passages.')
            entry.update(status='ready', pageCount=document.get('pageCount'), chunkCount=len(chunks),
                         chunksFile='documents/' + digest(str(file_path)) + '.json')
            write_json(directory / entry['chunksFile'], chunks)
            documents.append(document)
            prepared.append((file_path, document, chunks))
        except Exception as error:
            entry.update(status='needsReview', error=str(document_error(error)))
        report_documents.append(entry)
        write_json(directory / 'report.json', {'documents': report_documents, 'updatedAt': datetime.now().isoformat()})

    failures = [d for d in report_documents if d['status'] != 'ready']
    if not prepared:
        raise ValueError(failures[0]['error'] if failures else 'No searchable text was found.')
    # A failed document must not make its old searchable content disappear during an update.
    # Other documents are prepared and cached; retry only needs to complete the failed work.
    if failures and previous:
        raise coded_error('TS-PREP-005', f'{len(failures)} documents need attention. The previous index is still available.')

    embedding_model = payload.get('model') or {}
    if embedding_model.get('engine') == 'remote' and not embedding_model.get('apiKey'):
        raise coded_error('TS-CLOUD-001', 'Reconnect your cloud search model.', modelId=embedding_model.get('id'), operation='embedding')
    progress('embedding', 50, 'Preparing search model', processedFiles=len(files))
    embedding_key, embed, reason = engine.resolve_embedding_provider_from_spec(embedding_model, payload.get('embeddingGpuEnabled') is not False)
    if reason or embed is None:
        raise coded_error('TS-MODEL-002', 'The embedding model is unavailable.', modelId=embedding_model.get('id'), operation='embedding')
    total = sum(len(chunks) for _, _, chunks in prepared)
    count, stored = 0, []
    # Older adapters silently truncated inputs; do not reuse those vectors.
    embedding_cache = directory / 'embeddings' / 'full-input-v2' / digest(embedding_key)

    def cached_embed(text: str) -> list:
        filename = embedding_cache / (digest(text) + '.json')
        vector = read_json(filename)
        if vector is None:
            vector = embed(text)
            write_json(filename, vector)
        return vector

    def on_split(additional: int) -> None:
        nonlocal total
        total += additional

    for file_path, document, chunks in prepared:
        def on_embedding(done: int, size: int) -> None:
            progress('embedding', 50 + round((count + done) / total * 44), f'Making {file_path.name} searchable',
                     processedFiles=len(files), processedEmbeddings=count + done, totalEmbeddings=total)
        indexed = engine.indexed_chunks(material_id, title, document['id'], document['title'], file_path,
                                       chunks, embedding_key, cached_embed, on_embedding,
                                       embedding_model_spec=embedding_model, on_chunk_split=on_split)
        stored.extend(indexed)
        count += len(indexed)
        document['chunkCount'] = len(indexed)
        entry = next(d for d in report_documents if d['path'] == str(file_path))
        entry['chunkCount'] = len(indexed)
        # Details and citations must describe the actual searchable parts, not oversized originals.
        write_json(directory / entry['chunksFile'], [{k: v for k, v in chunk.items() if k != 'embedding'} for chunk in indexed])
        write_json(directory / 'report.json', {'documents': report_documents, 'updatedAt': datetime.now().isoformat()})
    material = engine.summarize_material(path, material_id, documents, stored)
    material.update(title=title, fileCount=len(files), preparation=settings, preparationModelName=model.get('name'),
                    preparationIssueCount=len(failures) + sum(bool(d.get('warning')) for d in report_documents),
                    isActive=previous.get('isActive', True) if previous else True,
                    embeddingModel=embedding_key, embeddingModelId=embedding_model.get('id'),
                    embeddingModelName=embedding_model.get('name'))
    if failures:
        material['detail'] += f' · {len(failures)} documents need attention'
    progress('saving', 95, 'Saving prepared collection')
    # This transaction replaces SQLite content only after all required embeddings are cached.
    upsert_material(user_data, material, documents, stored, embedding_model=embedding_key, replace_existing=True)
    progress('complete', 100, 'Ready for chat', processedFiles=len(files), processedEmbeddings=total, totalEmbeddings=total)
    return {'material': material}
