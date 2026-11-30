"""Embedding budgets are enforced after semantic grouping, without discarding text."""
import hashlib
import re

EMBEDDING_TEXT_LIMIT = 8000


class EmbeddingInputTooLong(ValueError):
    """Only an explicit input-size rejection may trigger automatic splitting."""


def input_too_long(status, detail):
    return status in (400, 413, 422) and bool(re.search(
        r'input length exceeds|maximum context length|exceeds? (?:the )?(?:model.?s? )?(?:maximum |max )?(?:context|token|input).*limit|'
        r'(?:input|text|sequence|request).{0,60}(?:too long|too many tokens)|'
        r'(?:input|token).{0,40}(?:exceeds?|exceeded).{0,40}(?:limit|maximum)|context_length_exceeded', detail, re.I))


def embedding_token_limit(model):
    limits = []
    for key in ('inputTokenLimit', 'contextLength'):
        value = model.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            limits.append(value)
    return min(limits) if limits else None


def embedding_byte_budget(model):
    # A conservative UTF-8 byte budget avoids assuming four characters per token.
    # Tokenizers differ; explicit provider rejections are still handled below.
    limit = embedding_token_limit(model)
    return min(EMBEDDING_TEXT_LIMIT, max(1, limit - 32)) if limit else 2048


def split_text(text, budget):
    parts, start, size, last_space = [], 0, 0, 0
    for i, char in enumerate(text):
        width = len(char.encode('utf-8'))
        if size + width > budget and i > start:
            end = last_space if last_space > start + (i - start) * .75 else i
            parts.append(text[start:end])
            start = end
            size = len(text[start:i].encode('utf-8'))
        size += width
        if char.isspace():
            last_space = i + 1
    parts.append(text[start:])
    # Never send an empty/whitespace-only input; retain that whitespace in a neighbor.
    for i in range(len(parts) - 1, -1, -1):
        if not parts[i].strip() and len(parts) > 1:
            empty = parts.pop(i)
            if i: parts[i - 1] += empty
            else: parts[0] = empty + parts[0]
    return parts


def linked_parts(chunk, texts, identity=''):
    if len(texts) == 1 and texts[0] == chunk['text']:
        return [chunk]
    parent = 'embedding-' + hashlib.sha256((identity + str(chunk.get('tokensmithChunkId', '')) + chunk['text']).encode()).hexdigest()[:20]
    return [{**chunk, 'text': text, 'chunkSize': len(text), 'wordCount': len(text.split()),
             'parentId': parent, 'part': i + 1, 'parts': len(texts),
             'tokensmithChunkId': f'{parent}-{i + 1}'} for i, text in enumerate(texts)]
