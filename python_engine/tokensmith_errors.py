"""Stable error payloads shared with the desktop recovery UI."""
import json
import re


class RecoveryError(ValueError):
    """An operational failure that must bypass model-output validation retries."""


def coded_error(code: str, message: str, **context) -> ValueError:
    safe = {key: value for key, value in context.items()
            if key in ('modelId', 'modelName', 'materialId', 'operation') and isinstance(value, str)}
    return RecoveryError(message + '\nTOKENSMITH_ERROR:' + json.dumps({'code': code, **safe}))


def provider_error(status, detail, model, operation):
    cloud = model.get('engine') == 'remote' or (not model.get('engine') and bool(model.get('remoteModelName')))
    if status == 401 and cloud:
        code = 'TS-CLOUD-001'
    elif cloud and (status == 402 or re.search(r'insufficient_quota|billing|credit balance|quota.*(?:exceed|exhaust)', detail, re.I)):
        code = 'TS-CLOUD-003'
    elif status == 403 and cloud:
        code = 'TS-CLOUD-002'
    elif status == 429 and cloud:
        code = 'TS-CLOUD-004'
    elif status == 404:
        code = 'TS-MODEL-002'
    elif re.search(r'out of memory|requires more system memory', detail, re.I):
        code = 'TS-MODEL-004'
    elif status == 413 or re.search(r'context.length|input too long', detail, re.I):
        code = 'TS-MODEL-005'
    elif status in (400, 422):
        code = 'TS-MODEL-008'
    elif status in (408, 504):
        code = 'TS-MODEL-003'
    else:
        code = 'TS-CLOUD-005' if cloud else 'TS-MODEL-001'
    return coded_error(code, f'The model returned HTTP {status}.', operation=operation, modelId=model.get('id'))


def document_error(error):
    message = str(error)
    if 'TOKENSMITH_ERROR:' in message:
        return error
    if isinstance(error, PermissionError) or 'permission denied' in message.lower():
        code = 'TS-FILE-003'
    elif isinstance(error, FileNotFoundError):
        code = 'TS-FILE-002'
    elif 'incorrect password' in message.lower():
        code = 'TS-FILE-004'
    elif 'failed to load document (pdfium:' in message.lower():
        code = 'TS-FILE-005'
    elif 'no readable' in message.lower():
        code = 'TS-FILE-007'
    else:
        return error
    return coded_error(code, message)
