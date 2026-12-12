"""Small, real PDFs for failure/recovery tests; no downloaded documents or OCR models."""
import hashlib
import struct
import sys
from pathlib import Path


def rc4(key, data):
    state = list(range(256))
    j = 0
    for i in range(256):
        j = (j + state[i] + key[i % len(key)]) % 256
        state[i], state[j] = state[j], state[i]
    i = j = 0
    result = bytearray()
    for value in data:
        i = (i + 1) % 256
        j = (j + state[i]) % 256
        state[i], state[j] = state[j], state[i]
        result.append(value ^ state[(state[i] + state[j]) % 256])
    return bytes(result)


def write_pdf(path, text, password=None):
    stream = ('BT /F1 12 Tf 30 700 Td (' + text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)') + ') Tj ET').encode()
    encryption = b''
    file_id = hashlib.md5(b'tokensmith-pdf-fixture').digest()
    if password:
        # Standard PDF revision 2 encryption, used only to create a password-protected fixture.
        padding = bytes.fromhex('28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a')
        user = (password.encode() + padding)[:32]
        owner = rc4(hashlib.md5((b'fixture-owner' + padding)[:32]).digest()[:5], user)
        key = hashlib.md5(user + owner + struct.pack('<i', -4) + file_id).digest()[:5]
        token = rc4(key, padding)
        stream = rc4(hashlib.md5(key + b'\x04\x00\x00\x00\x00').digest()[:10], stream)
        encryption = f'<< /Filter /Standard /V 1 /R 2 /Length 40 /P -4 /O <{owner.hex()}> /U <{token.hex()}> >>'.encode()
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
               b'<< /Length ' + str(len(stream)).encode() + b' >>\nstream\n' + stream + b'\nendstream',
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
    if encryption:
        objects.append(encryption)
    data = bytearray(b'%PDF-1.4\n'); offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data)); data.extend(f'{number} 0 obj\n'.encode() + obj + b'\nendobj\n')
    xref = len(data)
    data.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for offset in offsets[1:]:
        data.extend(f'{offset:010d} 00000 n \n'.encode())
    extra = f' /Encrypt 6 0 R /ID [<{file_id.hex()}> <{file_id.hex()}>]' if encryption else ''
    data.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R{extra} >>\nstartxref\n{xref}\n%%EOF\n'.encode())
    path.write_bytes(data)
    # Validate that this is a usable PDF, including with the known password.
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(str(path), password=password) as pdf:
        assert len(pdf) == 1


if __name__ == '__main__':
    path, kind, text = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if kind == 'corrupt':
        path.write_bytes(b'%PDF-1.4\ntruncated download')
    elif kind == 'empty':
        path.write_bytes(b'')
    elif kind == 'scanned':
        from PIL import Image, ImageDraw
        image = Image.new('RGB', (612, 792), 'white')
        ImageDraw.Draw(image).text((30, 40), text, fill='black')
        image.save(path, 'PDF')
    else:
        write_pdf(path, '' if kind == 'blank' else text, 'fixture-password' if kind == 'encrypted' else None)
