"""Fail on forbidden release artifacts, common secrets and machine-specific paths."""
from pathlib import Path
import re
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'private machine path': re.compile(r'/(?:home/[^/\s"<>]+|root/|workspace/)|[A-Z]:\\Users\\'),
    'credential': re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----'),
    'personal email': re.compile(r'[A-Za-z0-9._%+-]+@(?:gmail|qq|outlook|hotmail|163|126)\.[A-Za-z]+'),
}


def inspect_text(text):
    return [label for label, pattern in PATTERNS.items() if pattern.search(text)]


def public_paper_file(name):
    return name in {'paper/README.md', 'paper/appendix.pdf'} or (
        Path(name).parent == Path('paper/figures') and name.endswith('.png'))


def inspect_figure(data):
    # Allow only the image and resolution chunks emitted by pdftoppm.
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'invalid PNG signature'
    pos = 8
    chunks = []
    while pos + 12 <= len(data):
        end = pos + 8 + int.from_bytes(data[pos:pos + 4], 'big')
        kind = data[pos + 4:pos + 8]
        if kind not in {b'IHDR', b'pHYs', b'IDAT', b'IEND'}:
            return 'unexpected PNG metadata or chunk'
        if end + 4 > len(data) or zlib.crc32(data[pos + 4:end]) != int.from_bytes(data[end:end + 4], 'big'):
            return 'damaged PNG chunk'
        chunks.append(kind)
        pos = end + 4
        if kind == b'IEND':
            break
    if pos != len(data) or chunks[:1] != [b'IHDR'] or b'IDAT' not in chunks or chunks[-1] != b'IEND':
        return 'incomplete PNG or trailing data'
    return None


def release_files():
    output = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=ROOT)
    return sorted(set(part.decode() for part in output.split(b'\0') if part))


def main():
    errors = []
    for name in release_files():
        path = ROOT / name
        if path.is_symlink():
            errors.append((name, 'symlink not allowed'))
            continue
        if name.startswith('paper/') and not public_paper_file(name):
            errors.append((name, 'only the paper README, appendix PDF and PNG figures are public'))
            continue
        if path.suffix in {'.so', '.pyc', '.o', '.pth', '.pt', '.ckpt', '.npy', '.npz', '.zip'} or any(
                part in {'node_modules','datasets','weights','checkpoints','__pycache__','.env'} for part in path.parts):
            errors.append((name, 'forbidden release artifact'))
        if path.stat().st_size > 20 * 1024 * 1024:
            errors.append((name, 'unexpected large file'))
            continue
        if name.startswith('paper/figures/'):
            if issue := inspect_figure(path.read_bytes()):
                errors.append((name, issue))
        elif path.suffix == '.pdf':
            import fitz
            with fitz.open(path) as document:
                if any(document.metadata.get(key) for key in ['author','creator','title','subject','keywords','creationDate','modDate']):
                    errors.append((name, 'PDF metadata must be cleared'))
                if document.embfile_count():
                    errors.append((name, 'unexpected embedded file'))
                for issue in inspect_text('\n'.join(page.get_text() for page in document)):
                    errors.append((name, issue))
        else:
            text = path.read_text(encoding='utf-8')
            for issue in inspect_text(text):
                errors.append((name, issue))
    for name, reason in errors:
        print(f'FAIL {name}: {reason}')
    if errors:
        raise SystemExit(1)
    print(f'Release scan passed: {len(release_files())} files; no forbidden artifacts or recognized privacy markers')


if __name__ == '__main__':
    main()
