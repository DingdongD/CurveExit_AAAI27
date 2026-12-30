"""Create or verify content hashes for all nonignored release files."""
import argparse
import hashlib
from pathlib import Path

from check_release import ROOT, release_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    output = ROOT / 'SHA256SUMS'
    if args.write:
        output.write_text(''.join(f'{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n'
                                  for name in release_files() if name != 'SHA256SUMS'), encoding='utf-8')
    else:
        for line in output.read_text().splitlines():
            expected, name = line.split('  ', 1)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise SystemExit(f'Hash mismatch: {name}')
    print('Release checksums written' if args.write else 'Release checksums verified')


if __name__ == '__main__':
    main()
