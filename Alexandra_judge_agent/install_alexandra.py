"""Copy only new delivery files into an existing Tochka checkout."""
from pathlib import Path
import shutil
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 install_alexandra.py /path/to/project_tochka')
    source = Path(__file__).resolve().parent/'files'
    target = Path(sys.argv[1]).expanduser().resolve()
    if not (target/'nir_eval/business/evaluation.py').is_file():
        raise SystemExit('Target must be the root of project_tochka')
    entries = [(p, target/p.relative_to(source)) for p in source.rglob('*') if p.is_file()]
    if any(dst.exists() or dst.is_symlink() for _, dst in entries):
        raise SystemExit('Stopped: destination files already exist. Nothing copied.')
    for src, dst in entries:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open('rb') as inp, dst.open('xb') as out:
            shutil.copyfileobj(inp, out)
    print(f'Added {len(entries)} new files. No GitHub operation performed.')

if __name__ == '__main__': main()
