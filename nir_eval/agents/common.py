"""Small JSON/file contracts shared by the optional agents."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

from ..business.schema import ValidationError, canonical, digest, strict_json, fields


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return strict_json(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        stream.write(canonical(value)+'\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def append(path, value):
    with Path(path).open('a',encoding='utf-8') as stream:
        stream.write(canonical(value)+'\n');stream.flush();os.fsync(stream.fileno())


def copy_json(value): return strict_json(canonical(value))


def plain_filename(value):
    if not isinstance(value,str) or not value or value in {'.','..'} or Path(value).name!=value:
        raise ValidationError('Expected a plain filename')
    return value
