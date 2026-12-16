"""Bounded JSONL reads and durable, portable append operations."""
from contextlib import contextmanager
import os
from pathlib import Path
import threading
from ...business.schema import ValidationError,canonical,strict_json

_LOCKS={};_GUARD=threading.Lock()


def rows(path):
    path=Path(path)
    if not path.exists():return []
    if path.is_symlink() or path.stat().st_size>64*1024*1024:raise ValidationError('Unsafe or oversized retrieval cache file')
    result=[]
    with path.open('r',encoding='utf-8',newline='') as stream:
        for line in stream:
            if not line.endswith('\n'):raise ValidationError('Unfinished JSONL write; preserve source and recover separately')
            if len(line.encode('utf-8'))>4*1024*1024:raise ValidationError('Oversized retrieval cache row')
            result.append(strict_json(line))
            if len(result)>10000:raise ValidationError('Retrieval cache file exceeds 10000 rows')
    return result


def append(path,value):
    body=canonical(value)+'\n'
    if len(body.encode('utf-8'))>4*1024*1024:raise ValidationError('Oversized retrieval cache row')
    path=Path(path)
    if path.is_symlink() or path.exists() and path.stat().st_size+len(body.encode('utf-8'))>64*1024*1024:
        raise ValidationError('Retrieval cache file size limit exceeded')
    with path.open('a',encoding='utf-8') as stream:
        stream.write(body);stream.flush();os.fsync(stream.fileno())


@contextmanager
def locked(directory,name):
    root=Path(directory).resolve();root.mkdir(parents=True,exist_ok=True)
    path=root/('.'+name+'.lock')
    with _GUARD:lock=_LOCKS.setdefault(str(path),threading.RLock())
    with lock:
        if path.is_symlink():raise ValidationError('Lock path must not be a symlink')
        with path.open('a',encoding='utf-8') as stream:
            try:import fcntl
            except ImportError:fcntl=None
            if fcntl is not None:fcntl.flock(stream,fcntl.LOCK_EX)
            try:yield fcntl is not None
            finally:
                if fcntl is not None:fcntl.flock(stream,fcntl.LOCK_UN)
