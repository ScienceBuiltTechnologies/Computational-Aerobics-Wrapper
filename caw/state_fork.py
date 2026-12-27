"""Bounded JSON-only state snapshots and explicit transactional retention.

Owns only the declared in-memory channel, never model parameters/KV caches/files.
No automatic retention; model candidates cannot authorize a commit.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import threading

MAX_BYTES = 64 * 1024
MAX_DEPTH = 12
MAX_NODES = 8192


def _encode(doc):
    count = 0
    def check(value, depth=0):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ValueError("state structure exceeds bounds")
        if value is None or type(value) in (bool, str):
            if type(value) is str and len(value) > MAX_BYTES:
                raise ValueError("state string too long")
        elif type(value) is int:
            if abs(value) > 2**53-1: raise ValueError("state integer outside portable range")
        elif type(value) is float:
            if not math.isfinite(value): raise ValueError("nonfinite state")
        elif type(value) is list:
            for item in value: check(item, depth+1)
        elif type(value) is dict:
            for k,v in value.items():
                if type(k) is not str or len(k) > 128: raise ValueError("invalid state key")
                check(v, depth+1)
        else:
            raise ValueError("state must be plain JSON")
    if type(doc) is not dict: raise ValueError("state must be an object")
    check(doc)
    raw = json.dumps(doc,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
    if len(raw)>MAX_BYTES: raise ValueError("state exceeds byte budget")
    return raw


@dataclass(frozen=True)
class Snapshot:
    revision: int
    payload: bytes

    @property
    def sha256(self):
        return hashlib.sha256(self.payload).hexdigest()

    def read(self):
        return json.loads(self.payload)


@dataclass(frozen=True)
class RetentionPolicy:
    """Allowlist selected by the experiment controller, not candidate content."""
    channel: str = "discard"
    allowed_keys: tuple[str,...] = ()

    def __post_init__(self):
        if self.channel not in ("discard","explicit-retention"):
            raise ValueError("unknown retention channel")
        if type(self.allowed_keys) is not tuple or any(type(k) is not str or not k for k in self.allowed_keys):
            raise ValueError("invalid retention allowlist")
        if len(set(self.allowed_keys))!=len(self.allowed_keys):
            raise ValueError("duplicate retention keys")
        if (self.channel=="discard" and self.allowed_keys) or (self.channel=="explicit-retention" and not self.allowed_keys):
            raise ValueError("retention policy inconsistent")


DISCARD = RetentionPolicy()


class StateStore:
    def __init__(self, initial):
        self._payload = _encode(initial)
        self._revision = 0
        self._lock = threading.Lock()

    def snapshot(self):
        with self._lock:
            return Snapshot(self._revision,self._payload)

    def fork(self, policy=DISCARD):
        if type(policy) is not RetentionPolicy:
            raise ValueError("controller must supply an explicit retention policy")
        snap = self.snapshot()
        if not set(policy.allowed_keys)<=set(snap.read()):
            raise ValueError("retention key not in declared state schema")
        return Branch(self,snap,policy)

    def _commit(self, base, proposal, keys):
        with self._lock:
            if self._revision != base.revision or self._payload != base.payload:
                raise RuntimeError("stale branch; no retention applied")
            data = base.read()
            for k in keys: data[k] = proposal[k]
            new = _encode(data)
            self._payload = new
            self._revision += 1
            return Snapshot(self._revision,self._payload)


class Branch:
    def __init__(self, store, base, policy):
        self._store = store
        self._base = base
        self._policy = policy
        self._draft = base.payload
        self._outcome = "OPEN"
        self._result = None
        self._draft_sha = None
        self._committed_keys = ()
        self._owner = threading.get_ident()
        self._entered = False
        self._requested = None

    @property
    def outcome(self): return self._outcome

    def _open(self):
        if threading.get_ident()!=self._owner: raise RuntimeError("branch requires its owning controller thread")
        if self._outcome != "OPEN": raise RuntimeError("branch closed")

    def read(self):
        self._open()
        return json.loads(self._draft)

    def set(self,key,value):
        self._open()
        if self._requested is not None: raise RuntimeError("commit staged; branch is sealed for commit")
        doc = self.read()
        if key not in doc: raise ValueError("undeclared state key")
        doc[key] = value
        self._draft = _encode(doc)

    def _close(self,outcome,result,keys=()):
        self._draft_sha = hashlib.sha256(self._draft).hexdigest()
        self._draft = None
        self._result = result
        self._outcome = outcome
        self._committed_keys = keys

    def discard(self):
        self._open()
        self._close("DISCARDED",self._store.snapshot())

    def commit(self,keys):
        self._open()
        if not self._entered or self._requested is not None: raise RuntimeError("commit must be staged once inside context")
        if self._policy.channel != "explicit-retention":
            raise RuntimeError("retention not authorized")
        if type(keys) is not tuple or not keys or any(type(k) is not str for k in keys) or len(set(keys))!=len(keys):
            raise ValueError("commit requires explicit unique keys")
        if not set(keys)<=set(self._policy.allowed_keys):
            raise ValueError("commit outside retention allowlist")
        # Stage only. A later exception in this context discards the branch.
        self._requested=keys

    def receipt(self):
        if self._outcome == "OPEN": raise RuntimeError("branch still open")
        return {"outcome":self._outcome,"channel":self._policy.channel,
                "base_revision":self._base.revision,"base_sha256":self._base.sha256,
                "draft_sha256":self._draft_sha,"result_revision":self._result.revision,
                "result_sha256":self._result.sha256,"committed_keys":list(self._committed_keys)}

    def __enter__(self):
        self._open()
        if self._entered: raise RuntimeError("branch context already entered")
        self._entered=True
        return self

    def __exit__(self,exc_type,exc,tb):
        if self._outcome=="OPEN":
            if exc_type is None and self._requested is not None:
                try:
                    result=self._store._commit(self._base,self.read(),self._requested)
                    self._close("COMMITTED",result,self._requested)
                except BaseException:
                    self.discard()
                    raise
            else:
                self.discard()
        return False
