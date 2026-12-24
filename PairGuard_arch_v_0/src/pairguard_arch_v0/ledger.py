from __future__ import annotations
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import base64, json, os, hashlib, secrets, uuid, hmac
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
from .core import canonical_json, sha256_json, ContractError, ObservationEvent

class LedgerError(RuntimeError): pass
class IntegrityError(LedgerError): pass

def _atomic(path:Path,data:bytes,mode:int=0o600):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,mode)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
        try: os.chmod(path,mode)
        except OSError: pass
    except Exception:
        tmp.unlink(missing_ok=True); raise

@contextmanager
def _lock(path:Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=open(path,"a+b")
    try:
        try:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(f.fileno(),fcntl.LOCK_UN)
        except ImportError:
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
            try: yield
            finally: msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    finally: f.close()

def init_workspace(path:str|Path)->Path:
    root=Path(path).expanduser().resolve()
    if root.exists() and any(root.iterdir()): raise LedgerError("workspace must be empty")
    (root/"keys").mkdir(parents=True,exist_ok=True); (root/"evidence").mkdir(exist_ok=True); (root/"checkpoints").mkdir(exist_ok=True)
    sk=Ed25519PrivateKey.generate(); pk=sk.public_key()
    priv=sk.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption())
    pub=pk.public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    kid=hashlib.sha256(pub).hexdigest()[:24]
    _atomic(root/"keys/signing_private.pem",priv,0o600)
    _atomic(root/"keys/signing_public.pem",pub,0o644)
    _atomic(root/"keys/privacy_salt.bin",secrets.token_bytes(32),0o600)
    ws={"schema":"pairguard-arch-workspace-v0","created_at":datetime.now(timezone.utc).isoformat(),
        "signer_key_id":kid,"ledger":"evidence/ledger.jsonl",
        "integrity":"SHA256_HASH_CHAIN_PLUS_ED25519_SIGNATURE",
        "warning":"Local signing proves post-ingestion integrity only; it does not prove the truth or origin of manual observations."}
    _atomic(root/"workspace.json",(canonical_json(ws)+"\n").encode(),0o600)
    _atomic(root/"evidence/ledger.jsonl",b"",0o600)
    return root

def _load(root:Path):
    ws=json.loads((root/"workspace.json").read_text("utf-8"))
    if ws.get("schema")!="pairguard-arch-workspace-v0": raise LedgerError("workspace schema invalid")
    return ws
def _priv(root:Path):
    k=serialization.load_pem_private_key((root/"keys/signing_private.pem").read_bytes(),password=None)
    if not isinstance(k,Ed25519PrivateKey): raise IntegrityError("private key must be Ed25519")
    return k
def _pub(root:Path):
    k=serialization.load_pem_public_key((root/"keys/signing_public.pem").read_bytes())
    if not isinstance(k,Ed25519PublicKey): raise IntegrityError("public key must be Ed25519")
    return k


def account_reference(path:str|Path, stable_local_alias:str)->str:
    """Return a stable workspace-local pseudonym; never store a real account identifier.

    `stable_local_alias` should be a non-sensitive local label chosen by the operator.
    The random workspace salt makes the same alias map differently in another workspace.
    """
    root=Path(path).expanduser().resolve()
    alias=stable_local_alias.strip()
    if not alias or len(alias)>128:
        raise LedgerError("alias must contain 1..128 characters")
    salt_path=root/"keys/privacy_salt.bin"
    if not salt_path.is_file():
        raise IntegrityError("privacy salt missing")
    salt=salt_path.read_bytes()
    if len(salt)<32:
        raise IntegrityError("privacy salt invalid")
    return hmac.new(salt,alias.encode("utf-8"),hashlib.sha256).hexdigest()[:32]
def _body(r:dict): return {k:v for k,v in r.items() if k not in {"record_hash","signature"}}
def _read(root:Path,ws:dict):
    p=root/ws["ledger"]
    if not p.is_file(): raise IntegrityError("ledger missing")
    rows=[]
    with p.open("r",encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            try:
                x=json.loads(line)
                if not isinstance(x,dict): raise ValueError()
                rows.append(x)
            except Exception as exc: raise IntegrityError(f"invalid ledger row {i}") from exc
    return rows
def _verify(root:Path,ws:dict,rows:list[dict]):
    pubbytes=(root/"keys/signing_public.pem").read_bytes()
    kid=hashlib.sha256(pubbytes).hexdigest()[:24]
    if kid!=ws["signer_key_id"]: raise IntegrityError("key id mismatch")
    pub=_pub(root); prev="0"*64; ids=set()
    for seq,r in enumerate(rows,1):
        if r.get("sequence")!=seq or r.get("previous_hash")!=prev: raise IntegrityError(f"sequence/chain failure at {seq}")
        if not isinstance(r.get("event_id"),str) or r["event_id"] in ids: raise IntegrityError(f"replay/duplicate at {seq}")
        if r.get("signer_key_id")!=kid: raise IntegrityError("unexpected signer")
        digest=sha256_json(_body(r))
        if r.get("record_hash")!=digest: raise IntegrityError(f"hash mismatch at {seq}")
        try: pub.verify(base64.b64decode(r["signature"],validate=True),bytes.fromhex(digest))
        except (InvalidSignature,ValueError,KeyError,TypeError) as exc: raise IntegrityError(f"signature invalid at {seq}") from exc
        ids.add(r["event_id"]); prev=digest
    return {"valid":True,"count":len(rows),"last_sequence":len(rows),"last_hash":prev,
            "signer_key_id":kid,"integrity_scope":"post-ingestion integrity relative to this trusted local key"}
def verify_ledger(path:str|Path):
    root=Path(path).expanduser().resolve(); ws=_load(root)
    with _lock(root/"evidence/.lock"): return _verify(root,ws,_read(root,ws))
def append_record(path:str|Path,event_type:str,payload:dict,event_id:str|None=None):
    root=Path(path).expanduser().resolve(); ws=_load(root)
    if event_type not in {"observation","baseline","assessment","nucleus6"}: raise LedgerError("unsupported event type")
    if not isinstance(payload,dict): raise LedgerError("payload must be object")
    if event_type=="observation":
        # Revalidate the event at the trust boundary; no caller bypass.
        from .core import ObservationStatus
        try:
            event=ObservationEvent(event_id=payload["event_id"],session_id=payload["session_id"],
                sequence=payload["sequence"],account_ref=payload["account_ref"],probe_id=payload["probe_id"],
                status=ObservationStatus(payload["status"]),value=payload.get("value"),uncertainty=payload["uncertainty"],
                observed_at=payload["observed_at"],captured_at=payload["captured_at"],
                source=payload["source"],context=payload.get("context",{})).validate()
            payload=event.to_dict()
        except Exception as exc: raise LedgerError(f"observation schema invalid: {exc}") from exc
    with _lock(root/"evidence/.lock"):
        rows=_read(root,ws); _verify(root,ws,rows)
        eid=event_id or (payload.get("event_id") if event_type=="observation" else None) or str(uuid.uuid4())
        if not eid or any(x.get("event_id")==eid for x in rows): raise LedgerError("event_id replay")
        body={"sequence":len(rows)+1,"event_id":eid,"created_at":datetime.now(timezone.utc).isoformat(),
              "event_type":event_type,"payload":payload,"previous_hash":rows[-1]["record_hash"] if rows else "0"*64,
              "signer_key_id":ws["signer_key_id"]}
        digest=sha256_json(body); sig=_priv(root).sign(bytes.fromhex(digest))
        record={**body,"record_hash":digest,"signature":base64.b64encode(sig).decode("ascii")}
        p=root/ws["ledger"]
        with p.open("a",encoding="utf-8") as f:
            f.write(canonical_json(record)+"\n"); f.flush(); os.fsync(f.fileno())
        return record

def create_checkpoint(path:str|Path,destination:str|Path):
    root=Path(path).expanduser().resolve(); ws=_load(root)
    with _lock(root/"evidence/.lock"):
        state=_verify(root,ws,_read(root,ws))
    body={"schema":"pg-checkpoint-v0","workspace_key_id":ws["signer_key_id"],
          "sequence":state["last_sequence"],"last_hash":state["last_hash"],
          "created_at":datetime.now(timezone.utc).isoformat()}
    digest=sha256_json(body); sig=_priv(root).sign(bytes.fromhex(digest))
    obj={**body,"digest":digest,"signature":base64.b64encode(sig).decode("ascii")}
    _atomic(Path(destination).expanduser().resolve(),(canonical_json(obj)+"\n").encode(),0o600)
    return obj

def verify_checkpoint(path:str|Path,checkpoint_path:str|Path):
    root=Path(path).expanduser().resolve(); ws=_load(root)
    cp=json.loads(Path(checkpoint_path).read_text("utf-8"))
    body={k:v for k,v in cp.items() if k not in {"digest","signature"}}
    digest=sha256_json(body)
    if cp.get("digest")!=digest or cp.get("workspace_key_id")!=ws["signer_key_id"]:
        raise IntegrityError("checkpoint identity/hash mismatch")
    try: _pub(root).verify(base64.b64decode(cp["signature"],validate=True),bytes.fromhex(digest))
    except Exception as exc: raise IntegrityError("checkpoint signature invalid") from exc
    state=verify_ledger(root)
    if state["last_sequence"]<cp["sequence"]: raise IntegrityError("ledger rollback/truncation below external checkpoint")
    # Verify the exact checkpoint prefix even when the current ledger has later records.
    ws2=_load(root)
    rows=_read(root,ws2)
    if cp["sequence"]==0:
        prefix="0"*64
    else:
        prefix=rows[cp["sequence"]-1]["record_hash"]
    if prefix!=cp["last_hash"]:
        raise IntegrityError("checkpoint prefix hash mismatch (rollback or fork)")
    return {"valid":True,"checkpoint_sequence":cp["sequence"],"ledger_sequence":state["last_sequence"],
            "notice":"Store the checkpoint outside this workspace; a locally replaceable checkpoint cannot prevent coordinated rollback."}
