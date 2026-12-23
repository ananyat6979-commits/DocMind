"""Explicit tenant-scoped PostgreSQL adapter. Runtime credentials cannot migrate."""
from contextlib import contextmanager
from dataclasses import dataclass, replace, field
import re
from typing import Any

from docmind.liveness import ServiceLost


@dataclass(frozen=True)
class DatabaseScope:
    dsn: str = field(repr=False)
    tenant: str
    lease_job: str | None = None
    lease_token: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}",self.tenant):raise ValueError("Invalid tenant scope")
        if not self.dsn.startswith(("postgresql://","postgres://")):raise ValueError("PostgreSQL URL required")

    def fenced(self,job,token):return replace(self,lease_job=job,lease_token=token)


class LeaseLost(RuntimeError):
    pass


def database_unreachable(exc: BaseException) -> bool:
    """Whether a request failed because PostgreSQL refused, dropped or stopped answering it."""
    if isinstance(exc,ServiceLost):return True
    try:
        import psycopg
    except ImportError:
        return False
    # Timeouts and lock conflicts share the base class, but carry an SQL state.
    # Class 57P is a server that is shutting down or starting, 53 one without a free connection, memory or disk.
    return isinstance(exc,psycopg.OperationalError) and (exc.sqlstate is None or exc.sqlstate.startswith(("57P","53")))


class Record(dict):
    def __getitem__(self,key):
        return list(self.values())[key] if isinstance(key,int) else super().__getitem__(key)
    def __iter__(self):return iter(self.values())
    def keys(self):return super().keys()


def row_factory(cursor):
    names=[c.name for c in cursor.description] if cursor.description else []
    return lambda values: Record(zip(names,values))


# Existing storage statements contain no escaped or dollar-quoted SQL literals.
# Tokenize quoted strings before converting SQLite bind markers and the user column.
def translate(sql):
    parts=re.split(r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\")",sql)
    for i in range(0,len(parts),2):
        parts[i]=re.sub(r"\buser\b",'"user"',parts[i],flags=re.I).replace("?","%s")
    result="".join(parts)
    match=re.match(r"\s*INSERT OR REPLACE INTO (meta|documents|reviews)\(([^)]+)\)(.*)",result,re.I|re.S)
    if match:
        table,columns,tail=match.groups();names=[c.strip() for c in columns.split(',')]
        primary={"meta":"key","documents":"file_id","reviews":"response_id"}[table.lower()]
        updates=','.join(f'{c}=EXCLUDED.{c}' for c in names if c!=primary)
        result=f"INSERT INTO {table}({columns}){tail} ON CONFLICT (tenant_id,{primary}) DO UPDATE SET {updates}"
    return result


class Connection:
    def __init__(self,raw,scope):self.raw=raw;self.scope=scope
    def execute(self,sql,params=()):
        if sql=="BEGIN IMMEDIATE":
            return self.raw.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",("queue:"+self.scope.tenant,))
        match=re.fullmatch(r"PRAGMA table_info\((\w+)\)",sql)
        if match:
            return self.raw.execute("SELECT column_name AS name FROM information_schema.columns WHERE table_schema='docmind' AND table_name=%s",(match[1],))
        if "FROM sqlite_master" in sql:
            return self.raw.execute("SELECT table_name AS name FROM information_schema.tables WHERE table_schema='docmind'")
        return self.raw.execute(translate(sql),params)
    def executemany(self,sql,params):
        if sql.startswith("INSERT INTO chunks("):
            import numpy as np
            import json
            sql=sql.replace("metadata, embedding)","metadata, embedding, embedding_vector)").replace("?, ?, ?, ?, ?, ?, ?, ?, ?)","?, ?, ?, ?, ?, ?, ?, ?, ?, ?::vector)")
            params=[(*row,json.dumps(np.frombuffer(row[-1],dtype="float32").tolist())) for row in params]
        with self.raw.cursor() as cursor:cursor.executemany(translate(sql),params)
    def executescript(self,script):
        names=re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)",script)
        for name in names:
            if not self.raw.execute("SELECT to_regclass(%s) AS name",('docmind.'+name,)).fetchone()["name"]:
                raise RuntimeError("Database migration required before runtime startup")
    def corpus_lock(self,shared=False):
        function="pg_advisory_xact_lock_shared" if shared else "pg_advisory_xact_lock"
        self.raw.execute(f"SELECT {function}(hashtextextended(%s,0))",("corpus:"+self.scope.tenant,))
    def check_lease(self):
        if not self.scope.lease_job:return
        row=self.raw.execute("SELECT 1 FROM ingestion_jobs WHERE job_id=%s AND status='running' AND lease_token=%s AND lease_until>EXTRACT(EPOCH FROM clock_timestamp()) FOR SHARE",
            (self.scope.lease_job,self.scope.lease_token)).fetchone()
        if not row:raise LeaseLost("Ingestion lease expired or replaced")


# Opening a connection costs more than most statements, so each process keeps a few.
MAX_IDLE_CONNECTIONS = 16
_idle: dict[str, list] = {}
# When the network between them is cut, both sides give the connection up after about ten seconds.
# By default the server would keep a transaction open for two hours, and with it the lock that every quota check needs.
_KEEPALIVE: dict[str, Any] = {
    "keepalives_idle": 4, "keepalives_interval": 2, "keepalives_count": 3, "tcp_user_timeout": 10_000,
    "options": "-c tcp_keepalives_idle=4 -c tcp_keepalives_interval=2 -c tcp_keepalives_count=3 -c tcp_user_timeout=10000"}


def _begin(raw,scope):
    """Start the transaction. Its settings, tenant included, end with it."""
    unsafe=raw.execute("""SELECT rolsuper OR rolbypassrls AS unsafe,
        set_config('search_path','docmind,public,pg_catalog',true),
        set_config('docmind.tenant',%s,true),
        set_config('statement_timeout','15000',true),
        set_config('lock_timeout','5000',true)
        FROM pg_roles WHERE rolname=current_user""",(scope.tenant,)).fetchone()["unsafe"]
    if unsafe:raise RuntimeError("Runtime database role must not bypass row policies")


def _checkout(scope):
    import psycopg
    idle=_idle.setdefault(scope.dsn,[])
    while True:
        # list.pop is atomic, so two threads never receive the same connection.
        try:raw=idle.pop()
        except IndexError:break
        try:
            _begin(raw,scope)
            return raw
        except psycopg.OperationalError:raw.close()  # The server went away while it was idle.
        except BaseException:raw.close();raise
    raw=psycopg.connect(scope.dsn,row_factory=row_factory,connect_timeout=10,prepare_threshold=None,**_KEEPALIVE)
    try:_begin(raw,scope)
    except BaseException:raw.close();raise
    return raw


def ping(scope):
    """Return once the database has answered a statement."""
    with connect(scope) as conn:conn.execute("SELECT 1")


@contextmanager
def connect(scope):
    raw=_checkout(scope)
    try:
        conn=Connection(raw,scope);conn.check_lease()
        yield conn
        conn.check_lease()
        raw.commit()
    except BaseException:
        raw.close()  # Closing rolls back, and leaves nothing behind for the next user.
        raise
    idle=_idle[scope.dsn]
    if len(idle)<MAX_IDLE_CONNECTIONS:idle.append(raw)
    else:raw.close()
