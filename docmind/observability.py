"""Authenticate before quota allocation; trace every response, including rejections."""
import json
import os
import hashlib
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from starlette.responses import JSONResponse
from docmind.auth import authenticate
from docmind.liveness import DATABASE
from docmind.postgres import database_unreachable
from docmind.telemetry.tracing import record_request, span


class BodyTooLarge(Exception):
    pass


class RequestMonitor:
    def __init__(self, limit_per_minute=60, limit_per_ip=300, failed_auth_per_ip=30):
        self.limit = limit_per_minute
        self.ip_limit = limit_per_ip
        self.failed_auth_limit = failed_auth_per_ip
        self.failed_auth: dict[str, deque] = defaultdict(deque)
        self.buckets = defaultdict(deque)
        self.ip_buckets = defaultdict(deque)
        self.lock = threading.Lock()
        self.counts = defaultdict(int)
        self.tenant_counts: dict[str,dict[str,int]] = defaultdict(lambda: defaultdict(int))

    def _quota(self, buckets, identity, limit, now):
        for old in list(buckets):
            if not buckets[old] or buckets[old][-1] <= now-60: buckets.pop(old, None)
        if identity not in buckets and len(buckets) >= 1000: return False
        bucket = buckets[identity]
        while bucket and bucket[0] <= now-60: bucket.popleft()
        if len(bucket) >= limit: return False
        bucket.append(now)
        return True

    async def __call__(self, request, call_next):
        from docmind.tenancy import PRINCIPAL
        token=PRINCIPAL.set(None)
        try:
            # Liveness probes arrive every few seconds and would bury real traces.
            if request.url.path == "/health":return await self._dispatch(request,call_next)
            with span(request.method, kind="server") as current:
                response = await self._dispatch(request,call_next)
                if current is not None:
                    route = getattr(request.scope.get("route"),"path","unmatched")
                    current.update_name(f"{request.method} {route}")
                    current.set_attribute("http.response.status_code", response.status_code)
                    current.set_attribute("docmind.request_id", request.state.request_id)
                return response
        finally:PRINCIPAL.reset(token)

    async def _dispatch(self, request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = None
        if request.url.path != "/health":
            # Only the actual peer address is used. No untrusted forwarding headers.
            peer = request.client.host if request.client else "local"
            with self.lock:
                failures = self.failed_auth.get(peer, ())
                blocked = sum(at > time.monotonic()-60 for at in failures) >= self.failed_auth_limit
            # Checked before the key, so that a blocked caller learns nothing about it.
            principal, status = (None, 429) if blocked else authenticate(request.headers.get("x-api-key"))
            if status == 401:
                with self.lock: self._quota(self.failed_auth, peer, self.failed_auth_limit, time.monotonic())
            if blocked:
                response = JSONResponse({"detail":"Too many failed sign-ins; retry in a minute"},status_code=429,headers={"Retry-After":"60"})
            elif principal is None:
                response = JSONResponse({"detail": "API authentication is not configured" if status == 503 else "Invalid or missing X-API-Key"}, status_code=status)
            else:
                request.state.principal = principal
                from docmind.tenancy import PRINCIPAL
                PRINCIPAL.set(principal)
                if request.url.path != "/metrics":
                    if os.getenv('DOCMIND_DATABASE_URL'):
                        from anyio import to_thread
                        from docmind.tenancy import database_scope
                        from docmind.db import connect
                        scope=database_scope()
                        def shared_quota():
                            with connect(scope) as conn:
                                return conn.execute("SELECT take_quota(?,?,?,?) AS allowed",(principal.key_id,hashlib.sha256(peer.encode()).hexdigest(),self.limit,self.ip_limit)).fetchone()['allowed']
                        try:
                            with span("take_quota"):
                                async with DATABASE.needed():
                                    allowed=await to_thread.run_sync(shared_quota,abandon_on_cancel=True)
                        except Exception:
                            logging.getLogger(__name__).error('Shared quota backend unavailable; request_id=%s',request_id)
                            response=JSONResponse({'detail':'The database is not answering'},status_code=503,headers={'Retry-After':'5'})
                            allowed=True
                    else:
                        with self.lock:
                            now = time.monotonic()
                            allowed = self._quota(self.buckets, principal.key_id, self.limit, now)
                            allowed = self._quota(self.ip_buckets, peer, self.ip_limit, now) and allowed
                    if not allowed: response = JSONResponse({"detail":"Authenticated request quota exceeded"},status_code=429)
        if response is None:
            try:
                length = int(request.headers.get("content-length", "0"))
                if length < 0: raise ValueError("Negative content length")
                if length > 52*1024*1024: response = JSONResponse({"detail":"Request body too large"},status_code=413)
            except ValueError:
                response = JSONResponse({"detail":"Invalid content length"},status_code=400)
        if response is None:
            original_receive = request._receive
            received = 0
            async def bounded_receive():
                nonlocal received
                message = await original_receive()
                received += len(message.get("body", b""))
                if received > 52*1024*1024: raise BodyTooLarge("Request body exceeds limit")
                return message
            request._receive = bounded_receive
            try:
                response = await call_next(request)
            except BodyTooLarge:
                response = JSONResponse({"detail":"Invalid or oversized request body"},status_code=413)
            except Exception as exc:
                if database_unreachable(exc):
                    logging.getLogger(__name__).error("Database unavailable; request_id=%s",request_id)
                    response = JSONResponse({"detail":"Database unavailable"},status_code=503,headers={"Retry-After":"5"})
                else:
                    logging.getLogger(__name__).exception("Request failed; request_id=%s",request_id)
                    response = JSONResponse({"detail":"Request failed; consult server logs"},status_code=500)
        response.headers["X-Request-ID"] = request_id
        with self.lock:
            self.counts[str(response.status_code)] += 1
            observed_principal=getattr(request.state,'principal',None)
            if observed_principal:self.tenant_counts[observed_principal.tenant_id][str(response.status_code)] += 1
        # A path that matched no route is client text, so it must not become a metric label.
        matched = getattr(request.scope.get("route"),"path",None)
        record_request(matched or "unmatched", response.status_code, time.perf_counter()-started)
        logging.getLogger("docmind.requests").info(json.dumps({"request_id":request_id,"method":request.method,
            "route":matched or request.url.path,"status":response.status_code,
            "actor_id":getattr(getattr(request.state,"principal",None),"actor_id",None),
            "tenant_id":getattr(getattr(request.state,"principal",None),"tenant_id",None),
            "latency_ms":round((time.perf_counter()-started)*1000,2)}))
        return response
