"""What the agent does in Salesforce: read cases and leave drafts. It has no function that answers a customer.

Every draft carries a reference that Salesforce accepts only once. So when a connection breaks and
nobody knows whether the draft arrived, it is simply sent again.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

API = "v65.0"
TRIES = 5
LONGEST_WAIT = 30.0
DRAFT = "Reply_Draft__c"


class SalesforceError(RuntimeError):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"Salesforce answered {status} {code}: {message}")
        self.status, self.code = status, code


@dataclass(frozen=True)
class Case:
    id: str
    number: str
    message: str


def _error(response: httpx.Response) -> SalesforceError:
    try:
        body = response.json()
        body = body[0] if isinstance(body, list) else body
        return SalesforceError(response.status_code, str(body.get("errorCode") or body.get("error")),
                               str(body.get("message") or body.get("error_description")))
    except (ValueError, LookupError, AttributeError):
        return SalesforceError(response.status_code, "", response.reason_phrase)


def host(address: str) -> str:
    """The name of the server, from whatever address of their Salesforce a person copied."""
    name = address.strip().removeprefix("https://").split("/")[0].lower()
    return name.replace(".lightning.force.com", ".my.salesforce.com").replace(".my.salesforce-setup.com", ".my.salesforce.com")


class Salesforce:
    def __init__(self, address: str, client_id: str, client_secret: str, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._url = f"https://{host(address)}"
        self._keys = {"client_id": client_id.strip(), "client_secret": client_secret.strip()}
        self._client = client or httpx.Client(timeout=60)
        self._sleep = sleep
        self._token = ""
        self.user = ""  # The ID of the user that the keys act for. Known after the first request.

    @classmethod
    def from_environment(cls) -> Salesforce:
        missing = [name for name in ("SF_DOMAIN", "SF_CLIENT_ID", "SF_CLIENT_SECRET") if not os.getenv(name)]
        if missing:
            raise SystemExit(f"Set {', '.join(missing)} first. docs/CASES.md says where they come from.")
        return cls(os.environ["SF_DOMAIN"], os.environ["SF_CLIENT_ID"], os.environ["SF_CLIENT_SECRET"])

    def _sign_in(self) -> None:
        response = self._client.post(f"{self._url}/services/oauth2/token",
                                     data={"grant_type": "client_credentials", **self._keys})
        if response.status_code != 200:
            raise _error(response)
        answer = response.json()
        self._token = answer["access_token"]
        self.user = answer["id"].split("/")[-1]

    def call(self, method: str, path: str, **request: Any) -> Any:
        """Ask until there is an answer. Only for requests that may arrive twice."""
        attempt, renewed = 0, False
        while True:
            attempt += 1
            try:
                if not self._token:
                    self._sign_in()
                response = self._client.request(method, f"{self._url}{path}", **request,
                                                headers={"Authorization": f"Bearer {self._token}"})
            except httpx.TransportError as exc:
                if attempt >= TRIES:
                    raise
                logger.warning("Salesforce did not answer (%s). Trying again.", type(exc).__name__)
                self._sleep(min(2.0 ** attempt, LONGEST_WAIT))
                continue
            if response.is_success:
                return response.json() if response.content else None
            error = _error(response)
            if error.status == 401 and not renewed:
                self._token, renewed = "", True  # The session ran out.
                continue
            busy = error.status in (429, 500, 502, 503, 504) or error.code == "UNABLE_TO_LOCK_ROW"
            if not busy or attempt >= TRIES:
                raise error
            waits = response.headers.get("Retry-After", "")
            self._sleep(min(float(waits) if waits.isdigit() else 2.0 ** attempt, LONGEST_WAIT))

    def query(self, soql: str) -> Iterator[dict[str, Any]]:
        page = self.call("GET", f"/services/data/{API}/query", params={"q": soql})
        while True:
            yield from page["records"]
            if page["done"]:
                return
            page = self.call("GET", page["nextRecordsUrl"])

    def create(self, kind: str, values: dict[str, Any]) -> str | None:
        """The new record's ID, or None if Salesforce already has one with this reference."""
        try:
            return self.call("POST", f"/services/data/{API}/sobjects/{kind}", json=values)["id"]
        except SalesforceError as exc:
            if exc.code == "DUPLICATE_VALUE":
                return None
            raise

    def waiting_cases(self, limit: int) -> list[Case]:
        """Open cases without a draft, the oldest first. A case without a message is a note, so there is nobody to answer."""
        rows = self.query(f"SELECT Id, CaseNumber, Description FROM Case WHERE IsClosed = false "
                          f"AND Id NOT IN (SELECT Case__c FROM {DRAFT}) ORDER BY CaseNumber LIMIT {int(limit)}")
        return [Case(row["Id"], row["CaseNumber"], row["Description"].strip()) for row in rows if (row["Description"] or "").strip()]
