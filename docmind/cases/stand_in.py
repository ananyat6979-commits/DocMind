"""A pretend Salesforce in memory, for the tests and for trying the agent without an account.

It knows the records, the rights and the rules in the folder `salesforce`, and it can break down on
request: an expired session, a limit, a lost connection before or after a record was saved.
"""
from __future__ import annotations

import copy
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx

from docmind.cases.salesforce import API, DRAFT, Salesforce

Record = dict[str, Any]
_XML = {"m": "http://soap.sforce.com/2006/04/metadata"}
_FILES = Path(__file__).resolve().parents[2] / "salesforce"
_DRAFT = ET.parse(_FILES / "objects" / f"{DRAFT}.object").findall("m:fields", _XML)
# The fields that a draft really has, and how long their texts may be.
FIELDS = {field.findtext("m:fullName", "", _XML): int(field.findtext("m:length", "255", _XML)) for field in _DRAFT}
# Fields that the agent may see. Nobody needs a right for the first ones and for fields that must be filled in.
SEEN = {"Case.Id", "Case.CaseNumber", "Case.IsClosed", f"{DRAFT}.Id"} | {
    f"{DRAFT}.{field.findtext('m:fullName', '', _XML)}" for field in _DRAFT if field.findtext("m:required", "", _XML) == "true"} | {
    right.findtext("m:field", "", _XML) for right in
    ET.parse(_FILES / "permissionsets" / "DocMind_agent.permissionset").findall("m:fieldPermissions", _XML)}
# What each account may do. The same as in salesforce/permissionsets.
RIGHTS = {"agent": {("Case", "read"), (DRAFT, "read"), (DRAFT, "create"), ("CaseComment", "create")},
          "person": {("Case", "read"), ("Case", "create"), ("Case", "edit"), (DRAFT, "read"), (DRAFT, "edit"),
                     ("CaseComment", "read"), ("CaseComment", "create")}}


class Refused(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code


class StandIn:
    def __init__(self, messages: list[str], page: int = 200) -> None:
        self.records: dict[str, dict[str, Record]] = {"Case": {}, DRAFT: {}, "CaseComment": {}}
        self.faults: Iterator[str] = iter(())
        self.requests: list[str] = []
        self._page, self._clock, self._valid = page, datetime(2027, 1, 1, tzinfo=UTC), set[str]()
        for message in messages:
            self._save("Case", {"Subject": message[:80], "Description": message, "Status": "New"})

    def connect(self, role: str = "agent", sleep: Callable[[float], None] = lambda seconds: None) -> Salesforce:
        return Salesforce("stand-in.my.salesforce.com", role, "secret",
                          httpx.Client(transport=httpx.MockTransport(self._answer)), sleep)

    def expire(self) -> None:
        self._valid.clear()

    # ---- the server ---------------------------------------------------------
    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append(f"{request.method} {path}")
        if path == "/services/oauth2/token":
            role = parse_qs(request.content.decode())["client_id"][0]
            if role not in RIGHTS:
                return httpx.Response(400, json={"error": "invalid_client", "error_description": "invalid client"})
            token = f"{role}-{len(self.requests)}"
            self._valid.add(token)
            return httpx.Response(200, json={"access_token": token, "id": f"https://login.salesforce.com/id/organization/{role}"})
        fault = next(self.faults, "")
        if fault == "no connection":
            raise httpx.ConnectError("refused", request=request)
        if fault == "expired session":
            self.expire()
        if fault in ("busy", "too many requests"):
            return httpx.Response(503 if fault == "busy" else 429, json=[{"errorCode": "SERVER_UNAVAILABLE", "message": "wait"}])
        token = request.headers["Authorization"].removeprefix("Bearer ")
        if token not in self._valid:
            return httpx.Response(401, json=[{"errorCode": "INVALID_SESSION_ID", "message": "Session expired or invalid"}])
        try:
            status, body = self._do(request, token.split("-")[0])
        except Refused as exc:
            return httpx.Response(exc.status, json=[{"errorCode": exc.code, "message": str(exc)}])
        if fault == "lost answer":
            raise httpx.ReadTimeout("nothing came back", request=request)
        return httpx.Response(status, json=body) if body is not None else httpx.Response(status)

    def _do(self, request: httpx.Request, role: str) -> tuple[int, Any]:
        rest = request.url.path.removeprefix(f"/services/data/{API}/")
        if rest == "query":
            return 200, self._query(request.url.params["q"], role)
        if rest.startswith("query/"):
            return 200, self._pages[int(rest.removeprefix("query/"))]
        values = json.loads(request.content) if request.content else {}
        if rest == "composite":
            return 200, {"compositeResponse": self._all_or_nothing(values["compositeRequest"], role, values.get("collateSubrequests", True))}
        return self._change(request.method, rest, values, role)

    def _all_or_nothing(self, steps: list[Any], role: str, bundled: bool) -> list[Record]:
        before, answers = copy.deepcopy(self.records), []
        halted = {"httpStatusCode": 400, "body": [{"errorCode": "PROCESSING_HALTED", "message": "The transaction was rolled back."}]}
        if bundled and len({step["method"] for step in steps}) == 1:  # Then a wrong field stops all of them first.
            if any(field not in FIELDS for step in steps if f"/{DRAFT}" in step["url"] for field in step.get("body", {})):
                wrong = {"httpStatusCode": 400, "body": [{"errorCode": "INVALID_FIELD", "message": "No such column"}]}
                return [halted] * (len(steps) - 1) + [wrong]
        for step in steps:
            try:
                status, body = self._change(step["method"], step["url"].removeprefix(f"/services/data/{API}/"), step.get("body", {}), role)
            except Refused as exc:
                status, body = exc.status, [{"errorCode": exc.code, "message": str(exc)}]
            answers.append({"httpStatusCode": status, "body": body})
        if all(answer["httpStatusCode"] < 400 for answer in answers):
            return answers
        self.records = before
        return [answer if answer["httpStatusCode"] >= 400 else halted for answer in answers]

    def _change(self, method: str, rest: str, values: Record, role: str) -> tuple[int, Any]:
        _, kind, *name = rest.split("/")
        action = {"POST": "create", "PATCH": "edit", "DELETE": "delete", "GET": "read"}[method]
        if (kind, action) not in RIGHTS[role]:
            raise Refused(403, "INSUFFICIENT_ACCESS_OR_READONLY", f"{role} can't {action} {kind}")
        for field, value in values.items() if kind == DRAFT else ():
            if field not in FIELDS:
                raise Refused(400, "INVALID_FIELD", f"No such column '{field}' on sobject of type {DRAFT}")
            if isinstance(value, str) and len(value) > FIELDS[field]:
                raise Refused(400, "STRING_TOO_LONG", f"{field}: data value too large")
        if method == "POST":
            return 201, {"id": self._save(kind, self._ruled(kind, None, values, role)), "success": True}
        record = self.records[kind][name[0]]
        new = self._ruled(kind, record, {**record, **values}, role)
        if kind == DRAFT and new["Status__c"] == "Approved" != record["Status__c"]:
            new = self._flow(new)
        record.update(new)
        return 204, None

    def _ruled(self, kind: str, old: Record | None, new: Record, role: str) -> Record:
        """The validation rules, and the trigger for comments."""
        def refuse(message: str) -> None:
            raise Refused(400, "FIELD_CUSTOM_VALIDATION_EXCEPTION", message)
        if kind == "CaseComment" and role == "agent":
            refuse("The agent can't write to customers.")
        if kind == DRAFT:
            if role == "agent" and new["Status__c"] != "Waiting":
                refuse("The agent can only leave drafts that wait for a person.")
            if new["Status__c"] == "Approved" and not new.get("Reply__c"):
                refuse("Write a reply before you approve it.")
            if old and old["Status__c"] == "Sent":
                refuse("This reply was sent already.")
            if old is None and any(d["Reference__c"] == new["Reference__c"] for d in self.records[DRAFT].values()):
                raise Refused(400, "DUPLICATE_VALUE", "duplicate value found: Reference__c")
        return new

    def _flow(self, draft: Record) -> Record:
        """What salesforce/flows/Send_approved_reply.flow does."""
        if any(c["ParentId"] == draft["Case__c"] and c["CreatedDate"] > draft["CreatedDate"]
               for c in self.records["CaseComment"].values()):
            return {**draft, "Status__c": "Out of date"}
        self._save("CaseComment", {"ParentId": draft["Case__c"], "CommentBody": draft["Reply__c"], "IsPublished": True})
        self.records["Case"][draft["Case__c"]]["Status"] = "Working"
        return {**draft, "Status__c": "Sent", "Sent_At__c": self._now()}

    def _now(self) -> str:
        self._clock += timedelta(seconds=1)
        return self._clock.isoformat()

    def _save(self, kind: str, values: Record) -> str:
        number = len(self.records[kind]) + 1
        record = {"Id": f"{kind}-{number}", "CreatedDate": self._now(), **values}
        if kind == "Case":
            record |= {"CaseNumber": f"{number + 1000:08}", "IsClosed": False}
        self.records[kind][record["Id"]] = record
        return record["Id"]

    _pages: dict[int, Any] = {}

    def _query(self, soql: str, role: str) -> Any:
        match = re.fullmatch(r"SELECT (?P<fields>[\w, ]+?) FROM (?P<kind>\w+)(?: WHERE (?P<where>.+?))?"
                             r"(?: ORDER BY (?P<order>\w+))?(?: LIMIT (?P<limit>\d+))?", soql)
        if not match:
            raise Refused(400, "MALFORMED_QUERY", soql)
        if (match["kind"], "read") not in RIGHTS[role]:
            raise Refused(400, "INVALID_TYPE", f"sObject type '{match['kind']}' is not supported.")
        hidden = [field for field in match["fields"].split(", ") if role == "agent" and f"{match['kind']}.{field}" not in SEEN]
        if hidden:
            raise Refused(400, "INVALID_FIELD", f"No such column '{hidden[0]}' on entity '{match['kind']}'.")
        rows = list(self.records[match["kind"]].values())
        for condition in (match["where"] or "").split(" AND "):
            if condition == "IsClosed = false":
                rows = [row for row in rows if not row["IsClosed"]]
            elif outer := re.fullmatch(r"(\w+) NOT IN \(SELECT (\w+) FROM (\w+)\)", condition):
                taken = {row[outer[2]] for row in self.records[outer[3]].values()}
                rows = [row for row in rows if row[outer[1]] not in taken]
            elif condition:
                raise Refused(400, "MALFORMED_QUERY", condition)
        if match["order"]:
            rows.sort(key=lambda row: row[match["order"]])
        rows = rows[:int(match["limit"] or len(rows))]
        shown = [{field: row.get(field) for field in match["fields"].split(", ")} for row in rows]
        parts = [shown[i:i + self._page] for i in range(0, len(shown), self._page)] or [[]]
        first = len(self._pages)
        self._pages = {**self._pages, **{first + i: {
            "records": part, "done": i == len(parts) - 1,
            "nextRecordsUrl": f"/services/data/{API}/query/{first + i + 1}"} for i, part in enumerate(parts)}}
        return self._pages[first]
