"""Prepare a free Salesforce account once: the draft record, its rules, and an account for the agent.

This needs the rights of an administrator. Afterwards the keys are switched to the agent's own
account, which can only read cases and add drafts.
"""
from __future__ import annotations

import io
import json
import secrets
import time
import zipfile
from pathlib import Path
from typing import Any

from docmind.cases.salesforce import API, Salesforce

FILES = Path(__file__).resolve().parents[2] / "salesforce"
AGENT = "DocMind Agent"


def package() -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as files:
        for path in sorted(p for p in FILES.rglob("*") if p.is_file()):
            files.write(path, path.relative_to(FILES))
    return archive.getvalue()


def install(salesforce: Salesforce, only_check: bool = False) -> None:
    options = {"deployOptions": {"checkOnly": only_check, "rollbackOnError": True, "singlePackage": True,
                                 "testLevel": "NoTestRun"}}
    started = salesforce.call("POST", f"/services/data/{API}/metadata/deployRequest", files={
        "json": (None, json.dumps(options), "application/json"),
        "file": ("deploy.zip", package(), "application/zip")})
    while True:
        result = salesforce.call("GET", f"/services/data/{API}/metadata/deployRequest/{started['id']}",
                                 params={"includeDetails": "true"})["deployResult"]
        if result["done"]:
            break
        time.sleep(3)
    if not result["success"]:
        problems = result.get("details", {}).get("componentFailures", [])
        raise SystemExit("Salesforce refused the files:\n" + "\n".join(
            f"- {p.get('fileName')} line {p.get('lineNumber')}: {p.get('problem')}" for p in problems)
            + str(result.get("errorMessage") or ""))


def _first(salesforce: Salesforce, soql: str) -> dict[str, Any]:
    rows = list(salesforce.query(soql))
    if not rows:
        raise SystemExit(f"Salesforce has no answer to: {soql}")
    return rows[0]


def _grant(salesforce: Salesforce, permissions: str, person: str) -> None:
    chosen = _first(salesforce, f"SELECT Id FROM PermissionSet WHERE Name = '{permissions}'")["Id"]
    held = salesforce.query(f"SELECT Id FROM PermissionSetAssignment WHERE PermissionSetId = '{chosen}' "
                            f"AND AssigneeId = '{person}'")
    if not list(held):
        salesforce.create("PermissionSetAssignment", {"PermissionSetId": chosen, "AssigneeId": person})


def people(salesforce: Salesforce) -> str:
    """Give the administrator the reviewer's rights and create the agent's account. Returns its username."""
    admin = _first(salesforce, "SELECT Id, Email, TimeZoneSidKey, LocaleSidKey, EmailEncodingKey, LanguageLocaleKey "
                               f"FROM User WHERE Id = '{salesforce.user}'")
    _grant(salesforce, "DocMind_reviewer", admin["Id"])
    found = list(salesforce.query(f"SELECT Id, Username FROM User WHERE Name = '{AGENT}'"))
    if found:
        agent, username = found[0]["Id"], found[0]["Username"]
    else:
        username = f"agent.{secrets.token_hex(6)}@docmind.example"  # No two people in any Salesforce share a username.
        profile = _first(salesforce, "SELECT Id FROM Profile WHERE Name = 'Minimum Access - Salesforce'")["Id"]
        agent = salesforce.create("User", {
            "FirstName": AGENT.split()[0], "LastName": AGENT.split()[1], "Alias": "docmind", "Username": username,
            "ProfileId": profile, **{k: admin[k] for k in (
                "Email", "TimeZoneSidKey", "LocaleSidKey", "EmailEncodingKey", "LanguageLocaleKey")}})
    _grant(salesforce, "DocMind_agent", str(agent))
    return username


def test(salesforce: Salesforce) -> str:
    """Run the tests in salesforce/classes inside Salesforce. It takes back everything they do there."""
    result = salesforce.call("POST", f"/services/data/{API}/tooling/runTestsSynchronous",
                             json={"tests": [{"className": "ReplyDraftTest"}]})
    if result["numFailures"] or not result["numTestsRun"]:
        raise SystemExit("Salesforce's own tests failed:\n" + "\n".join(
            f"- {f.get('methodName')}: {f.get('message')} {f.get('stackTrace') or ''}" for f in result["failures"]))
    return f"{result['numTestsRun']} tests passed inside Salesforce"


def add_cases(salesforce: Salesforce, messages: list[str]) -> int:
    """Customers' messages as new cases. Messages that are there already are left out."""
    there = {(row["Description"] or "").strip() for row in salesforce.query("SELECT Description FROM Case")}
    new = [message for message in messages if message.strip() not in there]
    for message in new:
        subject = message if len(message) <= 80 else message[:80].rsplit(" ", 1)[0] + " ..."
        salesforce.create("Case", {"Subject": subject, "Description": message, "Origin": "Web", "Status": "New"})
    return len(new)
