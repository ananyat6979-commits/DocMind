"""python rehearse.py check|draft|report ...: the commands of docmind.cases against the pretend Salesforce, with 30 practice questions."""
import json
import time
from pathlib import Path

from docmind.cases import __main__ as cli
from docmind.cases.salesforce import DRAFT, Salesforce
from docmind.cases.stand_in import StandIn

there = StandIn([json.loads(line)["question"] for line in Path("study/simulated.jsonl").read_text().splitlines()[:30]])
Salesforce.from_environment = classmethod(lambda cls: there.connect())
started = time.time()
cli.main()
for draft in there.records[DRAFT].values():
    print(json.dumps({k: draft.get(k) for k in ("Message__c", "Reply__c", "Reason__c", "Searches__c", "Tokens__c", "Seconds__c")}))
print(round(time.time() - started), "seconds")
