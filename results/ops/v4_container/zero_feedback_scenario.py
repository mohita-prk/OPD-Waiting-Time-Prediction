"""Defect 2 scenario against a running V4 API (container or cluster): predict, wait, ONE feedback of 0 minutes, predict again.

    OPD_BASE_URL=http://127.0.0.1:8001 OPD_API_KEY=<key> python zero_feedback_scenario.py [wing] [department] [wait_s]

Prints one JSON document: the estimate/median before and after, their difference, the logged wing-correction state
(from the response drivers) and the S4 unit-offset driver. Uses a wing/department pair of your choice so a database that
already has state can be tested on a combination that has none. Standard library only.
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("OPD_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
KEY = os.environ["OPD_API_KEY"]
WING = sys.argv[1] if len(sys.argv) > 1 else "New Wing"
DEPARTMENT = sys.argv[2] if len(sys.argv) > 2 else "General"
WAIT = float(sys.argv[3]) if len(sys.argv) > 3 else 65.0
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12, "lab_tests_pending": 8,
        "distance_km": 12, "department": DEPARTMENT, "wing": WING}


def call(path, body=None):
    request = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "X-API-Key": KEY})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def driver(result, key):
    return next((d["minutes"] for d in result["drivers"] if d["key"] == key), 0.0)


before = call("/predict", BODY)
time.sleep(WAIT)
feedback = call("/feedback", {"request_id": before["request_id"], "actual_wait_min": 0})
after = call("/predict", BODY)
print(json.dumps({
    "wing": WING, "department": DEPARTMENT, "waited_s": WAIT,
    "before": {"estimate": before["estimate"], "median": before["median"], "recent_correction": driver(before, "recent_correction"),
               "unit_offset": driver(before, "unit_offset")},
    "feedback": feedback,
    "after": {"estimate": after["estimate"], "median": after["median"], "recent_correction": driver(after, "recent_correction"),
              "unit_offset": driver(after, "unit_offset")},
    "estimate_change": round(after["estimate"] - before["estimate"], 2),
    "median_change": round(after["median"] - before["median"], 2),
    "wing_part_bound_minutes": round(60 / 11, 2),
}, indent=2))
