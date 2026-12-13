"""Generate paired synthetic cohorts or replay them against the local prediction form."""

import argparse
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def generate(count, seed, scenario):
    rng = random.Random(seed)
    for index in range(count):
        vehicle_age = rng.randrange(3)
        premium = rng.randint(15000, 75000)
        row = {
            "Gender": rng.randrange(2),
            "Age": rng.randint(20, 80),
            "Driving_License": 1,
            "Region_Code": rng.randrange(53),
            "Previously_Insured": rng.randrange(2),
            "Annual_Premium": premium * (2 if scenario == "drift" else 1),
            "Policy_Sales_Channel": rng.choice([26, 124, 152]),
            "Vintage": rng.randint(10, 299),
            "Vehicle_Age_lt_1_Year": int(vehicle_age == 0),
            "Vehicle_Age_gt_2_Years": int(vehicle_age == 2),
            "Vehicle_Damage_Yes": rng.randrange(2),
        }
        if scenario == "invalid" and index % 10 == 0:
            row["Age"] = "invalid"
        yield row


def send(item, port):
    index, row = item
    request = Request(f"http://127.0.0.1:{port}/", data=urlencode(row).encode())
    start = perf_counter()
    status = None
    request_id = None
    outcome = "transport_error"
    try:
        with urlopen(request, timeout=15) as response:
            status = response.status
            request_id = response.headers.get("X-Request-ID")
            body = response.read()
            outcome = "unexpected_body"
            for label in ("Response-Yes", "Response-No"):
                if label.encode() in body:
                    outcome = label
                    break
    except HTTPError as error:
        status = error.code
        request_id = error.headers.get("X-Request-ID")
        outcome = "http_error"
        error.close()
    except (URLError, OSError):
        pass
    return {"row": index, "status": status, "outcome": outcome, "request_id": request_id,
            "elapsed_ms": round(1000 * (perf_counter() - start), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fixture = commands.add_parser("generate")
    fixture.add_argument("--rows", type=int, default=1000)
    fixture.add_argument("--seed", type=int, default=42)
    fixture.add_argument("--scenario", choices=["baseline", "drift", "invalid"], default="baseline")
    replay = commands.add_parser("replay")
    replay.add_argument("csv")
    replay.add_argument("--port", type=int, default=5000)
    replay.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "generate":
        if args.rows < 1:
            parser.error("--rows must be positive")
        rows = generate(args.rows, args.seed, args.scenario)
        first = next(rows)
        writer = csv.DictWriter(sys.stdout, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    else:
        if args.workers < 1:
            parser.error("--workers must be positive")
        with open(args.csv, newline="") as source, ThreadPoolExecutor(args.workers) as pool:
            for event in pool.map(lambda item: send(item, args.port), enumerate(csv.DictReader(source), 1)):
                print(json.dumps(event))


if __name__ == "__main__":
    main()
