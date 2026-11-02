"""Execute immutable method archives; host validators own every acceptance decision."""

import argparse
import os
from pathlib import Path

import yaml

from arise.runtime.artifacts import load_callable
from arise.runtime.provenance import digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["invoke"])
    for name in ["archive", "evidence", "output"]:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--expected-sha", required=True)
    args = parser.parse_args()
    evidence_sha = digest(args.evidence)
    data = yaml.safe_load(args.evidence.read_text())
    function, source_sha = load_callable(args.archive, args.entrypoint, args.expected_sha)
    result = function(data)
    if digest(args.evidence) != evidence_sha:
        raise ValueError("capability modified its evidence input")
    output = {
        "output": result,
        "execution": {
            "archive_sha": args.expected_sha,
            "code_sha": source_sha,
            "evidence_sha": evidence_sha,
            "run": os.environ.get("ARISE_RUN_ID"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(output, sort_keys=False))


if __name__ == "__main__":
    main()
