"""Managed initialization transport; paths relocate, source-reference identity does not."""

import argparse
import json
from pathlib import Path

from arise.domain.contracts import read_contract, write_contract
from arise.domain.protocol import EpisodeState, LocalizationReference
from arise.runtime.provenance import digest


def initialize_main(argv=None):
    from arise.reconstruction.initialization import assembly_main

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-origin", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--reference-source", required=True)
    options, remaining = parser.parse_known_args(argv)
    options.reference_source = json.loads(options.reference_source)
    original = read_contract(options.reference_origin, LocalizationReference)
    if digest(options.reference_origin) != options.reference_sha256:
        raise ValueError("initialization source reference changed")
    paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    paths.add_argument("--reference", type=Path, required=True)
    paths.add_argument("--output", type=Path, required=True)
    transported, _ = paths.parse_known_args(remaining)
    resolved = read_contract(transported.reference, LocalizationReference)
    masks = (Path(options.reference_source).parent / original.masks).resolve()
    if resolved != original.model_copy(update={"masks": masks}):
        raise ValueError("resolved initialization reference changed its observations")
    assembly_main(remaining)
    state_path = transported.output / "initial-state.yaml"
    state = read_contract(state_path, EpisodeState)
    state = state.model_copy(
        update={
            "reference_sha256": options.reference_sha256,
            "provenance": state.provenance.model_copy(
                update={
                    "source": f"{options.reference_source}/{options.reference_sha256}",
                }
            ),
        }
    )
    write_contract(state_path, state)
    report_path = transported.output / "report.json"
    report = json.loads(report_path.read_text())
    report.update(
        reference_sha256=options.reference_sha256,
        reference_source=options.reference_source,
        transport_reference_sha256=digest(transported.reference),
    )
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
