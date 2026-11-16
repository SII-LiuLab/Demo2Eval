"""Host-owned method generations, paired suites and pinned scene inheritance.

This is a process/observation contract, not malicious-code isolation. Candidate code
runs in a managed process; references and trusted scoring never enter its arguments.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

import yaml

from arise.rsi import agent
from arise.rsi.methods import worker
from arise.rsi.progress import PROTOCOL, compare_progress
from arise.rsi.scheduling import ordered_map
from arise.runtime import artifacts, jobs, store
from arise.runtime.artifacts import code_hash, reference_identity
from arise.runtime.jobs import JobSpec, Runner, cache_key
from arise.runtime.provenance import digest
from arise.runtime.store import Store

from . import experience
from .config import Experience, MethodPackage, MethodPin, MethodSuite
from .pipeline import measure_pipeline, run_validator
from .validation import EVALUATORS


class MethodDevelopment:
    def __init__(self, root: Path, suite_path: Path):
        self.root = root.resolve()
        self.ledger = self.root / "ledger.sqlite"
        self.runner = Runner(self.root)
        self.suite_path = suite_path.resolve()
        data = yaml.safe_load(self.suite_path.read_text())
        if data.get("pipeline_validator") is not None:
            validator = data["pipeline_validator"]
            replacements = {}
            for key in ("code_inputs", "resource_inputs"):
                validator[key] = [
                    replacements.setdefault(p, str((self.suite_path.parent / p).absolute()))
                    for p in validator[key]
                ]
            validator["argv"] = [replacements.get(a, a) for a in validator["argv"]]
        for case in data["cases"]:
            for key in ("evidence", "reference"):
                if case.get(key) is not None:
                    case[key] = str((self.suite_path.parent / case[key]).resolve())
            case["source_files"] = [
                str((self.suite_path.parent / p).resolve()) for p in case.get("source_files", [])
            ]
        self.suite = MethodSuite.model_validate(data)
        paths = [
            self.suite_path,
            Path(__file__),
            Path(__file__).with_name("controller.py"),
            Path(__file__).with_name("config.py"),
            Path(experience.__file__),
            Path(__file__).with_name("validation.py"),
            Path(agent.__file__),
            Path(worker.__file__),
            Path(artifacts.__file__),
            Path(jobs.__file__),
            Path(store.__file__),
        ]
        if self.suite.target_stage == "research-progress":
            paths += [PROTOCOL, Path(__file__).parents[1] / "progress.py"]
        if self.runner.budget_path.is_file():
            paths.append(self.runner.budget_path)
        paths += [c.evidence for c in self.suite.cases]
        paths += [c.reference for c in self.suite.cases if c.reference is not None]
        paths += [p for c in self.suite.cases for p in c.source_files]
        if self.suite.pipeline_validator is not None:
            paths += [Path(__file__).with_name("pipeline.py")]
            paths += [
                *self.suite.pipeline_validator.code_inputs,
                *self.suite.pipeline_validator.resource_inputs,
            ]
        self.frozen = {str(p): digest(p) for p in paths}
        # Distinct labels alone cannot make repeated evidence an independent source.
        if len({digest(c.evidence) for c in self.suite.cases}) != len(self.suite.cases):
            raise ValueError("old/new cases cannot reuse the same source evidence")
        self._check_native_references()
        self.definition = {"suite": self.suite.model_dump(mode="json"), "frozen": self.frozen}
        self.identity = code_hash(json.dumps(self.definition, sort_keys=True).encode())

    def _check_native_references(self):
        if self.suite.benchmark == "native-links-v1":
            with Store(self.ledger) as store:
                for case in self.suite.cases:
                    if not case.evidence_run or case.reference != case.evidence:
                        raise ValueError("native suites require canonical independent SDK evidence")
                    reference = reference_identity(
                        store, self.root, case.evidence_run, case.evidence
                    )
                    if (
                        case.source_identity != reference["scene_sha256"]
                        or case.name != reference["case"]
                    ):
                        raise ValueError("native case must retain its canonical source identity")

    def guard(self, *, check_deadline=True):
        """Execution needs a live lease; shutdown still verifies frozen input integrity."""
        if (
            check_deadline
            and self.runner.deadline_unix_s is not None
            and time.time() >= self.runner.deadline_unix_s
        ):
            raise RuntimeError("method experiment wall-clock budget exhausted")
        if any(not Path(p).is_file() or digest(Path(p)) != h for p, h in self.frozen.items()):
            raise ValueError("frozen scorer, suite, input or reference changed")

    def reference_preflight(self) -> dict:
        """Do not spend agent turns optimizing against an invalid host reference."""
        problems = []
        for case in self.suite.cases:
            if self.suite.pipeline_validator is not None:
                if case.reference is None:
                    problems.append({"case": case.name, "reason": "missing pipeline reference"})
                elif "arise.rsi.methods.native_geometry" in self.suite.pipeline_validator.argv:
                    from .native_geometry import reference_preflight

                    try:
                        reference_preflight(case.reference)
                    except (ValueError, OSError) as error:
                        problems.append({"case": case.name, "reason": str(error)})
                continue  # Other reference semantics belong to their downstream validator.
            reference = yaml.safe_load(case.reference.read_text()) if case.reference else None
            result = EVALUATORS[self.suite.benchmark](reference, {})
            if not result["known"]:
                problems.append({"case": case.name, "reason": result.get("reason")})
        return {"ready": not problems, "problems": problems}

    def baseline_preflight(self, identity: str) -> dict:
        """A crashing or uninterpretable parent cannot define a useful improvement target."""

        def measure(case):
            native = self.suite.pipeline_validator is not None
            run, verification = self._case_execution(identity, case, verify=not native)
            if native:
                from .pipeline import preparation_report

                report = preparation_report(self, identity, case, run)
                known = report is not None
                if (
                    known
                    and self._definition(identity).get("output_contract")
                    == "arise-prepared-geometry-1"
                ):
                    from .geometry import prepared_scene

                    try:
                        prepared_scene(
                            yaml.safe_load(report.read_text())["output"],
                            report.parent / "artifacts",
                        )
                    except (ValueError, OSError, KeyError, TypeError):
                        known = False
                result = {
                    "known": known,
                    "score": None,
                    "preparation_only": True,
                    "scope": "CPU archived-output preflight only. Parent/candidate native "
                    "quality is compared together after a proposal; no native pass inferred.",
                }
            else:
                result = self._measure(identity, run, case, verification)
            return {
                "case": case.name,
                "run": run,
                "verification": verification,
                "result": result,
            }

        rows = self._case_batches(measure)
        return {
            "suite": self.identity,
            "baseline": identity,
            "ready": all(
                r["result"]["known"]
                and (r["result"].get("preparation_only") or r["result"]["score"] is not None)
                for r in rows
            ),
            "cases": rows,
        }

    def _case_batches(self, function):
        # Independent new-source verification follows the complete fitting batch.
        measured = {}
        for split in ("regression", "validation"):
            cases = [c for c in self.suite.cases if c.split == split]
            for case, result in zip(
                cases, ordered_map(function, cases, self.suite.case_parallelism), strict=True
            ):
                measured[case.name] = result
        return [measured[c.name] for c in self.suite.cases]

    def _case_execution(self, identity, case, label="baseline", *, verify=True):
        """Reuse attested preparation and verification across host interruptions."""
        from .pipeline import preparation_report

        self.guard()
        with Store(self.ledger) as store:
            rows = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_case_execution' "
                "ORDER BY id DESC",
                (identity,),
            ).fetchall()
        saved = next(
            (
                r
                for row in rows
                if (r := json.loads(row[0])).get("suite") == self.identity
                and r["case"] == case.name
            ),
            None,
        )
        run, verification = (saved["run"], saved.get("verification")) if saved else (None, None)
        if run and self.suite.pipeline_validator:
            if preparation_report(self, identity, case, run) is None:
                run = None
        elif run and not self._measure(identity, run, case).get("known"):
            run = None
        if run is None:
            output = self.root / "method-comparisons" / uuid.uuid4().hex / (label + ".yaml")
            run = self._execute(identity, case, output)["id"]
            verification = None
            self._save_case(identity, case, run, verification)
        if self.suite.pipeline_validator and verify:
            if (
                verification is None
                or not self._measure(identity, run, case, verification)["known"]
            ):
                verification = run_validator(self, identity, case, run)
                self._save_case(identity, case, run, verification)
        return run, verification

    def _save_case(self, identity, case, run, verification):
        with Store(self.ledger) as store:
            store.event(
                identity,
                "method_case_execution",
                {
                    "suite": self.identity,
                    "case": case.name,
                    "run": run,
                    "verification": verification,
                },
            )

    def propose(self, package: MethodPackage, parent: str | None = None) -> str:
        self.guard()
        versions = {}
        for path in package.files:
            resolved = path.resolve()
            if not resolved.is_relative_to(package.root.resolve()) or not resolved.is_file():
                raise ValueError("method files must belong to the package root")
            versions[str(resolved.relative_to(package.root.resolve()))] = digest(resolved)
        for entrypoint in (package.entrypoint, package.plan_entrypoint):
            if entrypoint is None:
                continue
            entry, _, symbol = entrypoint.partition(":")
            if entry not in versions or not symbol.isidentifier() or not entry.endswith(".py"):
                raise ValueError("entrypoint must name an archived Python callable")
        if any(
            p not in versions or PurePosixPath(p).suffix not in {".md", ".txt"}
            for p in package.context_files
        ):
            raise ValueError("prompt/skill context must name archived .md/.txt files")
        for relative in package.context_files:
            (package.root / relative).read_text(encoding="utf-8")
        definition = package.model_dump(mode="json")
        inherited = self._definition(parent).get("experience", []) if parent else []
        if package.experience_delta and any(not entry.key for entry in package.experience_delta):
            raise ValueError("experience deltas require stable keys")
        memory = experience.merge_entries(
            inherited,
            [
                *self.learned_experience(),
                *(
                    entry.model_dump(mode="json")
                    for entry in (*package.experience, *package.experience_delta)
                ),
            ],
        )
        if memory:
            definition["experience"] = memory
            definition["experience_snapshot"] = {
                "version": "experience-snapshot-1",
                "sha256": experience.identity(memory),
                "retriever": experience.RETRIEVER,
                "retriever_sha256": digest(Path(experience.__file__)),
            }
        else:
            definition.pop("experience")
        if package.plan_entrypoint is None:
            definition.pop("plan_entrypoint")  # Preserve legacy package definitions.
        definition.update(
            versions=versions,
            change=package.entrypoint,
            method_suite=self.identity,
            benchmark=self.suite.benchmark,
            method_parent=parent,
            execution_limits={
                "timeout_s": self.suite.timeout_s,
                "memory_gib": self.suite.memory_gib,
            },
        )
        identity = code_hash(json.dumps(definition, sort_keys=True).encode())[:24]
        archive = self.root / "capabilities" / (identity + ".zip")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with Store(self.ledger) as store:
            if store.db.execute("SELECT id FROM candidates WHERE id=?", (identity,)).fetchone():
                return identity
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
                for relative in versions:
                    zipped.write(package.root / relative, relative)
            definition.update(archive=str(archive), archive_sha=digest(archive))
            store.candidate(identity, parent, "capability", self.identity, definition)
        return identity

    def learned_experience(self) -> list[dict]:
        from arise.rsi.review import review_experience

        fitting_sources = {
            case.source_identity for case in self.suite.cases if case.split == "regression"
        }
        with Store(self.ledger) as saved:
            rows = saved.db.execute(
                "SELECT detail FROM events WHERE kind='method_experience' ORDER BY id"
            ).fetchall()
            admitted = []
            for record in rows:
                row = json.loads(record[0])
                sources = row.get("fitting_sources")
                if sources is None and row.get("fitting_observations"):
                    sources = []
                    for observation in row["fitting_observations"]:
                        run = observation.get("runs", {}).get("A0")
                        definition = saved.db.execute(
                            "SELECT definition FROM runs WHERE id=?", (run,)
                        ).fetchone()
                        source = json.loads(definition[0]).get("parameters", {}).get(
                            "source_identity"
                        ) if definition else None
                        if source is None:
                            checks = saved.db.execute(
                                "SELECT definition FROM runs WHERE parent=? "
                                "AND capability='method-pipeline-validator'", (run,)
                            ).fetchall()
                            identities = {
                                json.loads(check[0]).get("parameters", {}).get("source_identity")
                                for check in checks
                            } - {None}
                            source = next(iter(identities)) if len(identities) == 1 else None
                        if source is None:
                            sources = []
                            break
                        sources.append(source)
                if row.get("suite") == self.identity or (
                    sources and set(sources) <= fitting_sources
                ):
                    admitted.append(row["experience"])
        return experience.merge_entries(
            [],
            admitted + review_experience(self.root, fitting_sources),
        )

    def experience_context(self, query: str, experiment: str, *, parent: str | None = None) -> str:
        """Development may inspect old branches; runtime reads only its exact snapshot."""
        entries = experience.merge_entries(
            self._definition(parent).get("experience", ()) if parent else (),
            self.learned_experience(),
        )
        selected = experience.retrieve(entries, query)
        with Store(self.ledger) as saved:
            saved.event(
                experiment,
                "development_experience_retrieved",
                {
                    "suite": self.identity,
                    "snapshot": experience.identity(entries),
                    "retriever": experience.RETRIEVER,
                    "entries": [experience.entry_key(entry) for entry in selected],
                },
            )
        return experience.render(selected)

    def _remember_comparison(self, result):
        """Keep executable successes and counterexamples without exposing held-out scores."""
        candidate = result["candidate"]
        definition = self._definition(candidate)
        fitting = [
            row
            for case, row in zip(self.suite.cases, result["cases"], strict=True)
            if case.split == "regression" and all(row[arm].get("known") for arm in ("A0", "A1"))
        ]
        if not fitting:
            return
        counterexamples = tuple(
            sorted({str(metric) for row in fitting for metric in row.get("metric_regressions", ())})
        )
        observed = [
            {
                "runs": row["runs"],
                "accepted": row["accepted"],
                "A0": row["A0"],
                "A1": row["A1"],
            }
            for row in fitting
        ]
        complete = all(row[arm].get("known") for row in result["cases"] for arm in ("A0", "A1"))
        adoption = result["accepted"] if complete else None
        outcome = (
            "supported"
            if result["accepted"]
            else (
                "counterexample"
                if counterexamples or any(not row["accepted"] for row in fitting)
                else "neutral"
            )
        )
        entry = Experience(
            key="program:" + candidate,
            version="comparison:" + experience.identity([observed, adoption]),
            context=definition["basis"],
            applicability=(
                definition["scope"],
                definition.get("hypothesis_family") or self.suite.target_stage,
            ),
            procedure=f"Inspect archive {definition['archive']} (sha256 "
            f"{definition['archive_sha']}), method {candidate}, entrypoint "
            f"{definition['entrypoint']}; conditionally execute with fresh admitted inputs.",
            evidence=(f"method-comparison:{candidate}:suite:{self.identity}",),
            limits=f"{result['scope']}. Aggregate adoption verdict: {adoption}. "
            "Only fitting observations are retained here. This does not make an "
            "unpublished program the runtime default or prove later-source benefit.",
            counterexamples=counterexamples,
            program=candidate,
            outcome=outcome,
        ).model_dump(mode="json")
        with Store(self.ledger) as saved:
            previous = saved.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_experience' "
                "ORDER BY id DESC LIMIT 1",
                (candidate,),
            ).fetchone()
            if not previous or json.loads(previous[0])["experience"] != entry:
                saved.event(
                    candidate,
                    "method_experience",
                    {
                        "suite": self.identity,
                        "fitting_sources": sorted({
                            case.source_identity for case in self.suite.cases
                            if case.split == "regression"
                        }),
                        "experience": entry,
                        "archive": definition["archive"],
                        "archive_sha256": definition["archive_sha"],
                        "fitting_observations": observed,
                        "independent_acceptance": adoption,
                    },
                )

    def _definition(self, identity):
        with Store(self.ledger) as store:
            row = store.db.execute(
                "SELECT definition FROM candidates WHERE id=?", (identity,)
            ).fetchone()
        if row is None:
            raise ValueError("unknown method version")
        definition = json.loads(row[0])
        if definition.get("method_suite") != self.identity:
            raise ValueError("method version belongs to another frozen suite")
        if digest(Path(definition["archive"])) != definition["archive_sha"]:
            raise ValueError("method archive changed")
        return definition

    def adopt_published(self, pin: MethodPin) -> str:
        """Compare the same released bytes on a new frozen suite without republishing.

        A method's ancestry may cross suites; scene-candidate scoring lineage may not.
        The comparison alias preserves that distinction and is never a runtime release.
        """
        self.guard(check_deadline=False)
        inherited = InheritedMethod(self.root, pin, self.runner)
        definition = dict(inherited.definition)
        if definition.get("method_suite") == self.identity:
            return pin.version
        definition.update(
            method_suite=self.identity,
            benchmark=self.suite.benchmark,
            adopted_release=pin.model_dump(),
            change="Compare immutable published method on this frozen suite",
        )
        identity = code_hash(json.dumps(definition, sort_keys=True).encode())[:24]
        with Store(self.ledger) as saved:
            if saved.db.execute("SELECT id FROM candidates WHERE id=?", (identity,)).fetchone():
                return identity
            saved.candidate(identity, None, "capability", self.identity, definition)
            saved.event(identity, "method_baseline_adopted", pin.model_dump())
        return identity

    def _execute(self, identity, case, output):
        return self.runner.run(self._preparation_spec(identity, case, output))

    def _preparation_spec(self, identity, case, output):
        return archive_spec(
            identity,
            self._definition(identity),
            case.evidence,
            output,
            self.suite.timeout_s,
            self.suite.memory_gib,
            {"suite": self.identity, "case": case.name},
            extra_inputs=case.source_files,
        )

    def _measure(self, identity, run_id, case, verification=None):
        if self.suite.pipeline_validator is not None:
            return measure_pipeline(self, identity, case, run_id, verification)
        definition = self._definition(identity)
        with Store(self.ledger) as store:
            row = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("missing comparison run")
        spec, job = json.loads(row["definition"]), json.loads(row["result"])
        params = spec["parameters"]
        if (
            params.get("candidate") != identity
            or params.get("suite") != self.identity
            or params.get("case") != case.name
            or spec["timeout_s"] != self.suite.timeout_s
            or spec["memory_gib"] != self.suite.memory_gib
        ):
            raise ValueError("comparison code, case or frozen budget differs")
        if row["state"] != "completed":
            return {"known": False, "accepted": False, "score": None, "reason": row["state"]}
        output = Path(spec["outputs"][0])
        if job["outputs"].get(str(output)) != digest(output):
            raise ValueError("comparison report changed")
        raw = yaml.safe_load(output.read_text())
        execution = raw.get("execution", {})
        if (
            execution.get("archive_sha") != definition["archive_sha"]
            or execution.get("code_sha")
            != definition["versions"][definition["entrypoint"].split(":")[0]]
            or execution.get("evidence_sha") != digest(case.evidence)
            or execution.get("run") != run_id
        ):
            raise ValueError("comparison lacks archived execution attestation")
        reference = yaml.safe_load(case.reference.read_text()) if case.reference else None
        return EVALUATORS[self.suite.benchmark](reference, raw.get("output"))

    def compare(
        self,
        baseline: str,
        candidate: str,
        *,
        baseline_evidence: dict | None = None,
        resume: bool = False,
    ) -> dict:
        self.guard()
        self._definition(baseline)
        self._definition(candidate)
        reused = {}
        if baseline_evidence is not None:
            if (
                baseline_evidence.get("suite") != self.identity
                or baseline_evidence.get("baseline") != baseline
                or not baseline_evidence.get("ready")
                or [r["case"] for r in baseline_evidence["cases"]]
                != [c.name for c in self.suite.cases]
            ):
                raise ValueError("baseline evidence belongs to another frozen comparison")
            for case, row in zip(self.suite.cases, baseline_evidence["cases"], strict=True):
                if self.suite.pipeline_validator and row["result"].get("preparation_only"):
                    from .pipeline import preparation_report

                    if preparation_report(self, baseline, case, row["run"]) is None:
                        raise ValueError("baseline preparation no longer has archived outputs")
                    # Reuse the archived CPU preparation; _case_execution still runs the
                    # native A0 check beside A1 after the proposal exists.
                    continue
                # Recheck actual archived jobs and output hashes, not the supplied cached score.
                measured = self._measure(baseline, row["run"], case, row.get("verification"))
                if not measured["known"] or measured["score"] is None:
                    raise ValueError("baseline evidence no longer has verified measured outputs")
                reused[case.name] = row
        with Store(self.ledger) as store:
            completed = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_comparison' "
                "ORDER BY id DESC LIMIT 1",
                (candidate,),
            ).fetchone()
        if completed:
            recorded = json.loads(completed[0])
            if all(c[arm].get("known") for c in recorded["cases"] for arm in ("A0", "A1")):
                if not resume:
                    raise ValueError("method already compared")
                checked = self._decision(baseline, candidate, recorded["cases"])
                if checked != recorded:
                    raise ValueError("completed comparison evidence changed")
                self._remember_comparison(checked)
                return checked
        with Store(self.ledger) as store:
            previous = store.db.execute(
                "SELECT detail FROM events WHERE entity=? AND kind='method_comparison_started'",
                (candidate,),
            ).fetchone()
            definition = {"baseline": baseline, "suite": self.identity}
            if previous and json.loads(previous[0]) != definition:
                raise ValueError("resumed comparison changed its parent or suite")
            if not previous:
                store.event(candidate, "method_comparison_started", definition)

        def pair(case):
            runs, verifications = {}, {}
            for arm, identity in (("A0", baseline), ("A1", candidate)):
                if arm == "A0" and case.name in reused:
                    runs[arm] = reused[case.name]["run"]
                    verifications[arm] = reused[case.name].get("verification")
                else:
                    runs[arm], verifications[arm] = self._case_execution(identity, case, arm)
            return {
                "case": case.name,
                "runs": runs,
                "verifications": verifications,
                "reused_parent": case.name in reused,
            }

        rows = self._case_batches(pair)
        with Store(self.ledger) as store:
            store.event(
                candidate,
                "method_comparison_cases",
                {
                    "baseline": baseline,
                    "suite": self.identity,
                    "cases": rows,
                },
            )
        result = self._decision(baseline, candidate, rows)
        with Store(self.ledger) as store:
            for case, outcome in zip(self.suite.cases, result["cases"], strict=True):
                store.evaluate(candidate, case.name, case.split, self.identity, outcome)
            store.event(candidate, "method_comparison", result)
        self._remember_comparison(result)
        return result

    def _decision(self, baseline, candidate, rows, *, check_deadline=True):
        self.guard(check_deadline=check_deadline)
        if [r["case"] for r in rows] != [c.name for c in self.suite.cases]:
            raise ValueError("missing or reordered suite cases")
        outcomes, gains = [], []
        compatible = True
        for case, row in zip(self.suite.cases, rows, strict=True):
            checks = row.get("verifications", {})
            old = self._measure(baseline, row["runs"]["A0"], case, checks.get("A0"))
            new = self._measure(candidate, row["runs"]["A1"], case, checks.get("A1"))
            known = (
                old["known"]
                and new["known"]
                and old["score"] is not None
                and new["score"] is not None
            )
            safe = known and new["accepted"] and new["score"] >= old["score"]
            regressions = []
            if self.suite.target_stage == "research-progress":
                comparison = compare_progress(
                    {
                        "metrics": old.get("metrics", {}),
                        "hard_constraints": old.get("hard_constraints", {}),
                    },
                    {
                        "metrics": new.get("metrics", {}),
                        "hard_constraints": new.get("hard_constraints", {}),
                    },
                    guardrails=self.suite.guardrails,
                    component_metrics=self.suite.guardrails
                    if self.suite.comparison_scope == "component"
                    else None,
                    minimum_gain=self.suite.minimum_gain,
                )
                regressions = comparison["regressions"]
            else:
                for metric, guard in self.suite.guardrails.items():
                    before, after = (
                        old.get("metrics", {}).get(metric),
                        new.get("metrics", {}).get(metric),
                    )
                    if before is None and guard.when_parent_known:
                        continue
                    direction = 1 if guard.direction == "higher" else -1
                    if (
                        before is None
                        or after is None
                        or direction * (after - before) < -guard.tolerance
                    ):
                        regressions.append(metric)
            if self.suite.target_stage == "research-progress":
                safe = known and new["accepted"] and comparison["allowed"]
                gain = comparison["improved"]
            else:
                gain = bool(known and new["score"] - old["score"] > self.suite.minimum_gain)
            safe = safe and not regressions
            compatible &= bool(safe)
            gains.append(bool(known and gain))
            outcomes.append(
                {
                    **row,
                    "A0": old,
                    "A1": new,
                    "accepted": bool(safe),
                    "metric_regressions": regressions,
                }
            )
        return {
            "baseline": baseline,
            "candidate": candidate,
            "suite": self.identity,
            "objective": self.suite.objective,
            "target_stage": self.suite.target_stage,
            "minimum_gain": self.suite.minimum_gain,
            "scope": (
                "research stage release; not SimReady certification"
                if self.suite.target_stage == "research-progress"
                else self.suite.target_stage + " method comparison"
            ),
            "accepted": compatible and any(gains),
            "improved": any(gains),
            "cases": outcomes,
        }

    def _publication_evidence(self, candidate, *, check_deadline=True):
        self.guard(check_deadline=check_deadline)
        self._check_native_references()
        definition = self._definition(candidate)
        with Store(self.ledger) as store:
            row = store.db.execute(
                "SELECT detail FROM events WHERE entity=? "
                "AND kind='method_comparison' "
                "ORDER BY id DESC LIMIT 1",
                (candidate,),
            ).fetchone()
        if row is None:
            raise ValueError("missing method comparison")
        recorded = json.loads(row[0])
        result = self._decision(
            recorded["baseline"], candidate, recorded["cases"], check_deadline=check_deadline
        )
        if result != recorded or not result["accepted"]:
            raise ValueError("regression, unknown result or no measured gain blocks publication")
        return definition, result

    @staticmethod
    def _match_publication(row, candidate, definition, result):
        if (
            row["candidate"] != candidate
            or row["name"] != definition["name"]
            or row["suite"] != result["suite"]
            or row["kind"] != "improvement"
            or json.loads(row["evidence"]) != result
        ):
            raise ValueError("persisted method release conflicts with its exact comparison")

    def publication(self, candidate: str) -> dict | None:
        """Reconcile committed work without extending its execution lease."""
        self.guard(check_deadline=False)
        with Store(self.ledger) as store:
            row = store.db.execute(
                "SELECT * FROM method_releases WHERE candidate=?", (candidate,)
            ).fetchone()
        if row is None:
            return None
        definition, result = self._publication_evidence(candidate, check_deadline=False)
        self._match_publication(row, candidate, definition, result)
        return {
            "method": {"name": definition["name"], "version": candidate},
            "comparison": result,
        }

    def publish(self, candidate: str) -> dict:
        existing = self.publication(candidate)
        if existing is not None:
            return existing["method"]
        definition, result = self._publication_evidence(candidate)
        with Store(self.ledger) as store, store.db:
            store.db.execute("BEGIN IMMEDIATE")
            row = store.db.execute(
                "SELECT * FROM method_releases WHERE candidate=?", (candidate,)
            ).fetchone()
            if row is not None:
                self._match_publication(row, candidate, definition, result)
                return {"name": definition["name"], "version": candidate}
            self.guard()
            store.db.execute(
                "INSERT INTO method_releases(name,candidate,created,suite,evidence) "
                "VALUES(?,?,?,?,?)",
                (
                    definition["name"],
                    candidate,
                    time.time(),
                    self.identity,
                    json.dumps(result, allow_nan=False),
                ),
            )
            store.db.execute(
                "INSERT INTO events(entity,kind,created,detail) VALUES(?,?,?,?)",
                (
                    candidate,
                    "method_published",
                    time.time(),
                    json.dumps(
                        {
                            "name": definition["name"],
                            "suite": self.identity,
                            "scope": result["scope"],
                        }
                    ),
                ),
            )
        return {"name": definition["name"], "version": candidate}

    def admit_baseline(self, identity: str) -> dict:
        """Admit an executable V0 without claiming a measured improvement."""
        self.guard()
        definition = self._definition(identity)
        with Store(self.ledger) as store:
            existing = store.db.execute(
                "SELECT name FROM method_releases WHERE candidate=?", (identity,)
            ).fetchone()
        if existing:
            return {"name": existing["name"], "version": identity}
        if self.suite.pipeline_validator is not None:
            from .pipeline import preparation_report

            cases = []
            for case in self.suite.cases:
                run, _ = self._case_execution(identity, case, verify=False)
                valid = preparation_report(self, identity, case, run) is not None
                cases.append({"case": case.name, "run": run, "output_contract_valid": valid})
            measured = {
                "suite": self.identity,
                "baseline": identity,
                "ready": all(c["output_contract_valid"] for c in cases),
                "cases": cases,
                "scope": "Archive callability/output contract only. Native fitness is "
                "measured later in the matched parent/candidate comparison.",
            }
        else:
            measured = self.baseline_preflight(identity)
        if not measured["ready"]:
            raise ValueError("initial method has no known benchmark output on every case")
        with Store(self.ledger) as store, store.db:
            store.db.execute(
                "INSERT INTO method_releases(name,candidate,created,suite,evidence,kind) "
                "VALUES(?,?,?,?,?,?)",
                (
                    definition["name"],
                    identity,
                    time.time(),
                    self.identity,
                    json.dumps(measured, allow_nan=False),
                    "baseline",
                ),
            )
            store.event(
                identity,
                "method_baseline_admitted",
                {"name": definition["name"], "scope": "callability only; no improvement claim"},
            )
        return {"name": definition["name"], "version": identity}


def execute_archive(
    runner,
    identity,
    definition,
    evidence,
    output,
    timeout_s,
    memory_gib,
    params,
    *,
    extra_inputs=(),
):
    """Execute archived code through the fixed method worker, never a selected interpreter."""
    return runner.run(
        archive_spec(
            identity,
            definition,
            evidence,
            output,
            timeout_s,
            memory_gib,
            params,
            extra_inputs=extra_inputs,
        )
    )


def archive_spec(
    identity,
    definition,
    evidence,
    output,
    timeout_s,
    memory_gib,
    params,
    *,
    extra_inputs=(),
    cacheable=False,
):
    archive = Path(definition["archive"])
    if digest(archive) != definition["archive_sha"]:
        raise ValueError("method archive changed")
    return JobSpec(
        capability="method:" + definition["name"],
        version=identity,
        timeout_s=timeout_s,
        memory_gib=memory_gib,
        cacheable=cacheable,
        inputs=tuple(dict.fromkeys((archive, evidence, *extra_inputs))),
        outputs=(output,),
        parameters={**params, "candidate": identity},
        environment={"ARISE_METHOD_OUTPUT_ROOT": str(output.parent / "artifacts")},
        argv=(
            sys.executable,
            "-u",
            "-m",
            "arise.rsi.methods.worker",
            "invoke",
            "--archive",
            str(archive),
            "--entrypoint",
            definition["entrypoint"],
            "--expected-sha",
            definition["archive_sha"],
            "--evidence",
            str(evidence),
            "--output",
            str(output),
        ),
    )


class InheritedMethod:
    def __init__(self, root: Path, pin: MethodPin, runner: Runner):
        self.root, self.pin, self.runner = root, pin, runner
        with Store(root / "ledger.sqlite") as store:
            row = store.db.execute(
                "SELECT c.definition,r.kind FROM method_releases r JOIN candidates c "
                "ON c.id=r.candidate WHERE r.name=? AND r.candidate=?",
                (pin.name, pin.version),
            ).fetchone()
        if row is None:
            raise ValueError("method pin must select a published version")
        self.definition = json.loads(row[0])
        self.kind = row["kind"]
        self._context()

    @classmethod
    def for_evaluation(cls, root: Path, pin: MethodPin, runner: Runner, suite: str):
        """Host-only evaluation of an unpublished archive, without making a release."""
        instance = cls.__new__(cls)
        instance.root, instance.pin, instance.runner = root, pin, runner
        with Store(root / "ledger.sqlite") as store:
            row = store.db.execute(
                "SELECT definition FROM candidates WHERE id=? AND kind='capability'",
                (pin.version,),
            ).fetchone()
        if row is None:
            raise ValueError("unknown evaluated method")
        instance.definition = json.loads(row[0])
        if (
            instance.definition.get("method_suite") != suite
            or instance.definition["name"] != pin.name
        ):
            raise ValueError("evaluation archive differs from its frozen method suite")
        instance.kind = "evaluation"
        instance._context()
        return instance

    def _context(self):
        self._guard()
        with zipfile.ZipFile(self.definition["archive"]) as zipped:
            self.context = "\n\n".join(
                zipped.read(p).decode("utf-8") for p in self.definition["context_files"]
            )
        self._retrieved_entries = ()

    def context_for(self, query: str, experiment: str, *, max_entries=6, conditions=None) -> str:
        self._guard()
        selected = experience.retrieve(
            self.definition.get("experience", ()), query, max_entries=max_entries,
            conditions=conditions,
        )
        self._retrieved_entries = tuple(experience.entry_key(entry) for entry in selected)
        with Store(self.root / "ledger.sqlite") as saved:
            saved.event(
                experiment,
                "method_experience_retrieved",
                {
                    **self.pin.model_dump(),
                    "retriever": experience.RETRIEVER,
                    "experience_snapshot": self.definition.get("experience_snapshot"),
                    "entries": self._retrieved_entries,
                },
            )
        return self.context + experience.render(selected)

    @property
    def has_guidance(self) -> bool:
        return bool(self.context or self._retrieved_entries)

    def guidance_used(self, experiment: str, candidate: str, native_runs: tuple[str, ...]):
        """Context reached a changed, natively assessed scene; loading alone is insufficient."""
        self._guard()
        if not self.has_guidance or not native_runs:
            raise ValueError("guidance use needs archived context and native evidence")
        with Store(self.root / "ledger.sqlite") as store:
            store.event(
                experiment,
                "method_guidance_evaluated"
                if self.kind == "evaluation"
                else "method_guidance_used",
                {
                    **self.pin.model_dump(),
                    "candidate": candidate,
                    "native_runs": native_runs,
                    "state": "completed",
                    "kind": self.kind,
                    "experience_snapshot": self.definition.get("experience_snapshot"),
                    "experience_retrieved": self._retrieved_entries,
                    "experience_applied": None,
                    "measured_experience_benefit": None,
                },
            )

    def _guard(self):
        if digest(Path(self.definition["archive"])) != self.definition["archive_sha"]:
            raise ValueError("published method archive changed")
        snapshot = self.definition.get("experience_snapshot")
        if snapshot and snapshot["sha256"] != experience.identity(self.definition["experience"]):
            raise ValueError("published experience snapshot changed")
        if snapshot and snapshot.get("retriever_sha256") not in (
            None,
            digest(Path(experience.__file__)),
        ):
            raise ValueError("published experience retriever changed")

    def loaded(self, experiment):
        self._guard()
        with Store(self.root / "ledger.sqlite") as store:
            store.event(
                experiment,
                "method_evaluation_loaded" if self.kind == "evaluation" else "method_loaded",
                {
                    **self.pin.model_dump(),
                    "kind": self.kind,
                    "experience_snapshot": self.definition.get("experience_snapshot"),
                },
            )

    def invoke(
        self, evidence: Path, output: Path, experiment: str, *, extra_inputs=(), cacheable=False
    ):
        return self._invoke(
            evidence, output, experiment, extra_inputs=extra_inputs, cacheable=cacheable
        )

    def invoke_plan(
        self, evidence: Path, output: Path, experiment: str, *, extra_inputs=(), cacheable=False
    ):
        """Host-only selection of the package-declared planner, never an agent override."""
        if not self.definition.get("plan_entrypoint"):
            raise ValueError("method package has no declared plan_entrypoint")
        return self._invoke(
            evidence,
            output,
            experiment,
            extra_inputs=extra_inputs,
            planning=True,
            cacheable=cacheable,
        )

    def _invoke(
        self, evidence, output, experiment, *, extra_inputs=(), planning=False, cacheable=False
    ):
        self._guard()
        if cacheable and not self.definition.get("plan_entrypoint"):
            raise ValueError("runtime caching is restricted to composed geometry invocations")
        definition = self.definition
        if planning:
            definition = {**definition, "entrypoint": definition["plan_entrypoint"]}
        spec = archive_spec(
            self.pin.version,
            definition,
            evidence,
            output,
            self.definition.get("execution_limits", {}).get("timeout_s", 60),
            self.definition.get("execution_limits", {}).get("memory_gib", 2),
            {"scene_session": experiment, **({"phase": "plan"} if planning else {})},
            extra_inputs=extra_inputs,
            cacheable=cacheable,
        )
        if cacheable and output.exists():
            # A cache miss must never overwrite an earlier composed attempt's raw report.
            with Store(self.root / "ledger.sqlite") as saved:
                rows = saved.db.execute(
                    "SELECT result FROM runs WHERE cache_key=? AND state='completed'",
                    (cache_key(spec),),
                ).fetchall()
            if not any(
                json.loads(row[0]).get("outputs", {}).get(str(output)) == digest(output)
                for row in rows
            ):
                raise ValueError(
                    "composed output lacks verified Runner provenance; use a fresh attempt"
                )
        result = self.runner.run(spec)
        with Store(self.root / "ledger.sqlite") as store:
            event = "method_evaluation_used" if self.kind == "evaluation" else "method_used"
            if planning:
                event = (
                    "method_evaluation_plan_used"
                    if self.kind == "evaluation"
                    else "method_plan_used"
                )
            store.event(
                experiment,
                event,
                {
                    **self.pin.model_dump(),
                    "run": result["id"],
                    "state": result["state"],
                    "experience_snapshot": self.definition.get("experience_snapshot"),
                    "experience_retrieved": self._retrieved_entries,
                    "experience_applied": None,
                },
            )
        keys = (
            ("id", "state", "outputs", "error", "log")
            if planning
            else ("id", "state", "outputs", "error")
        )
        return {k: result[k] for k in keys if k in result}
