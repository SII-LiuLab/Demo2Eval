"""Full fitting evidence and a small managed diagnostic bridge for the expert CLI."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from arise.domain import contracts
from arise.domain.contracts import SceneSpec, read_contract
from arise.runtime.artifacts import referenced_files
from arise.runtime.process import process_identity
from arise.runtime.provenance import digest
from arise.runtime.store import Store


def fitting_resources(
    root: Path, experiment: str, benchmark, source: Path, output: Path, *, method=None
):
    """Explicitly bind one fitting recording, robot geometry and native readback files."""
    scene = read_contract(source, SceneSpec)
    fit = benchmark.frozen.batch["groups"][benchmark.config.group]["fit"]
    if scene.case not in fit:
        raise ValueError("expert resources require this case's selected fitting episode")
    bundle = benchmark.frozen.evaluate.recording(benchmark.episodes[scene.case], scene.case)
    files = {source.resolve(), *map(Path, bundle.input_files), *referenced_files(scene)}
    files.update(
        Path(p) for p in getattr(benchmark.config, "method_inputs", ()) if Path(p).is_file()
    )
    method_input = getattr(benchmark.config, "resources", {}).get("input_geometry_method")
    if method_input and Path(method_input).is_file():
        files.add(Path(method_input))
    from arise.adapters.robots.description import geometry_models

    models = geometry_models(
        scene,
        benchmark.config.robot_asset,
        benchmark.config.models,
        output.parent / "expert-geometry-cache",
    )
    for model in models.values():
        files.update(model.input_files)
    files.add(benchmark.config.robot_asset)
    from arise.adapters import datasets
    from arise.adapters.robots import description, gripper, model, urdf
    from arise.reconstruction import calibration, convex, geometry, handeye, state
    from arise.simulation import assets, audit, components, diagnostics

    for module in (
        calibration,
        geometry,
        handeye,
        state,
        diagnostics,
        components,
        contracts,
        convex,
        assets,
        audit,
        datasets,
        description,
        model,
        urdf,
        gripper,
    ):
        files.add(Path(module.__file__))
    observation = getattr(benchmark.config, "resources", {}).get("summary_source")
    if observation and Path(observation).is_file():
        files.add(Path(observation))
    # Only this owner/episode; independent-source results are never searched.
    directories = [root / "agents" / experiment, root / "assessments" / experiment]
    from arise.rsi.memory import owned_fitting_work

    files.update(owned_fitting_work(directories[0]))
    reports = []
    for directory in directories:
        reports.extend(directory.rglob("replay.yaml"))
        reports.extend(directory.rglob("inspect.yaml"))
    admitted_reports = []
    for path in sorted(reports, key=lambda p: p.stat().st_mtime)[-12:]:
        import yaml

        value = yaml.safe_load(path.read_text()) or {}
        if value.get("episode") != scene.case:
            continue
        captured = path.parent / "scene.yaml"
        admitted_reports.append(
            {
                "report": str(path),
                "episode": scene.case,
                "scene": str(captured),
                "native_scene_sha256": value.get("scene_sha256"),
                "captured_scene_sha256": digest(captured) if captured.is_file() else None,
                "scene_binding_matches": captured.is_file()
                and digest(captured) == value.get("scene_sha256"),
            }
        )
        for name in (
            "scene.yaml",
            "replay.yaml",
            "replay.npz",
            "contacts.npz",
            "event-frames.npz",
            "inspect.yaml",
            "inspect.npz",
            "interaction-colliders.json",
            "interaction-colliders.npz",
            "collision-audit.json",
        ):
            p = path.parent / name
            if p.is_file():
                files.add(p)
    if method is not None:
        files.add(Path(method.definition["archive"]))
        for path in [Path(v["report"]) for v in reversed(admitted_reports)]:
            if path.parent.joinpath("replay.npz").is_file():
                import zipfile

                from arise.runtime.artifacts import load_callable

                archive = Path(method.definition["archive"])
                with zipfile.ZipFile(archive) as zipped:
                    supported = "diagnostics.py" in zipped.namelist()
                if supported:
                    target = output.parent / f"{output.stem}-aligned.npz"
                    summary = output.parent / f"{output.stem}-diagnosis.json"
                    try:
                        function, _ = load_callable(
                            archive,
                            "diagnostics.py:compare_trajectories",
                            method.definition["archive_sha"],
                        )
                        value = function(
                            source, benchmark.episodes[scene.case], path.parent, target
                        )
                        files.add(target)
                    except (ValueError, RuntimeError, KeyError, OSError, TypeError) as error:
                        value = {
                            "available": False,
                            "error": str(error),
                            "scope": "Offline diagnostic failed; original evidence retained",
                        }
                    summary.write_text(json.dumps(value, indent=2))
                    files.add(summary)
                    with Store(root / "ledger.sqlite") as store:
                        store.event(
                            experiment,
                            "method_diagnostic_used",
                            {
                                "method": method.pin.model_dump(),
                                "native_report": str(path),
                                "summary": str(summary),
                                "available": target.is_file(),
                                "scope": "Executed archived diagnostic; benefit remains unmeasured",
                            },
                        )
                break
    # Reuse completed calculations from this exact fitting owner. Different scene
    # hashes remain explicit; a previous review is advice, never a new measurement.
    previous_reviews = []
    with Store(root / "ledger.sqlite") as store:
        rows = store.db.execute(
            "SELECT detail FROM events WHERE entity=? AND kind='review_result' ORDER BY id DESC",
            (experiment,),
        ).fetchall()
    for row in rows:
        result = json.loads(row[0])
        if result.get("state") != "completed":
            continue
        retained = {}
        versions = dict(result.get("artifacts", {}))
        if result.get("report") and result.get("report_sha256"):
            versions[result["report"]] = result["report_sha256"]
        for name, sha in versions.items():
            path = Path(name).resolve()
            if (
                path.is_relative_to((root / "agents").resolve())
                and path.relative_to((root / "agents").resolve())
                .parts[0]
                .startswith(experiment + "-review-")
                and path.is_file()
                and digest(path) == sha
            ):
                files.add(path)
                retained[str(path)] = sha
        previous_reviews.append(
            {
                "review_id": result.get("review_id"),
                "files": retained,
                "scope": "Earlier fitting-owner calculations and advisory conclusions. "
                "Check the captured scene/version before reusing their numbers.",
            }
        )
        if len(previous_reviews) == 2:
            break
    manifest = {
        "version": "expert-fitting-resources-1",
        "episode": scene.case,
        "split": "fit",
        "scope": "Raw source, declared robot/case geometry, exact native traces. "
        "No independent layouts, evaluator internals or test observations.",
        "files": {str(p.resolve()): digest(p) for p in sorted(files) if p.is_file()},
        "native_runs": admitted_reports,
        "previous_reviews": previous_reviews,
        "working_files": [str(p.resolve()) for p in owned_fitting_work(directories[0])],
    }
    output.write_text(json.dumps(manifest, indent=2))
    return manifest


def compact_review_packet(root: Path, packet: dict) -> dict:
    """Move verbose history to a hashed fitting file without dropping evidence."""
    import copy
    import hashlib

    if len(json.dumps(packet, ensure_ascii=False).encode()) <= 24000:
        return packet
    context = {
        k: packet[k] for k in ("decision_context", "replay_objective", "feedback") if k in packet
    }
    if not context:
        return packet
    raw = json.dumps(context, ensure_ascii=False, sort_keys=True, indent=2)
    identity = hashlib.sha256(raw.encode()).hexdigest()
    directory = root / "review-inputs" / ("context-" + identity[:24])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "decision-context.json"
    if path.exists() and path.read_text() != raw:
        raise ValueError("immutable review decision context changed")
    path.write_text(raw)
    result = copy.deepcopy(packet)
    for key in context:
        result[key] = {
            "details": str(path),
            "sha256": identity,
            "section": key,
            "scope": "Complete fitting context retained; read this section before deciding",
        }
    files = result["files"]
    if len(files) < 8:
        files[str(path)] = identity
    else:
        pin = result.get("resource_manifest")
        manifest = (
            json.loads(Path(pin["path"]).read_text()) if pin else {"split": "fit", "files": {}}
        )
        manifest["files"] = {**manifest.get("files", {}), **files, str(path): identity}
        bound = directory / "resources.json"
        payload = json.dumps(manifest, sort_keys=True, indent=2)
        if bound.exists() and bound.read_text() != payload:
            raise ValueError("immutable review resource closure changed")
        bound.write_text(payload)
        if pin:
            files.pop(pin["path"], None)
        else:
            files.clear()
        files[str(bound)] = digest(bound)
        result["resource_manifest"] = {"path": str(bound), "sha256": digest(bound)}
    return result


def snapshot_review_inputs(root: Path, packet: dict) -> dict:
    """Freeze mutable analysis work; committed scenes, raw data and code stay guarded."""
    import copy
    import hashlib
    import tempfile

    if packet.get("input_snapshot"):
        return packet
    owner = (root / "agents" / packet["experiment"]).resolve()
    manifest_pin = packet.get("resource_manifest")
    manifest = json.loads(Path(manifest_pin["path"]).read_text()) if manifest_pin else None
    files = packet.get("files", {})
    mutable = {
        str(Path(p).resolve())
        for p in (manifest or {}).get("working_files", [])
        if Path(p).resolve().is_relative_to(owner)
    }
    mutable.update(
        str(Path(p).resolve())
        for p in files
        if Path(p).resolve().is_relative_to(owner)
        and Path(p).suffix in {".json", ".md", ".txt", ".py"}
        and (not manifest_pin or p != manifest_pin["path"])
    )
    if not mutable:
        resource_versions(packet)
        return packet
    resources = resource_versions(packet, mutable=mutable)
    expected = {**resources, **files}
    contents = {p: Path(p).read_bytes() for p in sorted(mutable)}
    versions = {p: hashlib.sha256(raw).hexdigest() for p, raw in contents.items()}
    # Working files may advance between the request and admission. Pin the bytes
    # actually supplied, while immutable candidate/source hashes stay strict.
    expected.update(versions)
    identity = hashlib.sha256(
        json.dumps({"versions": expected, "working": versions}, sort_keys=True).encode()
    ).hexdigest()[:24]
    parent = root / "review-inputs"
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / identity
    names = {p: f"{i:03d}_{Path(p).name}" for i, p in enumerate(versions)}
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            staging = Path(temporary) / "snapshot"
            staging.mkdir()
            for p, sha in versions.items():
                destination = staging / names[p]
                destination.write_bytes(contents[p])
                if digest(destination) != sha:
                    raise ValueError("review input snapshot copy differs: " + p)
            try:
                staging.rename(target)
            except FileExistsError:
                pass
    mapping = {p: str(target / names[p]) for p in versions}
    if any(digest(Path(mapping[p])) != sha for p, sha in versions.items()):
        raise ValueError("immutable review input snapshot changed")
    result = copy.deepcopy(packet)
    result["files"] = {mapping.get(p, p): versions.get(p, sha) for p, sha in files.items()}
    result["evidence"] = [mapping.get(p, p) for p in result.get("evidence", [])]
    if manifest:
        manifest["files"] = {
            mapping.get(p, p): versions.get(p, sha) for p, sha in resources.items()
        }
        manifest["working_files"] = list(mapping.values())
        manifest["snapshot_origins"] = {
            mapping[p]: {"original": p, "sha256": sha} for p, sha in versions.items()
        }
        path = target / "resources.json"
        raw = json.dumps(manifest, sort_keys=True, indent=2)
        if path.exists() and path.read_text() != raw:
            raise ValueError("review snapshot manifest changed")
        path.write_text(raw)
        result["files"].pop(manifest_pin["path"], None)
        result["files"][str(path)] = digest(path)
        result["resource_manifest"] = {"path": str(path), "sha256": digest(path)}
    index = target / "origins.json"
    index_raw = json.dumps(
        {p: {"snapshot": mapping[p], "sha256": sha} for p, sha in versions.items()},
        sort_keys=True,
        indent=2,
    )
    if index.exists() and index.read_text() != index_raw:
        raise ValueError("review snapshot origin index changed")
    index.write_text(index_raw)
    result["input_snapshot"] = {
        "id": identity,
        "index": {"path": str(index), "sha256": digest(index)},
        "working_file_count": len(mapping),
        "scope": "Mutable notes/programs are byte snapshots. Original paths inside programs "
        "are historical: read these copies and adapt calculations to explicit input/output "
        "paths. Do not run an unadapted program that writes its original owner's workspace. "
        "Committed candidate assets, raw evidence and evaluator code remain immutable.",
    }
    return result


def resource_versions(packet, *, mutable=()):
    pin = packet.get("resource_manifest")
    if not pin:
        return {}
    path = Path(pin["path"])
    if not path.is_file() or digest(path) != pin["sha256"]:
        raise ValueError("expert resource manifest changed")
    value = json.loads(path.read_text())
    if value.get("split") != "fit" or value.get("version") != "expert-fitting-resources-1":
        raise ValueError("expert resources must be explicit fitting evidence")
    versions = value["files"]
    if len(versions) > 512:
        raise ValueError("expert resource manifest exceeds bounded scope")
    for name, sha in versions.items():
        p = Path(name)
        if not p.is_absolute() or not p.is_file() or name not in mutable and digest(p) != sha:
            raise ValueError("expert resource is missing or changed: " + name)
    return versions


class DiagnosticBridge:
    """Transport only: existing host tools/Runner own advisory exploration and diagnostics."""

    def __init__(self, root, directory, experiment, callback, *, limit=4):
        self.root, self.directory, self.experiment = root, directory, experiment
        self.callback, self.limit = callback, limit
        self.stop = threading.Event()
        self.thread = None
        self.count = 0
        self.inflight = False
        self.heartbeat_due = 0.0

    def managed_wait(self):
        if self.callback is not None and time.monotonic() >= self.heartbeat_due:
            from arise.rsi.session import atomic

            self.heartbeat_due = time.monotonic() + 10
            atomic(
                self.directory / ".scene-channel/active.json",
                {
                    "owner": process_identity(os.getpid()),
                    "role": "expert-diagnostics",
                    "lease_expires_unix_s": time.time() + 90,
                },
            )
        return self.inflight

    def event(self, kind, value):
        with Store(self.root / "ledger.sqlite") as store:
            store.event(self.experiment, kind, value)

    def __enter__(self):
        if self.callback is None:
            return self
        from arise.rsi.session import atomic

        channel = self.directory / ".scene-channel"
        channel.mkdir(exist_ok=True)
        with Store(self.root / "ledger.sqlite") as store:
            prior = {
                value["request"]: value.get("action", {})
                for row in store.db.execute(
                    "SELECT detail FROM events WHERE entity=? "
                    "AND kind='review_diagnostic_requested'",
                    (self.experiment,),
                )
                if (value := json.loads(row[0])).get("directory") == str(self.directory)
            }
        index = self.directory / "diagnostics/index.json"
        receipts = json.loads(index.read_text()) if index.exists() else []
        completed = {row["request"]: row["result"] for row in receipts}
        self.count = max(len(prior), len(receipts))

        def native_probe(action):
            tool = action.get("tool")
            return action.get("operation") != "tool" or (
                isinstance(tool, dict)
                and (
                    str(tool.get("name", "")).startswith("native.")
                    or tool.get("name")
                    in {
                        "control.fit",
                        "initialization.fit",
                        "calibration.audit",
                        "calibration.fit",
                    }
                )
            )

        def unstarted(result):
            return result.get("execution_started") is False and result.get("state") in {
                "deferred",
                "cancelled",
                "timed_out",
            }

        actions = {**prior, **{r["request"]: r["action"] for r in receipts}}
        self.native_count = sum(
            native_probe(a) and not unstarted(completed.get(key, {})) for key, a in actions.items()
        )
        atomic(
            channel / "active.json",
            {"owner": process_identity(os.getpid()), "role": "expert-diagnostics"},
        )

        def work():
            seen = set()
            while not self.stop.wait(0.1):
                request = channel / "request.json"
                if not request.exists():
                    continue
                row = {}
                try:
                    row = json.loads(request.read_text())
                    identity = row["id"]
                    if identity in seen:
                        continue
                    seen.add(identity)
                    action = row["action"]
                    if not isinstance(action, dict):
                        raise ValueError("expert request must contain an action object")
                    if "verdict" in action:
                        continue  # The review session consumes its advisory checkpoint.
                    response_path = channel / "response.json"
                    if (
                        response_path.exists()
                        and json.loads(response_path.read_text())["id"] == identity
                    ):
                        continue
                    if identity in completed:
                        atomic(
                            response_path,
                            {"id": identity, "state": "continue", "result": completed[identity]},
                        )
                        continue
                    if identity in prior:
                        raise RuntimeError(
                            "interrupted diagnostic retained; reconcile its "
                            "Runner receipt before another execution"
                        )
                    if (self.root / "PAUSE").exists():
                        raise InterruptedError("campaign paused")
                    if native_probe(action) and self.native_count >= self.limit:
                        raise ValueError(
                            "native diagnostic allowance exhausted; reuse saved traces"
                        )
                    if action.get("operation") not in {
                        "inspect",
                        "response",
                        "replay",
                        "fit_response",
                        "tool",
                    }:
                        raise ValueError(
                            "expert may request managed native probes or an admitted tool"
                        )
                    if set(action) - {
                        "operation",
                        "until_s",
                        "source",
                        "source_basis",
                        "response",
                        "tool",
                    }:
                        raise ValueError("diagnostics cannot change commands or criteria")
                    if action.get("operation") == "tool":
                        tool = action.get("tool")
                        if not isinstance(tool, dict) or set(tool) != {"name", "arguments"}:
                            raise ValueError("tool exploration requires name and arguments")
                        if set(action) != {"operation", "tool"}:
                            raise ValueError("tool arguments belong in the admitted tool contract")
                    elif "tool" in action:
                        raise ValueError("tool payload belongs to managed tool exploration")
                    if action.get("operation") == "fit_response":
                        from arise.domain.control_alignment import ControlFitArguments

                        if (
                            not isinstance(action.get("response"), dict)
                            or "source" in action["response"]
                        ):
                            raise ValueError("source response arguments require a host-bound scene")
                        ControlFitArguments.model_validate(
                            {
                                **action["response"],
                                "source": "/host/bound-source",
                            }
                        )
                    elif "response" in action:
                        raise ValueError("response arguments belong to fit_response only")
                    if action.get("source") and len(str(action.get("source_basis", ""))) < 12:
                        raise ValueError("an expert proposal needs a source-supported hypothesis")
                    if (
                        action.get("until_s") is not None
                        and not 0 < float(action["until_s"]) <= 600
                    ):
                        raise ValueError("diagnostic prefix must be finite and positive")
                    requested_fingerprint = None
                    if action.get("source"):
                        from arise.rsi.evaluation import requested_scene_fingerprint

                        source = Path(action["source"]).resolve()
                        if not source.is_relative_to(self.directory.resolve()):
                            raise ValueError("expert proposal must belong to the review directory")
                        proposed = read_contract(source, SceneSpec)
                        if proposed.execution_profile != "plant":
                            raise ValueError(
                                "an alternative diagnostic source must declare the "
                                "plant proposal role; do not relabel an effective "
                                "replay snapshot as identified plant evidence"
                            )
                        requested_fingerprint = requested_scene_fingerprint(proposed)
                    self.count += 1
                    self.native_count += int(native_probe(action))
                    self.inflight = True
                    self.event(
                        "review_diagnostic_requested",
                        {"request": identity, "action": action, "directory": str(self.directory)},
                    )
                    result = self.callback(
                        action, self.directory / "diagnostics" / f"{self.count:03d}"
                    )
                    if native_probe(action) and unstarted(result):
                        self.native_count -= 1
                    if (
                        requested_fingerprint is not None
                        and result.get("valid") is not False
                        and result.get("requested_scene_fingerprint") != requested_fingerprint
                    ):
                        result = {
                            "valid": False,
                            "failure_kind": "host_binding",
                            "error": "native callback did not attest the requested source scene",
                            "requested_scene_fingerprint": requested_fingerprint,
                            "unbound_result": result,
                            "scope": "Actual job retained; it cannot satisfy the requested "
                            "comparison",
                        }
                    index = self.directory / "diagnostics/index.json"
                    index.parent.mkdir(parents=True, exist_ok=True)
                    receipts = json.loads(index.read_text()) if index.exists() else []
                    receipts.append({"request": identity, "action": action, "result": result})
                    atomic(index, receipts)
                    response = {"id": identity, "state": "continue", "result": result}
                    self.event(
                        "review_diagnostic_result",
                        {
                            "request": identity,
                            "directory": str(self.directory),
                            "action": action,
                            "result": result,
                        },
                    )
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                    response = {"id": row.get("id"), "state": "continue", "error": str(error)}
                    self.event(
                        "review_diagnostic_failed",
                        {
                            "request": row.get("id"),
                            "directory": str(self.directory),
                            "action": row.get("action"),
                            "error": str(error),
                        },
                    )
                self.inflight = False
                atomic(channel / "response.json", response)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        cancel = getattr(self.callback, "cancel", None)
        if self.inflight and cancel is not None:
            cancel()
        if self.thread:
            self.thread.join(timeout=2)
        (self.directory / ".scene-channel/active.json").unlink(missing_ok=True)


def guard_counterfactual(original, candidate, path, directory, benchmark):
    """Allow owned source-supported alternatives, never edited reset/action/task truth."""
    path = Path(path).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("expert proposal must belong to the review directory")
    if candidate.case != original.case or candidate.task.model_dump() != original.task.model_dump():
        raise ValueError("expert cannot change episode or task protocol")
    old = {r.name: r for r in original.robots}
    if set(old) != {r.name for r in candidate.robots}:
        raise ValueError("expert cannot replace the robot identity")
    fixed = {
        "name",
        "model",
        "description",
        "joints",
        "gripper_channels",
        "initial_joint_rad",
        "initial_gripper",
        "control",
    }
    for robot in candidate.robots:
        if robot.model_dump(include=fixed) != old[robot.name].model_dump(include=fixed):
            raise ValueError("expert cannot alter hardware or original robot reset")
    before = {i.name: i for i in original.instances}
    old_assets = {a.name: a for a in original.assets}
    assets = {a.name: a for a in candidate.assets}
    for item in candidate.instances:
        if item.name in original.task.objects and item.name in before:
            prior = old_assets[before[item.name].asset]
            if assets[item.asset].kinematic != prior.kinematic:
                raise ValueError("expert cannot add a kinematic shortcut to a task body")
    admitted = {p.resolve() for p in referenced_files(original)}
    for ref in referenced_files(candidate):
        if not ref.resolve().is_relative_to(directory.resolve()) and ref.resolve() not in admitted:
            raise ValueError("expert proposal references an unadmitted resource")
    benchmark.guard(candidate)
    return candidate
