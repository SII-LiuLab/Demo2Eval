"""Bounded reconstruction search and separately gated reusable-method publication."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter
from arise.domain.contracts import SceneSpec, read_contract, write_contract
from arise.rsi.comparison import compare, validate_change
from arise.rsi.config import LoopConfig, Method, entrypoint
from arise.rsi.frozen import FrozenCase
from arise.runtime.capabilities import Registry
from arise.runtime.jobs import JobSpec
from arise.runtime.store import Store


class Loop(FrozenCase):
    def run(self) -> dict:
        self.assert_frozen()
        group = self.batch["groups"][self.config.group]
        if not group.get("validation"):
            raise ValueError("a reusable search needs independent validation episodes")
        episodes = {p.name: p for p in NpyMp4Adapter().discover(Path(self.batch["raw_root"]))}
        scene = read_contract(self.config.scene, SceneSpec)
        if scene.case not in group["fit"]:
            raise ValueError("scene template must belong to the frozen fitting split")
        directory = self.root / "loops" / self.identity
        directory.mkdir(parents=True, exist_ok=True)
        initializer = self.initializer
        champion = self.experiment.propose(
            scene, self.config.scene, "initial evidence", "frozen baseline"
        )
        selected_cases = [(n, "fit") for n in group["fit"]]
        selected_cases += [(n, "validation") for n in group["validation"]]

        def assess(candidate, identity):
            reports = {}
            for name, split in selected_cases:
                self.assert_frozen()
                if name in self.config.initial_states:
                    from arise.domain.protocol import EpisodeState
                    from arise.reconstruction.state import apply_episode_state

                    state = read_contract(self.config.initial_states[name], EpisodeState)
                    if state.episode != name:
                        raise ValueError("initial-state file belongs to another episode")
                    current = apply_episode_state(candidate, state)
                else:
                    current = (
                        candidate
                        if name == candidate.case
                        else initializer(candidate, episodes[name], self.config.models)
                    )
                report = self.evaluate(current, episodes[name], directory / identity / name)
                self.experiment.record(identity, name, split, report)
                reports[name] = report
            return reports

        checkpoint = None
        with Store(self.ledger) as store:
            rows = store.db.execute(
                "SELECT kind,detail FROM events WHERE entity=? "
                "AND kind IN ('loop_checkpoint','loop_result') ORDER BY id DESC LIMIT 1",
                (self.identity,),
            ).fetchall()
            if rows and rows[0]["kind"] == "loop_result":
                return json.loads(rows[0]["detail"])
            if rows:
                checkpoint = json.loads(rows[0]["detail"])
                champion = checkpoint["champion"]
                source = json.loads(
                    store.db.execute(
                        "SELECT definition FROM candidates WHERE id=?", (champion,)
                    ).fetchone()[0]
                )["source"]
                scene = read_contract(Path(source), SceneSpec)
                reports = {
                    n: json.loads(
                        store.db.execute(
                            "SELECT result FROM evaluations WHERE candidate=? AND case_id=? "
                            "ORDER BY id DESC LIMIT 1",
                            (champion, n),
                        ).fetchone()[0]
                    )
                    for n, _ in selected_cases
                }
        if checkpoint is None:
            reports = assess(scene, champion)
        if any(not r.get("valid") for r in reports.values()):
            raise ValueError("baseline evaluation failed; repair the interface before optimization")
        trials, history = (checkpoint["trials"] if checkpoint else 0), []
        registry = Registry.load(self.config.tools)
        for method_index, method in enumerate(self.config.methods):
            if checkpoint and method_index < checkpoint["method_index"]:
                continue
            resumed = checkpoint and method_index == checkpoint["method_index"]
            stagnant = checkpoint["stagnant"] if resumed else 0
            start_round = checkpoint["next_round"] if resumed else 0
            for round_index in range(start_round, method.max_trials):
                if trials >= self.config.max_trials or stagnant >= 2:
                    break
                self.assert_frozen()
                context = {
                    "round": round_index,
                    "method": method.model_dump(mode="json"),
                    "fit_episodes": [str(episodes[n]) for n in group["fit"]],
                    "resources": self.config.resources,
                    "feedback": {n: reports[n] for n in group["fit"]},
                }
                # Methods receive fitting feedback only. Held-out cases are independent selectors.
                proposal_dir = directory / f"trial-{trials + 1}"
                proposal_dir.mkdir(exist_ok=True)
                current_path, context_path = (
                    proposal_dir / "input.yaml",
                    proposal_dir / "context.yaml",
                )
                candidate_path = proposal_dir / "scene.yaml"
                write_contract(current_path, scene)
                context["resources"] = {k: str(v) for k, v in self.config.resources.items()}
                context_path.write_text(yaml.safe_dump(context, sort_keys=False))
                capability = registry.capabilities[method.capability]
                descriptor = capability.describe()
                job = capability.run(
                    self.runner,
                    JobSpec(
                        capability=descriptor.name,
                        version=descriptor.version,
                        gpu=method.gpu,
                        inputs=(current_path, context_path) + tuple(self.config.resources.values()),
                        outputs=(candidate_path,),
                        argv=(
                            str(descriptor.executable),
                            "-u",
                            "-m",
                            "arise.rsi.baselines",
                            "--source",
                            str(current_path),
                            "--context",
                            str(context_path),
                            "--output",
                            str(candidate_path),
                        ),
                    ),
                )
                if job["state"] != "completed":
                    raise RuntimeError(f"method job failed: {job['id']}")
                candidate = read_contract(candidate_path, SceneSpec)
                changes = validate_change(scene, candidate, method)
                trials += 1
                if not changes:
                    stagnant += 1
                    with Store(self.ledger) as store:
                        store.event(job["id"], "proposal_unchanged", {"method": method.name})
                else:
                    identity = self.experiment.propose(
                        candidate,
                        candidate_path,
                        f"{method.name}@{method.version}: {method.applicability}",
                        json.dumps(changes, sort_keys=True),
                        parent=champion,
                    )
                    candidate_reports = assess(candidate, identity)
                    comparisons = {
                        n: compare(reports[n], candidate_reports[n], self.policy)
                        for n in group["validation"]
                    }
                    accepted = all(c["improved"] for c in comparisons.values())
                    with Store(self.ledger) as store:
                        store.event(
                            identity,
                            "task_selection",
                            {
                                "accepted": accepted,
                                "method": method.name,
                                "comparisons": comparisons,
                                "changes": changes,
                            },
                        )
                    history.append({"candidate": identity, "accepted": accepted})
                    if accepted:
                        champion, scene, reports = identity, candidate, candidate_reports
                        stagnant = 0
                    else:
                        stagnant += 1
                current_path.unlink()
                context_path.unlink()
                with Store(self.ledger) as store:
                    store.event(
                        self.identity,
                        "loop_checkpoint",
                        {
                            "champion": champion,
                            "method": method.name,
                            "method_index": method_index,
                            "stagnant": stagnant,
                            "next_round": round_index + 1,
                            "trials": trials,
                        },
                    )
        result = {
            "loop": self.identity,
            "champion": champion,
            "trials": trials,
            "state": "trial_budget" if trials >= self.config.max_trials else "routes_exhausted",
            "history": history,
            "capability_release": False,
            "fidelity_certified": False,
            "next": "diagnose failures or validate a new method; task fitting is case-specific",
        }
        write_contract(directory / "selected.yaml", scene)
        with Store(self.ledger) as store:
            store.event(self.identity, "loop_result", result)
        return result


def coordinate_search(scene: SceneSpec, context: dict) -> SceneSpec:
    """A small fallback optimizer; agents may register evidence-specific replacement methods."""
    method = Method.model_validate(context["method"])
    if not method.parameters:
        return scene
    index = context["round"] % len(method.parameters)
    parameter = method.parameters[index]
    data = scene.model_dump(mode="json")
    keys = parameter.path.strip("/").split("/")
    target = data
    for key in keys[:-1]:
        target = target[int(key)] if isinstance(target, list) else target[key]
    key = int(keys[-1]) if isinstance(target, list) else keys[-1]
    fraction = [0.25, 0.75, 0.5][context["round"] % 3]
    target[key] = parameter.lower + fraction * (parameter.upper - parameter.lower)
    data["version"] = method.name + f"-{context['round']}"
    return SceneSpec.model_validate(data)


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path)
    p.add_argument("--workbench", type=Path)
    for name in ["source", "context", "output"]:
        p.add_argument(f"--{name}", type=Path)
    args = p.parse_args()
    if args.config:
        config = LoopConfig.model_validate(yaml.safe_load(args.config.read_text()))
        if args.workbench is None:
            p.error("a loop needs an explicit workbench")
        print(yaml.safe_dump(Loop(config, args.workbench).run(), sort_keys=False))
        return
    if any(getattr(args, name) is None for name in ["source", "context", "output"]):
        p.error("a proposal needs source, context and output")
    context = yaml.safe_load(args.context.read_text())
    scene = read_contract(args.source, SceneSpec)
    method = Method.model_validate(context["method"])
    candidate = entrypoint(method.entrypoint)(scene, context)
    validate_change(scene, candidate, method)
    write_contract(args.output, candidate)


if __name__ == "__main__":
    main()
