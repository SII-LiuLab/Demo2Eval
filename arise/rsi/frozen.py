"""Bounded reconstruction search and separately gated reusable-method publication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from arise.adapters.backends.robodojo import (
    scene_inputs,
    source_inputs,
)
from arise.domain.contracts import SceneSpec, read_contract
from arise.rsi.config import LoopConfig, entrypoint
from arise.rsi.evaluation import Evaluator, NativeEvaluator
from arise.rsi.experiments import Experiment
from arise.runtime.capabilities import Registry
from arise.runtime.config import resolve_document
from arise.runtime.jobs import Runner
from arise.runtime.layout import package_root, source_files
from arise.runtime.provenance import digest


class FrozenCase:
    def __init__(
        self, config: LoopConfig, root: Path, evaluator: Evaluator | None = None, initializer=None
    ):
        self.config, self.root = config, root.resolve()
        self.runner = Runner(self.root)
        self.ledger = self.root / "ledger.sqlite"
        self.evaluate = evaluator or NativeEvaluator(config, self.runner)
        self.initializer = initializer or entrypoint(config.initializer)
        self.batch, batch_inputs = resolve_document(config.batch)
        from arise.rsi.access import audit_episode_access

        audit_episode_access(config.batch, config.group, config.development_access)
        self.policy = yaml.safe_load(config.policy.read_text())
        files = [config.scene, config.batch, config.policy, config.scoring, config.tools]
        if self.runner.budget_path.is_file():
            files.append(self.runner.budget_path)
        files += [*batch_inputs, *Registry.load(config.tools).inputs]
        if config.masks:
            config.validate_region_binding()
            files.append(config.masks)
        files += list(config.resources.values())
        if "recipe_control_alignment" in config.resources:
            from arise.domain.control_alignment import read_alignment

            alignment = read_alignment(config.resources["recipe_control_alignment"])
            files += [alignment.scene, *(e.trajectory for e in alignment.episodes)]
            files += [e.source_record.path for e in alignment.episodes if e.source_record]
        if "recipe_flashworld" in config.resources:
            from arise.rsi.background import generation_inputs

            files += list(generation_inputs(config.resources["recipe_flashworld"]))
        files += list(config.method_inputs)
        self.background_fit_inputs = ()
        if "recipe_3dgut_fit" in config.resources:
            from arise.rendering.gaussian.official_inputs import read_recipe, recipe_inputs

            recipe_path = config.resources["recipe_3dgut_fit"]
            if read_recipe(recipe_path).case != read_contract(config.scene, SceneSpec).case:
                raise ValueError("3dgut recipe must belong to the selected case")
            self.background_fit_inputs = recipe_inputs(recipe_path)
            files += list(self.background_fit_inputs)
        files += list(config.catalogs.values())
        files += list(config.initial_states.values())
        if config.initialization_recipes:
            from arise.reconstruction.initialization import InitializationRecipe

            for identity, path in config.initialization_recipes.items():
                recipe = read_contract(path, InitializationRecipe)
                reference = (path.parent / recipe.reference).resolve()
                plan = (path.parent / recipe.plan).resolve()
                from arise.domain.protocol import LocalizationReference

                observed = read_contract(reference, LocalizationReference)
                if observed.episode != identity:
                    raise ValueError("source initialization recipe belongs to another episode")
                files += [path, reference, plan, (reference.parent / observed.masks).resolve()]
        files += list(config.recording_bindings.values())
        recordings = config.recordings
        if not recordings and evaluator is None:
            from arise.adapters.datasets.npy_mp4 import NpyMp4Adapter

            available = {
                path.name: path for path in NpyMp4Adapter().discover(Path(self.batch["raw_root"]))
            }
            group = self.batch["groups"][config.group]
            required = {n for split in ("fit", "validation", "test") for n in group.get(split, [])}
            if not required <= available.keys():
                raise ValueError("frozen split references missing source recordings")
            recordings = {name: available[name] for name in required}
        if recordings:
            from arise.adapters.datasets import read_episode

            for name, path in recordings.items():
                binding = config.recording_bindings.get(name)
                bundle = read_episode(path, bindings=binding)
                files += list(bundle.input_files)
        self.appearance_resources = ()
        if config.appearance_audits:
            from arise.rendering.audit import AppearanceAudit, audit_inputs

            selected = read_contract(config.scene, SceneSpec).case
            for path in config.appearance_audits.values():
                plan = read_contract(path, AppearanceAudit)
                if selected not in self.batch["groups"][config.group].get("fit", []) or (
                    selected not in recordings
                    or plan.recording.resolve() != recordings[selected].resolve()
                ):
                    raise ValueError("appearance audit must bind the selected fitting recording")
                self.appearance_resources += audit_inputs(path)
            files += list(self.appearance_resources)
        if config.view_protocol:
            files.append(config.view_protocol)
        if config.development_access:
            files.append(config.development_access)
            from arise.domain.protocol import DevelopmentAccess

            access = read_contract(config.development_access, DevelopmentAccess)
            files.append((config.development_access.parent / access.protected_batch).resolve())
        if config.workflow:
            files.append(config.workflow)
        if config.execution_profiles:
            files.append(config.execution_profiles)
        files.append(config.robot_asset)
        if evaluator is None:
            files += list(scene_inputs(read_contract(config.scene, SceneSpec), config.robot_asset))
            files += list(source_inputs(config.robodojo))
        self.frozen = {str(p.resolve()): digest(p) for p in files}
        package = package_root()
        self.code = {str(p): digest(p) for p in source_files(package)}
        definition = {
            "files": self.frozen,
            "config": config.model_dump(mode="json"),
            "code": self.code,
        }
        self.identity = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[
            :16
        ]
        scoring = hashlib.sha256(
            json.dumps(
                [
                    digest(config.policy),
                    digest(config.scoring),
                    digest(config.view_protocol) if config.view_protocol else None,
                ]
            ).encode()
        ).hexdigest()
        if config.catalogs:
            scoring = hashlib.sha256(
                json.dumps(
                    [
                        scoring,
                        {name: digest(path) for name, path in sorted(config.catalogs.items())},
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
        self.experiment = Experiment(self.ledger, scoring)

    def assert_frozen(self):
        if any(digest(Path(p)) != expected for p, expected in self.frozen.items()):
            raise ValueError("scoring, split or fitting evidence changed; start a new experiment")
        if any(digest(Path(p)) != expected for p, expected in self.code.items()):
            raise ValueError("implementation changed during the optimization experiment")
