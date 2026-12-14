from __future__ import annotations

import json
from pathlib import Path

from app.memory.models import LearnerProfile


class LearnerStore:
    """Stores built-in TutorBench student profiles and live interactive session learner states."""

    def __init__(self, data_dir: Path, builtin_profiles: list[LearnerProfile] | None = None) -> None:
        self.dir = data_dir / "learners"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._templates: dict[str, LearnerProfile] = {}
        self._live: dict[str, LearnerProfile] = {}
        for p in builtin_profiles or []:
            self._templates[p.learner_id] = p
            self._live[p.learner_id] = p.clone_fresh()
        self._load_saved()

    def register_templates(self, profiles: list[LearnerProfile]) -> None:
        for p in profiles:
            self._templates[p.learner_id] = p
            if p.learner_id not in self._live:
                self._live[p.learner_id] = p.clone_fresh()

    def _load_saved(self) -> None:
        for path in self.dir.glob("*.json"):
            try:
                p = LearnerProfile.model_validate(json.loads(path.read_text(encoding="utf-8")))
                self._live[p.learner_id] = p
            except Exception:
                continue

    def list_profiles(self, kb_id: str | None = None) -> list[LearnerProfile]:
        items = list(self._live.values())
        if kb_id:
            items = [p for p in items if p.kb_id == kb_id]
        return items

    def get(self, learner_id: str) -> LearnerProfile | None:
        return self._live.get(learner_id)

    def get_template(self, learner_id: str) -> LearnerProfile | None:
        tpl = self._templates.get(learner_id)
        return tpl.clone_fresh() if tpl else None

    def save(self, profile: LearnerProfile) -> None:
        self._live[profile.learner_id] = profile
        (self.dir / f"{profile.learner_id}.json").write_text(
            profile.model_dump_json(indent=2), encoding="utf-8"
        )

    def reset(self, learner_id: str) -> LearnerProfile:
        tpl = self._templates.get(learner_id)
        if not tpl:
            raise KeyError(f"Unknown learner template: {learner_id}")
        fresh = tpl.clone_fresh()
        self.save(fresh)
        return fresh

    def create_custom(self, profile: LearnerProfile) -> LearnerProfile:
        self._templates[profile.learner_id] = profile.clone_fresh()
        self.save(profile)
        return profile
