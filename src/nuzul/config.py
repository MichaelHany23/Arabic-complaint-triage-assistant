"""Typed configuration and synthetic scenario loaders for Nuzul AI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"
DEFAULT_EXPERIMENTS_PATH = REPO_ROOT / "configs" / "experiments.yaml"
DEFAULT_SYNTHETIC_PATH = REPO_ROOT / "data" / "synthetic_presets.json"


@dataclass(frozen=True)
class CategorySpec:
    id: int
    slug: str
    name_en: str
    name_ar: str
    hotkey: str
    dispatchable: bool
    sla_critical_min: int
    sla_standard_min: int
    service_duration_min: int
    fn_cost: float
    fp_cost: float
    overflow_penalty: float
    default_shift_staff: int


@dataclass(frozen=True)
class PrecedenceRule:
    predecessor: str
    successor: str
    reason: str


@dataclass(frozen=True)
class TaxonomyConfig:
    brand_name_en: str
    brand_name_ar: str
    tagline_en: str
    tagline_ar: str
    human_review_cost: float
    default_budget_fraction: float
    travel_buffer_minutes: int
    categories: tuple[CategorySpec, ...]
    precedence_rules: tuple[PrecedenceRule, ...]

    @property
    def slugs(self) -> list[str]:
        return [c.slug for c in self.categories]

    @property
    def dispatchable_categories(self) -> list[CategorySpec]:
        return [c for c in self.categories if c.dispatchable]

    @property
    def by_slug(self) -> dict[str, CategorySpec]:
        return {c.slug: c for c in self.categories}


def load_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> TaxonomyConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cats = tuple(
        CategorySpec(
            id=int(item["id"]),
            slug=str(item["slug"]),
            name_en=str(item["name_en"]),
            name_ar=str(item["name_ar"]),
            hotkey=str(item["hotkey"]),
            dispatchable=bool(item["dispatchable"]),
            sla_critical_min=int(item["sla_minutes"]["critical"]),
            sla_standard_min=int(item["sla_minutes"]["standard"]),
            service_duration_min=int(item["service_duration_minutes"]),
            fn_cost=float(item["fn_cost"]),
            fp_cost=float(item["fp_cost"]),
            overflow_penalty=float(item["overflow_penalty"]),
            default_shift_staff=int(item["default_shift_staff"]),
        )
        for item in raw["categories"]
    )
    rules = tuple(
        PrecedenceRule(
            predecessor=str(r["predecessor"]),
            successor=str(r["successor"]),
            reason=str(r["reason"]),
        )
        for r in raw.get("precedence_rules", [])
    )
    esc = raw["escalation"]
    brand = raw["brand"]
    return TaxonomyConfig(
        brand_name_en=str(brand["name_en"]),
        brand_name_ar=str(brand["name_ar"]),
        tagline_en=str(brand["tagline_en"]),
        tagline_ar=str(brand["tagline_ar"]),
        human_review_cost=float(esc["human_or_llm_review_cost"]),
        default_budget_fraction=float(esc["default_budget_fraction"]),
        travel_buffer_minutes=int(esc["travel_buffer_minutes"]),
        categories=cats,
        precedence_rules=rules,
    )


def load_experiments_config(path: Path = DEFAULT_EXPERIMENTS_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_synthetic_presets(path: Path = DEFAULT_SYNTHETIC_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))
