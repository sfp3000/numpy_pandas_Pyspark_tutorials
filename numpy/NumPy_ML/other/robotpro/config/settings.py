"""Robot Framework variable file: the settings for one environment.

Values come from three layers, later ones winning:
  1. config/environments/base.yaml     shared defaults
  2. config/environments/<env>.yaml    overrides for the environment (ROBOTPRO_ENV, default qa)
  3. ROBOTPRO_<NAME> environment vars  e.g. ROBOTPRO_UI_BROWSER=firefox (parsed as YAML,
                                       so "true", "30" and "null" get their proper types)

YAML sections become prefixes: ui.base_url -> ${UI_BASE_URL}, api.sla_ms -> ${API_SLA_MS}.
A value written as "$env:NAME|default" is read from the environment variable NAME, which
keeps secrets out of the repository. --variable on the command line still wins over all of it.
"""
import os
import re
from pathlib import Path

import yaml

ENV_DIR = Path(__file__).resolve().parent / "environments"
ENV_REFERENCE = re.compile(r"^\$env:(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\|(?P<default>.*))?$")


def _load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _deep_merge(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve(value):
    if isinstance(value, dict):
        return {key: _resolve(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item) for item in value]
    if isinstance(value, str) and (match := ENV_REFERENCE.match(value)):
        resolved = os.getenv(match["name"]) or match["default"]
        if resolved is None:
            raise ValueError(f"Environment variable {match['name']} must be set")
        return resolved
    return value


def _flatten(data):
    variables = {}
    for section, content in data.items():
        if isinstance(content, dict):
            for key, value in content.items():
                variables[f"{section}_{key}".upper()] = value
        else:
            variables[section.upper()] = content
    return variables


def get_variables(env=None):
    env = (env or os.getenv("ROBOTPRO_ENV") or "qa").lower()
    env_file = ENV_DIR / f"{env}.yaml"
    if not env_file.is_file():
        known = ", ".join(sorted(p.stem for p in ENV_DIR.glob("*.yaml") if p.stem != "base"))
        raise ValueError(f"Unknown environment '{env}'. Known environments: {known}")
    data = _resolve(_deep_merge(_load(ENV_DIR / "base.yaml"), _load(env_file)))
    variables = _flatten(data)
    for name in variables:
        override = os.getenv(f"ROBOTPRO_{name}")
        if override is not None:
            variables[name] = yaml.safe_load(override)
    variables["ENV"] = env
    return variables
