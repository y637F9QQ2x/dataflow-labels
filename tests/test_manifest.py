"""plugin.json and the repository files must satisfy the extension repository rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from dataflow_labels import __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]
LICENSE_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(_read("plugin.json"))


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, f"missing key {key}"
        value = manifest[key]
        assert isinstance(value, kind) and not isinstance(value, bool), f"{key} has type {type(value).__name__}"
    assert set(manifest) == set(REQUIRED), "unexpected keys in plugin.json"


def test_metadata_version_and_api(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.fullmatch(version)
    assert version == "1.0.0" == __version__


def test_types(manifest):
    types = manifest["type"]
    assert types and set(types) <= ALLOWED_TYPES
    assert len(types) == len(set(types)) and all(isinstance(item, str) for item in types)
    assert types == ["helper"]


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == PLATFORMS
    assert all(isinstance(text, str) and text.strip() for text in instructions.values())


def test_name(manifest):
    name = manifest["name"]
    assert name == "Dataflow Labels"
    assert 1 <= len(name) <= 64 and name.strip() == name
    lowered = name.lower()
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in lowered, f"name must not contain {word!r}"


def test_descriptions(manifest):
    description = manifest["description"]
    assert description == "User-defined taint propagation over SSA"
    assert 0 < len(description) <= 50 and "\n" not in description
    long = manifest["longdescription"]
    assert 200 <= len(long) <= 4000 and long.startswith("Dataflow Labels ") and long.strip() == long
    assert "\r" not in long and "  " not in long
    # The long description promises only what the README describes.
    readme = _read("README.md")
    for phrase in ("MLIL SSA", "trace", "JSON", "Markdown", "leads for manual review, not proof"):
        assert phrase in long and phrase in readme, phrase


def test_license(manifest):
    assert _read("LICENSE") == LICENSE_TEXT
    assert manifest["license"] == {"name": "MIT", "text": LICENSE_TEXT}


def test_author_dependencies_and_minimum_version(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["dependencies"] == {}
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("﻿") and raw.endswith("\n") and "\r" not in raw
    json.loads(raw)


def test_repository_layout():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", "pyproject.toml"):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "core/__init__.py"):
        assert os.path.isfile(os.path.join(ROOT, "dataflow_labels", name)), name
    for name in ("models.py", "lattice.py", "engine.py", "sinks.py", "reporter.py"):
        assert os.path.isfile(os.path.join(ROOT, "dataflow_labels", "core", name)), name


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text


def test_readme_mentions_only_real_commands_and_settings():
    from dataflow_labels import plugin

    readme = _read("README.md")
    assert readme.startswith("# Dataflow Labels")
    for _, name, _, _, _ in plugin.COMMANDS:
        assert name.split("\\")[-1] in readme, name
    for key, _ in plugin.SETTINGS:
        assert key in readme, key
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target


def test_readme_json_examples_are_valid():
    from dataflow_labels.core.reporter import from_json
    from dataflow_labels.core.rules import parse_rules

    blocks = re.findall(r"```json\n(.*?)```", _read("README.md"), re.DOTALL)
    assert len(blocks) == 2
    rules = parse_rules(blocks[0])
    assert rules.label_names == ("network", "environment") and len(rules.sinks) == 2
    (alert,) = from_json(blocks[1])
    assert alert.site.callee_name == "system" and alert.rule.severity == "critical"
