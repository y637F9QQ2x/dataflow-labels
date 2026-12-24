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
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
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
    assert version == "1.0.4" == __version__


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
    assert all(text == "Install via the Extension Manager (Plugins > Manage Extensions)." for text in instructions.values())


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
    # Shown by the Extension Manager instead of the README (whose relative links would break there).
    assert "\n## Features\n" in long and "\n## Usage\n" in long
    assert "](" not in long, "no Markdown links in the long description"


def test_long_description_names_only_real_commands(manifest):
    from dataflow_labels import plugin

    names = {name.split("\\")[-1] for _, name, _, _, _ in plugin.COMMANDS} | {"Rules"}
    quoted = re.findall(r"`([^`]+)`", manifest["longdescription"])
    assert quoted
    for text in quoted:
        if text == "Settings > Dataflow Labels":
            continue
        name = text.split("Plugins > Dataflow Labels > ", 1)[-1]
        assert name in names, text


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
    assert not raw.startswith("\ufeff") and raw.endswith("\n") and "\r" not in raw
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
    assert text.startswith("# Dataflow Labels is a Binary Ninja plugin, not an installable Python distribution.")
    assert "fail_under = 90" in text and "branch = true" in text and 'include = ["dataflow_labels/core/*"]' in text


def test_gitattributes_keep_lf_line_endings():
    assert _read(".gitattributes") == "* text=auto eol=lf\n"


def test_ci_runs_every_os_and_python_version():
    ci = _read(".github/workflows/ci.yml")
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci.lower()
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "fail-fast: false" in ci and "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    assert "uses: Vector35/plugin_actions@v1" in _read(".github/workflows/release.yml")


BANNED_PHRASES = ("co-authored-by", "generated with cl" + "aude", "anthro" + "pic", "chat" + "gpt", "open" + "ai")


def test_no_ai_attribution_or_personal_paths():
    """Docs and code carry no AI attribution and no machine-specific paths."""
    paths = ["README.md", "plugin.json", "__init__.py"] + [
        os.path.relpath(os.path.join(directory, name), ROOT)
        for directory, _, files in os.walk(os.path.join(ROOT, "dataflow_labels"))
        for name in files
        if name.endswith(".py")
    ]
    for path in paths:
        text = _read(path)
        assert not [phrase for phrase in BANNED_PHRASES if phrase in text.lower()], path
    readme = _read("README.md")
    assert "\r" not in readme and readme.endswith("\n")


# Built from pieces so that this file does not contain the paths it looks for.
PERSONAL_PATHS = tuple(
    drive + sep + folder + sep
    for drive in ("C:", "c:")
    for sep in ("/", "\\", "\\\\")  # the last one: a backslash escaped in a string literal or JSON
    for folder in ("Users", "Tools")
) + ("/" + "home" + "/", "/" + "Users" + "/")
NOT_SHIPPED_DIRS = {".git", "__pycache__", ".pytest_cache", "htmlcov", "dist"}


def _shipped_files() -> list[str]:
    found = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = sorted(name for name in subdirectories if name not in NOT_SHIPPED_DIRS)
        for name in sorted(files):
            if name.startswith(".coverage") or name.endswith((".pyc", ".bndb")):
                continue  # ignored by .gitignore
            found.append(os.path.relpath(os.path.join(directory, name), ROOT))
    return found


def test_no_shipped_file_contains_a_personal_path():
    files = _shipped_files()
    assert "README.md" in files and os.path.join("tests", "test_manifest.py") in files
    for path in files:
        with open(os.path.join(ROOT, path), "rb") as handle:
            text = handle.read().decode("utf-8")
        assert not [part for part in PERSONAL_PATHS if part in text], path


README_SECTIONS = ("## Installation", "## Usage", "## Settings", "## Limitations", "## Prior art", "## Development", "## License")


def test_readme_sections_and_license_line():
    readme = _read("README.md")
    headings = [line for line in readme.split("\n") if line.startswith("## ")]
    positions = [headings.index(heading) for heading in README_SECTIONS]
    assert positions == sorted(positions), headings
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")
    assert "Kazuma Matsumoto" not in readme  # the name stays in the formal metadata only
    # The one third-party file (Vector 35's sample release workflow, MIT) is credited where the license is.
    license_section = readme.split("\n## License\n", 1)[1]
    assert "release.yml" in license_section and "Vector35/sample_plugin" in license_section and "MIT" in license_section
    for anchor in re.findall(r"\]\(#([a-z0-9-]+)\)", readme):
        assert anchor in {heading[3:].lower().replace(" ", "-") for heading in headings}, anchor


PRIOR_ART = (
    ("Mole", "Apache-2.0"),
    ("Format String Finder", "MIT"),
    ("Instruction Slicer", "MIT"),
    ("Taint_Muggle", "no license stated"),
    ("cwe_checker", "LGPL-3.0"),
    ("BinAbsInspector", "GPL-3.0"),
    ("CTADL", "Apache-2.0"),
    ("angr", "BSD-2-Clause"),
)


def test_readme_credits_the_prior_art():
    readme = _read("README.md")
    section = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for name, license_name in PRIOR_ART:
        entry = next(item for item in section.split("\n- ") if item.startswith(f"[{name}]("))
        assert f"({license_name})" in " ".join(entry.split()), name
    assert "No code from these projects is used; this implementation follows the public" in section
    assert "not affiliated with or endorsed by" in section
    # Credit without comparisons in our favor.
    assert not re.search(r"(?i)\b(first|only|best|better|faster|superior|unique)\b", section)


def test_readme_mentions_only_real_commands_and_settings():
    from dataflow_labels import plugin

    readme = _read("README.md")
    assert readme.startswith("# Dataflow Labels")
    assert "Plugins > Dataflow Labels" in readme and "Plugins > Dataflow Labels > Rules" in readme
    for _, name, _, _, _ in plugin.COMMANDS:
        assert name.split("\\")[-1] in readme, name
        assert name.replace("\\", " > ") in readme, name  # the rules commands with their submenu
    for key, properties in plugin.SETTINGS:
        assert key in readme, key
        assert f"| `{key}` | {properties['title']} |" in readme, key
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
