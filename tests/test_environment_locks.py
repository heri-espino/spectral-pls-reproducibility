"""Check frozen dependency lists without accessing package servers."""
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
LOCKS = ROOT / "environments"


def test_release_locks():
    direct = dict(re.findall(r"^  - ([\w-]+)==(\S+)$", (ROOT / "environment.yml").read_text(), re.M))
    assert direct["python"] == "3.11.18"
    for platform in ("linux-64", "win-64"):
        lines = (LOCKS / f"conda-{platform}.lock").read_text().splitlines()
        assert lines[:2] == [f"# platform: {platform}", "@EXPLICIT"]
        builds = {}
        for line in lines[2:]:
            match = re.fullmatch(
                rf"https://conda\.anaconda\.org/conda-forge/(?:noarch|{platform})/"
                r"([^/]+)\.(?:conda|tar\.bz2)#[0-9a-f]{64}", line
            )
            assert match, line
            name, version, _ = match[1].rsplit("-", 2)
            assert name not in builds
            builds[name] = version
        assert direct.items() <= builds.items()

    pins = {}
    for line in (LOCKS / "requirements-lock.txt").read_text().splitlines():
        req = Requirement(line)
        spec, = req.specifier
        assert spec.operator == "==" and "*" not in spec.version
        pins[req.name] = spec.version
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    for dep in project["dependencies"] + project["optional-dependencies"]["test"]:
        req = Requirement(dep)
        assert pins[req.name] in req.specifier
        assert pins[req.name] == direct.get("matplotlib-base" if req.name == "matplotlib" else req.name)
