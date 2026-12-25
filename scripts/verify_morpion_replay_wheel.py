"""Owner-run wheel acceptance using an existing pinned offline dependency donor.

Extract a built wheel into a fresh output directory and test its packaged replay
with the project's pinned Streamlit. No installation or dependency resolution.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement

HTML_PATH = "chipiron/environments/morpion/bootstrap/dashboard/record_replay_frontend/index.html"


def main() -> None:
    """Verify wheel resources and actual Streamlit component construction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # Fail before touching output if the exact approved UI dependency is absent.
    project = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    )
    [pin] = project["project"]["optional-dependencies"]["dashboard"]
    version = importlib.metadata.version("streamlit")
    if pin != f"streamlit=={version}":
        message = f"Pinned {pin} required; available: {version}. No packages installed."
        raise RuntimeError(message)
    unpacked = args.output.resolve() / "wheel"
    with zipfile.ZipFile(args.wheel) as wheel:
        [metadata_path] = [
            name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
        ]
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        requirements = [
            Requirement(value)
            for value in metadata.get_all("Requires-Dist", [])
            if Requirement(value).name == "streamlit"
        ]
        if metadata["Name"] != "chipiron" or [str(r) for r in requirements] != [
            f'{pin}; extra == "dashboard"'
        ]:
            message = "Wheel dashboard requirement differs from reviewed project pin."
            raise RuntimeError(message)
        html = wheel.read(HTML_PATH)
        for name in wheel.namelist():
            target = unpacked / name
            if not target.resolve().is_relative_to(unpacked):
                message = "Wheel member escapes output directory."
                raise ValueError(message)
        args.output.mkdir(exist_ok=False)
        wheel.extractall(unpacked)
    script = r"""
import importlib.metadata
import json, sys
from pathlib import Path
import streamlit
from streamlit.testing.v1 import AppTest
assert streamlit.__version__ == sys.argv[2], streamlit.__version__
assert importlib.metadata.version('streamlit') == sys.argv[2]
from chipiron.environments.morpion.bootstrap.dashboard import record_replay
assert Path(record_replay.__file__).is_relative_to(Path(sys.argv[1]))
html = Path(record_replay.__file__).with_name('record_replay_frontend') / 'index.html'
assert html.is_file() and 'Beginning' in html.read_text() and '>End</button>' in html.read_text()
app = AppTest.from_string(
    "from chipiron.environments.morpion.bootstrap.dashboard.record_replay import prepare_replay, render_prepared_replay\n"
    "render_prepared_replay(prepare_replay('[0, []]'), 'wheel-test')\n"
).run()
assert not app.exception, list(app.exception)
component = app.get('component_instance')[0]
args = json.loads(component.proto.json_args)
assert args['total'] == 0 and '<svg' in args['svg']
assert args['svg'].count('data-move="0"') == 36
print(json.dumps({'streamlit': streamlit.__version__, 'module': record_replay.__file__, 'html': str(html), 'component_constructed': True}))
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    # Wheel first; retain only existing dependency donors, explicitly removing
    # source checkouts from PYTHONPATH. The child asserts its wheel import path.
    donors = [
        path
        for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if path and Path(path).name == "site-packages"
    ]
    env["PYTHONPATH"] = os.pathsep.join([str(unpacked), *donors])
    code = 1
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(unpacked), version],
            cwd=args.output,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        (args.output / "acceptance.log").write_text(result.stdout + result.stderr)
        code = result.returncode
        report = {
            "wheel": str(args.wheel.resolve()),
            "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
            "packaged_html_sha256": hashlib.sha256(html).hexdigest(),
            "streamlit": version,
            "streamlit_requirement": pin,
            "exit_code": code,
        }
        (args.output / "RESULT.json").write_text(json.dumps(report, indent=2))
    finally:
        (args.output / "exit-code.txt").write_text(str(code) + "\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
