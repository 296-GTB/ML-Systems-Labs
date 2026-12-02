import platform
from pathlib import Path
from importlib.metadata import version
from packaging.version import Version

root = Path(__file__).resolve().parents[2]
results = root / "lab02" / "results"
results.mkdir(parents=True, exist_ok=True)

lines = [f"Python: {platform.python_version()}"]
if platform.python_version() != "3.11.8":
    lines.append("WARNING: Python differs from required 3.11.8")

for line in (root / "requirements.txt").read_text(
    encoding="utf-8-sig"
).splitlines():
    if "==" not in line:
        continue
    package, expected = line.strip().split("==")
    installed = version(package)
    status = "OK" if Version(installed) == Version(expected) else "MISMATCH"
    lines.append(f"{package}: {installed} | {status}")

output = "\n".join(lines)
(results / "versions.txt").write_text(output, encoding="utf-8")
print(output)


