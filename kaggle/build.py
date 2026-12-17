"""Write kaggle/dist/rt3d_doom_smoke.py: task.py with the harness and tasks embedded."""

import base64
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "dist" / "rt3d_doom_smoke.py"

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in ("src/rt3d_bench/**/*.py", "tasks/**/*.yaml"):
        for f in sorted(ROOT.glob(pattern)):
            z.write(f, f.relative_to(ROOT))

marker = 'BUNDLE = ""'
source = (ROOT / "kaggle" / "task.py").read_text()
assert source.count(marker) == 1
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(source.replace(marker, f'BUNDLE = "{base64.b64encode(buf.getvalue()).decode()}"'))
print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
