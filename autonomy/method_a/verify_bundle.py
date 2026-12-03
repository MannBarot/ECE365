"""Verify packaged immutable files; generated outputs are not part of the manifest."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST-SHA256.json').read_text())
errors=[]
for name,want in manifest.items():
    p=root/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:errors.append(name)
if errors:raise SystemExit('FAILED: '+', '.join(errors))
print(f'PASS: {len(manifest)} files verified')
