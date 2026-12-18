import json, hashlib, collections
from pathlib import Path
root=Path('.')
from routerinterp.representations.t011_r2.pilot_catalog import load_pilot_extraction_rows, load_pilot_manifest
rows=load_pilot_extraction_rows(root, cross_check_development=True)
man=load_pilot_manifest(root)
print('rows',len(rows),'unique ids',len({r['record_id'] for r in rows}))
cats=collections.Counter(r['research_category'] for r in rows); tops=collections.Counter(r['pilot_topic'] for r in rows)
print('categories',dict(cats)); print('n topics',len(tops),'per-topic counts',set(tops.values()))
ct=collections.Counter((r['pilot_topic'],r['research_category']) for r in rows); print('topic x category cell sizes',set(ct.values()), 'n cells',len(ct))
parts=collections.Counter(str(r.get('partition') or r.get('split') or r.get('pool')) for r in rows); print('partition/pool field',dict(parts))
print('original sessions',dict(collections.Counter(r['pilot_original_session'] for r in rows)))
h=hashlib.sha256(Path('execution_records/t011_r2/sample_pilot.json').read_bytes()).hexdigest()
ah=json.load(open('execution_records/t011_r2/artifact_hashes.json')); flat=json.dumps(ah)
print('sample_pilot.json sha256',h[:16],'recorded in t011_r2/artifact_hashes.json:',h in flat)
fx=hashlib.sha256(Path('tests/fixtures/t011_r2_pilot_discovery_rows.json').read_bytes()).hexdigest(); print('fixture sha',fx[:16],'recorded anywhere in t011_r2 hashes:', any(fx in Path(p).read_text() for p in map(str,Path('execution_records/t011_r2').rglob('*.json'))))
