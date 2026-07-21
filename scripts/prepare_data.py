"""Convert corpus + teacher outputs into MLX chat JSONL (train/valid/test).

Response-only loss comes from `--mask-prompt` at training time. The student prompt
is the SAME enrichment instruction the teacher saw (minus its reasoning), with
Qwen3 thinking disabled via /no_think.
Usage: python3 scripts/prepare_data.py [teacher_subdir=teacher_r1] [out_subdir=mlx_r1]
"""
import json, random, sys, pathlib

TEACHER = sys.argv[1] if len(sys.argv) > 1 else 'teacher_r1'
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else 'mlx_r1'
ROOT = pathlib.Path(__file__).parent.parent / 'data'
OUT = ROOT / OUTDIR
OUT.mkdir(parents=True, exist_ok=True)

SCHEMA = '''{
  "summary": "<3 sentences max, faithful to the document, no hype>",
  "section_type": "business_overview | risk_factors | financial_analysis",
  "specificity": "boilerplate | company_specific | highly_specific",
  "numeric_density": "low | medium | high",
  "forward_looking": "none | some | substantial",
  "audience_level": "general | informed | expert"
}'''

PROMPT = """/no_think You enrich corporate filings entering a document retrieval index. Read the document (an excerpt from a US public company annual report) and return ONE JSON object exactly matching this schema (pick exactly one value per categorical field):

{schema}

Document:
---
{text}
---

Return ONLY the JSON object, no other text."""

# Teacher outputs that break the schema would teach the student the wrong
# format; drop them from training data (a handful per teacher at most).
FIELDS = {
    'section_type': {'business_overview', 'risk_factors', 'financial_analysis'},
    'specificity': {'boilerplate', 'company_specific', 'highly_specific'},
    'numeric_density': {'low', 'medium', 'high'},
    'forward_looking': {'none', 'some', 'substantial'},
    'audience_level': {'general', 'informed', 'expert'},
}

def schema_ok(t):
    if not t.get('summary'):
        return False
    return all(str(t.get(f)) in allowed for f, allowed in FIELDS.items())

pairs = []
dropped = 0
for tf in sorted((ROOT / TEACHER).glob('*.json')):
    cf = ROOT / 'corpus' / tf.name
    if not cf.exists():
        continue
    art = json.loads(cf.read_text())
    t = json.loads(tf.read_text())
    if not schema_ok(t['teacher']):
        dropped += 1
        continue
    user = PROMPT.format(schema=SCHEMA, text=art['text'])
    assistant = json.dumps(t['teacher'], ensure_ascii=False)
    pairs.append({'name': tf.name, 'url': art['url'], 'cik': str(art.get('cik', tf.name)),
                  'messages': [{'role': 'user', 'content': user},
                               {'role': 'assistant', 'content': assistant}]})
print(f"dropped {dropped} out-of-schema teacher outputs")

# GROUP SPLIT BY COMPANY (CIK): all sections of a filing land in the same
# split, so no test document comes from a company seen in training. A plain
# document-level shuffle put 45/50 test docs in train-overlapping companies
# (caught 2026-07-14) — the classic grouped-split fix.
ciks = sorted({p['cik'] for p in pairs})
random.Random(42).shuffle(ciks)
n = len(pairs)
n_test_target = max(20, int(n * 0.2))
n_valid_target = max(10, int(n * 0.1))
test_ciks, valid_ciks, seen = set(), set(), 0
it = iter(ciks)
for c in it:
    test_ciks.add(c)
    seen = sum(1 for p in pairs if p['cik'] in test_ciks)
    if seen >= n_test_target:
        break
seen = 0
for c in it:
    valid_ciks.add(c)
    seen = sum(1 for p in pairs if p['cik'] in valid_ciks)
    if seen >= n_valid_target:
        break
test = [p for p in pairs if p['cik'] in test_ciks]
valid = [p for p in pairs if p['cik'] in valid_ciks]
train = [p for p in pairs if p['cik'] not in test_ciks | valid_ciks]
random.Random(42).shuffle(train)
assert not ({p['cik'] for p in test} & {p['cik'] for p in train}), "CIK leak train/test"
assert not ({p['cik'] for p in valid} & {p['cik'] for p in train}), "CIK leak train/valid"

for split, rows in [('train', train), ('valid', valid), ('test', test)]:
    with open(OUT / f'{split}.jsonl', 'w') as fh:
        for r in rows:
            fh.write(json.dumps({'messages': r['messages']}, ensure_ascii=False) + '\n')
with open(OUT / 'test_manifest.json', 'w') as fh:
    json.dump([{'name': r['name'], 'url': r['url']} for r in test], fh, indent=1)
print(f"train={len(train)} valid={len(valid)} test={len(test)} -> {OUT}")
