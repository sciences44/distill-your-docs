"""Teacher generation: the 8B teacher enriches each corpus document into the target JSON.

Mirrors the paper's teacher arm (reasoning 8B, temperature 0). The <think> block is the
reasoning; we strip it and keep the JSON answer. Resume-safe: skips existing outputs.
Usage: python3 scripts/gen_teacher.py [model] [out_subdir]
  model default: deepseek-r1:8b ; out_subdir default: teacher_r1
"""
import json, re, sys, time, pathlib, urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'deepseek-r1:8b'
SUB = sys.argv[2] if len(sys.argv) > 2 else 'teacher_r1'
ROOT = pathlib.Path(__file__).parent.parent / 'data'
CORPUS = ROOT / 'corpus'
OUT = ROOT / SUB
OUT.mkdir(parents=True, exist_ok=True)

SCHEMA = '''{
  "summary": "<3 sentences max, faithful to the document, no hype>",
  "section_type": "business_overview | risk_factors | financial_analysis",
  "specificity": "boilerplate | company_specific | highly_specific",
  "numeric_density": "low | medium | high",
  "forward_looking": "none | some | substantial",
  "audience_level": "general | informed | expert"
}'''

PROMPT = """You enrich corporate filings entering a document retrieval index. Read the document (an excerpt from a US public company annual report) and return ONE JSON object exactly matching this schema (pick exactly one value per categorical field):

{schema}

Field guide: section_type = which part of the report this text is. specificity = how much is generic legal/regulatory boilerplate vs concrete facts about THIS company. numeric_density = how much the text relies on figures and amounts. forward_looking = how much it discusses future plans and expectations vs current facts. audience_level = background a reader needs to use it.

Document:
---
{text}
---

Return ONLY the JSON object, no other text."""

def ask(text):
    body = json.dumps({
        'model': MODEL,
        'messages': [{'role': 'user', 'content': PROMPT.format(schema=SCHEMA, text=text)}],
        'stream': False,
        'options': {'temperature': 0, 'num_ctx': 8192}
    }).encode()
    req = urllib.request.Request('http://localhost:11434/api/chat', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

def extract_json(raw):
    s = re.sub(r'<think>.*?</think>', '', raw, flags=re.S)
    m = re.search(r'\{.*\}', s, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

files = sorted(CORPUS.glob('*.json'))
done = fail = 0
t_start = time.time()
for f in files:
    out = OUT / f.name
    if out.exists():
        done += 1
        continue
    art = json.loads(f.read_text())
    t0 = time.time()
    try:
        resp = ask(art['text'])
        raw = resp['message']['content']
        parsed = extract_json(raw)
        ms = int((time.time() - t0) * 1000)
        if parsed is None:
            fail += 1
            print(f"PARSE-FAIL {f.name}")
            continue
        out.write_text(json.dumps({'url': art['url'], 'title': art['title'],
                                   'teacher': parsed, 'latency_ms': ms,
                                   'model': MODEL}, ensure_ascii=False))
        done += 1
        if done % 20 == 0:
            el = time.time() - t_start
            print(f"progress {done}/{len(files)} fail={fail} elapsed={el/60:.0f}min")
    except Exception as e:
        fail += 1
        print(f"ERROR {f.name}: {e}")
        time.sleep(2)
print(f"TEACHER GEN DONE model={MODEL} ok={done} fail={fail}")
