"""Evaluate arms on the test split: latency, schema validity, label agreement vs teacher.

Arms: student (adapter), base zero-shot, base few-shot. Summaries are exported to
results/summaries_for_judge.jsonl for the LLM-judge pass (binary checks + negative control).
Usage: uv run python scripts/evaluate.py [--adapter adapters_r1_seed42] [--arms student,base,fewshot]
"""
import argparse, json, pathlib, re, time, random

from mlx_lm import load, generate

ROOT = pathlib.Path(__file__).parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)

FIELDS = {
    'section_type': {'business_overview','risk_factors','financial_analysis'},
    'specificity': {'boilerplate','company_specific','highly_specific'},
    'numeric_density': {'low','medium','high'},
    'forward_looking': {'none','some','substantial'},
    'audience_level': {'general','informed','expert'},
}

def parse_json(raw):
    s = re.sub(r'<think>.*?</think>', '', raw, flags=re.S).strip()
    m = re.search(r'\{.*\}', s, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def schema_ok(obj):
    if not isinstance(obj, dict) or 'summary' not in obj:
        return False
    return all(f in obj and str(obj[f]) in allowed for f, allowed in FIELDS.items())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default='adapters_r1_seed42')
    ap.add_argument('--data', default='mlx_r1')
    ap.add_argument('--arms', default='student,base,fewshot')
    ap.add_argument('--model', default='mlx-community/Qwen3-0.6B-4bit')
    args = ap.parse_args()

    test = [json.loads(l) for l in open(DATA / args.data / 'test.jsonl')]
    manifest = json.load(open(DATA / args.data / 'test_manifest.json'))
    train = [json.loads(l) for l in open(DATA / args.data / 'train.jsonl')]

    # few-shot: 2 fixed exemplars from train (seed 42)
    rng = random.Random(42)
    shots = rng.sample(train, 2)
    fewshot_prefix = ''
    for s in shots:
        fewshot_prefix += s['messages'][0]['content'] + '\n' + s['messages'][1]['content'] + '\n\n'

    judge_rows = []
    for arm in args.arms.split(','):
        adapter = str(ROOT / args.adapter) if arm == 'student' else None
        model, tokenizer = load(args.model, adapter_path=adapter)
        rows, lat = [], []
        for i, ex in enumerate(test):
            user = ex['messages'][0]['content']
            if arm == 'fewshot':
                user = fewshot_prefix + user
            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': user}], add_generation_prompt=True, tokenize=False)
            t0 = time.time()
            out = generate(model, tokenizer, prompt=prompt, max_tokens=400, verbose=False)
            ms = int((time.time() - t0) * 1000)
            parsed = parse_json(out)
            ok = schema_ok(parsed) if parsed else False
            gold = json.loads(ex['messages'][1]['content'])
            agree = {}
            if parsed:
                for f in FIELDS:
                    agree[f] = int(str(parsed.get(f)) == str(gold.get(f)))
            rows.append({'name': manifest[i]['name'], 'url': manifest[i]['url'],
                         'latency_ms': ms, 'schema_ok': ok, 'agree': agree,
                         'parsed': parsed, 'raw_len': len(out)})
            lat.append(ms)
            if parsed and 'summary' in (parsed or {}):
                judge_rows.append({'arm': arm, 'name': manifest[i]['name'],
                                   'summary': parsed['summary']})
        n = len(rows)
        valid = sum(r['schema_ok'] for r in rows)
        macro = {}
        for f in FIELDS:
            vals = [r['agree'].get(f, 0) for r in rows if r['agree']]
            macro[f] = round(100 * sum(vals) / max(len(vals), 1), 1)
        lat_sorted = sorted(lat)
        summary = {'arm': arm, 'n': n, 'schema_valid_pct': round(100*valid/n, 1),
                   'label_agreement_vs_teacher': macro,
                   'macro_avg': round(sum(macro.values())/len(macro), 1),
                   'latency_p50_ms': lat_sorted[n//2], 'latency_p90_ms': lat_sorted[int(n*0.9)]}
        print(json.dumps(summary, indent=1))
        (RESULTS / f'eval_{arm}.json').write_text(json.dumps({'summary': summary, 'rows': rows}, indent=1))
        del model

    with open(RESULTS / 'summaries_for_judge.jsonl', 'w') as fh:
        for r in judge_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"judge file: {len(judge_rows)} summaries -> results/summaries_for_judge.jsonl")

if __name__ == '__main__':
    main()
