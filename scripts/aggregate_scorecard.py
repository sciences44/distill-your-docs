"""Aggregate judge verdicts + eval summaries into results/scorecard.json.

Reads results/judged_all.jsonl (one JSON verdict per judged summary, fields:
id, arm, faithful, thesis, length_ok, no_hype, optional leak) and the
eval_*.json summaries, then prints and writes the consolidated scorecard.
"""
import json, pathlib, collections

ROOT = pathlib.Path(__file__).parent.parent
RES = ROOT / 'results'

verdicts = [json.loads(l) for l in open(RES / 'judged_all.jsonl') if l.strip()]
by_arm = collections.defaultdict(list)
for v in verdicts:
    by_arm[v['arm']].append(v)

judge = {}
for arm, rows in by_arm.items():
    n = len(rows)
    judge[arm] = {
        'n_judged': n,
        'faithful': round(sum(r['faithful'] for r in rows) / n, 2),
        'thesis': round(sum(r['thesis'] for r in rows) / n, 2),
        'length_ok': round(sum(r['length_ok'] for r in rows) / n, 2),
        'no_hype': round(sum(r['no_hype'] for r in rows) / n, 2),
    }
    if arm == 'fewshot':
        judge[arm]['leak_count'] = sum(r.get('leak', 0) for r in rows)
    if arm == 'negcontrol':
        judge[arm]['faithful_count'] = sum(r['faithful'] for r in rows)

evals = {}
name_map = {'eval_student_r1': 'student', 'eval_base': 'base',
            'eval_fewshot': 'fewshot', 'eval_student_llama': 'student_llama'}
for f, arm in name_map.items():
    p = RES / f'{f}.json'
    if p.exists():
        evals[arm] = json.load(open(p))['summary']

scorecard = {'corpus': 'edgar-corpus 2020/test, 250 docs (sections 1/1A/7), split 175/25/50',
             'judge': judge, 'evals': evals}

# composite usable rate = valid JSON x faithful
for arm in ('student', 'student_llama', 'base', 'fewshot'):
    if arm in evals and arm in judge:
        scorecard.setdefault('composite_usable', {})[arm] = round(
            evals[arm]['schema_valid_pct'] / 100 * judge[arm]['faithful'], 2)

(RES / 'scorecard.json').write_text(json.dumps(scorecard, indent=1))
print(json.dumps(scorecard, indent=1))
