"""Build the corpus: sections sampled from EDGAR-CORPUS (public SEC 10-K filings).

Streams the 2020 test split of eloukas/edgar-corpus (Apache-2.0, HuggingFace) and
keeps three section types per filing when long enough: Item 1 (business overview),
Item 1A (risk factors), Item 7 (management's discussion & analysis). Each document
is capped at ~4,096 characters. Fully reproducible: same source file, same order,
same filters -> same corpus.
Usage: python3 scripts/build_corpus.py [max_docs]
"""
import json, re, sys, hashlib, pathlib, urllib.request

OUT = pathlib.Path(__file__).parent.parent / 'data' / 'corpus'
CAP = 4096
MIN = 800
MAX_DOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 250

SOURCE = 'https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/main/2020/test.jsonl'
SECTIONS = {
    'section_1': 'business overview (Item 1)',
    'section_1A': 'risk factors (Item 1A)',
    'section_7': "management's discussion & analysis (Item 7)",
}

def clean(text):
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

OUT.mkdir(parents=True, exist_ok=True)
ok = 0
req = urllib.request.Request(SOURCE, headers={'User-Agent': 'distill-your-docs corpus builder'})
with urllib.request.urlopen(req, timeout=120) as stream:
    buf = b''
    while ok < MAX_DOCS:
        chunk = stream.read(1 << 20)
        if not chunk:
            break
        buf += chunk
        while b'\n' in buf and ok < MAX_DOCS:
            line, buf = buf.split(b'\n', 1)
            if not line.strip():
                continue
            try:
                filing = json.loads(line)
            except json.JSONDecodeError:
                continue
            cik, year = filing.get('cik', ''), filing.get('year', '')
            for sec, label in SECTIONS.items():
                if ok >= MAX_DOCS:
                    break
                text = clean(filing.get(sec) or '')
                if len(text) < MIN:
                    continue
                name = f"{filing.get('filename', cik)}::{sec}"
                h = hashlib.sha1(name.encode()).hexdigest()[:12]
                f = OUT / f"{h}.json"
                if f.exists():
                    ok += 1
                    continue
                f.write_text(json.dumps({
                    'url': f"hf://datasets/eloukas/edgar-corpus/2020/test.jsonl#{name}",
                    'domain': 'sec.gov (via edgar-corpus)',
                    'title': f"10-K {year} CIK {cik} — {label}",
                    'text': text[:CAP], 'chars': min(len(text), CAP),
                    'section': sec, 'cik': cik, 'year': year,
                }, ensure_ascii=False))
                ok += 1
                if ok % 25 == 0:
                    print(f"extracted {ok}")
print(f"DONE corpus: {ok} documents in {OUT}")
