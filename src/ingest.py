import argparse
import os
import glob
import json
from typing import List

CHUNK_SIZE = 250
CHUNK_OVERLAP = 50


def read_text_file(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+size]
        chunks.append(' '.join(chunk))
        i += size - overlap
    return chunks


def build_index_input(src_dir: str, out_jsonl: str):
    docs = []
    paths = glob.glob(os.path.join(src_dir, '**/*.*'), recursive=True)
    for p in paths:
        if os.path.isdir(p):
            continue
        ext = os.path.splitext(p)[1].lower()
        if ext in ['.txt', '.md']:
            text = read_text_file(p)
        else:
            # fallback: try reading as text
            try:
                text = read_text_file(p)
            except Exception:
                continue
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            docs.append({
                'id': f"{os.path.basename(p)}_{i}",
                'source': p,
                'chunk_id': i,
                'text': c
            })
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(out_jsonl, 'w', encoding='utf-8') as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    print(f"Wrote {len(docs)} chunks to {out_jsonl}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='data/samples', help='source folder')
    p.add_argument('--out', default='data/index_input.jsonl')
    p.add_argument('--build-index', action='store_true')
    args = p.parse_args()

    if args.build_index:
        build_index_input(args.src, args.out)
    else:
        build_index_input(args.src, args.out)