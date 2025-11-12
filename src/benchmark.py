import time, json, argparse
from concurrent.futures import ThreadPoolExecutor
from src.embed import Embedder
from src.retriever import FaissRetriever
from src.reader import Reader

def benchmark(cfg_path):
    cfg = json.load(open(cfg_path))
    embedder = Embedder(cfg["embedding_model"])
    retriever = FaissRetriever(cfg["index_dir"])
    reader = Reader(backend=cfg["reader"])
    dataset = [json.loads(l) for l in open(cfg["dataset"])][:50]
    latencies = []
    def run(q):
        t0=time.time()
        q_emb=embedder.embed([q["question"]])[0]
        ctx=[c[0] for c in retriever.search(q_emb,5)]
        reader.generate(q["question"],ctx)
        latencies.append((time.time()-t0)*1000)
    with ThreadPoolExecutor(8) as ex:
        ex.map(run,dataset)
    print(f"Mean latency {sum(latencies)/len(latencies):.1f} ms, p95 {sorted(latencies)[int(.95*len(latencies))]:.1f} ms")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    args=p.parse_args()
    benchmark(args.config)
