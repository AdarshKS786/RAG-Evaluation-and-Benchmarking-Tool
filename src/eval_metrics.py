import re
from collections import Counter




def normalize_answer(s: str) -> str:
s = s.lower()
s = re.sub(r"[^a-z0-9]+", " ", s)
return s.strip()




def exact_match(pred: str, gold: str) -> int:
return int(normalize_answer(pred) == normalize_answer(gold))




def f1_score(pred: str, gold: str) -> float:
p = normalize_answer(pred).split()
g = normalize_answer(gold).split()
common = Counter(p) & Counter(g)
same = sum(common.values())
if same == 0:
return 0.0
prec = same / len(p)
rec = same / len(g)
return 2 * prec * rec / (prec + rec)