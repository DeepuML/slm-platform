"""SMOG readability grade of the model answers saved by rl_eval.py. Local, no GPU, no dependencies.

  python rl_smog.py rl/final_phi.json

SMOG = 1.0430 * sqrt(polysyllables * 30 / sentences) + 3.1291 (polysyllable = 3+ syllables).
It measures how hard the text is to READ, not whether it is correct, so compare each model with the
reference answers. Sentences from all answers are pooled (SMOG needs at least 30). Syllables are
counted with a vowel-group heuristic, so grades are approximate.
"""
import json
import math
import re
import sys


def syllables(word):
    w = word.lower()
    if len(w) > 2 and w.endswith("e") and not w.endswith(("le", "ee")):
        w = w[:-1]
    elif len(w) > 3 and w.endswith(("es", "ed")) and not w.endswith(("ted", "ded", "ses", "ces", "ges")):
        w = w[:-2]
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def sentences(text):
    # split on . ! ? followed by space + capital, so "K.S.A. 44-556" and "3.5" mostly stay whole
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z])", text.strip())
    return [p for p in parts if re.search(r"[A-Za-z]", p)]


def smog(texts):
    n_sent = sum(len(sentences(t)) for t in texts)
    words = [w for t in texts for w in re.findall(r"[A-Za-z]+", t)]
    poly = sum(syllables(w) >= 3 for w in words)
    return {"smog": 1.0430 * math.sqrt(poly * 30 / max(1, n_sent)) + 3.1291, "sentences": n_sent,
            "poly_pct": 100 * poly / max(1, len(words)), "words_per_sent": len(words) / max(1, n_sent)}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "rl/final_phi.json"
    data = json.load(open(path, encoding="utf-8"))
    names = ["reference"] + [k for k in data["samples"][0] if k not in ("task", "source", "instruction", "reference")
                             and not k.endswith("_pass")]
    print(f"{path}: {len(data['samples'])} questions")
    print(f"{'model':18}{'SMOG':>7}{'sentences':>11}{'% 3+ syl':>10}{'words/sent':>12}")
    for n in names:
        r = smog([s[n] for s in data["samples"]])
        print(f"{n:18}{r['smog']:>7.2f}{r['sentences']:>11}{r['poly_pct']:>10.1f}{r['words_per_sent']:>12.1f}")
