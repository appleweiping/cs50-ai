"""
Helper: scan BERT's 144 attention heads to find interpretable relationships.

For a set of probe sentences we score every (layer, head) on how strongly it
implements a candidate syntactic relation (e.g. determiner -> its noun, or
preposition -> its object). This is used only to *choose* which heads to
document in analysis.md; the graded behaviour lives in mask.py.

Usage:
    python find_heads.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")

import torch
from transformers import AutoTokenizer, BertForMaskedLM

torch.set_num_threads(3)

MODEL = "bert-base-uncased"

# (sentence, list of (from_word, to_word)) pairs describing the relation we
# hope some head captures: token `from_word` should attend to `to_word`.
PROBES = {
    "determiner_to_noun": [
        ("the frightened dog chased the cat down the [MASK].",
         [("the", "dog"), ("the", "cat")]),
    ],
    "preposition_to_object": [
        ("she quietly put the [MASK] on the wooden table.",
         [("on", "table")]),
    ],
    "verb_to_object": [
        ("the hungry chef carefully sliced the warm bread [MASK].",
         [("sliced", "bread")]),
    ],
}


def token_positions(tokens, word):
    return [i for i, t in enumerate(tokens) if t == word]


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = BertForMaskedLM.from_pretrained(MODEL, attn_implementation="eager")

    # relation_name -> (layer, head) -> [scores]
    scores = {}

    for relation, cases in PROBES.items():
        scores[relation] = {}
        for text, pairs in cases:
            inputs = tokenizer(text, return_tensors="pt")
            with torch.no_grad():
                out = model(**inputs, output_attentions=True)
            tokens = inputs.tokens()
            attentions = out.attentions  # tuple[layer] of (1, heads, seq, seq)

            for li, layer in enumerate(attentions):
                heads = layer.shape[1]
                for h in range(heads):
                    attn = layer[0][h]  # (seq, seq)
                    vals = []
                    for from_w, to_w in pairs:
                        # use the pre-[MASK] surface forms present in tokens
                        fi = token_positions(tokens, from_w)
                        ti = token_positions(tokens, to_w)
                        for a in fi:
                            for b in ti:
                                vals.append(float(attn[a][b]))
                    if vals:
                        key = (li + 1, h + 1)
                        scores[relation].setdefault(key, []).append(
                            sum(vals) / len(vals))

    for relation, head_scores in scores.items():
        ranked = sorted(
            ((sum(v) / len(v), lh) for lh, v in head_scores.items()),
            reverse=True,
        )
        print(f"\n=== {relation}: top heads (avg attention on target) ===")
        for score, (layer, head) in ranked[:6]:
            print(f"  Layer {layer:2d} Head {head:2d}: {score:.3f}")


if __name__ == "__main__":
    main()
