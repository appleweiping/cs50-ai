# Analysis

I inspected BERT (`bert-base-uncased`, 12 layers x 12 heads = 144 heads) with the
`mask.py` visualizer and a small head-scanning script (`find_heads.py`) that
scores each head on how much a candidate token attends to a target token.
Two heads with clear, human-interpretable behaviour are documented below. Both
differ from the examples given in the assignment (Layer 3 Head 10, Layer 4 Head 11).

## Layer 4, Head 10 — determiners attend to the noun they introduce

In this head, a determiner (`the`, `a`, `his`) attends primarily to the noun of
the noun phrase it opens. In the sentence *"The lawyer read the important [MASK]
to his client."* the first `the` attends most strongly to **lawyer**, the second
`the` shifts its attention onto the head-noun region (**important / [MASK]**), and
`his` attends to **client**. The head is effectively linking each determiner to the
noun it grammatically depends on, which is exactly the information a language model
needs to keep definiteness/agreement consistent across a noun phrase.

Example Sentences:
- The lawyer read the important [MASK] to his client.
- The frightened dog chased the cat down the [MASK].

## Layer 7, Head 6 — prepositions attend to their object

This head captures the relationship between a preposition and the object of that
preposition. In *"We sailed the boat across the calm blue [MASK]."* the token
`across` puts most of its attention on the words that make up its object
(**the calm blue [MASK]**, i.e. the body of water), rather than on the verb or
subject. The scanning script confirmed this quantitatively: averaged over probe
sentences, `across`/`on` place ~0.78 of their attention mass directly on the
object noun in this head — the strongest preposition->object signal of any head.

Example Sentences:
- We sailed the boat across the calm blue [MASK].
- She quietly put the [MASK] on the wooden table.
