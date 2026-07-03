from logic import *

AKnight = Symbol("A is a Knight")
AKnave = Symbol("A is a Knave")

BKnight = Symbol("B is a Knight")
BKnave = Symbol("B is a Knave")

CKnight = Symbol("C is a Knight")
CKnave = Symbol("C is a Knave")

# Structural facts shared by every puzzle: each character is exactly one of
# knight or knave (never both, never neither).
def exactly_one_role(knight, knave):
    return And(
        Or(knight, knave),        # is a knight or a knave
        Not(And(knight, knave)),  # but not both
    )


# A knight's statements are true; a knave's statements are false. We encode
# a character X asserting statement S as a biconditional: XKnight <=> S.
# (If X is a knight the statement holds; if X is a knave it must be false.)

# Puzzle 0
# A says "I am both a knight and a knave."
knowledge0 = And(
    exactly_one_role(AKnight, AKnave),
    Biconditional(AKnight, And(AKnight, AKnave)),
)

# Puzzle 1
# A says "We are both knaves."
# B says nothing.
knowledge1 = And(
    exactly_one_role(AKnight, AKnave),
    exactly_one_role(BKnight, BKnave),
    Biconditional(AKnight, And(AKnave, BKnave)),
)

# Puzzle 2
# A says "We are the same kind."
# B says "We are of different kinds."
knowledge2 = And(
    exactly_one_role(AKnight, AKnave),
    exactly_one_role(BKnight, BKnave),
    Biconditional(AKnight, Or(And(AKnight, BKnight), And(AKnave, BKnave))),
    Biconditional(BKnight, Or(And(AKnight, BKnave), And(AKnave, BKnight))),
)

# Puzzle 3
# A says either "I am a knight." or "I am a knave.", but you don't know which.
# B says "A said 'I am a knave'."
# B says "C is a knave."
# C says "A is a knight."
knowledge3 = And(
    exactly_one_role(AKnight, AKnave),
    exactly_one_role(BKnight, BKnave),
    exactly_one_role(CKnight, CKnave),
    # A said one of the two statements; whichever it was, A's honesty ties the
    # statement's truth to A's role. "A is a knight" reduces to AKnight <=> AKnight
    # (always true), so A's own statement gives no information — exactly as intended.
    Or(
        Biconditional(AKnight, AKnight),  # A said "I am a knight."
        Biconditional(AKnight, AKnave),   # A said "I am a knave."
    ),
    # B claims A said "I am a knave." A saying that would mean (AKnight <=> AKnave),
    # which is a contradiction, so B's claim is true only if A is a knave-liar case.
    Biconditional(BKnight, Biconditional(AKnight, AKnave)),
    Biconditional(BKnight, CKnave),  # B says "C is a knave."
    Biconditional(CKnight, AKnight),  # C says "A is a knight."
)


def main():
    symbols = [AKnight, AKnave, BKnight, BKnave, CKnight, CKnave]
    puzzles = [
        ("Puzzle 0", knowledge0),
        ("Puzzle 1", knowledge1),
        ("Puzzle 2", knowledge2),
        ("Puzzle 3", knowledge3)
    ]
    for puzzle, knowledge in puzzles:
        print(puzzle)
        if len(knowledge.conjuncts) == 0:
            print("    Not yet implemented.")
        else:
            for symbol in symbols:
                if model_check(knowledge, symbol):
                    print(f"    {symbol}")


if __name__ == "__main__":
    main()
