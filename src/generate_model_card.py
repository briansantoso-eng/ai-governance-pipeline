"""
Stage 5 — Model Card Generation
================================
Goal: a script that queries the SQL database and auto-generates MODEL_CARD.md.
Every number in the card should be PULLED from the DB, never hardcoded — that's
what makes it a reproducible governance artifact instead of marketing copy.

POINTERS (write the code yourself):

1. Know the format
   - A model card documents: what the model does, training data, intended use,
     known limitations, and fairness metrics. Skim Google's model card paper
     (Mitchell et al., 2019) for the standard sections — ~10 min read.

2. Pull the stats from SQL
   - Overall accuracy, and accuracy / prediction rate broken down by demographic
     group (you computed these in Stage 4 — query them, don't recompute by hand).
   - Training date, batch_id, row counts, model_version — all already in your
     tables from Stages 1 and 3.

3. Render to markdown
   - Build the MODEL_CARD.md string from the queried values (an f-string or a
     simple template is plenty) and write it to the repo root.
   - Include a "Limitations / fairness" section that honestly reports any bias
     flags from Stage 4 — a card that hides them isn't governance.

When this runs, regenerating the card after a new training run should update the
numbers automatically. That "living document" property is the whole point.
"""


def main() -> None:
    # TODO: your Stage 5 code here
    raise NotImplementedError("Stage 5: generate MODEL_CARD.md")


if __name__ == "__main__":
    main()
