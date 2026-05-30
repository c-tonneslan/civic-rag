# civic-rag eval

`n = 25` questions

## Retrieval

| metric | value |
|---|---|
| recall@1 | 72.73% |
| recall@3 | 72.73% |
| recall@5 | 81.82% |
| recall@10 | 81.82% |
| MRR | 0.745 |

## Per question

| id | kind | rank | recall@5 | answer |
|---|---|---|---|---|
| q01 | specific | 1 | ✓ | — |
| q02 | yes-no-with-cite | 1 | ✓ | — |
| q03 | specific | 1 | ✓ | — |
| q04 | specific | 1 | ✓ | — |
| q05 | topical | — | ✗ | — |
| q06 | specific | 1 | ✓ | — |
| q07 | negative | — | — | — |
| q08 | topical | — | — | — |
| q09 | specific | — | — | — |
| q10 | specific | 1 | ✓ | — |
| q11 | topical | — | ✗ | — |
| q12 | specific | — | — | — |
| q13 | negative | — | — | — |
| q14 | topical | — | — | — |
| q15 | specific | — | — | — |
| q16 | specific | 1 | ✓ | — |
| q17 | yes-no-with-cite | — | — | — |
| q18 | specific | — | — | — |
| q19 | negative | — | — | — |
| q20 | topical | 5 | ✓ | — |
| q21 | topical | — | — | — |
| q22 | topical | — | — | — |
| q23 | specific | — | — | — |
| q24 | negative | — | — | — |
| q25 | topical | 1 | ✓ | — |

## Misses

- **q05** (topical): `Were there hearings authorized on a particular subject in early 2024?` — expected `ocd-bill/phila-24569`, got top-3 `ocd-bill/phila-24538, ocd-bill/phila-24502, ocd-bill/phila-24548`
- **q11** (topical): `Did Council pass any bills targeting predatory landlords or rental practices?` — expected `ocd-bill/phila-24553`, got top-3 `ocd-bill/phila-24451, ocd-bill/phila-24493, ocd-bill/phila-24482`
