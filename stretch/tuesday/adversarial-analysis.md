# Adversarial QA Analysis

## Hypothesis

The targeted failure mode is distractor entity selection. The input pattern is a context that contains multiple entities of the same type, such as multiple people, companies, cities, roles, dates, prices, or numbers. The expected failure is that the model returns a nearby distractor instead of the correct gold answer.

I hypothesized that the model would fail on this pattern because the QA head often relies on entity type and local keyword similarity. When the context contains several plausible answers of the same type, the model may select the most salient nearby entity instead of the entity that is correctly connected to the question.

## Set design

The adversarial set contains 30 examples grouped into four pattern tags:

- `same-type-distractor`: 10 examples with several people, companies, cities, countries, or platforms in the same context.
- `role-distractor`: 8 examples where several roles appear, such as actor, producer, manager, engineer, or director.
- `numeric-distractor`: 6 examples where the context contains multiple numbers, years, dates, prices, or ages.
- `control-easy`: 6 easier examples with one obvious answer and fewer distractors.

The control examples test whether the model can still answer easy extractive QA cases. The distractor examples test whether the model can connect the exact question wording to the correct answer span when several similar candidates appear in the same context.

## Results

The Lab 7B baseline on the curated tech-news QA set was EM = 0.34 and token-F1 = 0.46.

On the adversarial set, the model achieved:

- EM = 0.97
- token-F1 = 0.98
- n = 30

Per-pattern results:

| pattern_tag | EM | F1 | n |
|---|---:|---:|---:|
| control-easy | 1.00 | 1.00 | 6 |
| numeric-distractor | 1.00 | 1.00 | 6 |
| role-distractor | 1.00 | 1.00 | 8 |
| same-type-distractor | 0.90 | 0.94 | 10 |

The adversarial results were much stronger than the Lab 7B baseline. This suggests that the authored examples were easier and more controlled than the real curated tech-news QA examples. The model handled most role-based and numeric distractors correctly, and the only noticeable weakness appeared in the `same-type-distractor` group.

One example of the targeted pattern is qid `ADV_001`, where the question asks who announced the new phone. The context includes Apple, Samsung, and Google, but the gold answer is `Apple`. This tests whether the model can select the correct company rather than another same-type distractor.

Another example is qid `ADV_019`, where the context contains several years: 2018, 2020, and 2019. The gold answer is `2019`, so this tests whether the model can connect the launch event to the correct year instead of selecting another nearby number.

Overall, this probe shows that the model is reliable on short, clean, synthetic contexts, but the Lab 7B baseline still suggests that real news contexts are harder because they contain messier wording, longer passages, and less controlled answer spans.

## Production defense

A practical production defense is to add a confidence-threshold and human-review route for low-confidence or high-risk answers. In contexts with multiple same-type entities or many numeric distractors, the system should not automatically return the answer unless the model confidence is high and the answer span is clearly supported by the relevant sentence.

For sensitive domains, this defense would reduce the risk of returning a wrong person, company, date, price, or legal or medical detail. The QA system could still be useful as a first-pass assistant, but uncertain answers should be flagged for review instead of being shown as final.
