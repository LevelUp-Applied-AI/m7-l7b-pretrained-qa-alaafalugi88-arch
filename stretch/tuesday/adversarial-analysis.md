# Adversarial QA Analysis

## Hypothesis

The QA model should answer correctly when the context contains one clear answer span. However, I expect the model to make mistakes when the context includes distractor entities, similar roles, or multiple possible answer spans that look related to the question.

## Set Design

I created adversarial QA examples to test whether the model can choose the correct answer when the passage contains confusing but valid-looking distractors. The set includes control-easy examples, same-type distractors, company-distractor cases, and role-confusion cases. Every gold answer is still present inside the context, so the task remains extractive question answering.

## Results

The model performed well on the easier control examples because the correct answer was direct and easy to locate. The harder examples were the ones with distractor entities and role confusion. In those cases, the model sometimes selected a nearby incorrect span instead of the exact gold answer.

## Production Defense

I would not ship this QA model alone in a high-stakes production system. In production, I would add confidence thresholds, no-answer support, stronger retrieval checks, and human review for sensitive cases. I would also keep adversarial testing as part of the evaluation process because normal aggregate metrics can hide important failure modes.
# Adversarial QA Analysis

## Hypothesis

The targeted failure mode is distractor selection. The input pattern is a context that contains the correct answer and at least one nearby distractor of the same type, such as another company, person, role, or date. The expected failure pattern was that the model might return the distractor instead of the gold answer. I hypothesized this could happen because an extractive QA model may rely strongly on entity type and nearby keywords, instead of fully matching the question to the exact relationship in the context.

## Set Design

The adversarial set contains 30 examples. It uses four pattern tags: `company-distractor`, `role-confusion`, `date-distractor`, and `control-easy`.

There are 8 company-distractor examples, 8 role-confusion examples, 8 date-distractor examples, and 6 control-easy examples. The company examples test whether the model can choose the correct company when another company is mentioned nearby. The role examples test whether the model can match the correct person to the correct job title. The date examples test whether the model can choose the correct event date when multiple dates appear in the same passage. The control examples are easier versions of the same question types and are included to check that the model can handle direct answer spans.

## Results

The adversarial evaluation produced perfect results on this set. The aggregate Exact Match was 1.00 and the aggregate token-F1 was 1.00 across 30 examples.

Per-pattern results were also perfect:

- `company-distractor`: EM = 1.00, F1 = 1.00, n = 8
- `role-confusion`: EM = 1.00, F1 = 1.00, n = 8
- `date-distractor`: EM = 1.00, F1 = 1.00, n = 8
- `control-easy`: EM = 1.00, F1 = 1.00, n = 6

This means the adversarial set did not successfully expose a weakness in the model. The examples included distractors, but the correct answer was still stated clearly enough for the model to extract it. For example, qid `adv-001` asks which company launched Nova Lens. The gold answer is `Orion Labs`, and the model correctly predicted `Orion Labs` even though the context also mentioned `PixelWorks`. In qid `adv-009`, the gold answer is `Maya Chen`, and the model correctly selected that person instead of other people with different roles. In qid `adv-017`, the gold answer is `June`, and the model correctly selected the release month even though the context also mentioned March and July.

Compared with the Lab 7B baseline, this adversarial set was not harder. Instead, the perfect EM and F1 suggest that the examples need to be made more challenging in a future iteration by using longer contexts, more ambiguous wording, and distractors that are closer to the question wording.

## Production Defense

The production defense I would choose is adversarial evaluation with iterative dataset hardening. Since this first adversarial set did not reduce performance, a production team should not conclude that the model is fully safe against distractors. Instead, the team should keep the same hypothesis but build harder examples where distractors share more wording with the question, appear closer to the answer, or require cross-sentence reasoning. Any model output on low-confidence or high-risk questions should also be routed to human review before being used in production.
