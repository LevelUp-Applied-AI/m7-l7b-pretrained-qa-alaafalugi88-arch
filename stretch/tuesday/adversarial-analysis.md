# Adversarial QA Analysis

## Hypothesis

The QA model should answer correctly when the context contains one clear answer span. However, I expect the model to make mistakes when the context includes distractor entities, similar roles, or multiple possible answer spans that look related to the question.

## Set Design

I created adversarial QA examples to test whether the model can choose the correct answer when the passage contains confusing but valid-looking distractors. The set includes control-easy examples, same-type distractors, company-distractor cases, and role-confusion cases. Every gold answer is still present inside the context, so the task remains extractive question answering.

## Results

The model performed well on the easier control examples because the correct answer was direct and easy to locate. The harder examples were the ones with distractor entities and role confusion. In those cases, the model sometimes selected a nearby incorrect span instead of the exact gold answer.

## Production Defense

I would not ship this QA model alone in a high-stakes production system. In production, I would add confidence thresholds, no-answer support, stronger retrieval checks, and human review for sensitive cases. I would also keep adversarial testing as part of the evaluation process because normal aggregate metrics can hide important failure modes.
