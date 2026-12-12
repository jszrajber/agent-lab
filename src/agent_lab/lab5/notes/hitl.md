# HITL (Human-in-the-Loop)

## Definition
Human-in-the-loop (HITL) is a design approach in which a human actively participates in a system's decision-making or learning process. Instead of letting an automated system act fully on its own, people review, correct, approve, or guide its outputs.

## Where it is used
- **Machine learning:** labeling training data, reviewing uncertain predictions, and providing feedback (e.g., RLHF for language models).
- **Content moderation:** automated filters flag items, and human moderators make the final call on borderline cases.
- **Autonomous and agentic AI systems:** requiring approval before high-impact actions such as sending emails, making payments, or deleting data.
- **Medical and safety-critical domains:** clinicians confirm AI-generated diagnoses or alerts.
- **Document processing:** OCR or extraction results are verified by a person before entering downstream systems.

## Common patterns
1. **Approval gate:** the system pauses and waits for a human to approve or reject an action.
2. **Review and edit:** the system drafts an output and a human revises it.
3. **Escalation:** the system handles routine cases and routes low-confidence or edge cases to a human.
4. **Active learning / feedback loop:** human corrections are fed back to improve the model over time.

## Benefits
- Higher accuracy and reliability on difficult or ambiguous cases
- Accountability and oversight for consequential decisions
- Safety guardrails against harmful or irreversible actions
- Continuous improvement of models through human feedback

## Trade-offs and challenges
- Slower throughput and higher operating cost
- Reviewer fatigue and inconsistency between reviewers
- Risk of "rubber-stamping," where humans approve without real scrutiny
- Designing clear interfaces and escalation criteria takes effort

## Key design questions
- Which decisions require human review, and which can be automated?
- What confidence threshold triggers escalation?
- What context does the reviewer need to decide quickly and correctly?
- How are human decisions recorded and fed back into the system?

## Related concepts
- Human-on-the-loop (human monitors and can intervene, but is not required for each action)
- Human-out-of-the-loop (fully autonomous operation)
- Active learning, RLHF, AI oversight, and AI safety
