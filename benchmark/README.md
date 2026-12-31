# LExMem

Here we present 20 representative dialogues with 231 questions.

```
data/
  qa.json                                 231 questions
  dialogues/<dialogue_id>/dialogue.json   20 dialogues
generation/                               data-generation pipeline and prompts
```

## Dialogues

`dialogue.json` format:

```json
{"sessions": [{"session_id": "S01", "messages": [{"role": "user", "content": "..."}, ...]}, ...]}
```

Message IDs are `<dialogue_id>:<session_id>:M<NNNN>`, numbered from 1 within each session.

## Questions

Main fields of `qa.json`:

| Field | Meaning |
|---|---|
| `question_id`, `dialogue_id`, `question` | the question and the dialogue it is asked about |
| `method` | question type: `dense`, `sparse` or `same_type` |
| `answer_mode` | `named_slots` or `unordered_set` |
| `answer` | reference answer, one value per slot |
| `answer_keywords` | per slot: `canonical` answer and equivalent `aliases` |
| `evidence` | supporting message IDs, per slot |

> [!NOTE]
> A system being tested reads only `dialogue.json` and the `question_id`, `dialogue_id` and `question` fields.

## Generation

See [`generation/README.md`](generation/README.md).
