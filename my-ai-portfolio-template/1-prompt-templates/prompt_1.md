# Prompt 01: Structured Prompt

**Task:** Text Generation

## Weak prompt (before)
```
Explain Photosynthesis
```

## Improved prompt (after)
```
ROLE: You are a Biology Teacher
TASK: Explain Photosynthesis to class 8 student
CONTEXT: The student is studying for exams
INSTRUCTIONS : 5 Bullet points , within 100 words

```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before | 5  | 4 | 5 | 5 |
| ChatGPT | after | 5  | 5  | 3  | 5 |
| Gemini | before | 5 | 4 | 5 | 5 |
| Gemini | after | 5 | 5 | 3 | 5 |
| Claude | before |  |  |  |  |
| Claude | after |  |  |  |  |
| Copilot | before |  |  |  |  |
| Copilot | after |  |  |  |  |

## Failure observed

It doesnot followed tone . Before prompt engineering the response was too lengthy . 

## Change made
I followed a structured prompt instead of normal/vague prompt

## Result after change
Improved

## Honest conclusion
