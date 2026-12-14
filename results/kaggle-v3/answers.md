# Homework 2 — Media Agent

Run on Kaggle T4 with Sana 1600M fp16, 832x480, seed 7, 20 steps.

| Question | This run | Closest option |
| --- | --- | --- |
| Q1 tool calls | 3 | 3 |
| Q2 images | 4 | 4 |
| Q3 cost per image | $0.0190 | $0.03 |
| Q4 PASS | 2/3 | 2 |
| Q5 matches | 11/15 | 12 |
| Q6 reviews | 2 | 2 |

Q6 clips: None

The course uses Nebius Endpoints and Jobs. This account did not receive the GPU promo,
so the same control flow runs on Kaggle: `start_endpoint` loads Sana and `stop_endpoint`
drops it, while `generate_keyframe_options` does one load and several images. Q3 still
uses the course's H100 spot price ($2.07/h) for the cost definition; Kaggle T4 is free.

Learning in Public: The Joy Bird, 4 keyframe options, 4 accepted.
