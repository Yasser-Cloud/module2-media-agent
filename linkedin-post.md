Completed Module 2 of Production AI Agents for Generative Media!

I gave an agent its own GPU: it starts a Sana endpoint, makes a keyframe and stops the
endpoint, or runs a Job-like batch that makes four keyframe options in one load. One image
from a batch cost about $0.03 at the course's spot-H100 price.

Then a separate judge checks every keyframe against a brief, and the code — not the prompt —
decides whether it can become a video.

The most useful failure was on my own idea, The Joy Bird from Homework 1. The judge passed
the spring illustration 3/3, but it quietly missed the little brown satchel from the character
description. In the final T4 run it passed all four options, yet the satchel was unambiguous
in only one of them. The brief named the bird, the branch, the blossoms and the petals — and
the judge only checks what the brief names. A false PASS is exactly how a bad keyframe reaches
the expensive video step.

I also tested the same judge on the course fixtures: it caught the person 5/5, but the corner
signature only 1/5 (it called the scribble "illegible"). Naming signatures in the brief fixed
the replay.

Code and runs: https://github.com/Yasser-Cloud/module2-media-agent

@DataTalksClub @Nebius
