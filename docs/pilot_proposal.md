# Pilot proposal: annual structure counts along gas pipelines

*Hypothetical customer: a gas utility with transmission pipelines in Oregon. This is the document I'd send after showing them the [proof of concept](../README.md).*

## The short version

Every year you need to know how many occupied buildings sit along your pipelines, because that count sets each segment's safety class and with it how the pipe has to be built and operated. Today that usually means someone digitizing buildings by hand from imagery, or driving the corridor.

The proof of concept showed a building detection model finds most buildings in Oregon's 2024 statewide imagery, but its outlines still need a person to check them. So I'd propose a pilot where the model does the first pass and a reviewer works through only what changed: new buildings, changed ones, and ones that are gone. From my own time reviewing model output for pipeline corridors, that's dramatically faster than mapping from scratch. The pilot puts a number on it for your corridors.

## What counts depends on who's asking

The building layer is the same for every customer. The rules for what counts, and how often it's updated, are not. For you, the answers come from pipeline safety rules. For comparison, here's how other customers would answer:

| Customer | What the count is for | What counts as a structure | How often |
|---|---|---|---|
| **Gas pipeline operator (you)** | Safety class of each pipeline segment, which drives pipe strength and operating limits | Buildings intended for human occupancy: houses, apartments, mobile homes. Not sheds, carports, overhangs or shipping containers. | Once a year |
| Telecom company | Where people are, to plan new tower sites | Every occupied building | When planning a buildout |
| Insurance company | Exposure: what's insured and where | Every insured structure, including garages and outbuildings | On a set schedule, plus right after a hurricane, wildfire or flood |
| City planning department | Keeping the city's own building layer current | Every structure above a minimum size | As often as new imagery arrives |

## What I'd confirm with you first

| Question | Why it matters | What I've assumed |
|---|---|---|
| Which pipeline segments, and how wide a corridor? | Sets the pilot area | Two segments, about 10 miles in total, with the buildings within 220 yards of the pipe on either side (the corridor federal class location rules look at) |
| How do you treat attached buildings? | On the apartment test tile, 34 of 45 "misses" were townhouses and apartments the model drew as one building and OpenStreetMap split | Buildings that share walls are one outline. For multi-unit buildings we fill in an assumed unit count and your team corrects it where they know better. If you'd rather not, researching unit counts can be an add-on service. |
| What edge cases come up every year? | These are the calls reviewers will argue about | Mobile homes count, RVs don't, and a detached garage doesn't unless someone lives in it. We'd write these down with example photos. |
| What do you use today, and what format do you need back? | The pilot has to fit your existing process | Last year's count lives in a GIS layer, and you want the same kind of layer back with a count per segment |
| When is your annual assessment due? | Sets the deadline the whole process works back from | Imagery once a year, timed to finish before the assessment |

The attached buildings and edge cases questions are the ones I'd push hardest on. When I did this work before, only habitable buildings counted, so a mobile home was in and a shipping container was out. Getting rules like that written down with example photos, before anyone counts anything, saves a lot of rework.

## How it would work

```mermaid
flowchart LR
    A[This year's imagery] --> B[Model finds buildings in the corridor]
    B --> C[Compare with last year's layer]
    C --> D[Review queue: new, changed, or gone]
    D --> E[Reviewer approves, edits or rejects]
    E --> F[This year's layer and count per segment]
    F -. becomes next year's comparison .-> C
    E -. corrections .-> G[Retrain the model]
    G -.-> B
```

- Year one compares against whichever of OpenStreetMap, Microsoft Building Footprints or Overture Maps is most up to date for your corridor. From then on, each year compares against last year's reviewed layer. Buildings that haven't changed never reach a reviewer.
- The review queue is built for speed. Reviewers see one building at a time with keyboard shortcuts, like the review tool in this repo, and can act on many at once. If the model outlines every shipping container in a storage yard, a reviewer rejects them all in one step.
- Every correction becomes training data. In the proof of concept, 20 hand-corrected images of local imagery raised recall on all three test areas. A pilot produces far more corrections than that.
- Hard cases get flagged for a closer look. Houses under trees were 11 of the 142 cases I reviewed by hand. They go into the queue marked low confidence.

## Pilot plan (8 weeks)

| Weeks | What happens | Done when |
|---|---|---|
| 1–2 | Agree the counting rules with example photos. Pick the two segments. Get last year's count. | Your integrity engineer has signed off the rules |
| 3–5 | Run the model on 2024 statewide imagery along both segments and review the queue. Time every review session. | Both segments are fully reviewed |
| 6–7 | Retrain on the corrections, then run a third segment the model hasn't seen. | We have before and after numbers on new ground |
| 8 | Report and recommendation | You've decided whether to roll out across your system |

How we'd decide: roll out if the reviewed count matches a hand-checked sample from your team and the process takes a fraction of the hours your current method does. Model accuracy matters only as far as it moves those two numbers.

## Who does what

- Your side: an integrity engineer who owns the counting rules and signs off results, and a GIS contact who supplies last year's layer.
- Our side: a project lead (me) as your main contact, with a short weekly update, plus a reviewer and an ML engineer for retraining.

## What could go wrong

| Risk | What we'd do about it |
|---|---|
| The counting rules change mid-pilot | Agree them in week 1 with example photos. If they change anyway, recount everything so the numbers stay comparable. |
| Outlines stay loose, so reviewers edit more than they approve | Measure edits per building in the first week of review. If it's bad, retrain early or stop before spending the full eight weeks. |
| Trees hide houses | Flag tree-covered stretches for a closer look. Check whether leaf-off imagery exists for those areas. |
| The model can't tell who lives in a building | Occupancy edge cases go to the reviewer, who applies the written rules |
| The open layer used in year one has its own errors | OpenStreetMap had 21 gaps or errors across three small test areas. Year one gets a full review, and only later years rely on the comparison. |

## What I'd need to get started

1. A 30-minute call with your integrity engineer on the questions above
2. The two pilot segments and last year's count for them
3. The date your annual assessment is due
