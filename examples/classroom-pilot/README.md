# TokenSmith classroom pilot · faculty review copy

**For Kexin, Steve and the assessment team.** This packet tests whether structured practice improves independent problem-solving one week later. It contains draft instruments for databases and computer architecture. Both courses use the standard TokenSmith Practice file format. The two-page protocol accompanies the packet. Faculty review and a CTL study lead are pending.

## Try the B+ tree exercise

1. In TokenSmith, choose **Practice → Open practice file** and select `databases/02-practice.json`. The prepared exercise works offline.
2. For the first problem, choose **The root** and write “The root is full, so it must split.” Submit the response. A hint asks which node receives the separator and how much room it has. Repeat the choice to see the worked step. Choose **The leaf** and explain why the fourth parent slot is sufficient.
3. Advance to the next problem. This time the parent starts full. Trace the new separator up to the root and complete practice. The second problem has a different answer even though the underlying rule is the same.
4. For a fresh preview of delayed assessment, open `databases/04-one-week.json`. Its two written questions ask the student to compare insertion paths and audit an incident report. Both withhold feedback until completion. In class, staff release only the student question sheets, one encounter at a time.

Use `architecture/02-practice.json` to try the same interaction with cache lines. A student who expects a hit whenever a block was recently read must track the block left in its mapped line. The delayed tasks compare mapping policies and evaluate a proposed memory-layout change.

## What to release

| Encounter | Ordinary chat group | Structured Practice group |
|---|---|---|
| Before instruction, 5 min | 01-pretest-student.md | Same sheet |
| Instruction, 15 min | 02-practice-student.md and the assigned cloud chat | 02-practice.json and access to the same cloud chat |
| Immediately after, 5 min | 03-immediate-student.md | Same sheet |
| Seven days later (±1 day), 10 min | 04-one-week-student.md | Same sheet |

During instruction, use the same approved course excerpt, system instructions, model version and settings in both groups. The control group receives the same questions and answer options. The structured group additionally gets the authored hints, worked steps and retry rules. Give students the same blank response sheet or form for recording the final prediction during instruction. Track cloud outages and switch neither group to another model mid-session. The file exercises can run offline for demonstrations.

For all independent assessments use a supervised paper or restricted form with scratch paper. Collect responses before releasing solutions. Keep JSON, solutions, future forms and this packet with staff. An instructor can reproduce the assessments in Practice for review. For classroom use, replace any item students have already seen and confirm that neither the notes nor the chat retrieval library contains assessment keys.

### Shared materials for a rehearsal

Give both groups the same subject excerpt below. Put that excerpt in the chat context for both groups and start a fresh conversation for each participant. The student can ask any follow-up during the 15-minute practice period. A neutral common opening message is “I am practicing this topic with the course note below. Help me work through questions I choose to ask.” Faculty can substitute their own approved excerpt before freezing the study materials.

**Databases.** In this insertion model, an overflowing leaf splits into two leaves. One separator and an additional child pointer enter its parent. If an internal node overflows, it splits and sends a separator up one level. Splitting the root creates a new root. A node at its stated capacity can retain its entries. An internal node with four separators has five child pointers.

**Architecture.** A read hits when the requested block is resident in its mapped set. A direct-mapped cache has one line per set. A miss installs the requested block, replacing the previous occupant if necessary. In a two-way set, two blocks can reside together. The problems use block numbers directly and state the mapping rule.

## Blind scoring

Assign one study code per consenting participant across waves. Remove names, dates identifying individual classes, and group labels from scorer packets. Two faculty raters independently mark each of the four item-specific criteria in the relevant JSON (0 absent or incorrect, 1 demonstrated). Accept equivalent explanations. Score the submitted first answer out of four. A bare prediction earns only the criterion it satisfies. An observed blank on an administered item earns zero. Record an absent assessment as missing. The primary outcome is the mean across the two delayed items, available when both were administered. Report delayed follow-up counts by assignment.

**Calibration example from the first delayed database item.** “Only the insertion under A grows the tree because B still fits” earns 1/4 for the prediction unless the student also traces a stated capacity comparison. “A needs six children, so the root then needs six. Both split. B reaches five, fits, and leaves the root alone. Only A adds a level” earns 4/4. Raters score each criterion independently and reconcile differences after recording their original scores.

## Demonstrate how a staff correction travels

Use the database guided file in a staff-only profile. Complete or leave a session, then find **B+ tree splits · Guided practice** under **Suggested topics**. Select **Topic details → Edit course hints**. Change the first hint from “Which node receives a new separator first, and how much room does it have?” to “Write the parent’s separator count after the leaf splits. What would have to happen for the root to receive a separator?” Enter “Prompt a local capacity check before reasoning about the root.” Save a revised file.

Reopen the revision, advance to the second problem and choose **The root**. The revised hint should appear on this different problem. Reopen the first session from history to inspect the earlier hint. The affected choices share the same hint ID. This demonstrates revision reuse for authored responses. A faculty reviewer still has to decide whether the change improves tutoring. The two hints are illustrative drafts. Freeze one approved version per cohort.

Give raters the student error, the course convention, and the two hint texts in shuffled order. Rate the first hint on technical accuracy, diagnosis of the error, and whether the learner must still make the prediction. Use the anchors on page two of the protocol. Document the revision and reviewer decision before applying a change during a future cohort.

## Participation and data

Use short participant codes on consented assessments. Obtain separate permission for interaction records and optional written practice explanations. Use a minimal analysis copy containing code, course, assignment, item and pack revision, first response, hint exposure and assessment scores. Keep the identity key with the CTL lead. Practice exports can include source text, model metadata, timing and other fields. Review them locally and remove extra fields before sharing. Ordinary chat text needs its own collection procedure if the study team elects to retain it. No raw chats are required for the primary outcome. CTL and the instructors must settle institutional review, retention, withdrawal and deletion procedures before recruitment.

## Instructor review

- The databases instructor checks split-on-overflow conventions and scores two sample explanations. The architecture instructor repeats this check for mapping, residency and associativity.
- CTL confirms instrument difficulty, randomization, equivalent time, rating agreement, delayed attendance and the feasibility of the analysis before enrollment. Document requested changes, revision numbers and the date of approval.
- Candidate to invite for assessment design and analysis: Amanda Nolen, listed by Georgia Tech CTL as Assistant Director of Evaluation and Assessment. No participation has been confirmed. [Georgia Tech CTL directory](https://ctl.gatech.edu/technology-resources/people/)
- Teaching conventions draw on [UC Berkeley CS 186 on B+ tree insertion](https://cs186berkeley.net/notes/note4/) and [Cornell CS 3410 on cache mapping](https://www.cs.cornell.edu/courses/cs3410/2026sp/notes/caches.html). The scenarios and scoring criteria in this packet are original drafts.
