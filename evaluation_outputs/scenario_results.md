# Scenario Evaluation Results

Generated: 2026-05-10T22:06:35.081321+00:00

Overall scenario pass rate: **6/6**
Overall check pass rate: **23/23**

| Scenario | Status | Checks Passed | Top-1 Recommendation |
| :--- | :--- | :--- | :--- |
| S1 Cold Start | PASS | 4/4 | C1_CH1 | score=0.000 | reasons=Starter chapter; Content match: 0.00 |
| S2 After First Chapter | PASS | 5/5 | C1_CH2 | score=0.576 | reasons=Direct next chapter; Continue current course; Content match: 0.18 |
| S3 After Two Chapters | PASS | 3/3 | C1_CH3 | score=0.639 | reasons=Direct next chapter; Continue current course; Content match: 0.24 |
| S4 Remedial Trigger | PASS | 4/4 | C1_CH1 | score=1.864 | reasons=Review recent quiz errors; Review weak concepts; Starter chapter; Content match: 1.00 |
| S5 Remedial Recovery | PASS | 4/4 | C1_CH2 | score=0.576 | reasons=Direct next chapter; Continue current course; Content match: 0.18 |
| S6 Cross-Course Unlock Frontier | PASS | 3/3 | C2_CH1 | score=0.461 | reasons=Direct next chapter; Content match: 0.21 |

## S1. Cold Start

New learner with no completed chapters and no quiz history.

Status: **PASS**

Top recommendations:
- C1_CH1 | score=0.000 | reasons=Starter chapter; Content match: 0.00

Checks:
- [PASS] A recommendation is produced: Returned 1 recommendation(s).
- [PASS] Only starter chapters are recommended: All recommended chapters have no prerequisites.
- [PASS] Top recommendation is the first foundation chapter: Top-1 recommendation is C1_CH1.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.

## S2. After First Chapter

Learner completes C1_CH1 and requests new recommendations.

Status: **PASS**

Top recommendations:
- C1_CH2 | score=0.576 | reasons=Direct next chapter; Continue current course; Content match: 0.18
- C5_CH1 | score=0.505 | reasons=Direct next chapter; Content match: 0.26

Checks:
- [PASS] Top recommendation follows the course sequence: Top-1 recommendation is the expected follow-up chapter C1_CH2.
- [PASS] Completed content is not re-recommended without weakness: Completed chapter C1_CH1 is hidden when mastery is neutral.
- [PASS] Unlocked cross-course content can appear: Cross-course chapter C5_CH1 appears after being unlocked by C1_CH1.
- [PASS] Locked math content stays hidden: C2_CH1 is correctly withheld because C1_CH3 is not completed yet.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.

## S3. After Two Chapters

Learner completes C1_CH1 and C1_CH2, then requests the next step.

Status: **PASS**

Top recommendations:
- C1_CH3 | score=0.639 | reasons=Direct next chapter; Continue current course; Content match: 0.24
- C5_CH1 | score=0.309 | reasons=Unlocked follow-up; Content match: 0.26

Checks:
- [PASS] Top recommendation is the third chapter in the sequence: Top-1 recommendation is C1_CH3.
- [PASS] Previously completed chapters stay hidden: Completed chapters are not re-recommended in the neutral state.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.

## S4. Remedial Trigger

Learner completes C1_CH1 and repeatedly fails its quiz to induce weak mastery.

Status: **PASS**

Top recommendations:
- C1_CH1 | score=1.864 | reasons=Review recent quiz errors; Review weak concepts; Starter chapter; Content match: 1.00
- C1_CH2 | score=0.576 | reasons=Direct next chapter; Continue current course; Content match: 0.18
- C5_CH1 | score=0.505 | reasons=Direct next chapter; Content match: 0.26

Checks:
- [PASS] Weak concept mastery drops below the review threshold: Average mastery for ['CON01', 'CON02'] dropped to 0.171.
- [PASS] The completed weak chapter becomes top-1 review content: C1_CH1 becomes the top review recommendation.
- [PASS] The recommendation explanation acknowledges review behavior: Top recommendation explicitly includes the review reason.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.

## S5. Remedial Recovery

Learner first becomes weak on C1_CH1, then partially recovers mastery through correct answers.

Status: **PASS**

Top recommendations:
- C1_CH2 | score=0.576 | reasons=Direct next chapter; Continue current course; Content match: 0.18
- C5_CH1 | score=0.505 | reasons=Direct next chapter; Content match: 0.26

Checks:
- [PASS] Weak concept mastery recovers above the review threshold: Average mastery recovered to 0.594.
- [PASS] The old review item disappears after recovery: C1_CH1 is no longer recommended once mastery recovers.
- [PASS] The system returns to forward progression: Top-1 recommendation returns to C1_CH2.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.

## S6. Cross-Course Unlock Frontier

Learner finishes the full C1 foundation path and should only see genuinely unlocked next-step chapters.

Status: **PASS**

Top recommendations:
- C2_CH1 | score=0.461 | reasons=Direct next chapter; Content match: 0.21
- C6_CH1 | score=0.433 | reasons=Direct next chapter; Content match: 0.18
- C5_CH1 | score=0.313 | reasons=Unlocked follow-up; Content match: 0.26

Checks:
- [PASS] Only newly unlocked cross-course starters remain: Recommendations match the expected unlocked frontier: ['C2_CH1', 'C5_CH1', 'C6_CH1'].
- [PASS] Deeper locked chapters remain hidden: Locked downstream chapters are correctly withheld.
- [PASS] No prerequisite violations occur: All recommended chapters satisfy prerequisites.
