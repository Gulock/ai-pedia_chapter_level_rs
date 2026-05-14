# Agent-Based Evaluation Results

Generated: 2026-05-10T22:00:49.513359+00:00

Top-K used for ranking metrics: **3**
Requested random runs per agent: **10**

## What This Script Evaluates

This evaluation simulates multiple learner types against several recommendation strategies.
It is used to compare algorithms on objective offline metrics such as prerequisite validity,
sequence adherence, weak-concept recall, remedial response time, and catalog coverage.

## Algorithms

- **Random**: Randomly rank unlocked chapters.
- **Content-Only**: Rank chapters by TF-IDF profile similarity without prerequisite filtering.
- **Content + Prereqs**: Rank by content similarity and filter out locked chapters.
- **Full Hybrid**: Current deployed recommender with structure, mastery review, and continuity bonus.
- **Hybrid w/o Weakness**: Hybrid without weakness-aware review or remedial boost.
- **Hybrid w/o Continuity**: Hybrid without course continuity bonus.
- **Hybrid w/o Review Override**: Hybrid that keeps completed chapters filtered even when mastery is weak.

## Agents

- **Linear Learner**: Follows a structured learning path from AI basics into math foundations.
- **Struggling Learner**: Follows recommendations but initially fails quizzes on selected weak chapters.
- **Goal-Driven Learner**: Tries to reach the practical ML workflow course as quickly as prerequisites allow.

## Overall Metrics by Algorithm

| Algorithm | PVR | SA | WCR@K | Avg RRT | Coverage | Unresolved Fails |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Random | 0.0% | 40.8% | 0.0% | 5.000 | 83.3% | 19 |
| Content-Only | 65.0% | 16.7% | 0.0% | NA | 66.7% | 2 |
| Content + Prereqs | 0.0% | 16.7% | 0.0% | NA | 77.8% | 2 |
| Full Hybrid | 0.0% | 83.3% | 100.0% | 0.000 | 61.1% | 0 |
| Hybrid w/o Weakness | 0.0% | 83.3% | 0.0% | 6.000 | 77.8% | 1 |
| Hybrid w/o Continuity | 0.0% | 58.3% | 100.0% | 0.000 | 66.7% | 0 |
| Hybrid w/o Review Override | 0.0% | 83.3% | 0.0% | 6.000 | 77.8% | 1 |

## Metrics by Algorithm and Agent

| Algorithm | Agent | PVR | SA | WCR@K | Avg RRT | Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Random | Linear Learner | 0.0% | 40.0% | NA | NA | 50.0% |
| Random | Struggling Learner | 0.0% | NA | 0.0% | 5.000 | 83.3% |
| Random | Goal-Driven Learner | 0.0% | 41.7% | NA | NA | 55.6% |
| Content-Only | Linear Learner | 58.3% | 16.7% | NA | NA | 50.0% |
| Content-Only | Struggling Learner | 77.1% | NA | 0.0% | NA | 66.7% |
| Content-Only | Goal-Driven Learner | 55.6% | 16.7% | NA | NA | 50.0% |
| Content + Prereqs | Linear Learner | 0.0% | 16.7% | NA | NA | 50.0% |
| Content + Prereqs | Struggling Learner | 0.0% | NA | 0.0% | NA | 66.7% |
| Content + Prereqs | Goal-Driven Learner | 0.0% | 16.7% | NA | NA | 44.4% |
| Full Hybrid | Linear Learner | 0.0% | 100.0% | NA | NA | 50.0% |
| Full Hybrid | Struggling Learner | 0.0% | NA | 100.0% | 0.000 | 33.3% |
| Full Hybrid | Goal-Driven Learner | 0.0% | 66.7% | NA | NA | 44.4% |
| Hybrid w/o Weakness | Linear Learner | 0.0% | 100.0% | NA | NA | 50.0% |
| Hybrid w/o Weakness | Struggling Learner | 0.0% | NA | 0.0% | 6.000 | 66.7% |
| Hybrid w/o Weakness | Goal-Driven Learner | 0.0% | 66.7% | NA | NA | 44.4% |
| Hybrid w/o Continuity | Linear Learner | 0.0% | 66.7% | NA | NA | 50.0% |
| Hybrid w/o Continuity | Struggling Learner | 0.0% | NA | 100.0% | 0.000 | 33.3% |
| Hybrid w/o Continuity | Goal-Driven Learner | 0.0% | 50.0% | NA | NA | 44.4% |
| Hybrid w/o Review Override | Linear Learner | 0.0% | 100.0% | NA | NA | 50.0% |
| Hybrid w/o Review Override | Struggling Learner | 0.0% | NA | 0.0% | 6.000 | 66.7% |
| Hybrid w/o Review Override | Goal-Driven Learner | 0.0% | 66.7% | NA | NA | 44.4% |
