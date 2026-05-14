# AI-pedia Chapter-Level Recommender

This repository contains a prototype personalisation component for the AI-pedia learning platform. The system recommends chapter-level learning material by combining content similarity, prerequisite structure, learner progress, quiz-driven concept mastery, and remedial review logic.

The project was developed as part of a computer science master's dissertation. It is intended as a transparent educational recommender prototype rather than a production learning platform.

## What the System Does

The recommender works over a small structured AI and machine learning curriculum. It uses:

- TF-IDF chapter representations built from chapter titles, keywords, and enriched chapter text.
- A prerequisite graph to prevent pedagogically invalid recommendations.
- A lightweight learner model that tracks completed chapters, concept mastery, recent failed concepts, and the most recently failed chapter.
- Quiz-to-concept mappings to update mastery after quiz attempts.
- A hybrid ranking strategy that combines content similarity, direct-next progression, course continuity, weak-concept review, recent-failure boosting, and review override for completed but weak chapters.

The repository also includes a Streamlit demonstration interface and offline evaluation scripts.

## Repository Structure

```text
.
├── app.py                         # Streamlit prototype interface
├── src/
│   ├── config.py                  # Dataset path configuration
│   ├── data_loader.py             # CSV loading and mapping helpers
│   ├── embeddings.py              # TF-IDF chapter representation
│   ├── mastery.py                 # UserState and mastery update logic
│   └── recommender.py             # Hybrid recommendation algorithm
├── data/                          # Curriculum, concepts, quizzes, and prerequisite CSV files
├── evaluate_scenarios.py          # Scenario-based correctness checks
├── evaluate_agents.py             # Offline simulated-agent evaluation
├── evaluation_outputs/            # Generated evaluation CSV and Markdown outputs
├── generate_final_report_figures.py
│                                   # Generates report-ready figures from data/results
├── figures/final/                 # Generated final report figures
├── xiuyuan_final_report.tex       # Dissertation report source
└── requirements.txt               # Python dependencies
```

## Setup

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The project uses `pandas`, `numpy`, `scikit-learn`, and `streamlit`.

## Run the Interactive Demo

Start the Streamlit prototype from the repository root:

```bash
streamlit run app.py
```

The app provides:

- A course dashboard.
- Chapter reading pages.
- Quiz checkpoints.
- Learner-state tracking in Streamlit session state.
- A live recommendation sidebar with explanation labels.
- Preset demo states for linear progress, review behaviour, and cross-course exploration.

The prototype does not use persistent accounts or a production database. Learner state is stored only in the current Streamlit session.

## Run Scenario-Based Evaluation

The scenario evaluation checks fixed pedagogical cases such as cold start, sequential progression, remedial trigger, remedial recovery, and cross-course unlocking:

```bash
python evaluate_scenarios.py
```

Outputs are written to `evaluation_outputs/`, including:

- `scenario_summary.csv`
- `scenario_checks.csv`
- `scenario_results.md`

## Run Offline Agent-Based Evaluation

The agent evaluation compares the Full Hybrid recommender against baselines and ablated variants using simulated learner profiles:

```bash
python evaluate_agents.py
```

The default evaluation uses `top_k=3`, `runs_per_agent=10` for stochastic random runs, and a fixed random seed. These can be changed:

```bash
python evaluate_agents.py --top-k 3 --runs-per-agent 10 --seed 42
```

Outputs are written to `evaluation_outputs/`, including:

- `agent_metrics_overall.csv`
- `agent_metrics_by_agent.csv`
- `agent_episode_logs.csv`
- `agent_results.md`

## Generate Report Figures

After running the evaluation scripts, generate the final report figures:

```bash
python generate_final_report_figures.py
```

This creates PDF and PNG versions of:

- `prerequisite_graph`
- `mastery_update_curve`
- `score_breakdown_remedial`
- `evaluation_metrics`
- `agent_trajectories`

The outputs are saved in:

```text
figures/final/
```

For the LaTeX report, the PDF versions are recommended because they remain sharp when scaled.

## Typical Reproducibility Workflow

Run the following commands from the repository root:

```bash
python evaluate_scenarios.py
python evaluate_agents.py
python generate_final_report_figures.py
```

Then compile the LaTeX report if a local LaTeX installation is available:

```bash
pdflatex xiuyuan_final_report.tex
pdflatex xiuyuan_final_report.tex
```

The second LaTeX run updates references and figure numbering.

## Notes

- The dataset is intentionally small and self-constructed for controlled dissertation evaluation.
- The evaluation demonstrates technical correctness and educational plausibility under simulation, not real-world learning gains.
- The recommender is not collaborative filtering and does not use an LLM to generate recommendations.
- The current implementation is designed for transparency, inspection, and prototype evaluation.
