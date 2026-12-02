# Usability test — Retail Intelligence dashboard

Run with 5–10 classmates. One person at a time, about 10 minutes each. Do not help unless they are stuck for more than a minute; note where they got stuck.

## Before you start

- Open the dashboard link (or `streamlit run app.py`) with all filters cleared.
- Say: "This is a sales dashboard for an online gift retailer. I am testing the dashboard, not you. Please think aloud."

## Tasks

Record for each task: completed (yes / with help / no), time in seconds, and the answer given.

| # | Task | Correct answer (all filters cleared unless stated) | Page |
|---|------|------|------|
| 1 | Which month had the highest revenue? | November 2011 | Overview |
| 2 | Which country outside the UK brings the most revenue? | Ireland | Overview (map, or turn on "Exclude the United Kingdom") |
| 3 | What is the best-selling product by revenue? | Regency Cakestand 3 Tier | Products & rules |
| 4 | If a basket contains the Pink Regency Teacup and Saucer, what is it most likely to contain as well? | Green Regency Teacup and Saucer | Products & rules (search "TEACUP") |
| 5 | Which customer segment brings the largest share of revenue, and roughly what share? | Champions, about 74% | Customers |
| 6 | Show revenue by product group and weekday. Which weekday is strongest for Kitchen & Dining? | read from their heatmap | OLAP explorer |
| 7 | For the teacup rule, does a 20% discount pay off if 20% of extra baskets add the second product? | No | What-if simulation |

## Rating form (1 = strongly disagree, 5 = strongly agree)

| Statement | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| I could find the information I was asked for. | | | | | |
| The charts were easy to read. | | | | | |
| The filters did what I expected. | | | | | |
| The colours helped me tell things apart. | | | | | |
| The dashboard did not show too much at once. | | | | | |
| I would be confident using this without help. | | | | | |

Open questions: What was the most confusing part? What would you change first?

## Results sheet

| Participant | T1 | T2 | T3 | T4 | T5 | T6 | T7 | Total time (s) | Mean rating | Main comment |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | | | | | | | | | | |
| P2 | | | | | | | | | | |
| P3 | | | | | | | | | | |
| P4 | | | | | | | | | | |
| P5 | | | | | | | | | | |

## What to report

- **Task success rate** per task (% completed without help).
- **Mean time** per task.
- **Mean rating** per statement.
- The two or three most frequent problems, and what you changed in the dashboard because of them.
