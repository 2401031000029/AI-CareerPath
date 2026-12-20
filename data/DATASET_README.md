# Dataset Documentation — `career_dataset.csv`

> **Notice:** This is a **synthetic educational dataset** generated programmatically for learning, prototyping, and demonstrating the **AI CareerPath** machine learning workflow. It does **not** contain real-world survey data or any real individuals' personal information.

## Overview

- **File:** `data/career_dataset.csv`
- **Rows:** 300 synthetic student profiles (balanced: 50 per career category)
- **Columns:** 17 (1 ID column, 13 integer skill ratings, 2 categorical features, 1 target label)
- **Generation Seed:** `42` (reproducible)

## Target Career Categories (Balanced)

| Career Category | Records |
| --- | ---: |
| Data Scientist | 50 |
| Web Developer | 50 |
| Cybersecurity Analyst | 50 |
| AI/ML Engineer | 50 |
| Cloud Engineer | 50 |
| Software Developer | 50 |

## Column Reference

| Column | Type | Description / Allowed Values |
| --- | --- | --- |
| `student_id` | String | Unique synthetic identifier (`STU001`–`STU300`) |
| `education` | Categorical | `B.Tech IT`, `B.Tech Computer Engineering`, `BCA`, `B.Sc IT`, `B.Tech AI & Data Science`, `B.Sc Computer Science` |
| `python` | Integer (1–5) | Self-rated Python proficiency |
| `java` | Integer (1–5) | Self-rated Java proficiency |
| `html_css` | Integer (1–5) | Self-rated HTML/CSS proficiency |
| `javascript` | Integer (1–5) | Self-rated JavaScript proficiency |
| `sql` | Integer (1–5) | Self-rated SQL & database proficiency |
| `statistics` | Integer (1–5) | Self-rated statistics & probability proficiency |
| `networking` | Integer (1–5) | Self-rated computer networking proficiency |
| `linux` | Integer (1–5) | Self-rated Linux/command-line proficiency |
| `cybersecurity` | Integer (1–5) | Self-rated cybersecurity fundamentals proficiency |
| `cloud_computing` | Integer (1–5) | Self-rated cloud platforms & services proficiency |
| `machine_learning` | Integer (1–5) | Self-rated machine learning proficiency |
| `communication` | Integer (1–5) | Self-rated communication skills |
| `problem_solving` | Integer (1–5) | Self-rated analytical & problem-solving skills |
| `interest` | Categorical | `Data`, `Web Development`, `Cybersecurity`, `Artificial Intelligence`, `Cloud Computing`, `Software Development` |
| `career` | Categorical (Target) | Recommended career role (one of the 6 balanced categories above) |

## Design Notes

- **Skill overlap:** Profiles were sampled from overlapping Gaussian distributions (rounded and clamped to `1–5`), with extra variance added to ~20% of profiles to simulate generalists and borderline candidates.
- **Cross-interests:** Roughly one-third of students have a secondary/adjacent interest rather than the exact stereotypical interest for their target career, preventing the model from relying solely on the `interest` column.
- **Limitations:** Because this data is synthetic, model accuracy on this dataset demonstrates pipeline correctness rather than real-world career prediction validity.
