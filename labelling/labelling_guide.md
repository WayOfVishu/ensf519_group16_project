# Labelling guide

*Draft owner: Teresa · Keep it to one page · Used for the hand-labelled set (notebook 04) and the RQ2 hand check (notebook 05)*

> **Status:** the class definitions and hard-case rules below (`_TODO_`) were never finished. The hand-labelled set (Dec 4–5) and the RQ2 hand check were labelled with only the task description and sheet rules on this page, so each of us applied our own judgement of the four levels. This is the most likely reason for the moderate agreement (κ = 0.41 on the hand-labelled set, 0.28 between the two hand-check judges), and the report says so.

## The task

Read the description (title removed, level words shown as `[LEVEL]`) and choose the level that the **requirements** describe, not the level you think the employer meant to post. Label blind: don't look the posting up, and don't discuss it until both labels are in.

## The four classes

| Class | Typical signals in the requirements |
| --- | --- |
| Internship/Entry | _TODO_ |
| Associate | _TODO_ |
| Mid-Senior | _TODO_ |
| Director+ | _TODO_ |

## Hard cases (agree on these before anyone labels)

- **Associate vs Mid-Senior** (the boundary most likely to split us): _TODO_
- **Years of experience:** does "3+ years" alone decide the class, or only with other signals? _TODO_
- **"Preferred" vs "required":** do preferred qualifications count? _TODO_
- **Managing people vs leading projects:** _TODO_
- **Postings with almost no requirements:** _TODO_

## Labelling sheet

One row per posting: `posting_id`, `text`, `label`, `notes`.

- `label` must be one of the four class names exactly: `Internship/Entry`, `Associate`, `Mid-Senior`, `Director+`.
- Use `notes` for a short quote of the deciding phrase when a posting is hard.

## RQ2 hand check

One row per posting: `check_id`, `job_id`, `posted_label`, `text`, `judgement`, `better_label`, `notes`.

- `judgement`: `mislabelled` if the requirements clearly fit a different class than `posted_label`, otherwise `ok`.
- `better_label`: the class that fits, if mislabelled.
- `notes`: a short quote of the deciding phrase (three of these become the report's quoted examples).

You won't see whether the model flagged a posting: 20 of the 70 rows are unflagged controls.
