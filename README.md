# TDS FIFO Cascade Allocation

A synthetic dataset for practicing **temporal/cascading allocation matching** —
the "waterfall" problem that shows up anywhere money owed and money paid drift
out of lockstep: withholding-tax dues vs challans, invoices vs installment
payments, subscription dues vs partial billing.

## The story

Each (segment, tax-section) pair owes a monthly "Due." Payments against that due
arrive as one or more challans — but not always on time, not always whole, and
occasionally posted under the **wrong section entirely** (a real, permanent data
error, not a timing artifact). The correct reconciliation is a chronological FIFO
queue per (segment, section): the oldest unpaid due gets first claim on payments
as they arrive, and a payment only partially used by one due carries its leftover
balance forward to the next due in line.

## Files

| File | Description |
|---|---|
| `tds_due.csv` | ~600 monthly due obligations (`due_id`, `segment`, `section`, `due_month`, `due_date`, `amount_due`) |
| `tds_payment.csv` | ~670 payment challans (`payment_id`, `segment`, `section`, `payment_date`, `amount_paid`, `challan_number`) |
| `ground_truth_allocation.csv` | The reference FIFO solution: every `(due_id, payment_id, amount_allocated)` triple |
| `ground_truth_open_dues.csv` | Per-due leftover unpaid balance after correct allocation (0 for fully paid) |
| `ground_truth_unallocated_payments.csv` | Per-payment leftover unused balance |

Ground truth was produced by **running the reference FIFO algorithm during
generation**, not hand-labeled — so it's guaranteed internally consistent, and
money is conserved exactly: `sum(amount_due) == sum(amount_allocated) +
sum(open_balance)` to the cent.

## The challenge

This is a deterministic sequencing problem, not a fuzzy-matching one — given the
right process model there's exactly one correct answer. The interesting part is
that the *obvious* first attempt (match same segment+section+calendar-month) gets
it wrong for a meaningful chunk of the data, not because matching is hard, but
because it has no model of **carry-forward**. `notebook.ipynb` builds both:

1. A naive same-month heuristic — explains ~83% of total due amount.
2. A correct chronological FIFO allocator, reimplemented from scratch — explains
   ~97%, and matches the ground truth exactly (0.0000 max deviation).

The remaining ~3% is the actually valuable signal: real exceptions (in this
dataset, cross-section misposting) that a correct algorithm correctly refuses to
explain away, rather than the naive approach's false-alarm-laden 17%.

## Regenerating / scaling up

```
python generate_data.py --months 24 --seed 7
```

`--months` controls how many months of activity to simulate (more months = more
opportunities for multi-month carry-forward chains); behavior probabilities
(on-time / late / split / misposted) are named constants in `generate_data.py`.

## Why this shape of dataset

Most "matching" datasets are single-round: match A to B once, done. This one is
about **state carried across a sequence** — the same shape as bin-packing,
waterfall billing, or FIFO inventory costing. It's a good complement to a
fuzzy-matching dataset (like this series' companion, Fuzzy Invoice Reconciliation)
because the skill being tested is different: not "how do I compare two noisy
strings," but "did I correctly model how state flows through a process."
