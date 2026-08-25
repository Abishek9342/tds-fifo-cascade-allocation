"""Synthetic generator for the TDS FIFO Cascade Allocation dataset.

Models a recurring problem in any withholding-tax system: a company deducts
tax throughout each month (a "Due"), then pays it to the government in one
or more challans (a "Payment"). Because of cash-flow timing, dues and
payments never line up cleanly 1:1 — payments get split, delayed by a
month, or occasionally posted under the WRONG tax section entirely (a
genuine data-entry mistake that no algorithm should silently paper over).

The correct allocation is: FIFO per (segment, section) queue, chronological,
with carry-forward in BOTH directions — an old shortfall can be satisfied by
a later payment, and a later due can claim an earlier payment's leftover
surplus. This generator builds the queues, injects realistic timing noise,
then runs the reference FIFO allocator itself to produce ground truth — so
the "answer key" is guaranteed self-consistent with the data, not hand-typed.

Deterministic: same --seed always produces the same files.
"""
import argparse
import os

import numpy as np
import pandas as pd

SECTIONS = ["194C", "194J", "194Q", "194H", "192", "195"]
SEGMENTS = [f"SEG-{c}" for c in ["NORTH", "SOUTH", "EAST", "WEST", "CENTRAL", "ONLINE"]]


def fifo_allocate(dues: list[dict], payments: list[dict]) -> tuple[list[dict], dict, dict]:
    """Reference allocator — chronological FIFO, carry-forward both ways."""
    dues = sorted(dues, key=lambda d: d["due_date"])
    payments = sorted(payments, key=lambda p: p["payment_date"])
    due_remaining = {d["due_id"]: d["amount_due"] for d in dues}
    pay_remaining = {p["payment_id"]: p["amount_paid"] for p in payments}
    allocations = []
    pi = 0
    for d in dues:
        need = due_remaining[d["due_id"]]
        while need > 0.01 and pi < len(payments):
            p = payments[pi]
            avail = pay_remaining[p["payment_id"]]
            if avail <= 0.01:
                pi += 1
                continue
            take = round(min(need, avail), 2)
            allocations.append({"due_id": d["due_id"], "payment_id": p["payment_id"], "amount_allocated": take})
            need = round(need - take, 2)
            pay_remaining[p["payment_id"]] = round(pay_remaining[p["payment_id"]] - take, 2)
            if pay_remaining[p["payment_id"]] <= 0.01:
                pi += 1
        due_remaining[d["due_id"]] = round(need, 2)
    return allocations, due_remaining, pay_remaining


def generate(n_months: int, seed: int, out_dir: str) -> None:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2025-04-01")

    due_rows, pay_rows = [], []
    due_id_ctr = pay_id_ctr = 1
    queues: dict[tuple[str, str], dict[str, list[dict]]] = {}

    for segment in SEGMENTS:
        for section in SECTIONS:
            queues[(segment, section)] = {"dues": [], "payments": []}

    for m in range(n_months):
        month_start = base + pd.DateOffset(months=m)
        due_month = month_start.strftime("%Y-%m")
        for segment in SEGMENTS:
            for section in SECTIONS:
                if rng.random() < 0.08:
                    continue  # not every segment has activity in every section every month
                amount = round(float(rng.uniform(5000, 300000)), 2)
                due_date = (month_start + pd.DateOffset(months=1)).replace(day=7)
                due_id = f"D{due_id_ctr:05d}"
                due_id_ctr += 1
                due_rows.append({"due_id": due_id, "segment": segment, "section": section,
                                  "due_month": due_month, "due_date": due_date.date().isoformat(), "amount_due": amount})
                queues[(segment, section)]["dues"].append({"due_id": due_id, "due_date": due_date.date().isoformat(), "amount_due": amount})

                behavior = rng.choice(
                    ["on_time", "late_1mo", "split_2", "misposted"],
                    p=[0.68, 0.15, 0.12, 0.05],
                )
                pay_section = section
                if behavior == "misposted":
                    pay_section = rng.choice([s for s in SECTIONS if s != section])

                if behavior == "split_2":
                    parts = [round(amount * 0.6, 2), round(amount * 0.4, 2)]
                    dates = [due_date, due_date + pd.Timedelta(days=int(rng.integers(3, 15)))]
                else:
                    parts = [amount]
                    delay = 35 if behavior == "late_1mo" else int(rng.integers(0, 5))
                    dates = [due_date + pd.Timedelta(days=delay)]

                for amt, pdate in zip(parts, dates):
                    pay_id = f"P{pay_id_ctr:05d}"
                    pay_id_ctr += 1
                    pay_rows.append({"payment_id": pay_id, "segment": segment, "section": pay_section,
                                      "payment_date": pdate.date().isoformat(), "amount_paid": amt,
                                      "challan_number": f"CHLN{pay_id_ctr:07d}"})
                    queues[(segment, pay_section)]["payments"].append({"payment_id": pay_id, "payment_date": pdate.date().isoformat(), "amount_paid": amt})

    all_allocations, all_due_remaining, all_pay_remaining = [], {}, {}
    for key, q in queues.items():
        if not q["dues"] and not q["payments"]:
            continue
        allocs, due_rem, pay_rem = fifo_allocate(q["dues"], q["payments"])
        all_allocations.extend(allocs)
        all_due_remaining.update(due_rem)
        all_pay_remaining.update(pay_rem)

    due_df = pd.DataFrame(due_rows)
    pay_df = pd.DataFrame(pay_rows)
    alloc_df = pd.DataFrame(all_allocations)
    due_df["open_balance"] = due_df["due_id"].map(all_due_remaining).round(2)
    pay_df["unallocated_balance"] = pay_df["payment_id"].map(all_pay_remaining).round(2)

    os.makedirs(out_dir, exist_ok=True)
    due_df.drop(columns=["open_balance"]).to_csv(os.path.join(out_dir, "tds_due.csv"), index=False)
    pay_df.drop(columns=["unallocated_balance"]).to_csv(os.path.join(out_dir, "tds_payment.csv"), index=False)
    alloc_df.to_csv(os.path.join(out_dir, "ground_truth_allocation.csv"), index=False)
    due_df[["due_id", "open_balance"]].to_csv(os.path.join(out_dir, "ground_truth_open_dues.csv"), index=False)
    pay_df[["payment_id", "unallocated_balance"]].to_csv(os.path.join(out_dir, "ground_truth_unallocated_payments.csv"), index=False)

    print(f"Dues:        {len(due_df)} rows across {len(SEGMENTS)} segments x {len(SECTIONS)} sections")
    print(f"Payments:    {len(pay_df)} rows")
    print(f"Allocations: {len(alloc_df)} rows (ground truth)")
    n_open = (due_df["open_balance"].round(2) > 0.01).sum()
    n_unalloc = (pay_df["unallocated_balance"].round(2) > 0.01).sum()
    print(f"Genuinely open dues (real exceptions, e.g. misposting): {n_open}")
    print(f"Genuinely unallocated payments:                          {n_unalloc}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=os.path.join(os.path.dirname(__file__), "data"))
    args = ap.parse_args()
    generate(args.months, args.seed, args.out)
