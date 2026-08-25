"""Two allocators for the TDS FIFO Cascade dataset, compared against ground
truth:

  naive_same_month_allocate() — the obvious first attempt: assume each due
    is paid by payments dated in the same or immediately-following month,
    same (segment, section). Fails on late payments and misposted section.

  fifo_allocate() — chronological FIFO per (segment, section) queue, with
    carry-forward in both directions. Reimplemented independently here (not
    imported from generate_data.py) so this is a genuine from-scratch
    solve, not a re-run of the answer key.

Run: python solve.py
"""
import os

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def load():
    due = pd.read_csv(os.path.join(DATA_DIR, "tds_due.csv"))
    pay = pd.read_csv(os.path.join(DATA_DIR, "tds_payment.csv"))
    return due, pay


def naive_same_month_allocate(due: pd.DataFrame, pay: pd.DataFrame) -> pd.DataFrame:
    """First-attempt heuristic: for each due, sum up payments in the SAME
    (segment, section) whose payment_date falls in the due's own due_month
    calendar month. No cross-month borrowing, no cross-section awareness."""
    due = due.copy()
    pay = pay.copy()
    due["due_date"] = pd.to_datetime(due["due_date"])
    pay["payment_date"] = pd.to_datetime(pay["payment_date"])
    due["window_month"] = due["due_date"].dt.strftime("%Y-%m")
    pay["window_month"] = pay["payment_date"].dt.strftime("%Y-%m")

    grouped_pay = pay.groupby(["segment", "section", "window_month"])["amount_paid"].sum()
    explained = []
    for _, d in due.iterrows():
        key = (d["segment"], d["section"], d["window_month"])
        avail = grouped_pay.get(key, 0.0)
        explained.append(min(d["amount_due"], avail))
    due["naive_explained"] = explained
    return due


def fifo_allocate(due: pd.DataFrame, pay: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    due = due.copy()
    pay = pay.copy()
    due["open_balance"] = due["amount_due"]
    pay["unallocated_balance"] = pay["amount_paid"]

    for (segment, section), due_group in due.groupby(["segment", "section"]):
        pay_group = pay[(pay["segment"] == segment) & (pay["section"] == section)].sort_values("payment_date")
        due_sorted = due_group.sort_values("due_date")
        pay_ids = pay_group["payment_id"].tolist()
        pay_bal = {pid: pay.loc[pay["payment_id"] == pid, "amount_paid"].iloc[0] for pid in pay_ids}
        pi = 0
        for _, d in due_sorted.iterrows():
            need = d["amount_due"]
            while need > 0.01 and pi < len(pay_ids):
                pid = pay_ids[pi]
                avail = pay_bal[pid]
                if avail <= 0.01:
                    pi += 1
                    continue
                take = min(need, avail)
                need -= take
                pay_bal[pid] -= take
                if pay_bal[pid] <= 0.01:
                    pi += 1
            due.loc[due["due_id"] == d["due_id"], "open_balance"] = round(need, 2)
        for pid, bal in pay_bal.items():
            pay.loc[pay["payment_id"] == pid, "unallocated_balance"] = round(bal, 2)

    return due, pay


def evaluate():
    due, pay = load()

    naive = naive_same_month_allocate(due, pay)
    naive_pct = naive["naive_explained"].sum() / naive["amount_due"].sum() * 100
    print(f"Naive same-month heuristic explains {naive_pct:.1f}% of total due amount")

    fifo_due, fifo_pay = fifo_allocate(due, pay)
    truth_open = pd.read_csv(os.path.join(DATA_DIR, "ground_truth_open_dues.csv")).set_index("due_id")["open_balance"]
    truth_unalloc = pd.read_csv(os.path.join(DATA_DIR, "ground_truth_unallocated_payments.csv")).set_index("payment_id")["unallocated_balance"]

    pred_open = fifo_due.set_index("due_id")["open_balance"]
    pred_unalloc = fifo_pay.set_index("payment_id")["unallocated_balance"]

    open_match = (pred_open.round(2) - truth_open.round(2)).abs().max()
    unalloc_match = (pred_unalloc.round(2) - truth_unalloc.round(2)).abs().max()
    print(f"\nFIFO reconstruction vs ground truth:")
    print(f"  Max difference in open-due balances:        {open_match:.4f}")
    print(f"  Max difference in unallocated-payment balances: {unalloc_match:.4f}")
    print(f"  Total genuinely open (needs review): Rs {pred_open[pred_open > 0.01].sum():,.2f} across {(pred_open > 0.01).sum()} dues")

    explained_fifo_pct = (fifo_due["amount_due"].sum() - fifo_due["open_balance"].sum()) / fifo_due["amount_due"].sum() * 100
    print(f"\nFIFO explains {explained_fifo_pct:.1f}% of total due amount (vs naive's {naive_pct:.1f}%)")
    print(f"Gap closed by proper FIFO carry-forward: {explained_fifo_pct - naive_pct:.1f} percentage points")


if __name__ == "__main__":
    evaluate()
