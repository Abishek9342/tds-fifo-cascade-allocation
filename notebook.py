# %% [markdown]
# # TDS FIFO Cascade Allocation
#
# A withholding-tax "Due" (money owed to the government, deducted throughout
# a month) and its "Payment" (a challan actually paid) should line up
# one-to-one — but in practice they don't: payments get split across two
# challans, arrive a month late, or occasionally get posted under the
# **wrong tax section entirely** by mistake.
#
# The right way to reconcile this is a **chronological FIFO queue per
# (segment, section)**, with carry-forward in *both* directions — an old
# shortfall can be satisfied by a later payment, and a later due can claim
# an earlier payment's leftover surplus. This notebook builds that from
# scratch and shows exactly how much better it does than the obvious first
# attempt (match same-month, same-bucket).

# %%
import pandas as pd

due = pd.read_csv("data/tds_due.csv")
pay = pd.read_csv("data/tds_payment.csv")
print(f"Dues:     {len(due)} rows")
print(f"Payments: {len(pay)} rows")
due.head()

# %% [markdown]
# ## Attempt 1 — the naive approach
#
# The obvious first idea: for each due, sum up payments in the *same*
# (segment, section) dated in the *same calendar month*. This is what you'd
# write in five minutes — and it's wrong often enough to matter.

# %%
due_n = due.copy()
pay_n = pay.copy()
due_n["due_date"] = pd.to_datetime(due_n["due_date"])
pay_n["payment_date"] = pd.to_datetime(pay_n["payment_date"])
due_n["window_month"] = due_n["due_date"].dt.strftime("%Y-%m")
pay_n["window_month"] = pay_n["payment_date"].dt.strftime("%Y-%m")

grouped_pay = pay_n.groupby(["segment", "section", "window_month"])["amount_paid"].sum()
due_n["naive_explained"] = [
    min(d["amount_due"], grouped_pay.get((d["segment"], d["section"], d["window_month"]), 0.0))
    for _, d in due_n.iterrows()
]
naive_pct = due_n["naive_explained"].sum() / due_n["amount_due"].sum() * 100
print(f"Naive same-month match explains {naive_pct:.1f}% of total due amount")
print(f"That leaves {100 - naive_pct:.1f}% looking like a discrepancy — most of it isn't one.")

# %% [markdown]
# ## Attempt 2 — chronological FIFO with carry-forward
#
# Process each (segment, section) queue in date order. For every due, keep
# consuming payments — in the order they arrived, oldest first — until it's
# satisfied or payments run out. Crucially: **don't reset the payment
# pointer per due** — a payment only partially consumed by one due carries
# its leftover balance forward to the next.

# %%
def fifo_allocate(due: pd.DataFrame, pay: pd.DataFrame):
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


fifo_due, fifo_pay = fifo_allocate(due, pay)
explained_pct = (fifo_due["amount_due"].sum() - fifo_due["open_balance"].sum()) / fifo_due["amount_due"].sum() * 100
print(f"FIFO explains {explained_pct:.1f}% of total due amount")
print(f"Gap closed vs the naive attempt: {explained_pct - naive_pct:.1f} percentage points")

# %% [markdown]
# ## Checking against ground truth
#
# The generator ran the reference FIFO allocator itself to build the answer
# key, so a correct independent reimplementation should match it exactly —
# not "close enough," exactly, since this is a deterministic algorithm, not
# a fuzzy-match problem.

# %%
truth_open = pd.read_csv("data/ground_truth_open_dues.csv").set_index("due_id")["open_balance"]
truth_unalloc = pd.read_csv("data/ground_truth_unallocated_payments.csv").set_index("payment_id")["unallocated_balance"]
pred_open = fifo_due.set_index("due_id")["open_balance"]
pred_unalloc = fifo_pay.set_index("payment_id")["unallocated_balance"]

print("Max difference vs ground truth (open dues):       ", (pred_open.round(2) - truth_open.round(2)).abs().max())
print("Max difference vs ground truth (unalloc payments):", (pred_unalloc.round(2) - truth_unalloc.round(2)).abs().max())

# %% [markdown]
# ## The residual isn't noise — it's real
#
# What's left unexplained after FIFO isn't algorithm error, it's genuine
# data problems (in this dataset: payments posted under the wrong tax
# section). A good reconciliation tool's job is to correctly narrow the
# "needs a human" pile down to *only* these — not the 17 percentage points
# the naive approach couldn't explain for purely mechanical reasons.

# %%
open_dues = fifo_due[fifo_due["open_balance"] > 0.01].sort_values("open_balance", ascending=False)
print(f"Genuinely open dues: {len(open_dues)}, totaling Rs {open_dues['open_balance'].sum():,.2f}")
open_dues[["due_id", "segment", "section", "due_month", "amount_due", "open_balance"]].head(10)

# %% [markdown]
# ## Takeaways
#
# - A **deterministic sequencing problem** (unlike dataset 1's fuzzy
#   matching) — given the same rule, there's exactly one right answer, so
#   this is really a test of "did you model the process correctly," not
#   "did you guess well."
# - The naive same-month approach isn't *wrong*, it's just missing a model
#   of **carry-forward** — cash flow timing means dues and payments drift
#   out of lockstep constantly, and the fix isn't fuzzier matching, it's a
#   better process model (a queue, not a lookup).
# - The ~3% that even correct FIFO can't explain is the actually interesting
#   part: those are the rows worth a human's time, and the whole point of
#   getting the algorithm right is not burying them under 17% of false
#   alarms.
