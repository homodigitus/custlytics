# Share of wallet

Two customers bought ten times each. One bought everything from you, the other does most of their
shopping at a competitor. The second has more room to grow, but your data show the same number for both.

`WalletModel` estimates the difference from purchase counts plus what you know about the customers, after
[Glady and Croux (2009)](https://doi.org/10.1177/1094670508328983):

```python
import custlytics as cl
from custlytics.wallet import WalletModel

customers = cl.generate_wallets(backend="polars")

model = WalletModel(average_share=0.4)
model.fit(
    customers,
    "transactions",
    size_covariates=["income"],  # how much do they buy in total?
    share_covariates=["tenure"],  # how loyal are they?
)
result = model.predict(customers)
print(
    result.select(
        "transactions", "wallet_size", "wallet_share", "wallet_potential"
    ).head(4)
)
```

```text
┌──────────────┬─────────────┬──────────────┬──────────────────┐
│ transactions ┆ wallet_size ┆ wallet_share ┆ wallet_potential │
╞══════════════╪═════════════╪══════════════╪══════════════════╡
│ 4            ┆ 14.51       ┆ 0.28         ┆ 10.51            │
│ 15           ┆ 25.40       ┆ 0.56         ┆ 10.40            │
│ 1            ┆ 4.42        ┆ 0.34         ┆ 3.42             │
│ 3            ┆ 13.29       ┆ 0.18         ┆ 10.29            │
└──────────────┴─────────────┴──────────────┴──────────────────┘
```

`wallet_potential` is the expected number of purchases made elsewhere.

!!! warning "Rank customers, do not forecast amounts"

    Purchases elsewhere are never observed. The result depends on assumptions that only you can supply.

## What you have to supply

**The average share.** Of everything your customers buy in the category, how much do they buy from you?
Purchase data barely reveal this. In a simulation, entering half the true value almost tripled the
predicted purchases elsewhere, but the top 10% of customers stayed 79% the same. Too high a value hurts
the ranking more. Your market share is a lower bound. With `average_share="estimate"` the model infers
the value and warns with the plausible range.

**An outside signal of wallet size**, such as income, household size or company size. Past purchases alone
mix size and loyalty.

**What unexplained differences mean.** If a customer buys more than similar customers, is their wallet
larger (`unexplained="size"`, the default) or do they prefer you (`"share"`)? The data cannot tell, and it
can reverse the ranking. Customers who rank high either way are the safest targets:

```python
import polars as pl

top = {}
for meaning in ("size", "share"):
    m = WalletModel(average_share=0.4, unexplained=meaning)
    m.fit(customers, "transactions", ["income"], ["tenure"])
    ranked = m.predict(customers).sort("wallet_potential", descending=True)
    top[meaning] = set(ranked["customer_id"].head(1_000))
print(len(top["size"] & top["share"]), "of 1,000 customers are on both lists")
```

```text
362 of 1,000 customers are on both lists
```

## Does it help?

We hid part of the real orders in two public datasets and tried to rank customers by what was hidden. The
outside signal was simulated. Numbers are rank correlations with the hidden purchases:

| Data | WalletModel | Ranking by current purchases |
| --- | --- | --- |
| UCI Online Retail, with an outside signal | 0.54 | 0.36 |
| CDNOW, with an outside signal | 0.47 | 0.47 |

With past purchases only there was no reliable gain. If you have no outside signal, rank by current
purchases instead.

`model.goodness_of_fit(customers)` tests whether purchase counts look like the model. It cannot confirm the
split into size and share. For that, survey a few hundred customers and compare.
