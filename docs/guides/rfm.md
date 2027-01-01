# Segment customers (RFM)

RFM describes each customer by three numbers: how recently they bought (**recency**), how often
(**frequency**) and how much they spent (**monetary**).

```python
import custlytics as cl

tx = cl.generate_transactions(n_customers=1_000, backend="polars")
segments = cl.rfm(tx, "customer_id", "date", "amount")
print(segments.drop("r_score", "f_score", "m_score").head(4))
```

```text
┌─────────────┬─────────┬───────────┬──────────┬───────────┬─────────────────────┐
│ customer_id ┆ recency ┆ frequency ┆ monetary ┆ rfm_score ┆ segment             │
╞═════════════╪═════════╪═══════════╪══════════╪═══════════╪═════════════════════╡
│ C00000      ┆ 154.77  ┆ 1         ┆ 241.88   ┆ 211       ┆ hibernating         │
│ C00001      ┆ 299.51  ┆ 1         ┆ 329.68   ┆ 112       ┆ hibernating         │
│ C00002      ┆ 62.91   ┆ 3         ┆ 1389.98  ┆ 434       ┆ potential_loyalists │
│ C00003      ┆ 35.83   ┆ 3         ┆ 791.49   ┆ 433       ┆ potential_loyalists │
└─────────────┴─────────┴───────────┴──────────┴───────────┴─────────────────────┘
```

## How scores work

Each value becomes a score from 1 (worst) to 5 (best), based on the share of customers who do strictly
worse. Customers with equal values always get equal scores. If 60% of your customers bought once, all
of them get a frequency score of 1, so score groups can differ in size.

Use `q` for a different number of levels, and `segments=False` if you only want scores:

```python
terciles = cl.rfm(tx, "customer_id", "date", "amount", q=3, segments=False)
```

## Segments

Segments combine the recency and frequency scores:

| Segment | Recency score | Frequency score | Idea |
| --- | --- | --- | --- |
| `champions` | 5 | 4-5 | Reward them, ask for reviews |
| `loyal_customers` | 3-4 | 4-5 | Keep them close |
| `potential_loyalists` | 4-5 | 2-3 | Encourage the next order |
| `new_customers` | 5 | 1 | Make the second purchase easy |
| `promising` | 4 | 1 | Remind them while they are warm |
| `need_attention` | 3 | 3 | Time-limited offers |
| `about_to_sleep` | 3 | 1-2 | Win back before they leave |
| `at_risk` | 1-2 | 3-4 | Were good customers: reach out personally |
| `cannot_lose_them` | 1-2 | 5 | Were your best customers: act now |
| `hibernating` | 1-2 | 1-2 | Low priority |

The mapping is available as `cl.SEGMENTS`.

```python
from custlytics.plotting import plot_rfm_segments

plot_rfm_segments(segments)
```

![Customers by RFM segment](../img/fig-rfm-segments.png)

## Keep in mind

- RFM describes the past. To predict future purchases, use [lifetime value](clv.md).
- Scores are relative to your current customers. A score of 5 today and last year can mean different
  behaviour.
- The ideas in the table are common practice, not proven effects. To find out whether an offer really
  works for a segment, [test it](uplift.md).
