# Link discovery evaluation

Datasets: 14 · true links in scope: 26 · candidates: 46 from the sampled engine, 0 more from the full-column scan

True links the sampled engine never proposed: 0 · never proposed by engine + scan: 0

| Method | Suggested | True links found | False links | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Old: sampled engine, suggest every candidate | 46 | 26 | 20 | 56.5% | 100.0% | 0.722 |
| New: engine + full scan + semantic scorer | 26 | 26 | 0 | 100.0% | 100.0% | 1.000 |

False links removed by the scorer: 20 · false links kept: 0 · true links lost: 0

## Examples of removed coincidences

- category_marketing_campaigns.product_category_name ↔ product_category_name_translation.product_category_name_english: similar names but most values differ
- olist_order_items_dataset.order_item_id ↔ olist_order_payments_dataset.payment_installments: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.order_item_id ↔ olist_order_payments_dataset.payment_sequential: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.freight_value ↔ olist_order_payments_dataset.payment_value: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.order_item_id ↔ olist_order_reviews_dataset.review_score: only a few distinct values (≤12) and different names: likely chance
- olist_order_items_dataset.price ↔ olist_products_dataset.product_name_lenght: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.price ↔ olist_products_dataset.product_length_cm: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.price ↔ olist_products_dataset.product_width_cm: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.price ↔ olist_products_dataset.product_height_cm: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.price ↔ olist_products_dataset.product_photos_qty: amounts/sizes are measurements, not join keys
- olist_order_items_dataset.freight_value ↔ olist_products_dataset.product_photos_qty: amounts/sizes are measurements, not join keys
- olist_order_payments_dataset.payment_installments ↔ olist_order_reviews_dataset.review_score: amounts/sizes are measurements, not join keys
