SELECT tx_id AS id,
       tx_time AS event_time,
       client_id,
       card_type AS product_type,
       sample_part,
       score,
       decision,
       is_fraud AS target,
       amount, hour, tx_count_1h, merchant_category, is_foreign
FROM {source}
WHERE tx_time < CAST(:report_date AS date) + 1
