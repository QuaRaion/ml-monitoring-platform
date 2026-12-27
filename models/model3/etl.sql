-- target — что было известно на дату отчёта: фрод, подтверждённый позже, ещё не виден.
-- Поэтому в несозревших месяцах Bad Rate ниже настоящего.
SELECT application_id AS id,
       created_at AS event_time,
       client_id,
       product AS product_type,
       sample_part,
       score,
       decision,
       CASE WHEN fraud_confirmed_at < CAST(:report_date AS date) + 1 THEN 1 ELSE 0 END AS target,
       amount, client_age, device_age_days, sim_age_days, requests_7d,
       shop_category, delivery_type
FROM {source}
WHERE created_at < CAST(:report_date AS date) + 1
