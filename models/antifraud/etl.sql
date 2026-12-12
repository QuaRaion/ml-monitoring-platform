-- Витрина модели на дату отчёта. {source} берётся из config.yaml,
-- :report_date передаёт DAG. Колонки id, event_time, product_type,
-- sample_part, score, decision, target и признаки из конфига обязательны.
SELECT request_id AS id,
       event_time,
       client_id,
       product_type,
       sample_part,
       score,
       decision,
       is_fraud AS target,
       loan_amount, client_age, monthly_income, applications_24h,
       device_age_days, phone_age_days, ip_risk_score, distance_km,
       channel, employment_type
FROM {source}
WHERE event_time < CAST(:report_date AS date) + 1
