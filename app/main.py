"""Временная страница для первой контрольной точки: сводка по сырым данным."""
import pandas as pd
import plotly.express as px
import streamlit as st

from monitoring.db import get_engine

st.set_page_config(page_title="Мониторинг моделей", layout="wide")
st.title("Мониторинг моделей")
st.caption("Пока только сводка по сырым данным. Метрики появятся на следующих этапах.")

QUERY = """
SELECT date_trunc('month', event_time) AS month, product_type,
       count(*) AS calls, avg(is_fraud) AS fraud_rate
FROM raw.antifraud_applications
GROUP BY 1, 2 ORDER BY 1, 2
"""

try:
    data = pd.read_sql(QUERY, get_engine())
except Exception as error:
    st.warning("Данных нет. Запустите: docker compose run --rm simulator")
    st.caption(str(error).splitlines()[0])
    st.stop()

st.plotly_chart(px.line(data, x="month", y="calls", color="product_type", title="Заявки по месяцам"))
st.plotly_chart(px.line(data, x="month", y="fraud_rate", color="product_type", title="Доля фрода по месяцам"))
