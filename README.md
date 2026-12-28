# Мониторинг дрифта ML-моделей

Сервис по расписанию считает качество и стабильность моделей бинарной
классификации и показывает, какой из них нужно внимание. Пример — антифрод,
все данные синтетические.

![Список моделей](docs/images/model3-overview.png)

- **Качество:** Precision, Recall, ROC AUC, Average Precision, ожидаемое против факта.
- **Стабильность:** PSI, Hit Rate, WoE, IV и ROC AUC prod vs ref.
- **Статусы:** норма, внимание или критично. Пороги у каждой модели свои.
- **Разрезы:** по продуктам, признакам и месяцам.
- **Подключение модели:** папка с конфигом и SQL, код сервиса не меняется.

## Как устроено

```
PostgreSQL: заявки, скор, метки  (вместо прода — симулятор)
        ▼
Airflow: build_mart → check_quality → compute_metrics → evaluate_status
        ▼
PostgreSQL: метрики и статусы ─► Streamlit
```

Для каждой папки `models/<имя>/` создаётся свой DAG. Сервис только читает готовые
скоры и сам ничего не скорит.

## Запуск

Нужен Docker с памятью от 4 ГБ.

```bash
docker compose build
docker compose up -d postgres
docker compose run --rm simulator     # данные и обучение демонстрационных моделей
docker compose up -d                  # Airflow и интерфейс
```

| Сервис | Адрес | Доступ |
|---|---|---|
| Интерфейс | http://localhost:8501 | без пароля |
| Airflow | http://localhost:8080 | admin / admin |
| PostgreSQL | localhost:5433 | monitoring / monitoring |

Отчёты появятся через пару минут: DAG'и запускаются сами. Пароли годятся только
для локального стенда.

Задача `evaluate_status` **краснеет намеренно**, если у модели есть критичное
отклонение. Расчёт к этому моменту уже сохранён.

## Команды

```bash
docker compose run --rm streamlit python -m monitoring validate model1         # проверить конфиг и SQL
docker compose run --rm streamlit python -m monitoring run model1 2026-12-27   # посчитать на дату
docker compose run --rm streamlit python -m pytest -p no:cacheprovider tests   # тесты
```

Тестам интерфейса нужны посчитанные отчёты всех моделей.

## Документация

- [Как подключить модель](docs/adding-a-model.md)
- [Метрики, интервалы и статусы](docs/metrics.md)
- [Сценарий демонстрации](docs/demo.md)

## Структура

```
models/       конфиги, SQL витрин и собственные графики моделей
monitoring/   расчёт метрик, статусы, графики, CLI
dags/         генерация DAG из конфигов
app/          интерфейс Streamlit
simulator/    синтетические данные и обучение моделей
tests/        тесты
```

## Ограничения

- Нет авторизации, уведомлений и переобучения моделей.
- Витрина читается в память целиком, для больших объёмов расчёт нужно переносить в SQL.
- Нет миграций: при изменении колонок `results.*` схему нужно удалить и пересчитать.
