# Forecast Lab

[![Forecast Lab CI](https://github.com/DimBaVa/forecast-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DimBaVa/forecast-lab/actions/workflows/ci.yml)
[![Python 3.12.11](https://img.shields.io/badge/Python%203.12.11-3776AB?style=flat&logo=python&logoColor=white)](.python-version)
[![FastAPI](https://img.shields.io/badge/FastAPI-007C70?style=flat&logo=fastapi&logoColor=white)](#api)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-B45000?style=flat&logo=scikitlearn&logoColor=white)](forecast_lab/models.py)
[![MLflow](https://img.shields.io/badge/MLflow-2264AE?style=flat&logo=mlflow&logoColor=white)](#mlflow)
[![Airflow](https://img.shields.io/badge/Airflow-017C82?style=flat&logo=apacheairflow&logoColor=white)](#airflow)
[![Docker](https://img.shields.io/badge/Docker-1769BD?style=flat&logo=docker&logoColor=white)](#docker-и-откат)

Сервис сравнивает прогнозы месячной инфляции на три месяца вперед.
Аналитик выбирает ряд, модели и длину истории. Для каждого квартала
сервис показывает прогноз, факт, MAE, RMSE и время расчета.

[Паспорт проекта](project_passport.md) · [Методика оценки](eval/README.md) · [Данные ИПЦ](data/README.md)

## Quick Start

Для macOS и Linux нужны Git, Make и [uv](https://docs.astral.sh/uv/).
Команда `make install` создает окружение с Python 3.12.11 и устанавливает
зависимости. Для первого прогноза достаточно CPU.

```bash
git clone https://github.com/DimBaVa/forecast-lab.git
cd forecast-lab
make install
make run
```

Откройте [Forecast Lab](http://127.0.0.1:8897/), оставьте учебный ряд и нажмите
«Запустить сравнение». В таблице появятся результаты Ridge и сезонного прогноза.
Если порт занят, выполните `make run PORT=8080` и откройте [порт 8080](http://127.0.0.1:8080/).

Остановите сервер сочетанием Ctrl+C или откройте второй терминал в каталоге проекта.
Команда `make check` запускает тесты и проверяет порог MAE. Список команд доступен
через `make help`. Для запуска без Make см. [подробную инструкцию](#запуск).

## Архитектура

Вариант В. Основная модель сервиса работает на CPU и использует Ridge из scikit-learn.
Интерфейс и CLI вызывают один модуль оценки `forecast_lab/benchmark.py`.
Он проверяет данные, формирует окна и сравнивает модели из `models.py`.
FastAPI обслуживает интерфейс и запросы к моделям. Airflow запускает этапы
из `pipeline.py`, а `track.py` сохраняет эксперименты и регистрирует Ridge в MLflow.
Для запуска сервиса достаточно готового экспорта из `artifacts/`.

## Запуск

Нужны Python 3.12.11, uv и CPU. Команды для macOS и Linux выполняются из корня проекта.

Для базового окружения ориентируйтесь на 2 ГиБ свободной памяти и 2 ГиБ на диске.
Сам сервис проверен в контейнере с 1 ГиБ памяти и одним CPU. Для Chronos 3 Large
рекомендуется запас от 8 ГиБ свободной памяти и 10 ГиБ на диске под окружение
и веса. Это ориентиры для планирования, точный минимум зависит от платформы.

```bash
uv venv --python 3.12.11
source .venv/bin/activate
uv pip install -r requirements/test.txt
python -m uvicorn forecast_lab.api:app --host 127.0.0.1 --port 8897 --no-access-log
```

[Интерфейс](http://127.0.0.1:8897/) · [Документация API](http://127.0.0.1:8897/docs)

При открытии виден сохраненный результат. Для нового расчета выберите
учебный ряд, ИПЦ России или свой CSV и нажмите «Запустить сравнение».
Ridge и сезонная модель работают без загрузки весов. В новом терминале
выполните `source .venv/bin/activate` перед остальными командами.

## Данные и модели

CSV в UTF-8 содержит два столбца. Даты идут с первого числа каждого месяца
по порядку, без повторов и пропусков. Пример начала файла:

```csv
timestamp,target
2018-01-01,0.59
2018-02-01,0.31
```

Минимальная длина ряда равна сумме длины истории и числа прогнозируемых
точек. Для 12 окон по три месяца и истории в 60 месяцев нужно 96 строк.
Для длинных рядов используются последние окна. Максимальный размер файла
в интерфейсе 500 КБ. Скачиваемый отчет содержит факты и прогнозы.

```bash
python -m forecast_lab --models ridge --gate ridge
python -m forecast_lab --cpi --models ridge --output local/cpi.json
python -m forecast_lab --csv eval/demo.csv --context 60 --horizon 3 --windows 12 --period 12 --models ridge
```

### Chronos

```bash
uv pip install -r requirements/chronos.txt
python -m forecast_lab --models ridge bolt chronos2 chronos3 --download --output local/demo.json
python -m forecast_lab --cpi --models chronos2 chronos3 --features fx_usd_20d m2_yoy_pct brent_mom fao_mom real_retail_yoy --output local/cpi-multi.json
```

Флаг `--download` разрешает загрузку с Hugging Face. Без него используются
локальные веса. Bolt Tiny занимает около 35 МБ, Chronos 2 около 478 МБ,
Chronos 3 Large около 3 ГБ на диске. Модели загружаются по очереди.
Прогнозом служит медиана. Каждое окно обрабатывается отдельно.
Для Chronos 3 Mini выполните `python -m forecast_lab --models mini --download`.
После загрузки обновите страницу. При выборе ИПЦ панель исторических признаков
появляется для Chronos 2, Chronos 3 Large и Mini. Ridge и сезонная модель
используют только историю целевого ряда.

Для другой совместимой модели Chronos с config.json и model.safetensors
задайте ID и ревизию до запуска сервера или CLI:

```bash
export FORECAST_HF_ID=amazon/chronos-bolt-tiny
export FORECAST_HF_REVISION=a0e552de83495b5c28c14c71c374f3e33280b340
python -m forecast_lab --models hf --download
```

## Пользовательские данные

Используйте открытые или обезличенные ряды. Сервер обрабатывает загруженный CSV
в памяти. В технический журнал попадают идентификатор запроса, маршрут, статус,
версия и время выполнения. Для прогноза по истории также сохраняются длина ряда
и горизонт. Содержимое CSV, значения истории и токен в этот журнал не записываются.
Скачанный JSON содержит фактические значения и прогнозы. Проверьте его перед передачей.
В режиме remote история передается настроенному серверу. В интерфейсе отправка
требует подтверждения, в CLI ее включает явный выбор модели remote.

## API

```bash
curl -s http://127.0.0.1:8897/health
curl -s http://127.0.0.1:8897/version
curl -s http://127.0.0.1:8897/predict -H 'Content-Type: application/json' -d '{"history":[1,2,3,4,5,6,7,8,9,10,11,12,2,3,4,5,6,7,8,9,10,11,12,13],"horizon":3}'
curl -s http://127.0.0.1:8897/predict/release -H 'Content-Type: application/json' -d '{"horizon":3}'
```

| Маршрут | Назначение |
|---|---|
| GET /health, GET /version | Состояние, сборка, доступные модели и версия выпуска |
| POST /compare | Сравнение на исторических окнах |
| POST /predict | От 24 до 2048 значений и горизонт от 1 до 64. По умолчанию Ridge обучается на истории запроса |
| POST /predict/release | Прогноз на первые 1, 2 или 3 месяца 2026 года по фиксированным весам из Registry. История заканчивается декабрем 2025 года |

Настройки читаются из окружения процесса. Список приведен в [.env.example](.env.example).
Для проверки HTTP-адаптера запустите стандартный сервер и в другом терминале выполните:

```bash
export FORECAST_API_URL=http://127.0.0.1:8897/predict
export FORECAST_API_VERSION=ridge-trend-season-v1-alpha1
python -m forecast_lab --models ridge remote
```

Внешний сервер должен принимать history и horizon и возвращать forecast
и version. Вне localhost нужен HTTPS. Токен передается через FORECAST_API_TOKEN,
таймаут составляет 30 секунд. В режиме remote история каждого окна уходит
по указанному адресу. Для интерфейса нужен отдельный сервер прогнозирования.
Передача встроенной панели ИПЦ запрещена. Сервис предназначен для локального запуска.

## Проверка и выпуск

```bash
python -m unittest discover -s tests -v
python -m forecast_lab.pipeline --candidate ridge
python -m forecast_lab.pipeline --candidate last
```

Последняя команда должна завершиться с кодом 1. В local/pipeline/runs
каждый запуск имеет свой каталог. Шаг prepare фиксирует входы в inputs.json,
evaluate сохраняет прогнозы в evaluation.json, validate повторяет расчет и
записывает решение в validation.json. Только после успешной проверки publish
сохраняет веса в local/pipeline/releases и ссылку на выпуск в published.json.
Для запуска по шагам используйте `--step prepare --run trial1` и тот же
идентификатор для остальных шагов.

### Airflow

```bash
uv venv --python 3.12.11 .venv-airflow
uv pip install --python .venv-airflow/bin/python apache-airflow==2.11.0 --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.11.0/constraints-3.12.txt
sh scripts/airflow.sh verify
```

DAG forecast_release запускается вручную через dag.test(). Скрипт проверяет
успех, блокировку last и повтор Ridge. Итог находится в local/pipeline/airflow-proof.json.

### MLflow

```bash
uv pip install -r requirements/mlflow.txt
python -m forecast_lab.track
.venv/bin/mlflow server --backend-store-uri sqlite:///local/tracking.db --host 127.0.0.1 --port 5001
```

[MLflow](http://127.0.0.1:5001) хранит параметры, метрики, отчеты и версию Ridge.
После регистрации скрипт повторно загружает модель, сверяет прогноз и создает
local/registered-ridge.json. Чтобы использовать новый выпуск, задайте
`export FORECAST_RELEASE=local/registered-ridge.json` перед запуском API.
Команда `unset FORECAST_RELEASE` и перезапуск возвращают комплектный выпуск.
Для эксперимента на ИПЦ выполните `python -m forecast_lab.track --cpi`
после установки Chronos и загрузки весов.

### Docker и откат

```bash
docker build -t forecast-lab:0.3.1 .
python scripts/docker_smoke.py
docker run --rm --name forecast-lab-demo --memory=1g --cpus=1 --read-only -p 127.0.0.1:8898:8000 -e FORECAST_MODEL=ridge forecast-lab:0.3.1
```

Образ содержит две модели для CPU, данные и экспорт Registry. Для Chronos
используйте локальное окружение. Скрипт запускает три временных контейнера
и пишет результаты в local/docker-smoke.json. Для ручной проверки замените
порт в примерах API на 8898. Журналы доступны через `docker logs forecast-lab-demo`.

Для отката остановите контейнер через Ctrl+C и повторите команду запуска с
`FORECAST_MODEL=seasonal`. Проверьте /health, /version и повторите запрос
/predict. Ожидается версия seasonal-naive-v1 и значения за те же месяцы
прошлого года. Фиксированный прогноз /predict/release при этом не меняется.

[GitHub Actions](.github/workflows/ci.yml) при push и pull request выполняет
тесты, проверку качества, публикацию, мониторинг и проверку контейнера.
Отчеты доступны в артефактах запуска forecast-proof с идентификатором коммита.

## Мониторинг

```bash
python scripts/monitor.py artifacts/inflation-v2.json
```

Сопоставляйте прогноз и опубликованный факт по ряду, месяцу и дате расчета.
Храните версию, request_id и дату получения факта отдельно от технических логов.
Скрипт принимает отчет с полными кварталами. Если MAE два квартала подряд выше
сезонной, проверьте даты публикаций, единицы и пересмотры. При подтвержденном
ухудшении вернитесь к предыдущей модели.

При 422 проверьте типы, длину ряда и даты. При 409 дождитесь завершения расчета.
Ошибки 5xx ищите по X-Request-ID в журнале. Проверьте наличие весов и память.
