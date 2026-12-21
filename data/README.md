# Источник данных российского ИПЦ

Панель собрана из таблиц cpi_history и panel файла inflation_covariates.xlsx.
Данные за 153 месяца с января 2014 по сентябрь 2026 года находятся в
[cpi_panel.csv](cpi_panel.csv). Хеш SHA-256 панели находится в [отчете](../artifacts/cpi-history.json). Исходная дата выгрузки
не зафиксирована. Ссылки ниже взяты из словаря книги.

| Столбец | Что измеряет | Источник и правило доступности |
|---|---|---|
| y | Изменение ИПЦ к предыдущему месяцу, % | [Roschart](https://roschart.ru/dataset/ipc-mes-09-2026-indeksy-potrebitelskih-cen-na-tovary-i-uslug), последний месяц истории считается опубликованным |
| fx_usd_20d | Логарифмическое изменение за 20 котировок | [Банк России](https://www.cbr.ru/scripts/XML_dynamic.asp), R01235 |
| m2_yoy_pct | Денежная масса М2, г/г | [Банк России](https://www.cbr.ru/dataservice/dataNew), конец следующего месяца |
| brent_mom | Brent, изменение за месяц | [EIA](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RBRTE&f=M), конец следующего месяца |
| fao_mom | Индекс продовольственных цен, изменение за месяц | [ФАО](https://www.fao.org/media/docs/worldfoodsituationlibraries/wfs-library/food_price_indices_data.csv?sfvrsn=523ebd2a_86&download=true), 15-е число следующего месяца |
| real_retail_yoy | Реальный оборот розницы, г/г | [ЕМИСС](https://fedstat.ru/indicator/31066), конец следующего месяца |

Признаки уже сдвинуты по правилам книги. Проксидаты не гарантируют фактический
момент публикации. Последняя строка содержит только факт и никогда не входит
в историю прогноза. Архивные редакции рядов не восстановлены. Основной
контрольный набор проекта синтетический и хранится отдельно в eval.
