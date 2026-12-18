# YAT-19 · Детектор таблиц на архивных сканах

Программа обрабатывает изображения внутри ZIP-архива, определяет страницы с
таблицами и возвращает для каждой найденной таблицы четыре угловые точки
в пикселях исходного изображения (слева сверху, далее по часовой стрелке).

Это переработанная версия [ai_table_detection](https://github.com/WirrWarr-rgb/ai_table_detection)
(исходный коммит `20b1faef500b114a8359f07783dab08ed086c23b`).
Сохранены модель, алгоритм геометрического уточнения, разметка, настройки
и формат результатов. Код организован как пакет Python с отдельными модулями.
Авторство исходной работы сохранено в разделе «Источник и авторство».

## Как работает программа

1. **Индексирование.** Скрипт читает имена изображений из ZIP и связывает их
   с метаданными YAT-19. Полностью распаковывать архив не требуется.
2. **Детекция.** YOLO26n-pose предсказывает рамку каждой таблицы
   (размер входа 416, порог уверенности 0,175).
3. **Уточнение формы.** Внутри рамки OpenCV выделяет границы (Canny) и
   длинные отрезки (преобразование Хафа). Если линии в верхней и нижней частях
   дают согласованный наклон, рассчитывается повёрнутый четырёхугольник.
   При недостатке данных сохраняется исходная прямоугольная рамка.
4. **Сохранение.** На каждый скан создаётся запись JSONL; список страниц
   с таблицами записывается в отдельный CSV.
5. **Оценка.** Страницы и таблицы сравниваются с эталонной разметкой.
   Для таблиц используется IoU многоугольников и взаимно-однозначное сопоставление
   с максимальным количеством совпадений.

## Структура

| Каталог или файл | Назначение |
|---|---|
| `yat19/dataset.py` | Индекс ZIP, выборка по архивным делам, извлечение изображений |
| `yat19/annotations.py` | CVAT XML → YOLO Pose и эталонные контуры |
| `yat19/training.py` | Запуск обучения по YAML |
| `yat19/inference.py` | Адаптер YOLO, чтение страниц и сохранение предсказаний |
| `yat19/geometry.py` | Геометрия, наклон по линиям, визуализация |
| `yat19/metrics.py` | IoU, сопоставление и итоговые метрики |
| `yat19/storage.py` | CSV, JSONL, проверка четырёх точек |
| `scripts/` | Совместимые с исходной версией команды |
| `annotations/`, `configs/` | Исходная проверенная разметка и параметры обучения |
| `results/`, `examples/` | Материалы эксперимента исходной команды |
| `tests/` | Модульные и сравнительные тесты |

## Быстрый запуск (Windows / PowerShell)

Установите Python 3.12. Откройте PowerShell в корневом каталоге проекта:

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/raw, weights
```

Скачайте вручную следующие файлы (не добавляйте их в Git):

- [images 0.zip](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/images%201440/images%200.zip) → `data/raw/images 0.zip` (5000 страниц).
- [metadata.csv](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/metadata.csv) → `data/raw/metadata.csv`.
- [epoch4.pt](https://github.com/WirrWarr-rgb/ai_table_detection/releases/download/v1.0.0/epoch4.pt) → `weights/epoch4.pt`.

Используйте только доверенную копию весов. Сравните контрольную сумму SHA-256:

```powershell
(Get-FileHash weights/epoch4.pt -Algorithm SHA256).Hash.ToLower()
```

Ожидаемая сумма по исходному проекту:
`8807f003b352eea74be5af3997a847c0e9000b116d368ef7beb7ea2aefddf1aa`.

Индексирование и быстрый тест на 5 сканах:

```powershell
& $python -m yat19 index
& $python -m yat19 detect --weights weights/epoch4.pt --limit 5 --output data/smoke/predictions.jsonl --summary data/smoke/pages_with_tables.csv --examples data/smoke/examples
```

Полный запуск на всех страницах архива:

```powershell
& $python -m yat19 detect --weights weights/epoch4.pt --imgsz 416 --confidence 0.175 --geometry lines
```

На Linux/macOS вместо первых команд используйте `python3.12 -m venv .venv`,
`source .venv/bin/activate`, `python -m pip install -r requirements.txt`,
`mkdir -p data/raw weights`; в последующих командах замените
`& $python` на `python`. Для проверки хеша используйте `sha256sum weights/epoch4.pt`
(Linux) или `shasum -a 256 weights/epoch4.pt` (macOS).

### Результаты запуска

- `data/final/predictions.jsonl`: одна строка на страницу, включая
  страницы без таблиц. У каждой таблицы есть `score` и `corners`.
- `data/final/pages_with_tables.csv`: идентификатор страницы и число таблиц.
- При передаче `--examples ПАПКА` сохраняются изображения с контурами.

Условный пример строки JSONL (значения приведены только для демонстрации формата):

```json
{"page_id":"sample.jpg","status":"ok","tables":[{"score":0.86,"corners":[[50,40],[420,45],[415,300],[45,295]]}]}
```

## Обучение и оценка

Данные YAT-19 разделены по архивным делам: изображения одного дела не
пересекаются между обучением, валидацией и тестом. Сохранены исходные
разбиения и параметры эксперимента.

```powershell
& $python -m yat19 convert annotations/train.xml annotations/val.xml annotations/test.xml --output data/prepared
& $python -m yat19 train --config configs/experiment_cpu.yaml --data data/prepared/dataset.yaml
& $python -m yat19 convert annotations/train.xml annotations/val.xml annotations/test.xml annotations/curated/train_extra.xml annotations/curated/test_extra.xml --splits annotations/curated/splits.csv --output data/prepared_curated
& $python -m yat19 train --config configs/train_curated.yaml --data data/prepared_curated/dataset.yaml
```

Конвертация требует пустого выходного каталога. Первый этап включает 12 эпох,
второй — 5. При повторном обучении пути в YAML при необходимости замените
фактическими путями к весам. Повторное обучение не гарантирует идентичный
чекпойнт: для проверки эквивалентности используйте один и тот же `epoch4.pt`.

Для оценки на двух независимых наборах страниц:

```powershell
foreach ($cohort in "test90", "fresh24") {
    $pages = "annotations/curated/${cohort}_pages.txt"
    & $python -m yat19 detect --weights weights/epoch4.pt --pages $pages --output "data/evaluation/${cohort}.jsonl" --summary "data/evaluation/${cohort}_pages.csv"
    & $python -m yat19 evaluate "data/evaluation/${cohort}.jsonl" --truth data/prepared_curated/ground_truth.jsonl --pages $pages --confidence 0.175 --output "data/evaluation/${cohort}_metrics.csv" --examples "data/evaluation/${cohort}_examples"
}
```

## Проверка после рефакторинга

```powershell
& $python -m unittest discover -s tests -v
```

Для сравнения с распакованным исходным репозиторием (укажите свой путь):

```powershell
& $python tests/compare_baseline.py ../ai_table_detection-main
```

Сравнены исходная и новая реализации: разметка всех 466 страниц и 291 таблицы,
81 тестовый контур (включая 43 уточнённых), 1000 проверок сопоставления,
разбиение при 10 значениях seed, индекс ZIP, записи JSONL, CSV и метрики
на небольшом синтетическом архиве. Пройдены 6 самостоятельных тестов.
В тестах использовались Python 3.12, OpenCV 5.1.0, NumPy 2.5.5,
Pillow 13.0.0 и PyYAML 6.0.4. Адаптер модели проверен с подставным объектом YOLO,
без реального инференса.

С реальным чекпойнтом дополнительно проверены шесть сканов из первого архива
YAT-19 (три с эталонной разметкой таблиц и три без таблиц). Оригинальная
и переработанная версии выдали полностью одинаковые JSONL и CSV:
5 детекций на 4 страницах, 0 ошибок чтения, 0 различий.
[Отчёт регрессионной проверки](results/refactor_regression.json).

**Ограничение:** повторный полный прогон на всех 5000 сканах не выполнен.
Для проверки реальных предсказаний на большем наборе запустите обе версии
с одинаковыми архивом, весами, параметрами, устройством и набором страниц,
затем выполните:

```powershell
& $python tests/compare_predictions.py original_predictions.jsonl new_predictions.jsonl
```

## Результаты исходного эксперимента (не новый прогон)

Ниже — исторические показатели, взятые из приложенного исходного репозитория.
Они не являются независимо воспроизведёнными метриками данной переработки.

| Выборка | F1 страниц | F1 таблиц, IoU ≥ 0,50 | F1 таблиц, IoU ≥ 0,75 |
|---|---:|---:|---:|
| Валидация (36) | 0,976 | 0,921 | 0,825 |
| Основной тест (90) | 0,842 | 0,811 | 0,703 |
| Дополнительный тест (24) | 0,889 | 0,900 | 0,700 |

По сводке исходной команды, на 5000 страницах модель нашла 2640 контуров
на 1849 страницах, ошибок чтения не было. Это количество детекций, а не
гарантированное число истинных таблиц.

[Метрики](results/metrics.csv) · [Чекпойнт и порог](results/selection.json) ·
[Сводка архива](results/archive_summary.json)

## Источник и авторство

Исходный проект: [WirrWarr-rgb/ai_table_detection](https://github.com/WirrWarr-rgb/ai_table_detection).

- **WirrWarr-rgb** — подготовка данных, разбиение по архивным делам,
  разметка, исходная конвертация YOLO Pose.
- **SerafimaLoisen** — конфигурации обучения, инференс, вычисление метрик,
  оформление результатов.

Новая версия: организационный и алгоритмический рефакторинг, регрессионные
тесты и документация. Исходные XML, конфигурации, веса по ссылке, примеры
и исторические результаты принадлежат исходной работе; они не выдаются
за вновь собранные данные или новые эксперименты.

Датасет: [YAT-19](https://huggingface.co/datasets/konstantinkozhin/YAT-19).
