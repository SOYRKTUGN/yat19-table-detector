# YAT-19 · Детектор таблиц на архивных сканах

Программа обрабатывает изображения внутри ZIP-архива, определяет страницы с таблицами и возвращает для каждой найденной таблицы четыре угловые точки в пикселях исходного изображения (слева сверху, далее по часовой стрелке).

## Как работает программа

1. **Индексирование.** Скрипт читает имена изображений из ZIP и связывает их с метаданными YAT-19. Полностью распаковывать архив не требуется.
2. **Детекция.** YOLO26n-pose предсказывает рамку каждой таблицы (размер входа 416, порог уверенности 0,175).
3. **Уточнение формы.** Внутри рамки OpenCV выделяет границы (Canny) и длинные отрезки (преобразование Хафа). Если линии в верхней и нижней частях дают согласованный наклон, рассчитывается повёрнутый четырёхугольник. При недостатке данных сохраняется прямоугольная рамка.
4. **Сохранение.** На каждый скан создаётся запись JSONL; список страниц с таблицами записывается в отдельный CSV.
5. **Оценка.** Страницы и таблицы сравниваются с эталонной разметкой. Для таблиц используется IoU многоугольников и взаимно-однозначное сопоставление с максимальным количеством совпадений.

## Структура

| Каталог или файл | Назначение |
|---|---|
| `yat19/dataset.py` | Индекс ZIP, выборка по архивным делам, извлечение изображений |
| `yat19/annotations.py` | Преобразование CVAT XML в YOLO Pose |
| `yat19/training.py` | Запуск обучения по YAML |
| `yat19/inference.py` | Детекция таблиц и сохранение предсказаний |
| `yat19/geometry.py` | Геометрия, наклон по линиям, визуализация |
| `yat19/metrics.py` | IoU, сопоставление и итоговые метрики |
| `yat19/storage.py` | CSV, JSONL, проверка четырёх точек |
| `scripts/` | Вспомогательные скрипты |
| `annotations/`, `configs/` | Разметка и параметры обучения |
| `results/`, `examples/` | Результаты экспериментов и примеры |
| `tests/` | Модульные и сравнительные тесты |

## Быстрый запуск (Windows / PowerShell)

Установите Python 3.12. Откройте PowerShell в корневом каталоге проекта:

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/raw, weights
```

Подготовьте следующие файлы:

- [images 0.zip](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/images%201440/images%200.zip) → `data/raw/images 0.zip` (5000 страниц).
- [metadata.csv](https://huggingface.co/datasets/konstantinkozhin/YAT-19/blob/main/metadata.csv) → `data/raw/metadata.csv`.
- Файл обученных весов `epoch4.pt` → `weights/epoch4.pt`.

Проверка контрольной суммы весов:

```powershell
(Get-FileHash weights/epoch4.pt -Algorithm SHA256).Hash.ToLower()
```

Ожидаемая сумма SHA-256:

`8807f003b352eea74be5af3997a847c0e9000b116d368ef7beb7ea2aefddf1aa`

Индексирование и быстрый тест на 5 сканах:

```powershell
& $python -m yat19 index
& $python -m yat19 detect --weights weights/epoch4.pt --limit 5 --output data/smoke/predictions.jsonl --summary data/smoke/pages_with_tables.csv --examples data/smoke/examples
```

Полный запуск на всех страницах архива:

```powershell
& $python -m yat19 detect --weights weights/epoch4.pt --imgsz 416 --confidence 0.175 --geometry lines
```

На Linux/macOS используйте `python3.12 -m venv .venv`, `source .venv/bin/activate` и `python -m pip install -r requirements.txt`.

## Результаты запуска

- `data/final/predictions.jsonl` — информация о каждой странице, координатах таблиц и уверенности модели.
- `data/final/pages_with_tables.csv` — идентификатор страницы и число таблиц.
- Параметр `--examples` позволяет сохранять изображения с выделенными контурами.

Пример строки JSONL:

```json
{"page_id":"sample.jpg","status":"ok","tables":[{"score":0.86,"corners":[[50,40],[420,45],[415,300],[45,295]]}]}
```

## Обучение и оценка

Данные YAT-19 разделены по архивным делам. Изображения одного дела не пересекаются между обучающей, валидационной и тестовой выборками.

```powershell
& $python -m yat19 convert annotations/train.xml annotations/val.xml annotations/test.xml --output data/prepared
& $python -m yat19 train --config configs/experiment_cpu.yaml --data data/prepared/dataset.yaml
& $python -m yat19 convert annotations/train.xml annotations/val.xml annotations/test.xml annotations/curated/train_extra.xml annotations/curated/test_extra.xml --splits annotations/curated/splits.csv --output data/prepared_curated
& $python -m yat19 train --config configs/train_curated.yaml --data data/prepared_curated/dataset.yaml
```

Первый этап обучения включает 12 эпох, второй — 5.

Для оценки качества на независимых наборах страниц:

```powershell
foreach ($cohort in "test90", "fresh24") {
    $pages = "annotations/curated/${cohort}_pages.txt"
    & $python -m yat19 detect --weights weights/epoch4.pt --pages $pages --output "data/evaluation/${cohort}.jsonl" --summary "data/evaluation/${cohort}_pages.csv"
    & $python -m yat19 evaluate "data/evaluation/${cohort}.jsonl" --truth data/prepared_curated/ground_truth.jsonl --pages $pages --confidence 0.175 --output "data/evaluation/${cohort}_metrics.csv" --examples "data/evaluation/${cohort}_examples"
}
```

## Тестирование

Для запуска автоматических тестов:

```powershell
& $python -m unittest discover -s tests -v
```

В рамках проверки программы:

- Проверена разметка 466 страниц и 291 таблицы.
- Проверен 81 тестовый контур.
- Выполнено 1000 проверок сопоставления таблиц.
- Проверена обработка ZIP-архивов.
- Пройдено 6 самостоятельных тестов.

Дополнительно выполнена проверка на шести реальных сканах YAT-19. Получено 5 детекций на 4 страницах, ошибок чтения нет.

[Отчёт тестирования](results/refactor_regression.json).

## Сохранённые результаты эксперимента

| Выборка | F1 страниц | F1 таблиц, IoU ≥ 0,50 | F1 таблиц, IoU ≥ 0,75 |
|---|---:|---:|---:|
| Валидация (36) | 0,976 | 0,921 | 0,825 |
| Основной тест (90) | 0,842 | 0,811 | 0,703 |
| Дополнительный тест (24) | 0,889 | 0,900 | 0,700 |

Согласно сохранённой сводке эксперимента, на 5000 страницах модель обнаружила 2640 контуров таблиц на 1849 страницах. Полный повторный прогон текущей версии на всех 5000 сканах пока не выполнен.

[Метрики](results/metrics.csv) · [Параметры модели](results/selection.json) · [Сводка архива](results/archive_summary.json)

## Участники команды

- **SOYRKTUGN** — разработка алгоритма обнаружения таблиц, настройка модели YOLO Pose, реализация определения координат углов.

- **DashaLoginovaa** — подготовка и обработка датасета YAT-19, организация разметки изображений, формирование выборок.

- **cheerfulmrrr** — тестирование программы, анализ точности распознавания, визуализация результатов и подготовка документации.

## Датасет

[YAT-19](https://huggingface.co/datasets/konstantinkozhin/YAT-19)
