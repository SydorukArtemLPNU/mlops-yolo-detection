# MLOps YOLO Object Detection Project

## Опис

Навчальний MLOps-проєкт для задачі object detection з використанням YOLO.
Виконавець: Сидорук Артем, гр. КІ-404, НУ «Львівська політехніка».

## Production-сценарій

Автоматичне виявлення людей та засобів індивідуального захисту на будівельному майданчику.

## Основні інструменти

- Ubuntu Server
- Python
- Git / GitHub
- DVC
- Ultralytics YOLO
- Jupyter Notebook
- FastAPI
- Docker
- CI/CD
- Kubernetes
- Monitoring

## Структура проєкту

- `src/` — Python-код
- `data/` — дані
- `datasets/` — датасети
- `models/` — моделі
- `notebooks/` — Jupyter Notebook
- `configs/` — конфігурації
- `tests/` — тести
- `docker/` — Docker-файли
- `reports/` — звіти
- `scripts/` — допоміжні скрипти

## Відтворення середовища

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Smoke test YOLO

```bash
yolo detect predict model=yolo11n.pt source='https://ultralytics.com/images/bus.jpg' conf=0.25
python src/predict.py
```
