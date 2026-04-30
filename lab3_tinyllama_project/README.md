# NKS Lab 3: TinyLlama Deployment

Проект адаптирован под:
- базовую модель `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- `LoRA`-адаптер, полученный в ЛР2
- предметную область книги `Artificial Intelligence for Humans, Volume 3: Deep Learning and Neural Networks`

## Структура проекта

```text
lab3_tinyllama_project/
├── .gitignore
├── README.md
├── REPORT_NOTES.md
├── api_server.py
├── merge_lora_adapter.py
├── requirements.txt
├── run_chat.py
└── static/
    └── index.html
```

## 1. Подготовка окружения

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Подготовка адаптера

В корень проекта помещается папка `tinyllama_lora_adapter`, полученная после распаковки ZIP-архива из ЛР2.

Ожидаемая структура:

```text
tinyllama_lora_adapter/
├── adapter_config.json
├── adapter_model.safetensors
└── ...
```

## 3. Объединение базовой модели и LoRA-адаптера

```bash
python merge_lora_adapter.py \
  --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --adapter-path ./tinyllama_lora_adapter \
  --output-path ./my_tinyllama_lab3_model
```

После выполнения команды появится папка `my_tinyllama_lab3_model/` с объединённой моделью.

## 4. Запуск консольного чата

```bash
python run_chat.py
```

При необходимости путь к модели можно передать через переменную окружения:

```bash
MODEL_PATH=./my_tinyllama_lab3_model python run_chat.py
```

## 5. Запуск FastAPI-сервера

```bash
python api_server.py
```

После запуска интерфейс будет доступен по адресу:

```text
http://127.0.0.1:8000
```

Проверка статуса:

```text
http://127.0.0.1:8000/health
```

## 6. Файлы для репозитория

В GitLab рекомендуется загружать:
- `run_chat.py`
- `api_server.py`
- `static/index.html`
- `.gitignore`
- `requirements.txt`
- `README.md`
- `REPORT_NOTES.md`
- скриншоты работы

Файлы весов модели (`*.bin`, `*.safetensors`) и папку `venv/` в репозиторий добавлять не следует. В `README.md` достаточно оставить инструкцию по воспроизведению и команде объединения модели.
