# Зависимости и локальный запуск

## Синтетический режим

`requirements-demo.lock` фиксирует полный набор Python-зависимостей и SHA-256 колёс для Linux x86_64 и CPython 3.12. В него входят Streamlit, Qdrant Client, Pydantic, pandas, NumPy, python-docx, PyYAML и pytest. Синтетическое демо использует in-memory Qdrant и не требует CUDA, Ollama, загрузки весов или внешних LLM API. Команды установки и проверки приведены в [README](../README.md).

## Штатный режим

`app.py` рассчитан на заранее подготовленное локальное окружение с CUDA и совместимым драйвером NVIDIA. На рабочем стенде использовались Ollama 0.40.18, Qwen2.5:14b, Qdrant 1.13.6, PyTorch 2.14.1+cu126, FlagEmbedding 1.4.2 и Transformers 5.24.1. Это зафиксированные версии рабочего окружения. Воспроизводимая установка всего GPU-стека из публичного архива отдельно не проверена. CPU lock обслуживает только синтетический запуск и тесты.

Подготовьте:

- Локальную Ollama с уже установленной Qwen2.5:14b, адрес `127.0.0.1:11434`.
- Qdrant на `127.0.0.1:6333` и согласованную коллекцию `regulatory_chunks`.
- Базу `regulations.sqlite` в рабочем каталоге. Артефакты поиска и базы должны соответствовать одним и тем же редакциям регламентов, локаторам и ACL. Приложение читает базу и обновляет локальные записи очереди.
- Локальный snapshot BGE-M3 по ревизии из `config/retrieval.yaml`. Код проверяет `bge-manifest.json` и хеши файлов перед загрузкой модели.
- Каталоги симуляции почты с доступом только для владельца процесса. Для консоли специалиста передайте `DOCUVERSE_QUALITY_CONSOLE_TOKEN` из локального хранилища секретов. Храните токен вне репозитория.

Из корня проекта, в подготовленном GPU-окружении:

```bash
export DOCUVERSE_BGE_M3_PATH=/absolute/path/to/bge-m3-snapshot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
PYTHONPATH=src:. .venv/bin/python -m streamlit run app.py \
  --server.address=127.0.0.1 --server.port=8501 \
  --server.headless=true --browser.gatherUsageStats=false
```

Замените путь к snapshot и путь к Python на фактические. Откройте `http://127.0.0.1:8501` и проверьте состояние компонентов в боковой панели. База SQLite, сервисы поиска и модели остаются в локальном контуре.
