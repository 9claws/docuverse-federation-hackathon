# Сторонние компоненты

| Компонент | Роль и источник условий |
|---|---|
| Qwen2.5:14b | Локальная модель штатного стенда. Apache-2.0 для опубликованного инструкционного варианта. [Карточка и лицензия](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/LICENSE) · [Тег Ollama](https://ollama.com/library/qwen2.5:14b) |
| BGE-M3 | Dense и sparse представления штатного стенда, MIT на закреплённой ревизии. [Карточка ревизии](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) |
| Ollama | Локальный сервер генерации. [MIT](https://github.com/ollama/ollama/blob/main/LICENSE) |
| Qdrant | Векторная БД. [Лицензия сервера 1.13.6](https://github.com/qdrant/qdrant/blob/v1.13.6/LICENSE) · [Лицензия клиента](https://github.com/qdrant/qdrant-client/blob/master/LICENSE) |
| Streamlit | Интерфейс и локальные тесты. [Лицензия](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| Python, SQLite, NumPy, pandas, Pydantic, python-docx и другие | Точные версии CPU комплекта ограничены `requirements-demo.lock`. Условия, авторские уведомления и заявленная SPDX информация доступны в metadata соответствующих колёс PyPI. |

Архив исходников не включает веса, библиотеки, колёса, образы и драйверы. Авторские права на исходный код проекта и разрешение на дальнейшее использование определяет правообладатель. Статус лицензирования проекта открыт.
