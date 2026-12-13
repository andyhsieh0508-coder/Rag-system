# 可攜式執行設定

執行程式不依賴開發電腦的使用者名稱、OneDrive 或固定磁碟位置。部署端可使用作業系統環境變數、專案根目錄的 `.env`，或 `NEWS_RAG_ENV_FILE` 指定其他設定檔。

## 建立部署設定

```powershell
Copy-Item .env.example .env
```

`.env` 不會提交到 GitHub。範例：

```dotenv
NEWS_RAG_HOME=D:/services/news-rag
NEWS_SOURCE_SQLITE_PATH=data/app.db
NEWS_SOURCE_SYNC_BATCH_SIZE=500
NEWS_RAG_INDEX_DB_PATH=index/news_rag.db

NEWS_RAG_SEARCH_BACKEND=qdrant
NEWS_RAG_QDRANT_URL=http://127.0.0.1:6333
NEWS_RAG_QDRANT_API_KEY=
NEWS_RAG_QDRANT_PARENT_COLLECTION=news_parents_bge_m3_v1
NEWS_RAG_QDRANT_CHILD_COLLECTION=news_children_bge_m3_v1
NEWS_RAG_QDRANT_TIMEOUT=10.0

NEWS_RAG_EMBEDDING_BACKEND=sentence_transformer
NEWS_RAG_EMBEDDING_MODEL=BAAI/bge-m3
NEWS_RAG_EMBEDDING_DIMENSION=1024

NEWS_RAG_RERANKER_BACKEND=lexical
NEWS_RAG_RERANKER_MODEL=BAAI/bge-reranker-v2-m3

NEWS_RAG_ANSWER_BACKEND=iai
NEWS_RAG_IAI_URL=https://www.iai.nkust.edu.tw/aihub
NEWS_RAG_IAI_API_KEY=<your-api-key>
NEWS_RAG_IAI_MODEL=Furen-std

NEWS_RAG_API_HOST=0.0.0.0
NEWS_RAG_API_PORT=8080
```

相對路徑都以 `NEWS_RAG_HOME` 為基準，因此上例的實際索引路徑為：

```text
D:/services/news-rag/index/news_rag.db
```

也可以直接指定絕對路徑：

```dotenv
NEWS_RAG_INDEX_DB_PATH=E:/rag-data/news-index.db
```

## 指定不同設定檔

```powershell
$env:NEWS_RAG_ENV_FILE="D:\rag-config\production.env"
news-rag show-config
```

作業系統已設定的環境變數優先於 `.env`，適合由部署平台或啟動腳本覆寫個別設定。

## 確認有效設定

```powershell
news-rag show-config
```

這個指令只顯示解析後的設定，不會建立資料庫或索引。應先確認：

- `home_dir` 是部署端預期的工作目錄。
- `db_path` 是部署端自己的索引位置。
- Ollama URL 與模型名稱正確。
- API host 與 port 沒有衝突。

CLI 仍可臨時覆寫 API 位址：

```powershell
news-rag serve --host 0.0.0.0 --port 9090
```

CLI 參數優先於 `.env` 的 API host/port。
