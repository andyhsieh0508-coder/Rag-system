# News RAG Agent

一個可在本機執行的新聞問答 RAG 專案。系統從開發者指定的新聞資料來源讀取標題與內文，在本機建立可重新產生的搜尋索引，再根據檢索到的證據回答問題並附上引用。

> 本專案不包含、也不綁定某一份正式新聞資料庫或既有索引。每位開發者可在自己的電腦設定資料庫位置並重新建立索引。

## 目前功能

- Parent/Child chunking：兼顧文件脈絡與細粒度搜尋。
- BM25 與向量搜尋，透過 RRF 融合結果。
- Rerank、Context Expansion 與 Evidence Gate。
- 預設使用不需下載模型的 Hashing Embedding，方便先驗證流程。
- 可切換 Sentence Transformers embedding、reranker 與 Ollama 本機 LLM。
- 支援 PowerShell CLI 問答，也可選擇啟動 HTTP API 供網站呼叫。
- 支援新聞資料庫完整同步與依 `updated_at` 進行增量同步。

## 資料庫設計

系統會使用兩個彼此分離的資料庫：

| 資料庫 | 用途 | 是否由本專案修改 |
| --- | --- | --- |
| 新聞來源資料庫 | 網站原有的新聞標題與內文 | 否，以唯讀模式連線 |
| RAG 索引資料庫 | 儲存同步資料、Parent/Child chunks、向量與同步進度 | 是，可刪除後重新建立 |

目前內建的新聞來源 adapter 支援 **SQLite**，並預期存在以下資料表與欄位：

```text
news_articles
├── id          新聞唯一識別碼
├── title       新聞標題
├── content     新聞內文
└── updated_at  建立增量同步游標所需的更新時間
```

只有 `title` 與 `content` 會進入 chunking、embedding、retrieval 與回答流程。標題或內文為空的資料會被略過。

資料庫的**檔案位置可以自由設定**；但目前 adapter 的資料庫類型、資料表名稱與必要欄位仍有上述規格。如果要連接 MySQL、PostgreSQL，或使用不同的 schema，需要實作新的 `NewsSource` adapter，不需要重寫 RAG 核心流程。

詳細同步規格請參考 [docs/database-sync.md](docs/database-sync.md)。

## 安裝

需求：Python 3.11 以上。

```powershell
git clone https://github.com/andyhsieh0508-coder/Rag-system.git
Set-Location Rag-system

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . --no-deps
```

如果只想先確認 RAG 流程，不連接正式資料庫：

```powershell
news-rag demo "台積電最近有什麼投資計畫？"
```

## 設定自己的新聞資料庫

複製設定範例：

```powershell
Copy-Item .env.example .env
```

修改 `.env` 中的路徑：

```dotenv
# 所有相對路徑的基準目錄
NEWS_RAG_HOME=.

# 網站新聞資料庫，只會以唯讀模式開啟
NEWS_SOURCE_SQLITE_PATH=D:/website/data/app.db

# 本機 RAG 索引，可指定到另一個目錄
NEWS_RAG_INDEX_DB_PATH=D:/rag-data/news_rag.db

NEWS_SOURCE_SYNC_BATCH_SIZE=500
```

建議讓來源資料庫與 RAG 索引使用不同檔案。`.env`、正式資料庫與產生的索引都不應提交到 GitHub。

可以用下列指令確認程式最後採用的設定：

```powershell
news-rag show-config
```

## 從資料庫建立索引

先檢查路徑、資料表及必要欄位：

```powershell
news-rag source-check
```

第一次執行完整同步並建立索引：

```powershell
news-rag sync --full --index
```

之後只同步新增或更新的新聞：

```powershell
news-rag sync --incremental --index
```

同步進度儲存在 RAG 索引資料庫，不會寫回網站的新聞資料庫。若更換電腦、來源資料庫或 embedding 模型，建議使用新的索引檔並重新執行完整同步。

## 問答測試

預設回答器不需要外部 LLM，可先確認檢索與引用流程：

```powershell
news-rag ask "台積電最近有什麼投資計畫？"
```

輸出 JSON：

```powershell
news-rag ask "台積電最近有什麼投資計畫？" --json
```

## 使用本機模型

### Embedding 模型

安裝模型相關套件：

```powershell
python -m pip install -e ".[models]"
```

在 `.env` 設定 Sentence Transformers 模型：

```dotenv
NEWS_RAG_EMBEDDING_BACKEND=sentence_transformer
NEWS_RAG_EMBEDDING_MODEL=BAAI/bge-m3
```

更換 embedding 模型後需要重新建立索引：

```powershell
news-rag reindex
```

### Ollama 回答模型

先安裝並啟動 Ollama，再確認已下載指定模型，例如：

```powershell
ollama pull qwen3:1.7b
news-rag ask "台積電最近有什麼投資計畫？" --llm --model qwen3:1.7b
```

也可以在 `.env` 設定預設模型：

```dotenv
NEWS_RAG_OLLAMA_URL=http://127.0.0.1:11434
NEWS_RAG_OLLAMA_MODEL=qwen3:1.7b
```

## 選用：啟動 HTTP API

PowerShell 本機測試不需要 FastAPI 或 HTTP。只有當其他網站或另一台電腦需要透過網路呼叫 RAG 時，才需要啟動 API。

```powershell
news-rag serve --host 127.0.0.1 --port 8080
```

測試問答端點：

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8080/v1/ask `
  -ContentType "application/json" `
  -Body '{"question":"台積電最近有什麼投資計畫？"}'
```

健康檢查：

```text
GET /health/live
GET /health/ready
```

`news-rag serve` 預設使用 Python 標準函式庫的 HTTP server，不強制依賴 FastAPI。需要 FastAPI adapter 時可另外安裝 `.[api]`。

## 匯入 JSONL 或 CSV

除了直接同步 SQLite，也可以匯入 JSONL 或 CSV。每筆資料至少需要 `id`、`title`、`content`：

```json
{"id":"news-001","title":"新聞標題","content":"完整內文"}
```

```powershell
news-rag import sample_data/news.jsonl --index
```

## 主要處理流程

1. `NewsSource` 從外部新聞資料庫讀取標題與內文。
2. `NewsSyncService` 將完整或增量資料同步至本機 RAG 資料庫。
3. `ArticleNormalizer` 清理內容，`ParentChildChunker` 建立 Parent 與 Child chunks。
4. `EmbeddingModel` 建立向量，並寫入 `SearchIndex`。
5. 問答時分別執行 BM25 與 Dense Search，再以 RRF 融合。
6. 候選內容經 rerank、文章聚合及相鄰 chunk 擴展。
7. Evidence Gate 判定證據是否足夠，再產生附引用的回答。

## 專案分層

- `domain`：資料模型及 ports，不依賴資料庫、模型或 Web framework。
- `application`：同步、索引、檢索與問答 use cases。
- `infrastructure`：SQLite、embedding、reranker、Ollama 等 adapters。
- `interfaces`：CLI、HTTP API、資料匯入介面。

這種分層讓其他開發者可以替換資料來源、模型或對外介面，同時保留既有的 RAG 流程。

## 測試

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```
