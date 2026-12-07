# 網站新聞資料庫同步

目前版本只從網站 SQLite 資料庫的 `news_articles` 讀取：

- `id`：同步與索引識別。
- `title`：RAG 標題內容。
- `content`：RAG 新聞內文。
- `updated_at`：增量同步游標。

只有 `title` 與 `content` 會進入 chunking、embedding、retrieval 和 LLM。
來源資料庫使用 read-only SQLite URI 開啟，不會建立或修改任何資料表。

## 設定

複製設定範本：

```powershell
Copy-Item .env.example .env
```

修改 `.env`：

```dotenv
NEWS_SOURCE_SQLITE_PATH=D:/website/data/app.db
NEWS_SOURCE_SYNC_BATCH_SIZE=500
NEWS_RAG_INDEX_DB_PATH=D:/rag-data/news_rag.db
```

來源 DB 與 RAG index DB 必須使用不同檔案。

## 檢查來源資料庫

```powershell
news-rag source-check
```

成功時會回傳來源路徑、新聞總數、可索引新聞數及最新資料位置。

## 第一次同步

```powershell
news-rag sync --full --index
```

這會讀取所有標題與非空內文，寫入本機 RAG 文章快取並建立索引。

## 後續增量同步

```powershell
news-rag sync --incremental --index
```

同步游標保存在 RAG index DB 的 `sync_state`，不會寫入來源 DB。

## 目前限制

- `content` 為空的文章會跳過，不使用 `summary` 補值。
- 增量同步依 `(updated_at, id)` 排序。
- 來源 schema 沒有刪除標記，因此來源文章被刪除時不會自動從 RAG index 移除。
- `--full` 會重新掃描全部文章，但只會重建內容雜湊已變更的索引。
