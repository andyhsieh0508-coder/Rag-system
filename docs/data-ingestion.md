# 新聞資料接入

## 目前正式資料來源

- 來源：`新聞排序系統/deployment/hf_space/data/news.jsonl`
- 格式：每行一個 JSON object
- 筆數：1,090
- 驗證結果：1,090 valid / 0 invalid
- 結構：文章欄位位於 `input` 物件，外層保留資料集 ID 與 metadata

```json
{
  "id": "news-id",
  "input": {
    "source": "UDN",
    "published_at": "2026-07-03T00:28:42",
    "title": "新聞標題",
    "content": "完整新聞內文"
  },
  "metadata": {}
}
```

## 支援格式

匯入器支援 `.jsonl`、`.ndjson`、`.csv`，文字編碼支援 UTF-8、UTF-8 BOM、CP950 與 Big5。

常見欄位會自動對應：

| 系統欄位 | 可接受欄位 |
|---|---|
| ID | `id`, `article_id`, `news_id`, `uuid`, `新聞ID`, `編號` |
| 標題 | `title`, `headline`, `news_title`, `標題`, `新聞標題` |
| 內文 | `content`, `body`, `text`, `article_content`, `content_full`, `content_preview`, `內文`, `內容`, `新聞內文` |
| 來源 | `source`, `publisher`, `media`, `來源`, `媒體` |
| 發布時間 | `published_at`, `published_time`, `publish_time`, `date`, `datetime`, `發布時間`, `日期` |
| URL | `url`, `link`, `news_url`, `網址`, `連結` |

若資料沒有 ID，系統會優先根據 URL，否則根據標題、發布時間與內文產生穩定 ID。重複匯入相同新聞會 upsert，不會無限新增重複資料。

## 操作流程

先驗證，不寫入資料庫：

```powershell
$env:PYTHONPATH="src"
python -X utf8 -m news_rag.interfaces.cli validate "path\to\news.jsonl"
```

驗證通過後匯入並建立索引：

```powershell
python -X utf8 -m news_rag.interfaces.cli import "path\to\news.jsonl" --index
```

若要保留有效資料並略過錯誤列：

```powershell
python -X utf8 -m news_rag.interfaces.cli import "path\to\news.csv" --skip-errors --index
```

## 目前本機索引狀態

| 類型 | 數量 |
|---|---:|
| Articles | 1,094 |
| Parents | 1,094 |
| Child chunks | 2,309 |
| Index manifest | 1,094 |

其中 4 篇是原始 demo 資料，1,090 篇來自實際新聞資料集。

## 已知資料品質問題

- 部分新聞內文包含訂閱、Google News、延伸閱讀等網站尾端文字。
- 部分文章內有重複句子。
- 部分資料沒有原始新聞 URL。
- 預設 Hashing embedding 與 lexical reranker 適合流程驗證，不代表正式搜尋品質。

下一階段應先建立清理規則與檢索評估集，再比較 BGE-M3、BM25 混合搜尋及 Cross-Encoder reranker。
