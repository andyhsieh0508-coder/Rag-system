from news_rag.interfaces.importers import _article_from_mapping


def test_importer_accepts_chinese_aliases_and_generates_stable_id():
    data = {
        "標題": "台積電擴大先進製程投資",
        "新聞內文": "公司表示將持續投資先進製程與研發。",
        "媒體": "測試財經網",
        "日期": "2026/12/03",
        "連結": "https://example.com/news/123",
    }

    first = _article_from_mapping(data, 2)
    second = _article_from_mapping(data, 2)

    assert first.id.startswith("generated-")
    assert first.id == second.id
    assert first.title == data["標題"]
    assert first.source == data["媒體"]
    assert first.published_at is not None


def test_importer_accepts_common_english_aliases():
    article = _article_from_mapping(
        {
            "news_id": "n-1",
            "headline": "TSMC expands investment",
            "body": "The company announced a new investment plan.",
            "publisher": "Example News",
            "publish_time": "2026-12-03 08:30:00",
            "link": "https://example.com/n-1",
        },
        2,
    )

    assert article.id == "n-1"
    assert article.title == "TSMC expands investment"
    assert article.published_at is not None


def test_importer_accepts_nested_news_scoring_format():
    article = _article_from_mapping(
        {
            "id": "nested-1",
            "input": {
                "source": "聯合新聞網",
                "published_at": "2026-12-03T09:15:00",
                "title": "台積電先進製程新聞",
                "content": "這是一篇具有完整新聞內文的測試資料。",
            },
            "metadata": {"category": "semiconductor"},
        },
        1,
    )

    assert article.id == "nested-1"
    assert article.source == "聯合新聞網"
    assert article.content.startswith("這是一篇")


def test_importer_accepts_full_content_column():
    article = _article_from_mapping(
        {
            "id": "csv-1",
            "title": "完整內文欄位測試",
            "content_full": "CSV 中的完整新聞內容。",
        },
        2,
    )

    assert article.content == "CSV 中的完整新聞內容。"
