from app.tools import build_tools


class FakeStore:
    ids: list = []
    chunks: dict = {}

    def documents(self):
        return {"a.pdf": 1}


def tools():
    return {t.name: t for t in build_tools(FakeStore(), llm=None)}


def test_empty_index():
    assert "error" in tools()["search_documents"].invoke({"query": "x"})


def test_unknown_source_lists_files():
    result = tools()["summarise_document"].invoke({"source": "b.pdf"})
    assert "a.pdf" in result["error"]


def test_report():
    args = {"title": "T", "sections": [{"heading": "H", "content": "C"}]}
    assert tools()["make_report"].invoke(args)["report_markdown"].startswith("# T")
