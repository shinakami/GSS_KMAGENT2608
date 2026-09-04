from contextlib import nullcontext

from src.bdbu_agent.ui_rendering import render_timing_monitor, render_web_sources


class FakeUi:
    def __init__(self):
        self.expanders = []
        self.markdowns = []
        self.captions = []
        self.dataframes = []

    def expander(self, label):
        self.expanders.append(label)
        return nullcontext()

    def markdown(self, value):
        self.markdowns.append(value)

    def caption(self, value):
        self.captions.append(value)

    def dataframe(self, value, **kwargs):
        self.dataframes.append((value, kwargs))


def test_knowledge_timing_without_web_sources_does_not_reference_source():
    ui = FakeUi()

    render_web_sources(ui, [])
    render_timing_monitor(
        ui,
        {"total_seconds": 1.25, "stages": [{"stage": "知識檢索", "seconds": 1.25}]},
        {},
    )

    assert ui.markdowns == []
    assert ui.captions == []
    assert len(ui.dataframes) == 1
    assert ui.dataframes[0][0] == [{"階段": "前處理／知識檢索", "秒數": 1.25}]


def test_source_quality_stays_with_each_web_source():
    ui = FakeUi()
    sources = [
        {
            "citation_id": 7,
            "title": "BDBU 來源",
            "url": "https://example.com",
            "quality_dimensions": {"authority": 90, "freshness": 80},
        }
    ]

    render_web_sources(ui, sources)
    render_timing_monitor(ui, {"stages": [{"stage": "前處理", "seconds": 2}]}, {})

    assert len(ui.markdowns) == 1
    assert "[S7]" in ui.markdowns[0]
    assert ui.captions == ["五維品質：authority 90｜freshness 80"]
    assert len(ui.dataframes) == 1


def test_message_without_sources_cannot_reuse_previous_source():
    ui = FakeUi()
    render_web_sources(
        ui,
        [{
            "title": "前一則來源",
            "url": "https://example.com/previous",
            "quality_dimensions": {"authority": 95},
        }],
    )
    previous_captions = list(ui.captions)

    render_web_sources(ui, None)
    render_timing_monitor(ui, {}, {"stages": [{"stage": "文件產製", "seconds": 3}]})

    assert ui.captions == previous_captions
    assert len(ui.dataframes) == 1
