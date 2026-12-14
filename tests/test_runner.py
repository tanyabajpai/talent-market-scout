from scout.runner import run_scout, save_run
from conftest import FakeAPI


def test_runner_handles_pause_and_saves(api, fake_llm, tmp_path):
    api(FakeAPI(total=40)); fake_llm(ambiguous_first=True)
    out = run_scout({"role": "Engineer", "location": "Texas"}, lambda qs: ["Software", "Houston"][: len(qs)],
                    review_plan=lambda plan: True)
    assert out["questions_log"][0]["answers"] == ["Software", "Houston"]
    save_run(out, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"brief.json", "brief.md", "questions.json"}
