import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from scripts.export_grpo_roll import export_grpo_roll


def _assert_valid_ground_truth(gt: str) -> None:
    assert ":" in gt
    mode, payload = gt.split(":", 1)
    assert mode in {"single", "multi", "grouped"}
    if mode == "single":
        assert re.fullmatch(r"[A-Z]", payload)
    elif mode == "multi":
        parts = payload.split(",")
        assert len(parts) >= 2 and all(re.fullmatch(r"[A-Z]", p) for p in parts)
    else:
        parts = payload.split("|")
        assert len(parts) >= 2 and all(re.fullmatch(r"[A-Z]", p) for p in parts)


def test_export_grpo_roll_uses_official_templates_for_all_four_benchmarks(tmp_path):
    tom_path = tmp_path / "tom.jsonl"
    tom_path.write_text(
        json.dumps({
            "story": "Nadia moved the key while Jonah stepped outside.",
            "question": "Where does Jonah look for the key?",
            "answer": {"correct_answers": ["On the desk"], "wrong_answers": ["In the drawer", "In his bag", "By the door"]},
            "meta": {"id": "tom_1", "lang": "en", "difficulty": "hard", "report_dimension": "Belief", "primary_cognitive_operation": "belief_state_update"},
        }) + "\n",
        encoding="utf-8",
    )

    som_path = tmp_path / "som.jsonl"
    som_rows = [
        {
            "story": "①林深更改了日程。②唐宁没看公告。",
            "question": "唐宁如何准备会议？",
            "answer": {"correct_answers": ["按旧日程准备"], "wrong_answers": ["按新日程准备", "缺席", "提前回家"]},
            "meta": {"id": "som_q1", "lang": "zh", "qtype": "Q1", "dim": "1.1.1", "difficulty": "hard"},
        },
        {
            "story": "①周砚在场。②白璐离开。",
            "question": "哪些判断成立？（多选）",
            "answer": {"correct_answers": ["周砚知情", "方案已改"], "wrong_answers": ["白璐知情", "会议取消", "无人参与"]},
            "meta": {"id": "som_q2_multi", "lang": "zh", "qtype": "Q2", "dim": "1.1.2", "difficulty": "hard"},
        },
        {
            "story": "①周砚在场。②白璐离开。",
            "question": "哪些判断成立？（多选）",
            "answer": {"correct_answers": ["周砚知情"], "wrong_answers": ["白璐知情", "会议取消", "无人参与", "全员同意"]},
            "meta": {"id": "som_q2_single", "lang": "zh", "qtype": "Q2", "dim": "1.1.2", "difficulty": "hard"},
        },
        {
            "story": "①陈屿把文件锁进柜子。",
            "question": "请判断：陈屿认为文件在柜子里。",
            "answer": {"correct_answers": ["是"], "wrong_answers": ["否", "无法确定"]},
            "meta": {"id": "som_q3", "lang": "zh", "qtype": "Q3", "dim": "1.1.3", "difficulty": "hard"},
        },
        {
            "story": "①开放题故事。",
            "question": "分析原因。",
            "answer": {"correct_answers": ["要点1\n要点2"], "wrong_answers": []},
            "meta": {"id": "som_q4", "lang": "zh", "qtype": "Q4", "dim": "1.1.1", "q4_reference": ["要点1", "要点2"]},
        },
    ]
    som_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in som_rows) + "\n", encoding="utf-8")

    emo_path = tmp_path / "emo.jsonl"
    emo_rows = [
        {
            "story": "Alex practiced for months and lost by one point.",
            "question": "How does Alex feel?",
            "answer": {"correct_answers": ["Disappointed"], "wrong_answers": ["Guilty", "Proud", "Relieved", "Bored", "Jealous"]},
            "meta": {"id": "emo_eu_e", "subset": "emotional_understanding", "question_subtype": "emotion", "paired_group_id": "emo_eu_1", "language": "en", "difficulty": "hard"},
        },
        {
            "story": "Alex practiced for months and lost by one point.",
            "question": "Why does Alex feel that way?",
            "answer": {"correct_answers": ["Narrowly missing the win after long effort."], "wrong_answers": ["Winning easily.", "Skipping practice.", "Forgetting the match."]},
            "meta": {"id": "emo_eu_c", "subset": "emotional_understanding", "question_subtype": "cause", "paired_group_id": "emo_eu_1", "language": "en", "difficulty": "hard"},
        },
        {
            "story": "Sam's friend received bad news.",
            "question": "What should Sam do?",
            "answer": {"correct_answers": ["Listen calmly and offer support."], "wrong_answers": ["Change the subject.", "Walk away.", "Blame them."]},
            "meta": {"id": "emo_ea_1", "subset": "emotional_application", "question_subtype": "Action", "language": "en", "difficulty": "hard"},
        },
    ]
    emo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in emo_rows) + "\n", encoding="utf-8")

    fantom_path = tmp_path / "fantom.jsonl"
    fantom_rows = [
        {
            "story": "Nadia: The code is 4821.\n[Jonah arrives]\nVictor: Welcome Jonah.",
            "question": "Did Jonah hear the code?",
            "answer": {"correct_answers": ["no"], "wrong_answers": ["yes"]},
            "meta": {"id": "fan_bin", "question_type": "infoAccessibilityQAs_binary", "fact_question": "What is the code?", "fact_answer": "4821"},
        },
        {
            "story": "Nadia: The code is 4821.\n[Jonah arrives]\nVictor: Welcome Jonah.",
            "question": "List all participants who can answer.",
            "answer": {"correct_answers": ["Nadia", "Victor"], "wrong_answers": ["Jonah"]},
            "meta": {"id": "fan_list", "question_type": "answerabilityQA_list", "fact_question": "What is the code?"},
        },
    ]
    fantom_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in fantom_rows) + "\n", encoding="utf-8")

    hitom_path = tmp_path / "hitom.jsonl"
    hitom_path.write_text(
        json.dumps({
            "story": "1. A enters.",
            "question": "Where?",
            "answer": {"correct_answers": ["box"], "wrong_answers": [f"loc_{i}" for i in range(14)]},
            "meta": {"id": "hi_1", "order": 3},
        }) + "\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "roll.jsonl"
    manifest_path = tmp_path / "manifest.json"
    manifest = export_grpo_roll(
        inputs=[
            ("ToMBench", tom_path),
            ("SoMBench", som_path),
            ("EmoBench", emo_path),
            ("FanToM", fantom_path),
            ("HiToM", hitom_path),
        ],
        output_path=out_path,
        manifest_path=manifest_path,
        max_prompt_tokens=1024,
        source_model="claude-opus-5-5",
    )

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    # ToM(1) + SoM(4: Q1, Q2_multi, Q2_single, Q3; Q4 skipped) + Emo(2: EU_grouped, EA) + FanToM(2) = 9; HiToM skipped
    assert len(rows) == 9
    assert manifest["total_exported"] == 9
    assert manifest["by_benchmark"] == {"EmoBench": 2, "FanToM": 2, "SoMBench": 4, "ToMBench": 1}
    assert manifest["sombench_q3_verdict_distribution"] == {"是": 1}
    assert manifest_path.exists()

    by_id = {r["sample_id"]: r for r in rows}
    # Official template parity checks
    assert "[Story]" in by_id["tom_1"]["prompt"] and "[Candidate Answers]" in by_id["tom_1"]["prompt"]
    assert by_id["tom_1"]["messages"][0]["role"] == "system" and by_id["tom_1"]["messages"][1]["content"] == by_id["tom_1"]["prompt"]

    assert by_id["som_q2_multi"]["answer_mode"] == "multi"
    assert by_id["som_q2_single"]["answer_mode"] == "single"
    assert by_id["emo_eu_1"]["answer_mode"] == "grouped"
    assert "## Scenario" in by_id["emo_eu_1"]["prompt"] and "## Question 2" in by_id["emo_eu_1"]["prompt"]
    assert "## Scenario" in by_id["emo_ea_1"]["prompt"] and "## Choices" in by_id["emo_ea_1"]["prompt"]
    assert "Information: What is the code? 4821" in by_id["fan_bin"]["prompt"]
    assert "Target: What is the code?" in by_id["fan_list"]["prompt"]
    assert by_id["fan_list"]["answer_mode"] == "multi"

    for row in rows:
        assert row["tag"] == "tom_exact" and row["domain"] == "tom_exact"
        _assert_valid_ground_truth(row["ground_truth"])


def test_export_grpo_roll_quarantines_overlength_prompts_and_supports_cli(tmp_path):
    long_path = tmp_path / "fantom_long.jsonl"
    long_story = " ".join(["Nadia discussed the quarterly budget details with Victor."] * 140)
    rows_in = [
        {
            "story": long_story,
            "question": "Did Jonah hear it?",
            "answer": {"correct_answers": ["no"], "wrong_answers": ["yes"]},
            "meta": {"id": "long_1", "question_type": "beliefQAs"},
        },
        {
            "story": "Nadia told Victor the code is 12.",
            "question": "Did Victor hear it?",
            "answer": {"correct_answers": ["yes"], "wrong_answers": ["no"]},
            "meta": {"id": "short_1", "question_type": "beliefQAs"},
        },
    ]
    long_path.write_text("\n".join(json.dumps(r) for r in rows_in) + "\n", encoding="utf-8")

    out_path = tmp_path / "roll_out.jsonl"
    rej_path = tmp_path / "rejected_overlength.jsonl"
    man_path = tmp_path / "manifest.json"
    res = subprocess.run(
        [
            sys.executable,
            "scripts/export_grpo_roll.py",
            "--input", f"FanToM={long_path}",
            "--output", str(out_path),
            "--rejected-overlength", str(rej_path),
            "--manifest", str(man_path),
            "--max-prompt-tokens", "512",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    exported = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    rejected = [json.loads(line) for line in rej_path.read_text(encoding="utf-8").splitlines()]
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    assert [r["sample_id"] for r in exported] == ["short_1"]
    assert [r["sample_id"] for r in rejected] == ["long_1"]
    assert rejected[0]["estimated_prompt_tokens"] > 512
    assert manifest["total_exported"] == 1
    assert manifest["overlength_rejected"] == 1
