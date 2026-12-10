import json
from feedback.stage1_load_predictions import _extract_letters, _is_correct, get_dimension_key
from feedback.stage2_diagnosis import allocate_sombench_reports_by_qtype
from feedback.stage3_synthesis import (
    EmoBenchGroupedQuestionFlat,
    EmoBenchQuestionFlat,
    ToMBenchQuestionFlat,
    _parse_existing_pair_id,
    _validate_synthesized_question,
    synthesize_from_reports,
)
from feedback.prompts import build_stage2_generation_from_report_prompt
from feedback.report_summary import generate_summary_report
from filter.eval.eval_answerability_full import _build_prompt as build_answerability_prompt
from filter.pipeline import prepare_filter_input
from filter.utils import is_correct_mcq, row_to_sample, sample_prompt_type
from src.evaluation.prompts import extract_prediction_value


def test_sombench_report_allocation_preserves_available_qtypes():
    dim_counts = {
        "1.1.1__Q1__zh": 2,
        "1.1.2__Q2__zh": 35,
        "1.1.3__Q3__zh": 10,
        **{f"1.2.{i}__Q4__zh": 5 for i in range(1, 72)},
    }

    allocations = allocate_sombench_reports_by_qtype(dim_counts, total_reports=80)

    by_qtype = {}
    for key, value in allocations.items():
        qtype = key.split("__")[1]
        by_qtype[qtype] = by_qtype.get(qtype, 0) + value

    assert sum(allocations.values()) == 80
    assert set(by_qtype) == {"Q1", "Q2", "Q3", "Q4"}
    assert all(value >= 1 for value in by_qtype.values())
    assert by_qtype["Q4"] <= 8
    assert by_qtype["Q3"] >= 20


def test_tombench_storage_removes_embedded_options_from_question():
    question = ToMBenchQuestionFlat(
        target_moment="A story.",
        story="A story.",
        question="What does A believe? A. The red box B. The blue box C. The green box D. The yellow box",
        correct_letter="B",
        meta_ability="false_belief",
        meta_id="synthetic-1",
    )

    stored = question.to_storage_dict()

    assert stored["question"] == "What does A believe?"
    assert stored["answer"]["correct_answers"] == ["The blue box"]
    assert len(stored["answer"]["wrong_answers"]) == 3


def test_emobench_storage_preserves_metadata_and_choice_texts():
    question = EmoBenchQuestionFlat(
        story_full="A story.",
        question="What should Alex do?",
        correct_answer="Talk to a teacher",
        wrong_answer_1="Keep the secret",
        wrong_answer_2="Confront the bully",
        meta_id="synthetic-2",
        meta_subset="emotional_application",
        meta_question_subtype="Action",
        meta_coarse_category="",
        meta_finegrained_category="",
        meta_dimension="emotional_application",
        meta_choice_texts=["Talk to a teacher", "Keep the secret", "Confront the bully"],
    )

    stored = question.to_storage_dict()

    assert stored["meta"]["subset"] == "emotional_application"
    assert stored["meta"]["question_subtype"] == "Action"
    assert stored["meta"]["choice_texts"] == [
        "Talk to a teacher", "Keep the secret", "Confront the bully"
    ]
    assert stored["meta"]["dimension"] == ["emotional_application"]


def test_emobench_grouped_schema_expands_to_paired_subquestions():
    question = EmoBenchGroupedQuestionFlat(
        story_full="A story.",
        emotion_question="How does Alex feel?",
        emotion_correct_answer="Relief",
        emotion_wrong_answers=["Anger", "Sadness", "Pride", "Fear", "Guilt"],
        cause_question="Why does Alex feel that way?",
        cause_correct_answer="The problem was resolved.",
        cause_wrong_answers=["The problem got worse.", "Alex ignored it.", "Alex left."],
        meta_id="synthetic-3",
        meta_coarse_category="relief",
        meta_finegrained_category="relief",
        meta_dimension="emotion_recognition",
    )

    rows = question.to_storage_rows()

    assert len(rows) == 2
    assert {row["meta"]["question_subtype"] for row in rows} == {"emotion", "cause"}
    assert len({row["meta"]["paired_group_id"] for row in rows}) == 1
    assert all(row["meta"]["subset"] == "emotional_understanding" for row in rows)


def test_emobench_dimension_key_keeps_subset_and_ea_eu_mode():
    assert "EU" in get_dimension_key(
        {"subset": "emotional_understanding", "dimension": ["emotion_recognition"], "language": "en"},
        "EmoBench",
    )
    assert "EA" in get_dimension_key(
        {"subset": "emotional_application", "dimension": ["Action"], "language": "en"},
        "EmoBench",
    )


def test_emobench_eu_prompt_requests_linked_grouped_questions():
    prompt = build_stage2_generation_from_report_prompt(
        report={
            "dimension": "EU__emotion_recognition",
            "common_error_patterns": [],
            "primary_cognitive_operation": "emotion_attribution",
            "difficulty_distribution": {},
            "_meta": {"dimension": "EU__emotion_recognition", "lang": "en"},
        },
        dataset_name="EmoBench",
    )

    assert "both linked EU subquestions" in prompt
    assert "cause answer" in prompt


def test_sombench_q3_variants_rotate_verdict_targets():
    from feedback.prompts import build_stage2_generation_from_report_prompt

    report = {
        "dimension": "1.1.1__Q3__zh",
        "common_error_patterns": [],
        "primary_cognitive_operation": "social_inference",
        "difficulty_distribution": {},
        "_meta": {"dimension": "1.1.1__Q3__zh", "lang": "zh"},
    }
    prompts = [
        build_stage2_generation_from_report_prompt(report, "SoMBench", variant_index=i, lang="zh")
        for i in range(3)
    ]

    assert "correct_verdict\": \"是\"" in prompts[0]
    assert "correct_verdict\": \"否\"" in prompts[1]
    assert "correct_verdict\": \"无法确定\"" in prompts[2]


def test_hard_mix_schedules_hard_medium_and_easy_variants():
    import re
    from collections import Counter

    report = {
        "dimension": "false_belief",
        "common_error_patterns": [],
        "primary_cognitive_operation": "belief_state_update",
        "difficulty_distribution": {"easy": 0.2, "medium": 0.5, "hard": 0.3},
    }

    # Verify smooth interleaving across a 20-slot cycle and across 5-sample reports
    picked = []
    for idx in range(20):
        prompt = build_stage2_generation_from_report_prompt(
            report,
            "ToMBench",
            variant_index=idx % 5,
            schedule_index=idx,
            target_difficulty="hard_mix",
        )
        m = re.search(r"Target difficulty: \*\*(\w+)\*\*", prompt)
        assert m is not None
        picked.append(m.group(1))

    assert Counter(picked) == {"hard": 14, "medium": 5, "easy": 1}
    # First 5 variants (one report with samples_per_report=5) are no longer 100% hard
    assert "medium" in picked[:5]

    # Explicit target_difficulty="hard" forces 100% hard across all variants
    for idx in range(5):
        prompt_hard = build_stage2_generation_from_report_prompt(
            report,
            "ToMBench",
            variant_index=idx,
            schedule_index=idx,
            target_difficulty="hard",
        )
        assert "Target difficulty: **hard**" in prompt_hard


def test_tombench_synthesis_forces_create_mode_for_fenced_json(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3

    calls = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            calls.append(mode)
            assert mode == "create"
            question = ToMBenchQuestionFlat(
                target_moment="A story.",
                story="A story.",
                question="What does Alex believe? A. Red B. Blue C. Green D. Yellow",
                correct_letter="A",
                meta_ability="false_belief",
                meta_id="synthetic-1",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[question])) for _ in prompts]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda config: FakeClient())

    results, stats = synthesize_from_reports(
        reports=[{
            "dimension": "false_belief",
            "common_error_patterns": [],
            "primary_cognitive_operation": "belief_state_update",
            "difficulty_distribution": {},
        }],
        dataset_name="ToMBench",
        synthesis_llm_config={"model_name": "test"},
        samples_per_report=1,
        max_retries=1,
    )

    assert calls == ["create"]
    assert stats["succeeded"] == 1
    assert len(results) == 1


def test_stage3_resume_recognizes_question_type_suffix_in_ids():
    assert _parse_existing_pair_id("synthetic_tombench_000_0_0") == (0, 0)
    assert _parse_existing_pair_id("synthetic_tombench_001_0_0") == (1, 0)
    assert _parse_existing_pair_id("synthetic_tombench_003_4_0") == (3, 4)
    assert _parse_existing_pair_id("synthetic_tombench_012_4") == (12, 4)
    assert _parse_existing_pair_id("not-a-synthetic-id") is None


def test_stage3_validator_rejects_length_bias_and_retries(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3

    biased = {
        "story": "A concise story.",
        "question": "What does Alex believe?",
        "answer": {
            "correct_answers": ["She thinks the parcel arrived yesterday morning before noon and was moved upstairs."],
            "wrong_answers": ["Left early.", "Not sure.", "Stayed home."],
        },
    }
    assert _validate_synthesized_question(biased, "ToMBench") == (
        "correct_option_significantly_longer_than_distractors_match_option_lengths"
    )

    prompts_seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            prompts_seen.extend(prompts)
            if len(prompts_seen) == 1:
                q = ToMBenchQuestionFlat(
                    target_moment="Maya left her notebook on the desk before going out.",
                    story="Maya left her notebook on the desk before going out.",
                    question=(
                        "What does Maya think? "
                        "A. She believes the notebook is still sitting untouched on the same corner of her desk. "
                        "B. Upstairs. "
                        "C. Kitchen. "
                        "D. Gone."
                    ),
                    correct_letter="A",
                    meta_ability="false_belief",
                    meta_id="s1",
                )
            else:
                q = ToMBenchQuestionFlat(
                    target_moment="Maya left her notebook on the desk before going out.",
                    story="Maya left her notebook on the desk before going out.",
                    question=(
                        "What does Maya think? "
                        "A. The notebook is still on the study desk. "
                        "B. The notebook was moved to the kitchen. "
                        "C. The notebook is locked inside the cabinet. "
                        "D. The notebook was borrowed by her brother."
                    ),
                    correct_letter="A",
                    meta_ability="false_belief",
                    meta_id="s1",
                )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q]))]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda config: FakeClient())
    results, stats = synthesize_from_reports(
        reports=[{
            "dimension": "false_belief",
            "common_error_patterns": [],
            "primary_cognitive_operation": "belief_state_update",
            "difficulty_distribution": {},
        }],
        dataset_name="ToMBench",
        synthesis_llm_config={"model_name": "test"},
        samples_per_report=1,
        max_retries=2,
    )

    assert len(prompts_seen) == 2
    assert "correct option significantly longer than distractors" in prompts_seen[1]
    assert stats["succeeded"] == 1
    assert len(results) == 1


def test_hard_synthesis_rejects_explicit_isolation_signposts():
    sample = {
        "story": "Alex stayed in the room working completely alone and swapped the jars without telling anyone.",
        "question": "What does Maya expect inside the jar?",
        "answer": {
            "correct_answers": ["Sugar"],
            "wrong_answers": ["Salt", "Flour", "Rice"],
        },
    }
    err = _validate_synthesized_question(sample, "ToMBench", difficulty="hard")
    assert err == "explicit_isolation_signpost_detected_rewrite_boundaries_implicitly"
    assert _validate_synthesized_question(sample, "ToMBench", difficulty="medium") is None


def test_hard_prompt_and_easy_repair_enforce_cot_hardening_rules():
    from filter.repair.repair_prompts import REPAIR_EASY_PROMPT

    report = {
        "dimension": "Belief: Content false beliefs",
        "common_error_patterns": ["Agent A misreads a partial cue."],
        "primary_cognitive_operation": "belief_state_update",
        "difficulty_distribution": {"hard": 1.0},
    }
    prompt = build_stage2_generation_from_report_prompt(
        report,
        "ToMBench",
        target_difficulty="hard",
    )
    assert "Partial Knowledge + Misleading Attribution" in prompt
    assert "Competing Cross-Dimension Conflict" in prompt
    assert "NEVER write explicit boolean signposts" in prompt
    assert "NO SPOILER / STOP AT TARGET MOMENT" in prompt
    assert "truncated messages" in REPAIR_EASY_PROMPT
    assert "partial" in REPAIR_EASY_PROMPT.lower()


def test_tombench_schema_plans_before_story_and_strips_plan_on_storage():
    from feedback.prompts import SYNTHESIS_FORMAT_REGISTRY

    fields = list(ToMBenchQuestionFlat.model_fields.keys())
    assert fields[0] == "reasoning_trap_plan"
    skeleton_keys = list(SYNTHESIS_FORMAT_REGISTRY["ToMBench"]["json_skeleton"]["questions"][0].keys())
    assert skeleton_keys[0] == "reasoning_trap_plan"

    q = ToMBenchQuestionFlat(
        reasoning_trap_plan="Obs vs hidden swap; C=omniscient truth.",
        target_moment="Short natural story.",
        story="Short natural story.",
        question="What does Sam expect? A. Tea B. Coffee C. Cocoa D. Milk",
        correct_letter="A",
        meta_ability="false_belief",
        meta_id="s1",
    )
    stored = q.to_storage_dict()
    assert "reasoning_trap_plan" not in stored
    assert stored["answer"] == {
        "correct_answers": ["Tea"],
        "wrong_answers": ["Coffee", "Cocoa", "Milk"],
    }


def test_hard_tombench_rejects_story_continuing_after_target_moment():
    sample = ToMBenchQuestionFlat(
        reasoning_trap_plan="Partial cue; hidden update; distractors use world truth.",
        target_moment='Maya asks, "Did the key stay in the drawer?"',
        story=(
            'Maya asks, "Did the key stay in the drawer?" '
            "Liam immediately opens the drawer and points to the key."
        ),
        question='At that moment, what does Maya intend to find out? A. The key location. B. The weather. C. The time. D. The price.',
        correct_letter="A",
        meta_ability="pragmatic_inference",
        meta_id="s1",
    )
    stored = sample.to_storage_dict()
    stored["_target_moment"] = sample.target_moment
    assert _validate_synthesized_question(stored, "ToMBench", difficulty="hard") == (
        "story_continues_after_target_moment"
    )


def test_hard_tombench_accepts_story_ending_at_target_moment():
    sample = ToMBenchQuestionFlat(
        reasoning_trap_plan="Partial cue; hidden update; distractors use world truth.",
        target_moment='Maya asks, "Did the key stay in the drawer?"',
        story='Maya asks, "Did the key stay in the drawer?"',
        question='At that moment, what does Maya intend to find out? A. The key location. B. The weather. C. The time. D. The price.',
        correct_letter="A",
        meta_ability="pragmatic_inference",
        meta_id="s1",
    )
    stored = sample.to_storage_dict()
    stored["_target_moment"] = sample.target_moment
    assert _validate_synthesized_question(stored, "ToMBench", difficulty="hard") is None


def test_stage1_preserves_multiple_prediction_letters():
    assert _extract_letters(r"\boxed{A,C}") == ["A", "C"]
    assert _is_correct(r"\boxed{A,C}", ["A", "C"], prompt_type="mcq_multi")
    assert not _is_correct(r"\boxed{A}", ["A", "C"], prompt_type="mcq_multi")


def test_stage1_scores_grouped_predictions_against_each_subquestion():
    meta = {
        "sub_questions": [
            {"correct_letters": ["C"]},
            {"correct_letters": ["B"]},
        ]
    }
    assert _is_correct(r"\boxed{C}\n\boxed{B}", [], prompt_type="mcq_grouped", meta=meta)
    assert not _is_correct(r"\boxed{C}\n\boxed{A}", [], prompt_type="mcq_grouped", meta=meta)


def test_retry_prompt_reports_structured_output_failure():
    prompt = build_stage2_generation_from_report_prompt(
        report={
            "dimension": "false_belief",
            "common_error_patterns": [],
            "primary_cognitive_operation": "belief_state_update",
            "difficulty_distribution": {},
        },
        dataset_name="BigToM",
        previous_question={"_failure_reason": "structured_output_failed"},
    )

    assert "structured output failed" in prompt.lower()
    assert "too easy" not in prompt.lower()


def test_summary_report_uses_final_dataset_path(tmp_path):
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "SoMBench.parquet").write_bytes(b"placeholder")
    report = generate_summary_report({"SoMBench": {}}, ["SoMBench"], "all", "model", tmp_path)
    assert "SoMBench.parquet" in report


def test_answerability_prompt_explains_grouped_and_multi_answers():
    grouped = build_answerability_prompt({
        "story": "Story",
        "question": "Grouped",
        "answer": {"correct_answers": [], "wrong_answers": []},
        "meta": {
            "prompt_type_override": "mcq_grouped",
            "sub_questions": [{"question": "Q1", "options": {"A": "x"}, "correct_letters": ["A"]}],
        },
    }, "EmoBench")
    assert "Sub-question 1" in grouped
    multi = build_answerability_prompt({
        "story": "Story", "question": "Choose all",
        "answer": {"correct_answers": ["x", "y"], "wrong_answers": ["z"]},
        "meta": {},
    }, "SoMBench")
    assert "multiple correct answers" in multi


def test_emobench_grouped_reports_use_grouped_schema_route():
    from feedback.stage3_synthesis import EmoBenchGroupedSynthesisOutput

    assert EmoBenchGroupedSynthesisOutput.__name__ == "EmoBenchGroupedSynthesisOutput"


def test_filter_merges_emobench_eu_rows_before_evaluation():
    rows = [
        {
            "story": "A story.", "question": "How does Alex feel?",
            "answer": {"correct_answers": ["Relief"], "wrong_answers": ["Anger", "Fear"]},
            "meta": {"id": "g_emotion", "subset": "emotional_understanding", "language": "en",
                     "question_subtype": "emotion", "paired_group_id": "group-1",
                     "dimension": ["emotion_recognition"]},
        },
        {
            "story": "A story.", "question": "Why does Alex feel that way?",
            "answer": {"correct_answers": ["The problem ended"], "wrong_answers": ["It worsened", "No reason"]},
            "meta": {"id": "g_cause", "subset": "emotional_understanding", "language": "en",
                     "question_subtype": "cause", "paired_group_id": "group-1",
                     "dimension": ["emotion_cause"]},
        },
    ]

    merged = prepare_filter_input(rows, "EmoBench")

    assert len(merged) == 1
    assert merged[0]["meta"]["prompt_type_override"] == "mcq_grouped"
    assert len(merged[0]["meta"]["sub_questions"]) == 2


def test_filter_grouped_rows_use_grouped_prompt_and_reward_parsing():
    merged = prepare_filter_input([
        {"story": "S", "question": "E", "answer": {"correct_answers": ["r"], "wrong_answers": ["a"]},
         "meta": {"id": "e", "subset": "emotional_understanding", "question_subtype": "emotion", "paired_group_id": "g", "language": "en"}},
        {"story": "S", "question": "C", "answer": {"correct_answers": ["why"], "wrong_answers": ["no"]},
         "meta": {"id": "c", "subset": "emotional_understanding", "question_subtype": "cause", "paired_group_id": "g", "language": "en"}},
    ], "EmoBench")
    sample = row_to_sample(merged[0])

    assert sample_prompt_type(sample) == "mcq_grouped"
    from types import SimpleNamespace
    response = SimpleNamespace(content="\\boxed{A}\n\\boxed{C}")
    assert extract_prediction_value("mcq_grouped", response) == ["A", "C"]
    assert is_correct_mcq("mcq_grouped", response, ["A", "C"])


def test_report_sanitizer_drops_post_target_confirmation_items():
    from feedback.prompts import _sanitize_report_items

    items = [
        "At least one relevant agent must respond in a way that confirms or disambiguates the implied intention.",
        "Agent A ignores the subsequent response of Agent C as evidence of a shared intention.",
        "Include a literal-meaning distractor that should trigger a word-by-word interpretation shortcut.",
        "Agent A's partial observation must precede the hidden update.",
    ]
    assert _sanitize_report_items(items) == items[2:]


def test_generation_prompt_omits_confirmation_constraints_from_report():
    report = {
        "dimension": "Intention: Intentions explanations",
        "primary_cognitive_operation": "pragmatic_inference",
        "common_error_patterns": ["Agent A reads the utterance literally."],
        "hard_constraints": [
            "At least one relevant agent must respond in a way that confirms the implied intention.",
            "The intended meaning must be inferable only from the preceding context.",
        ],
        "_meta": {"lang": "en"},
    }
    prompt = build_stage2_generation_from_report_prompt(report, "ToMBench", target_difficulty="hard")
    assert "respond in a way that confirms" not in prompt
    assert "inferable only from the preceding context" in prompt


def _hard_tombench_row(story, correct, wrong, target=None):
    return {
        "story": story,
        "question": "At that moment, what does Nora intend?",
        "answer": {"correct_answers": [correct], "wrong_answers": wrong},
        "meta": {"id": "s1"},
        "_target_moment": target if target is not None else story.split(". ")[-1],
    }


def test_hard_tombench_rejects_gaze_smile_template():
    story = (
        "Nora hid the watch in the owl box while Claire was downstairs. "
        'Nora caught Owen\'s eye, smiled toward the side table, and asked, "Isn\'t that box cheerful?"'
    )
    row = _hard_tombench_row(
        story,
        "Prompt Owen to bring the box holding the watch",
        ["Ask Owen whether the box looks cheerful", "Joke with Owen about the box design", "Ask Owen to move the box aside"],
        target='Nora caught Owen\'s eye, smiled toward the side table, and asked, "Isn\'t that box cheerful?"',
    )
    assert _validate_synthesized_question(row, "ToMBench", difficulty="hard") == (
        "gaze_smile_template_cue_rewrite_with_assigned_evidence_channel"
    )


def test_hard_tombench_rejects_whimsical_decoy_and_lone_hedge():
    story = "A goofy frog umbrella hung by the door. Nora read the revised schedule."
    row = _hard_tombench_row(
        story,
        "She expects the meeting at noon",
        ["She expects the meeting at ten", "She expects the meeting at two", "She expects the meeting at four"],
    )
    assert _validate_synthesized_question(row, "ToMBench", difficulty="hard") == (
        "whimsical_decoy_object_remove_amusement_red_herring"
    )

    story = "Nora read the first page of the revised schedule."
    row = _hard_tombench_row(
        story,
        "She is unsure whether the meeting moved",
        ["She is certain the meeting is at ten", "She is certain the meeting is at two", "She is certain it was cancelled"],
    )
    assert _validate_synthesized_question(row, "ToMBench", difficulty="hard") == (
        "single_hedged_option_match_certainty_style_across_options"
    )


def test_tombench_rejects_option_with_unseen_named_entity():
    story = "Nora read the first page of the revised schedule."
    row = _hard_tombench_row(
        story,
        "She thinks the meeting is at noon",
        ["She thinks Miriam cancelled it", "She thinks the meeting is at two", "She thinks the meeting is at four"],
    )
    assert _validate_synthesized_question(row, "ToMBench", difficulty="hard") == (
        "option_introduces_entity_absent_from_story"
    )


def test_hard_prompt_rotates_evidence_channel_and_forbids_templates():
    from feedback.prompts import _EVIDENCE_CHANNELS

    report = {"dimension": "d", "primary_cognitive_operation": "pragmatic_inference", "_meta": {"lang": "en"}}
    p0 = build_stage2_generation_from_report_prompt(report, "ToMBench", variant_index=0, target_difficulty="hard")
    p1 = build_stage2_generation_from_report_prompt(report, "ToMBench", variant_index=1, target_difficulty="hard")
    assert _EVIDENCE_CHANNELS[0] in p0 and _EVIDENCE_CHANNELS[1] not in p0
    assert _EVIDENCE_CHANNELS[1] in p1
    assert "catches eye / glances toward X / smiles" in p0
    assert "never invent a new character" in p0


def test_synthesis_covers_every_report_before_second_variant(monkeypatch):
    import feedback.stage3_synthesis as s3

    seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode, desc):
            return [None for _ in prompts]

    def fake_prompt(**kwargs):
        seen.append((kwargs["report"]["id"], kwargs["variant_index"]))
        return "p"

    monkeypatch.setattr(s3.runner, "create_llm_client", lambda cfg: FakeClient())
    monkeypatch.setattr(s3, "build_stage2_generation_from_report_prompt", fake_prompt)
    reports = [{"id": i, "_meta": {"lang": "en"}} for i in range(3)]
    s3.synthesize_from_reports(reports, "ToMBench", {}, samples_per_report=2, max_retries=1)
    assert seen == [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]


def test_difficulty_gate_rejects_easy_question_and_retries_with_too_easy_feedback(monkeypatch, tmp_path):
    import feedback.stage3_synthesis as s3
    from types import SimpleNamespace

    story = "Maya read the first page of the revised schedule."
    prompts_seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode, desc):
            prompts_seen.extend(prompts)
            q = ToMBenchQuestionFlat(
                reasoning_trap_plan="plan",
                target_moment=story,
                story=story,
                question="When does Maya expect the meeting? A. At noon B. At ten C. At two D. At four",
                correct_letter="A",
                meta_ability="false_belief",
                meta_id="x",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    class FakeGate:
        model_name = "qwen3.8-flash"
        k = 4

        def __init__(self):
            self.calls = 0

        def evaluate(self, rows, dataset_name):
            self.calls += 1
            correct = 4 if self.calls == 1 else 1
            return {r["meta"]["id"]: {"correct": correct, "total": 4, "solve_rate": correct / 4} for r in rows}

        def passes(self, stats):
            return stats["solve_rate"] <= 0.75

    monkeypatch.setattr(s3.runner, "create_llm_client", lambda cfg: FakeClient())
    gate = FakeGate()
    log_file = tmp_path / "gate.jsonl"
    rows, stats = s3.synthesize_from_reports(
        [{"dimension": "d", "primary_cognitive_operation": "belief_state_update", "_meta": {"lang": "en"}}],
        "ToMBench", {}, samples_per_report=1, max_retries=2,
        target_difficulty="hard", difficulty_gate=gate, gate_log_file=log_file,
    )

    assert len(rows) == 1 and stats["difficulty_gate_rejected"] == 1
    assert "Previous Attempt Was Too Easy" in prompts_seen[1]
    assert "4/4 correct by the target model" in prompts_seen[1]
    log = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [entry["passed"] for entry in log] == [False, True]


def test_difficulty_gate_drops_question_still_easy_after_last_round(monkeypatch):
    import feedback.stage3_synthesis as s3
    from types import SimpleNamespace

    story = "Maya read the first page of the revised schedule."

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode, desc):
            q = ToMBenchQuestionFlat(
                target_moment=story, story=story,
                question="When does Maya expect the meeting? A. At noon B. At ten C. At two D. At four",
                correct_letter="A", meta_ability="false_belief", meta_id="x",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    class AlwaysEasyGate:
        model_name, k = "qwen3.8-flash", 4

        def evaluate(self, rows, dataset_name):
            return {r["meta"]["id"]: {"correct": 4, "total": 4, "solve_rate": 1.0} for r in rows}

        def passes(self, stats):
            return stats["solve_rate"] <= 0.75

    monkeypatch.setattr(s3.runner, "create_llm_client", lambda cfg: FakeClient())
    rows, stats = s3.synthesize_from_reports(
        [{"dimension": "d", "_meta": {"lang": "en"}}], "ToMBench", {},
        samples_per_report=1, max_retries=2, target_difficulty="hard", difficulty_gate=AlwaysEasyGate(),
    )
    assert rows == [] and stats["difficulty_gate_rejected"] == 2


def test_difficulty_gate_scores_with_eval_pipeline(monkeypatch):
    import feedback.difficulty_gate as dg
    from src.llm.client import LLMResponse

    class FakeContentClient:
        def batch_generate(self, prompts, desc="", system_prompts=None):
            return [LLMResponse(content="\boxed{A}", reasoning="") for _ in prompts]

    monkeypatch.setattr(dg.runner, "create_content_client", lambda cfg: FakeContentClient())
    gate = dg.DifficultyGate({"model_name": "qwen3.8-flash", "api_key": "k", "api_url": "u"}, k=4)
    row = {
        "story": "s", "question": "q",
        "answer": {"correct_answers": ["right"], "wrong_answers": ["w1", "w2", "w3"]},
        "meta": {"id": "synthetic_tombench_000_0_0", "lang": "en"},
    }
    stats = gate.evaluate([row], "ToMBench")["synthetic_tombench_000_0_0"]
    assert stats["total"] == 4 and 0 <= stats["correct"] <= 4
    assert gate.passes({"correct": 3, "total": 4, "solve_rate": 0.75})
    assert not gate.passes({"correct": 4, "total": 4, "solve_rate": 1.0})


def test_difficulty_gate_does_not_count_missing_or_unparseable_answers_as_wrong(monkeypatch):
    import feedback.difficulty_gate as dg

    row = {
        "story": "Maya saw the clock.",
        "question": "What did Maya see?",
        "answer": {"correct_answers": ["The clock"], "wrong_answers": ["The door", "A bell", "A lamp"]},
        "meta": {"id": "clock", "lang": "en"},
    }
    responses = ["\\boxed{A}", "\\boxed{B}", None, "No answer available."]

    class FakeContentClient:
        def batch_generate(self, prompts, desc="", system_prompts=None):
            from src.llm.client import LLMResponse

            assert len(prompts) == 1
            return [LLMResponse(content=responses.pop(0), reasoning="")]

    monkeypatch.setattr(dg.runner, "create_content_client", lambda cfg: FakeContentClient())
    # Keep the production judge and gate; fix the option positions for these four responses.
    monkeypatch.setattr(
        "src.evaluation.prediction.build_option_bundle",
        lambda *args, **kwargs: (
            {"A": "The clock", "B": "The door", "C": "A bell", "D": "A lamp"},
            ["A"], ["B", "C", "D"], 0,
        ),
    )
    gate = dg.DifficultyGate(
        {"model_name": "mock", "api_key": "k", "api_url": "u"},
        k=4, min_solve_rate=0.25, max_solve_rate=0.75,
    )
    stats = gate.evaluate([row], "ToMBench")["clock"]
    assert not gate.passes(stats)
    assert gate.rejection_reason(stats) == "missing_eval_stats"
    assert stats["total"] == 2


def test_synthesis_prompt_treats_incomplete_gate_scoring_as_a_retry_not_a_difficulty_signal():
    from feedback.prompts import build_stage2_generation_from_report_prompt

    prompt = build_stage2_generation_from_report_prompt(
        {"dimension": "belief"}, "ToMBench", target_count=1, target_difficulty="hard",
        previous_question={"story": "Previous draft", "gate_reason": "missing_eval_stats"},
    )
    assert "Previous Attempt Could Not Be Scored" in prompt
    assert "Previous Attempt Was Too Easy" not in prompt


def test_diagnosis_prompt_preserves_cot_head_and_tail_and_sanitizes_anti_patterns():
    from feedback.prompts import build_batch_diagnosis_prompt, _sanitize_report_items

    head = "HEAD_MARKER " + ("A" * 350)
    middle = "MIDDLE_FILLER " * 60
    tail = "TAIL_FINAL_BELIEF_ERROR " + ("Z" * 100)
    prompt = build_batch_diagnosis_prompt(
        [{"_actual_prompt": "Q?", "_wrong_reasoning": head + middle + tail, "_wrong_answers": ["B"], "_gold_answers": ["A"]}],
        "Belief: Content false beliefs",
        "ToMBench",
    )
    assert "HEAD_MARKER" in prompt
    assert "TAIL_FINAL_BELIEF_ERROR" in prompt
    assert "[middle truncated]" in prompt
    assert "NEVER prescribe explicit narrator belief/mental-state verbs" in prompt

    items = [
        "Use a glance and smile cue to hint at the hidden item.",
        "Make the correct answer 'pick one at random'.",
        "Enforce 'almost none != 0' when counting items.",
        "Place a genuine physical timing gap before the second inspection.",
    ]
    assert _sanitize_report_items(items) == [items[-1]]


def test_stage2_cyclic_sampling_prevents_quota_starvation_and_boosts_high_error_dims():
    from collections import Counter
    from feedback.stage2_diagnosis import sample_bad_cases_weighted
    from feedback.prompts import resolve_variant_difficulty

    cases = [{"sample_idx": 1, "_difficulty": 2}, {"sample_idx": 2, "_difficulty": 1}]
    sampled = sample_bad_cases_weighted(cases, n_samples=10, random_seed=7)
    assert len(sampled) == 10
    assert {c["sample_idx"] for c in sampled} == {1, 2}

    report = {
        "dimension": "Knowledge: Knowledge-attention links",
        "difficulty_distribution": {"easy": 0.2, "medium": 0.5, "hard": 0.3},
        "difficulty_policy": "weighted",
        "_meta": {"dim_error_rate": 0.65, "hard_dimension_error_rate": 0.55, "hard_dimension_weight": 0.85},
    }
    picked = [resolve_variant_difficulty(report, variant_index=i % 5, schedule_index=i) for i in range(20)]
    assert Counter(picked)["hard"] >= 17


def test_stage3_prompt_encodes_review72_rules_and_rotates_by_schedule_index():
    from feedback.prompts import (
        _EVIDENCE_CHANNELS,
        _NAME_POOL_HINTS,
        build_stage2_generation_from_report_prompt,
    )

    report = {"dimension": "Knowledge: Information-knowledge links", "primary_cognitive_operation": "information_access", "_meta": {"lang": "zh"}}
    p_a = build_stage2_generation_from_report_prompt(
        report, "ToMBench", variant_index=0, schedule_index=0, target_difficulty="hard", lang="zh",
    )
    p_b = build_stage2_generation_from_report_prompt(
        report, "ToMBench", variant_index=0, schedule_index=3, target_difficulty="hard", lang="zh",
    )
    assert _EVIDENCE_CHANNELS[0] in p_a
    assert _EVIDENCE_CHANNELS[3] in p_b and _EVIDENCE_CHANNELS[0] not in p_b
    assert _NAME_POOL_HINTS["zh"][0] in p_a
    assert _NAME_POOL_HINTS["zh"][3] in p_b
    assert "NEVER narrate the queried mental state" in p_a
    assert "0.80x-1.20x" in p_a
    assert "bundle two independent claims" in p_a


def test_stage3_bilingual_validators_footer_strip_and_metadata_preservation(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3

    q = ToMBenchQuestionFlat(
        target_moment="程悦看向桌上的罐子。",
        story="程悦看向桌上的罐子。",
        question=(
            "许文预期罐子里装的是什么？ "
            "A. Room B. 里的咖啡豆 "
            "B. 燕麦片 "
            "C. 绿茶包\n请选择正确答案。 "
            "D. 红茶包"
        ),
        correct_letter="A",
        meta_ability="theory_of_mind",
        meta_id="s1",
    )
    stored = q.to_storage_dict()
    assert stored["answer"]["correct_answers"] == ["Room B. 里的咖啡豆"]
    assert "请选择正确答案" not in stored["answer"]["wrong_answers"][1]

    zh_leak = {
        "story": "顾清离开后，沈舟换了标签，顾清误以为里面还是红茶。",
        "question": "顾清以为里面是什么？",
        "answer": {"correct_answers": ["红茶"], "wrong_answers": ["绿茶", "花茶", "白茶"]},
        "_target_moment": "顾清误以为里面还是红茶。",
    }
    assert _validate_synthesized_question(zh_leak, "ToMBench", difficulty="hard") == (
        "explicit_isolation_signpost_detected_rewrite_boundaries_implicitly"
    )

    zh_gaze = {
        "story": "顾清与沈舟对视一眼后微笑着指了指茶杯，问大家要不要加茶。",
        "question": "顾清的真实意图是什么？",
        "answer": {"correct_answers": ["提醒收拾茶杯"], "wrong_answers": ["夸奖茶杯好看", "询问茶水温度", "推荐新款茶叶"]},
        "_target_moment": "顾清与沈舟对视一眼后微笑着指了指茶杯，问大家要不要加茶。",
    }
    assert _validate_synthesized_question(zh_gaze, "ToMBench", difficulty="hard") == (
        "gaze_smile_template_cue_rewrite_with_assigned_evidence_channel"
    )

    meta_long = {
        "story": "Two jars stood on the shelf.",
        "question": "Which jar does she mean?",
        "answer": {
            "correct_answers": ["Cannot tell which jar; she must pick at random"],
            "wrong_answers": [
                "The left terracotta jar on the top",
                "The blue ceramic jar on the middle",
                "The green glass jar on the bottom",
            ],
        },
        "_target_moment": "Two jars stood on the shelf.",
    }
    assert _validate_synthesized_question(meta_long, "ToMBench", difficulty="hard") == (
        "indeterminacy_meta_option_longer_than_distractors"
    )

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            item = ToMBenchQuestionFlat(
                target_moment="沈舟把茶叶罐放回最上层。",
                story="顾清看到标签后走了出去，沈舟把茶叶罐放回最上层。",
                question="顾清认为罐子里是什么？",
                correct_letter="A",
                options={"A": "花茶", "B": "绿茶", "C": "红茶", "D": "白茶"},
                meta_ability="theory_of_mind",
                meta_difficulty="hard",
                meta_id="s1",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[item])) for _ in prompts]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    rows, stats = synthesize_from_reports(
        reports=[{
            "dimension": "Belief: Content false beliefs__zh",
            "primary_cognitive_operation": "belief_state_update",
            "_meta": {"dimension": "Belief: Content false beliefs__zh", "lang": "zh"},
        }],
        dataset_name="ToMBench",
        synthesis_llm_config={"model_name": "test"},
        samples_per_report=1,
        max_retries=1,
        target_difficulty="hard",
    )
    assert stats["succeeded"] == 1
    assert rows[0]["meta"]["dimension"] == ["Belief: Content false beliefs__zh"]
    assert rows[0]["meta"]["report_dimension"] == "Belief: Content false beliefs__zh"
    assert rows[0]["meta"]["primary_cognitive_operation"] == "belief_state_update"
    assert rows[0]["meta"]["difficulty"] == "hard"


def test_difficulty_gate_band_rejects_zero_solve_missing_stats_and_retries(monkeypatch, tmp_path):
    import feedback.difficulty_gate as dg
    import feedback.stage3_synthesis as stage3
    from types import SimpleNamespace

    gate = dg.build_difficulty_gate({
        "enabled": True,
        "k": 4,
        "min_solve_rate": 0.125,
        "max_solve_rate": 0.75,
        "fail_open": False,
        "llm": {"model_name": "checkpoint-124", "api_key": "k", "api_url": "u"},
    })
    assert gate is not None
    assert not gate.passes(None)
    assert gate.rejection_reason(None) == "missing_eval_stats"
    assert not gate.passes({"correct": 0, "total": 4, "solve_rate": 0.0})
    assert gate.rejection_reason({"correct": 0, "total": 4, "solve_rate": 0.0}) == "too_hard_or_unanswerable"
    assert gate.passes({"correct": 2, "total": 4, "solve_rate": 0.5})
    assert not gate.passes({"correct": 4, "total": 4, "solve_rate": 1.0})

    story = "Maya read the first page of the revised schedule."
    prompts_seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            prompts_seen.extend(prompts)
            q = ToMBenchQuestionFlat(
                reasoning_trap_plan="plan",
                target_moment=story,
                story=story,
                question="When does Maya expect the meeting? A. At noon B. At ten C. At two D. At four",
                correct_letter="A",
                meta_ability="false_belief",
                meta_id="x",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    calls = {"n": 0}

    def fake_evaluate(rows, dataset_name):
        calls["n"] += 1
        correct = 0 if calls["n"] == 1 else 2
        return {r["meta"]["id"]: {"correct": correct, "total": 4, "solve_rate": correct / 4} for r in rows}

    gate.evaluate = fake_evaluate
    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    log_file = tmp_path / "gate_band.jsonl"
    rows, stats = stage3.synthesize_from_reports(
        [{"dimension": "d", "primary_cognitive_operation": "belief_state_update", "_meta": {"lang": "en"}}],
        "ToMBench", {}, samples_per_report=1, max_retries=2,
        target_difficulty="hard", difficulty_gate=gate, gate_log_file=log_file,
    )
    assert len(rows) == 1 and stats["difficulty_gate_rejected"] == 1
    assert "Unanswerable / Broken" in prompts_seen[1]
    assert "0/4 correct by the target model" in prompts_seen[1]
    log = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [entry["reason"] for entry in log] == ["too_hard_or_unanswerable", None]


def test_filter_pipeline_guards_all_failed_and_repair_prompts_enforce_symmetry():
    import pandas as pd
    from filter.pipeline import _assign_one, assign_labels
    from filter.repair.repair_prompts import REPAIR_EASY_PROMPT, REPAIR_UNANSWERABLE_PROMPT

    assert _assign_one("all_failed", True, True, allow_all_failed_as_hard=True) == ("shortcut", "shortcut")
    assert _assign_one("all_failed", True, False, allow_all_failed_as_hard=False) == ("bad", "unanswerable")
    assert _assign_one("all_failed", True, False, allow_all_failed_as_hard=True) == ("hard", None)

    input_df = pd.DataFrame([
        {"story": "s1", "question": "q1", "answer": {"correct_answers": ["a"], "wrong_answers": ["b", "c", "d"]}, "meta": {"id": "id_1"}},
    ])
    passk_df = pd.DataFrame([{"sample_id": "id_1", "pass_at_k": 0.0, "bucket": "all_failed"}])
    ans_df = pd.DataFrame([{"sample_id": "id_1", "label": "answerable", "reason": "ok", "answerable": True}])
    shortcut_df = pd.DataFrame(columns=["sample_id", "no_story_pass", "no_question_pass", "no_options_pass", "is_shortcut"])
    labels_df = assign_labels(input_df, passk_df, ans_df, shortcut_df, iter_n=1, allow_all_failed_as_hard=False)
    assert labels_df.loc[0, "label"] == "bad"
    assert labels_df.loc[0, "repair_type"] == "unanswerable"

    assert "NEVER use narrator epistemic spoilers" in REPAIR_EASY_PROMPT
    assert "No Distractor-Killing Patches" in REPAIR_EASY_PROMPT
    assert "0.80x-1.20x" in REPAIR_EASY_PROMPT
    assert "factually true or practically superior" in REPAIR_UNANSWERABLE_PROMPT


def test_too_easy_retry_prompt_enforces_topological_escalation_not_reskinning():
    prompt = build_stage2_generation_from_report_prompt(
        {
            "dimension": "Belief: Content false beliefs",
            "primary_cognitive_operation": "belief_state_update",
            "_meta": {"lang": "en"},
        },
        "ToMBench",
        target_difficulty="hard",
        previous_question={
            "story": "Old story.",
            "question": "Old question?",
            "answer": {"correct_answers": ["A"], "wrong_answers": ["B", "C", "D"]},
            "gate_reason": "too_easy",
            "solver_result": "4/4 correct by checkpoint-124",
        },
    )
    assert "No Structural Isomorphism" in prompt
    assert "Counter-Directional Partial Cue" in prompt
    assert "No Distractor-Killing Patches" in prompt
    assert "No Front-Loaded Explanatory Parables" in prompt
    assert "Explicit Retry Delta in `reasoning_trap_plan`" in prompt
    assert "Use a completely different story scenario" not in prompt


def test_stage3_rejects_shared_leading_claim_and_numeric_fraction_gloss():
    shared_prefix = {
        "story": "White box had 12 pairs left.",
        "question": "White asked what Chen feels and why.",
        "answer": {
            "correct_answers": ["心里发沉，因为三百度那箱几乎没动，老人多半没来"],
            "wrong_answers": [
                "心里发沉，因为她觉得自己备货备多了",
                "心里发沉，因为她担心老人们回家不戴",
                "心里发沉，因为她觉得白璐只是客套话",
            ],
        },
        "_target_moment": "White box had 12 pairs left.",
    }
    assert _validate_synthesized_question(shared_prefix, "ToMBench", difficulty="hard") == (
        "all_options_share_identical_leading_claim_use_2x2_orthogonal_options"
    )

    orthogonal_ok = dict(shared_prefix)
    orthogonal_ok["answer"] = {
        "correct_answers": ["心里发沉，因为三百度那箱几乎没动，老人多半没来"],
        "wrong_answers": [
            "暗自庆幸，因为三百度余货不多且都能退回厂家",
            "心里发沉，因为她担心老人们回家后很快搁置不戴",
            "轻松满足，因为登记的五十八位老人全都配上了",
        ],
    }
    assert _validate_synthesized_question(orthogonal_ok, "ToMBench", difficulty="hard") is None

    numeric_gloss = {
        "story": "Forty meals were listed.",
        "question": "How many soft meals does Han expect?",
        "answer": {
            "correct_answers": ["他估计约有十七八份，略少于一半"],
            "wrong_answers": [
                "他估计约有二十二份，超过了一半",
                "他估计正好有二十份，恰好是一半",
                "他估计约有十二份，不到三分之一",
            ],
        },
        "_target_moment": "Forty meals were listed.",
    }
    assert _validate_synthesized_question(numeric_gloss, "ToMBench", difficulty="hard") == (
        "numeric_options_contain_fraction_gloss_use_bare_estimates"
    )

    bare_ok = dict(numeric_gloss)
    bare_ok["answer"] = {
        "correct_answers": ["约十七八份"],
        "wrong_answers": ["约二十二份", "约二十份", "约十二份"],
    }
    assert _validate_synthesized_question(bare_ok, "ToMBench", difficulty="hard") is None


def test_synthesis_enables_thinking_on_retry_rounds(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3
    from feedback.prompts import SYNTHESIS_FORMAT_REGISTRY

    seen_thinking = []
    story = "Maya left her notebook on the desk before going out."

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            q = ToMBenchQuestionFlat(
                reasoning_trap_plan="plan",
                target_moment=story,
                story=story,
                question="What does Maya think? A. On desk B. In bag C. On chair D. In bin",
                correct_letter="A",
                meta_ability="false_belief",
                meta_id="s1",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    def fake_create(cfg):
        seen_thinking.append(cfg.get("enable_thinking"))
        return FakeClient()

    class GateOnce:
        model_name = "checkpoint-124"
        k = 4

        def __init__(self):
            self.calls = 0

        def evaluate(self, rows, dataset_name):
            self.calls += 1
            c = 4 if self.calls == 1 else 2
            return {r["meta"]["id"]: {"correct": c, "total": 4, "solve_rate": c / 4} for r in rows}

        def passes(self, stats):
            return stats["solve_rate"] <= 0.75

    monkeypatch.setattr(stage3.runner, "create_llm_client", fake_create)
    rows, _ = stage3.synthesize_from_reports(
        [{"dimension": "d", "primary_cognitive_operation": "belief_state_update", "_meta": {"lang": "en"}}],
        "ToMBench",
        {"model_name": "claude-opus-5-5", "enable_thinking": False, "retry_enable_thinking": True},
        samples_per_report=1,
        max_retries=2,
        target_difficulty="hard",
        difficulty_gate=GateOnce(),
    )
    assert len(rows) == 1
    assert seen_thinking == [True, True]

    seen_thinking.clear()
    rows_disabled, _ = stage3.synthesize_from_reports(
        [{"dimension": "d", "primary_cognitive_operation": "belief_state_update", "_meta": {"lang": "en"}}],
        "ToMBench",
        {"model_name": "claude-opus-5-5", "enable_thinking": False, "retry_enable_thinking": False},
        samples_per_report=1,
        max_retries=2,
        target_difficulty="hard",
        difficulty_gate=GateOnce(),
    )
    assert len(rows_disabled) == 1
    assert seen_thinking == [False, False]
    assert "counter-directional" in ToMBenchQuestionFlat.model_fields["reasoning_trap_plan"].description
    assert "new topological hop" in SYNTHESIS_FORMAT_REGISTRY["ToMBench"]["json_skeleton"]["questions"][0]["reasoning_trap_plan"]


def test_difficulty_gate_extracts_deshuffled_tail_cot_and_representative_trace(monkeypatch):
    import feedback.difficulty_gate as dg
    from src.llm.client import LLMResponse

    row = {
        "story": "Maya set her bag on the chair before leaving.",
        "question": "Where does Maya think her bag is?",
        "answer": {"correct_answers": ["On the chair"], "wrong_answers": ["In the locker", "Under the desk", "By the door"]},
        "meta": {"id": "bag_1", "lang": "en"},
    }
    long_prefix = "HEAD_NOISE_" * 120
    tail_a = "TAIL_SHORTCUT_A: Since locker was locked, Maya assumes On the chair."
    tail_b = "TAIL_LONG_B: Detailed check -> On the chair."
    responses = [
        LLMResponse(content=r"\boxed{B}", reasoning=long_prefix + tail_a),
        LLMResponse(content=r"\boxed{C}", reasoning=tail_b),
    ]
    option_bundles = [
        ({"A": "In the locker", "B": "On the chair", "C": "Under the desk", "D": "By the door"}, ["B"], ["A", "C", "D"], 0),
        ({"A": "Under the desk", "B": "In the locker", "C": "On the chair", "D": "By the door"}, ["C"], ["A", "B", "D"], 1),
    ]

    class FakeContentClient:
        def batch_generate(self, prompts, desc="", system_prompts=None):
            return [responses.pop(0)]

    monkeypatch.setattr(dg.runner, "create_content_client", lambda cfg: FakeContentClient())
    monkeypatch.setattr("src.evaluation.prediction.build_option_bundle", lambda *a, **kw: option_bundles.pop(0))

    gate = dg.DifficultyGate(
        {"model_name": "checkpoint-124", "api_key": "k", "api_url": "u"},
        k=2, min_solve_rate=0.5, max_solve_rate=0.5,
    )
    stats = gate.evaluate([row], "ToMBench")["bag_1"]
    assert stats["correct"] == 2 and stats["total"] == 2
    assert stats["selected_option_counts"] == {"On the chair": 2}
    trace = stats["solver_trace"]
    assert trace is not None
    assert trace["selected_option_text"] == "On the chair"
    assert trace["selected_letters"] == ["C"]
    assert trace["option_map"]["C"] == "On the chair"
    assert "TAIL_LONG_B" in trace["reasoning_tail"]

    # Also verify tail truncation on long single trace
    long_only = dg._format_trace_entry(
        {"options": {"A": "On the chair"}},
        {"is_correct": True, "extracted": "A"},
        max_tail_chars=50,
    )
    assert long_only["selected_option_text"] == "On the chair"
    truncated = dg._format_trace_entry(
        {"options": {"A": "On the chair"}, "pred": {"reasoning": ("X" * 100) + "FINAL_DECISION_TAIL", "content": r"\boxed{A}"}},
        {"is_correct": True, "extracted": "A"},
        max_tail_chars=40,
        trace_mode="tail_truncate",
    )
    assert "earlier reasoning omitted" in truncated["reasoning_tail"]
    assert "FINAL_DECISION_TAIL" in truncated["reasoning_tail"]
    assert "XXXXX" in truncated["reasoning_tail"] and len(truncated["reasoning_tail"]) < 100


def test_difficulty_gate_supports_anchor_tail_truncate_and_prompt_summary_modes(monkeypatch):
    import feedback.difficulty_gate as dg
    from src.llm.client import LLMResponse

    # 1. anchor mode: slices cleanly at sentence boundary where option comparison starts, and keeps full content up to 1500 chars
    story_reasoning = (
        "First I trace the initial setup in detail and track all three rooms carefully. "
        "Second paragraph summarizes who entered when. "
        "Looking at the options: Option A fails because the key moved; Option B matches Maya's belief."
    )
    long_content = ("Full explanation sentence. " * 25) + r"\boxed{B}"
    anchor_entry = dg._format_trace_entry(
        {"options": {"A": "Locker", "B": "Chair"}, "pred": {"reasoning": story_reasoning, "content": long_content}},
        {"is_correct": True, "extracted": "B"},
        max_tail_chars=90,
        trace_mode="anchor",
    )
    assert anchor_entry["trace_mode"] == "anchor"
    assert anchor_entry["reasoning_tail"].startswith("...[earlier reasoning omitted]...\nLooking at the options:")
    assert len(anchor_entry["content"]) > 400  # preserves full content beyond tail_truncate's 400-char cap

    # 2. tail_truncate mode: preserves exact fixed tail behavior and 400-char content cap
    trunc_entry = dg._format_trace_entry(
        {"options": {"A": "Locker", "B": "Chair"}, "pred": {"reasoning": story_reasoning, "content": long_content}},
        {"is_correct": True, "extracted": "B"},
        max_tail_chars=60,
        trace_mode="tail_truncate",
    )
    assert trunc_entry["trace_mode"] == "tail_truncate"
    assert len(trunc_entry["content"]) == 403
    assert trunc_entry["reasoning_tail"] == "...[earlier reasoning omitted]...\n" + story_reasoning[-60:]

    # 3. prompt_summary mode: appends summary instruction to evaluation prompt and extracts [Summary] into prompt
    prompts_seen = []

    class FakeClient:
        def batch_generate(self, prompts, desc="", system_prompts=None):
            prompts_seen.extend(prompts)
            return [
                LLMResponse(
                    content="[Summary]: Option A contradicts timing; Option B matches Maya's belief.\n\\boxed{B}",
                    reasoning=story_reasoning,
                )
            ]

    monkeypatch.setattr(dg.runner, "create_content_client", lambda cfg: FakeClient())
    monkeypatch.setattr(
        "src.evaluation.prediction.build_option_bundle",
        lambda *a, **kw: ({"A": "Locker", "B": "Chair", "C": "Desk", "D": "Door"}, ["B"], ["A", "C", "D"], 0),
    )
    gate = dg.build_difficulty_gate({
        "enabled": True,
        "k": 1,
        "min_solve_rate": 0.0,
        "max_solve_rate": 0.5,
        "trace_mode": "prompt_summary",
        "llm": {"model_name": "checkpoint-124", "api_key": "k", "api_url": "u"},
    })
    assert gate is not None
    stats = gate.evaluate(
        [{
            "story": "Maya left.",
            "question": "Where?",
            "answer": {"correct_answers": ["Chair"], "wrong_answers": ["Locker", "Desk", "Door"]},
            "meta": {"id": "m1", "lang": "en"},
        }],
        "ToMBench",
    )["m1"]
    assert "[Summary]:" in prompts_seen[0]
    assert stats["solver_trace"]["trace_mode"] == "prompt_summary"
    assert stats["solver_trace"]["summary"] == "Option A contradicts timing; Option B matches Maya's belief."
    prompt = build_stage2_generation_from_report_prompt(
        {"dimension": "d", "primary_cognitive_operation": "belief_state_update", "_meta": {"lang": "en"}},
        "ToMBench",
        target_difficulty="hard",
        previous_question={
            "story": "Maya left.", "question": "Where?",
            "answer": {"correct_answers": ["Chair"], "wrong_answers": ["Locker", "Desk", "Door"]},
            "gate_reason": "too_easy",
            "solver_result": "1/1 correct by checkpoint-124",
            "solver_trace": stats["solver_trace"],
            "selected_option_counts": stats["selected_option_counts"],
        },
    )
    assert "Trace Mode" in prompt and "prompt_summary" in prompt
    assert "Solver Explicit Summary" in prompt
    assert "Option A contradicts timing; Option B matches Maya's belief." in prompt


def test_retry_prompt_injects_deshuffled_solver_cot_and_anti_drift_rules():
    for reason in ("too_easy", "too_hard_or_unanswerable"):
        prompt = build_stage2_generation_from_report_prompt(
            {
                "dimension": "Emotion: Hidden emotions",
                "primary_cognitive_operation": "emotion_attribution",
                "_meta": {"lang": "en"},
            },
            "ToMBench",
            target_difficulty="hard",
            previous_question={
                "story": "Old story.",
                "question": "Old question?",
                "answer": {"correct_answers": ["Sad"], "wrong_answers": ["Worried", "Relieved", "Angry"]},
                "gate_reason": reason,
                "solver_result": "4/4 correct by checkpoint-124" if reason == "too_easy" else "0/4 correct by checkpoint-124",
                "selected_option_counts": {"Worried": 4} if reason == "too_hard_or_unanswerable" else {"Sad": 4},
                "solver_trace": {
                    "is_correct": reason == "too_easy",
                    "selected_letters": ["C"],
                    "selected_option_text": "Sad" if reason == "too_easy" else "Worried",
                    "option_map": {"A": "Angry", "B": "Relieved", "C": "Sad", "D": "Worried"},
                    "reasoning_tail": "...[earlier reasoning omitted]...\nMedic left so check cancelled -> pick C.",
                    "content": r"\boxed{C}",
                },
            },
        )
        assert "Target Solver's Reasoning Trace on the Rejected Draft" in prompt
        assert "Shuffled Option Mapping for This Rollout" in prompt
        assert "A: Angry | B: Relieved | C: Sad | D: Worried" in prompt
        assert "Medic left so check cancelled -> pick C." in prompt
        assert "Do NOT play whack-a-mole" in prompt
        assert prompt.count("Medic left so check cancelled -> pick C.") == 1


def test_report_sanitizer_preserves_negated_guardrails_and_expands_binary_mcq():
    from feedback.prompts import _sanitize_report_items

    legacy_spoilers = [
        "At least one relevant agent must respond in a way that confirms or disambiguates the implied intention without stating it explicitly.",
        "Use a glance and smile cue to hint at the hidden item.",
        "Make the correct answer 'pick one at random'.",
        "Enforce 'almost none != 0' when counting items.",
    ]
    assert _sanitize_report_items(legacy_spoilers) == []

    valid_guardrails = [
        "The story must end at the queried utterance or act. No later reply, action, or acceptance by any agent may confirm or disambiguates the intention.",
        "Nothing after the utterance, such as a listener's reply, a search, or a discovery, may confirm or disambiguate the answer.",
        "The covert exchange must happen privately between Agent A and Agent B through a non-verbal or coded channel other than glances or smiles.",
        "Gaze, smiles, and tone descriptions are not allowed.",
        "The story ends at the moment of the utterance, without relying on any subsequent reaction or verbal confirmation.",
        "故事在 Agent A 接收信号后立即结束，不出现任何后续回应或确认性反应，答案只能由此前的证据推出。",
        "问题只询问说服策略这一层，不同时询问情绪结果或后续行为，避免复合提问。",
        "Seed caveat: in both seeds, a later reaction helps disambiguate. New items must make the nomination intention inferable before the queried exchange.",
        "Container X carries a content label naming Object X; Agent A opens it, confirms Object X is absent, and reseals it.",
        "Plausible-range distractor ignoring the observer's confirmed subtotal.",
        "Disambiguate it structurally with an explicit temporal anchor before the decisive event.",
        "Intermediate-location distractor attracts a model that misses a later move.",
    ]
    assert _sanitize_report_items(valid_guardrails) == valid_guardrails

    report = {
        "dimension": "Non-Literal Communication: Involuntary lies",
        "primary_cognitive_operation": "causal_reasoning",
        "common_error_patterns": ["Agent A confuses sincerity with factual truth."],
        "required_distractor_logic": [
            "'Yes' must attract models that reason 'Agent A tells the truth', conflating sincerity with accuracy."
        ],
        "hard_constraints": [
            valid_guardrails[1],
            valid_guardrails[2],
            "For 4-choice MCQ synthesis, expand any binary ('Yes'/'No', 'True'/'False') seed options referenced in this report into 4 distinct, parallel proposition options.",
        ],
        "_meta": {"lang": "en"},
    }
    prompt = build_stage2_generation_from_report_prompt(report, "ToMBench", target_difficulty="hard")
    assert "other than glances or smiles" in prompt
    assert "Nothing after the utterance" in prompt
    assert "expand them into 4 distinct, parallel proposition/explanation options" in prompt


def test_option_grounding_accepts_plural_weekdays_and_months_and_reports_ungrounded_token():
    from feedback.stage3_synthesis import _find_ungrounded_option_entity

    draft_saturdays = {
        "story": (
            "Every Monday at the Harbor Ledger, Sylvia, the city editor, initials each change on the pitch board "
            "before the planning meeting, and this week she initialed two of Damon's: his flood-damage pitch, struck "
            "through with Warren's name written beside it, and a new card in Damon's hand reading 'Ferry closure, the "
            "one I dropped last spring for desk shifts.' On Wednesday the weekend rota came back with Damon's name in "
            "the Saturday desk slot again, the only day the ferry crews had agreed to talk on the record. Tessa, back "
            "from two days at the courthouse, stopped by Sylvia's office and said Damon had told her, 'The desk can't "
            "run short on a Saturday, so the reporting can wait,' adding that his flood notes were still spread across "
            "his desk. Sylvia told Warren she would speak to Damon herself and tell him that both things count: "
            "keeping the desk covered and the story he pitched for himself. Warren nodded and carried the flood folder "
            "back to his own desk. Sylvia signed off the page-three proofs, sent them down to layout, and pulled up "
            "the Saturday rota on her screen. Then she walked to Damon's desk, moved a stack of flood clippings aside, "
            "and sat on the corner of it."
        ),
        "question": "As Sylvia sits down at Damon's desk, which approach best fits what she told Warren she would say, given what she knows about Damon?",
        "answer": {
            "correct_answers": [
                "She tells him the desk needs his steady Saturdays, and the ferry closure he dropped last spring deserves its turn."
            ],
            "wrong_answers": [
                "She tells him the desk can easily run short one Saturday, so the worry he gave Tessa is unfounded.",
                "She tells him the desk needs his steady Saturdays, and the flood-damage piece on his desk deserves its turn.",
                "She moves his Saturday desk slot on the rota over to Warren, so that the ferry day is already cleared.",
            ],
        },
        "_target_moment": "Then she walked to Damon's desk, moved a stack of flood clippings aside, and sat on the corner of it.",
    }
    assert _validate_synthesized_question(draft_saturdays, "ToMBench", difficulty="hard") is None

    draft_fridays = {
        "story": (
            "Sylvia, the metro editor, signs off the newsroom's room bookings each week, and every Friday since November "
            "the small archive room, where the county stores its old flood maps, has been booked from four to six under "
            "Tessa's name. On Monday Warren, the deputy editor, handed Sylvia the new rota: Tessa had put herself down "
            "for every weekend breaking-news shift through March, plus the election-night liveblog. When Sylvia brought "
            "up the river-flooding feature Tessa had pitched last autumn, which was shelved the week Damon went on "
            "leave and Tessa took over his desk, Warren shook his head and said Tessa had told him, 'That river piece "
            "is dead, forget it,' while she emptied the pitch folder that same week. Damon, back from leave and "
            "reading the rota over Warren's shoulder, said Tessa had told him the liveblog was the shift everyone in "
            "the building fights for. Sylvia told Warren she would talk to Tessa herself and tell her that the desk "
            "needs reporters it can rely on, but that every reporter also needs one piece that is truly her own. Warren "
            "nodded, signed the overtime sheet, and went down to the print room. Sylvia printed the rota, laid it face "
            "down on her desk, and called Tessa into her office."
        ),
        "question": "Based on what Sylvia knows, which approach best fits the message she told Warren she would give Tessa?",
        "answer": {
            "correct_answers": [
                "She tells Tessa the desk relies on her, and the river feature she keeps researching on Fridays deserves its own slot."
            ],
            "wrong_answers": [
                "She tells Tessa the desk relies on her, and the election-night liveblog Damon praised is a piece to make her own.",
                "She skips the talk and crosses Tessa's name off the March weekend shifts on Warren's printed rota herself.",
                "She tells Tessa the desk relies on her, and since Tessa called the river piece dead, a fresh pitch can be her own.",
            ],
        },
        "_target_moment": "Sylvia printed the rota, laid it face down on her desk, and called Tessa into her office.",
    }
    assert _validate_synthesized_question(draft_fridays, "ToMBench", difficulty="hard") is None

    unseen_person = dict(draft_saturdays)
    unseen_person["answer"] = {
        "correct_answers": draft_saturdays["answer"]["correct_answers"],
        "wrong_answers": [
            "She tells him Miriam already took the Saturday desk shift so he can leave.",
            draft_saturdays["answer"]["wrong_answers"][1],
            draft_saturdays["answer"]["wrong_answers"][2],
        ],
    }
    assert _find_ungrounded_option_entity(
        unseen_person["story"],
        unseen_person["answer"]["correct_answers"] + unseen_person["answer"]["wrong_answers"],
    ) == "Miriam"
    assert _validate_synthesized_question(unseen_person, "ToMBench", difficulty="hard") == (
        "option_introduces_entity_absent_from_story"
    )


def test_stage3_preserves_gate_cot_trace_when_subsequent_rewrite_fails_validation(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3

    story_valid = (
        "Sylvia checked the Monday rota for Denver while Damon carried the field-course keys to Tessa."
    )
    story_bad_draft = (
        "Sylvia checked the Monday rota for Denver while Damon carried the field-course keys to Tessa."
    )
    prompts_seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            prompts_seen.extend(prompts)
            round_n = len(prompts_seen)
            if round_n == 1:
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 1 plan",
                    target_moment=story_valid,
                    story=story_valid,
                    question=(
                        "What does Sylvia say? "
                        "A. Both lab and Denver "
                        "B. Only lab "
                        "C. Only Denver "
                        "D. Only field"
                    ),
                    correct_letter="A",
                    meta_ability="social_inference",
                    meta_id="s1",
                )
            elif round_n == 2:
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 2 plan",
                    target_moment=story_bad_draft,
                    story=story_bad_draft,
                    question=(
                        "What does Sylvia say? "
                        "A. Ask Miriam about Denver "
                        "B. Only lab "
                        "C. Only Denver "
                        "D. Only field"
                    ),
                    correct_letter="A",
                    meta_ability="social_inference",
                    meta_id="s1",
                )
            else:
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 3 plan",
                    target_moment=story_valid,
                    story=story_valid,
                    question=(
                        "What does Sylvia say? "
                        "A. Mention both the lab rota and Denver "
                        "B. Mention only the lab rota on Monday "
                        "C. Mention only the Tessa keys on Monday "
                        "D. Mention only the Damon notes on Monday"
                    ),
                    correct_letter="A",
                    meta_ability="social_inference",
                    meta_id="s1",
                )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    class GateRound1EasyThenAccept:
        model_name = "checkpoint-93"
        k = 4

        def __init__(self):
            self.calls = 0

        def evaluate(self, rows, dataset_name):
            self.calls += 1
            if self.calls == 1:
                return {
                    r["meta"]["id"]: {
                        "correct": 4,
                        "total": 4,
                        "solve_rate": 1.0,
                        "selected_option_counts": {"Both lab and Denver": 4},
                        "solver_trace": {
                            "trace_mode": "anchor",
                            "is_correct": True,
                            "selected_letters": ["A"],
                            "selected_option_text": "Both lab and Denver",
                            "option_map": {"A": "Both lab and Denver", "B": "Only lab", "C": "Only Denver", "D": "Only field"},
                            "reasoning_tail": "...[earlier reasoning omitted]...\nROUND1_SHORTCUT_TRACE: pick A.",
                            "content": r"\boxed{A}",
                        },
                    }
                    for r in rows
                }
            return {r["meta"]["id"]: {"correct": 2, "total": 4, "solve_rate": 0.5} for r in rows}

        def passes(self, stats):
            return stats["solve_rate"] <= 0.75

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    rows, stats = stage3.synthesize_from_reports(
        [{"dimension": "Desire: Desires influence on actions", "primary_cognitive_operation": "social_inference", "_meta": {"lang": "en"}}],
        "ToMBench",
        {"model_name": "claude-opus-5-5"},
        samples_per_report=1,
        max_retries=3,
        target_difficulty="hard",
        difficulty_gate=GateRound1EasyThenAccept(),
    )

    assert stats["succeeded"] == 1 and len(rows) == 1
    assert len(prompts_seen) == 3
    # Round 3 prompt must retain Round 1's CoT trace AND report Round 2's validation failure + Miriam + draft
    assert "Previous Attempt Was Too Easy" in prompts_seen[2]
    assert "ROUND1_SHORTCUT_TRACE: pick A." in prompts_seen[2]
    assert "Additional Structural Validation Failure on Intermediate Rewrite" in prompts_seen[2]
    assert "Miriam" in prompts_seen[2]
    assert "Ask Miriam about Denver" in prompts_seen[2]
    assert prompts_seen[2] != prompts_seen[1]


def test_stage3_rotates_variant_topology_and_injects_sibling_anti_isomorphism(monkeypatch):
    from types import SimpleNamespace
    from feedback.prompts import _VARIANT_TOPOLOGY_DIRECTIVES
    import feedback.stage3_synthesis as stage3

    report = {
        "dimension": "Knowledge: Information-knowledge links__zh",
        "primary_cognitive_operation": "information_access",
        "_meta": {"lang": "zh"},
    }
    p0 = build_stage2_generation_from_report_prompt(report, "ToMBench", variant_index=0, target_difficulty="hard", lang="zh")
    p1 = build_stage2_generation_from_report_prompt(report, "ToMBench", variant_index=1, target_difficulty="hard", lang="zh")
    p2 = build_stage2_generation_from_report_prompt(report, "ToMBench", variant_index=2, target_difficulty="hard", lang="zh")
    assert _VARIANT_TOPOLOGY_DIRECTIVES[0] in p0 and _VARIANT_TOPOLOGY_DIRECTIVES[1] not in p0
    assert _VARIANT_TOPOLOGY_DIRECTIVES[1] in p1 and _VARIANT_TOPOLOGY_DIRECTIVES[2] not in p1
    assert _VARIANT_TOPOLOGY_DIRECTIVES[2] in p2 and _VARIANT_TOPOLOGY_DIRECTIVES[0] not in p2

    # Verify new cot-retry-01 anti-shortcut rules are present in the corresponding prompts
    assert "at least 4 units away from the midpoint" in p0
    assert "4-stage 'glass wall/door" in p0
    p_soc = build_stage2_generation_from_report_prompt(
        {"dimension": "d", "primary_cognitive_operation": "social_inference", "_meta": {"lang": "en"}},
        "ToMBench",
        target_difficulty="hard",
    )
    assert "at least TWO (ideally three) options match BOTH halves" in p_soc
    p_emo = build_stage2_generation_from_report_prompt(
        {"dimension": "d", "primary_cognitive_operation": "emotion_attribution", "_meta": {"lang": "en"}},
        "ToMBench",
        target_difficulty="hard",
    )
    assert "NEVER let 3 of 4 causal clauses be objectively false" in p_emo

    prompts_seen = []

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            prompts_seen.extend(prompts)
            idx = len(prompts_seen)
            story = f"周日早班清点后，陆安核对了第{idx}号货架的标签。"
            q = ToMBenchQuestionFlat(
                reasoning_trap_plan=f"UNIQUE_TRAP_PLAN_{idx}",
                target_moment=story,
                story=story,
                question=f"第{idx}题：陆安认为货架上有多少箱？ A. 十箱以内 B. 二十箱左右 C. 三十箱以上 D. 五十箱以上",
                correct_letter="A",
                meta_ability="information_access",
                meta_id=f"s{idx}",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    rows, stats = stage3.synthesize_from_reports(
        [report],
        "ToMBench",
        {"model_name": "claude-opus-5-5"},
        samples_per_report=2,
        max_retries=1,
        target_difficulty="hard",
    )
    assert stats["succeeded"] == 2 and len(rows) == 2
    assert len(prompts_seen) == 2
    assert "Sibling Variants Already Generated for This Report" not in prompts_seen[0]
    assert "Sibling Variants Already Generated for This Report" in prompts_seen[1]
    assert "UNIQUE_TRAP_PLAN_1" in prompts_seen[1]
    assert all("_reasoning_trap_plan" not in r for r in rows)


def test_difficulty_gate_returns_all_rollout_traces(monkeypatch):
    from types import SimpleNamespace
    import feedback.difficulty_gate as dg

    monkeypatch.setattr(dg.runner, "create_content_client", lambda cfg: SimpleNamespace())

    def fake_predict(samples, dataset_name, client, k, protocol="cot"):
        return [
            {
                "sample_id": samples[0]["sample_id"],
                "prompt_type": "mcq_single",
                "options": {"A": "Right", "B": "Wrong"},
                "pred": {"reasoning": f"Rollout {i} reasoning.", "content": r"\boxed{A}" if i < 3 else r"\boxed{B}"},
            }
            for i in range(k)
        ]

    def fake_judge(records):
        return [
            {"is_correct": i < 3, "extracted": "A" if i < 3 else "B", "error_reason": None if i < 3 else "wrong_answer"}
            for i in range(len(records))
        ]

    monkeypatch.setattr(dg, "predict_records", fake_predict)
    monkeypatch.setattr(dg, "judge_repeat", fake_judge)

    gate = dg.DifficultyGate({"model_name": "ckpt", "api_key": "k"}, k=4, min_solve_rate=0.25, max_solve_rate=0.75)
    row = {
        "story": "S.",
        "question": "Q?",
        "answer": {"correct_answers": ["Right"], "wrong_answers": ["Wrong", "W2", "W3"]},
        "meta": {"id": "s_rollout", "lang": "en"},
    }
    stats = gate.evaluate([row], "ToMBench")["s_rollout"]
    assert stats["correct"] == 3 and stats["total"] == 4
    assert len(stats["rollout_traces"]) == 4
    assert sum(1 for t in stats["rollout_traces"] if t["is_correct"]) == 3
    assert sum(1 for t in stats["rollout_traces"] if not t["is_correct"]) == 1


def test_quality_reviewer_prompt_normalization_and_fail_modes(monkeypatch):
    from types import SimpleNamespace
    import feedback.quality_reviewer as qr

    seen_prompts = []

    class FakeReviewerClient:
        def __init__(self, responses):
            self._responses = responses

        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            seen_prompts.extend(prompts)
            return list(self._responses)

    # Non-empty defect_categories forces reject even if raw decision says accept
    inconsistent_accept = qr.QualityReviewDecision(
        decision="accept",
        defect_categories=["competing_interpretation"],
        issues=["Sub-zone sign does not bar watching from outside."],
        revision_guidance="Restrict staying in the studio altogether.",
        summary="Competing literal invitation remains valid.",
    )
    monkeypatch.setattr(
        qr.runner,
        "create_llm_client",
        lambda cfg: FakeReviewerClient([SimpleNamespace(content=inconsistent_accept)]),
    )
    reviewer = qr.QualityReviewer({"model_name": "reviewer-model", "api_key": "k"})
    verdicts = reviewer.review_batch(
        [
            {
                "row": {
                    "story": "Studio pottery story.",
                    "question": "What is Gu Qing's intention?",
                    "answer": {"correct_answers": ["Hint to leave"], "wrong_answers": ["Invite to watch", "W2", "W3"]},
                    "meta": {"lang": "zh", "difficulty": "hard"},
                    "_reasoning_trap_plan": "PLAN_MARKER_256",
                },
                "report": {
                    "dimension": "Intention: Intentions explanations__zh",
                    "primary_cognitive_operation": "pragmatic_inference",
                    "hard_constraints": ["Must rule out literal interpretation."],
                },
                "gate_stats": {
                    "correct": 3,
                    "total": 4,
                    "solve_rate": 0.75,
                    "rollout_traces": [
                        {"is_correct": False, "selected_option_text": "Invite to watch", "reasoning_tail": "ROLLOUT_TAIL_WATCH"}
                    ],
                },
                "sibling_questions": [{"question": "Sibling Q?", "_reasoning_trap_plan": "SIBLING_PLAN_0"}],
            }
        ],
        "ToMBench",
    )
    assert verdicts[0]["decision"] == "reject"
    assert verdicts[0]["defect_categories"] == ["competing_interpretation"]
    assert "PLAN_MARKER_256" in seen_prompts[0]
    assert "ROLLOUT_TAIL_WATCH" in seen_prompts[0]
    assert "SIBLING_PLAN_0" in seen_prompts[0]
    assert "Scope of Report Constraints" in seen_prompts[0]
    assert "Report Design Blueprint" in seen_prompts[0]

    # Empty response respects fail_open=False vs fail_open=True
    monkeypatch.setattr(qr.runner, "create_llm_client", lambda cfg: FakeReviewerClient([SimpleNamespace(content=None)]))
    strict_reviewer = qr.QualityReviewer({"model_name": "r", "api_key": "k"}, fail_open=False)
    lenient_reviewer = qr.QualityReviewer({"model_name": "r", "api_key": "k"}, fail_open=True)
    sample = [{"row": {"story": "S", "question": "Q", "answer": {}, "meta": {}}, "report": {}}]
    assert strict_reviewer.review_batch(sample, "ToMBench")[0]["decision"] == "error"
    assert lenient_reviewer.review_batch(sample, "ToMBench")[0]["decision"] == "accept"


def test_stage3_quality_reviewer_rejects_defective_candidate_and_preserves_critique_and_cot_on_retry(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3
    from feedback.stage3_synthesis import ToMBenchQuestionFlat

    prompts_seen = []
    story_valid = "After closing the studio, Sylvia placed the spare clay jars inside the locked cabinet."
    story_ungrounded = "After closing the studio, Sylvia asked Miriam about the spare clay jars."

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            prompts_seen.extend(prompts)
            attempt = len(prompts_seen)
            if attempt == 1:
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 1 plan",
                    target_moment=story_valid,
                    story=story_valid,
                    question=(
                        "What does Sylvia expect? "
                        "A. Fewer than 34 jars remain "
                        "B. Exactly 34 jars remain "
                        "C. More than 34 jars remain "
                        "D. Exactly 14 jars remain"
                    ),
                    correct_letter="A",
                    meta_ability="pragmatic_inference",
                    meta_id="s1",
                )
            elif attempt == 2:
                # Intermediate rewrite introduces an ungrounded entity so structural validation rejects it
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 2 plan",
                    target_moment=story_ungrounded,
                    story=story_ungrounded,
                    question=(
                        "What does Sylvia say? "
                        "A. Ask Miriam about the cabinet "
                        "B. Ask Damon about the cabinet "
                        "C. Ask Tessa about the cabinet "
                        "D. Ask Warren about the cabinet"
                    ),
                    correct_letter="A",
                    meta_ability="pragmatic_inference",
                    meta_id="s1",
                )
            else:
                q = ToMBenchQuestionFlat(
                    reasoning_trap_plan="round 3 fixed plan",
                    target_moment=story_valid,
                    story=story_valid,
                    question=(
                        "What does Sylvia do? "
                        "A. Lock the studio doors before counting "
                        "B. Leave the cabinet open for evening class "
                        "C. Hand the studio key to the supplier "
                        "D. Move the jars onto the front table"
                    ),
                    correct_letter="A",
                    meta_ability="pragmatic_inference",
                    meta_id="s1",
                )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    class FakeDifficultyGate:
        model_name = "checkpoint-93"
        k = 4

        def evaluate(self, rows, dataset_name):
            return {
                r["meta"]["id"]: {
                    "correct": 3,
                    "total": 4,
                    "solve_rate": 0.75,
                    "selected_option_counts": {"Fewer than 34": 3, "Exactly 34": 1},
                    "solver_trace": {
                        "trace_mode": "anchor",
                        "is_correct": True,
                        "selected_letters": ["A"],
                        "selected_option_text": "Fewer than 34 jars remain",
                        "reasoning_tail": "SOLVER_BYPASS_TRACE_413: used unclosed morning sales.",
                        "content": r"\boxed{A}",
                    },
                    "rollout_traces": [],
                }
                for r in rows
            }

        def passes(self, stats):
            return 0.25 <= stats["solve_rate"] <= 0.75

    class FakeQualityReviewer:
        model_name = "opus-reviewer"

        def __init__(self):
            self.calls = 0

        def review_batch(self, items, dataset_name):
            self.calls += 1
            if self.calls == 1:
                return [
                    {
                        "decision": "reject",
                        "defect_categories": ["quantifier_or_boundary_ambiguity", "cot_shortcut_bypass"],
                        "issues": ["Uses +/-1 boundary on 'almost none' and solver bypassed stale whiteboard check."],
                        "revision_guidance": "Use a >=4-unit margin and close intermediate sales.",
                        "summary": "Rejected due to +/-1 quantifier edge and CoT shortcut.",
                    }
                    for _ in items
                ]
            return [
                {
                    "decision": "accept",
                    "defect_categories": [],
                    "issues": [],
                    "revision_guidance": "",
                    "summary": "Cleanly determinable with no shortcuts.",
                }
                for _ in items
            ]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    out_file = tmp_path / "candidates.jsonl"
    gate_log = tmp_path / "gate.jsonl"
    rows, stats = stage3.synthesize_from_reports(
        [{"dimension": "Knowledge: Information-knowledge links__zh", "primary_cognitive_operation": "pragmatic_inference", "_meta": {"lang": "en"}}],
        "ToMBench",
        {"model_name": "claude-opus-5-5"},
        samples_per_report=1,
        max_retries=3,
        output_file=out_file,
        target_difficulty="hard",
        difficulty_gate=FakeDifficultyGate(),
        gate_log_file=gate_log,
        quality_reviewer=FakeQualityReviewer(),
    )

    assert stats["succeeded"] == 1 and len(rows) == 1
    assert stats["difficulty_gate_rejected"] == 0
    assert stats["quality_review_rejected"] == 1
    assert len(prompts_seen) == 3

    # Round 2 retry receives reviewer critique + Round 1 solver CoT
    assert "Failed Content Quality Review" in prompts_seen[1]
    assert "quantifier_or_boundary_ambiguity" in prompts_seen[1]
    assert "SOLVER_BYPASS_TRACE_413" in prompts_seen[1]

    # Round 3 retry retains Round 1 critique + CoT AND Round 2 structural validation error
    assert "Failed Content Quality Review" in prompts_seen[2]
    assert "SOLVER_BYPASS_TRACE_413" in prompts_seen[2]
    assert "Additional Structural Validation Failure on Intermediate Rewrite" in prompts_seen[2]
    assert "Damon" in prompts_seen[2]

    # gate_log records both the rejected review and the final accepted entry
    gate_entries = [json.loads(line) for line in gate_log.read_text(encoding="utf-8").splitlines()]
    assert len(gate_entries) == 2
    assert gate_entries[0]["passed"] is False
    assert gate_entries[0]["reason"] == "quality_review_rejected"
    assert gate_entries[0]["quality_review"]["defect_categories"] == [
        "quantifier_or_boundary_ambiguity",
        "cot_shortcut_bypass",
    ]
    assert gate_entries[1]["passed"] is True
    assert gate_entries[1]["quality_review"]["decision"] == "accept"
    assert len(out_file.read_text(encoding="utf-8").splitlines()) == 1


def test_stage3_quality_reviewer_without_difficulty_gate(monkeypatch):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3
    from feedback.stage3_synthesis import ToMBenchQuestionFlat

    calls = 0

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            nonlocal calls
            calls += 1
            story = f"Before opening the shop, Nadia spoke to Jonah beside the blue tin on attempt {calls}."
            q = ToMBenchQuestionFlat(
                reasoning_trap_plan=f"plan {calls}",
                target_moment=story,
                story=story,
                question=(
                    "What does Nadia mean? "
                    "A. She wants Jonah to wait outside "
                    "B. She wants Jonah to stay for dinner "
                    "C. She forgot to bring the shop keys "
                    "D. She already packed the blue tin"
                ),
                correct_letter="A",
                meta_ability="pragmatic_inference",
                meta_id=f"s{calls}",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[q])) for _ in prompts]

    class RejectFirstReviewer:
        model_name = "opus-reviewer"

        def __init__(self):
            self.round = 0

        def review_batch(self, items, dataset_name):
            self.round += 1
            if self.round == 1:
                return [{
                    "decision": "reject",
                    "defect_categories": ["competing_interpretation"],
                    "issues": ["Door rule does not prevent staying outside."],
                    "revision_guidance": "Close the loophole.",
                    "summary": "Ambiguous.",
                }]
            return [{
                "decision": "accept",
                "defect_categories": [],
                "issues": [],
                "revision_guidance": "",
                "summary": "OK.",
            }]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    rows, stats = stage3.synthesize_from_reports(
        [{"dimension": "Intention: Intentions explanations", "primary_cognitive_operation": "pragmatic_inference", "_meta": {"lang": "en"}}],
        "ToMBench",
        {"model_name": "claude-opus-5-5"},
        samples_per_report=1,
        max_retries=2,
        target_difficulty="hard",
        difficulty_gate=None,
        quality_reviewer=RejectFirstReviewer(),
    )
    assert stats["succeeded"] == 1
    assert stats["quality_review_rejected"] == 1
    assert "attempt 2" in rows[0]["story"]


def test_build_quality_reviewer_from_config():
    from feedback.quality_reviewer import build_quality_reviewer

    assert build_quality_reviewer(None) is None
    assert build_quality_reviewer({"enabled": False}) is None
    reviewer = build_quality_reviewer({
        "enabled": True,
        "fail_open": True,
        "max_traces": 2,
        "llm": {
            "model_name": "claude-opus-5-5",
            "api_url": "https://example.test/v1",
            "api_key": "secret-qr",
        },
    })
    assert reviewer is not None
    assert reviewer.model_name == "claude-opus-5-5"
    assert reviewer.fail_open is True
    assert reviewer.max_traces == 2


def test_emobench_dimension_key_preserves_finegrained_eu_and_ea_buckets():
    eu_en = get_dimension_key(
        {
            "subset": "emotional_understanding",
            "language": "en",
            "coarse_category": "complex_emotions",
            "finegrained_category": "emotion_transition",
            "dimension": ["emotional_understanding", "emotion_recognition", "complex_emotions", "emotion_transition"],
        },
        "EmoBench",
    )
    eu_zh = get_dimension_key(
        {
            "subset": "emotional_understanding",
            "language": "zh",
            "coarse_category": "",
            "finegrained_category": "",
            "dimension": ["emotional_understanding", "emotion_recognition", "personal_beliefs_and_experiences", "persona"],
        },
        "EmoBench",
    )
    ea_en = get_dimension_key(
        {
            "subset": "emotional_application",
            "language": "en",
            "question_subtype": "Response",
            "dimension": ["emotional_application", "Personal-Others", "Response"],
        },
        "EmoBench",
    )
    ea_zh = get_dimension_key(
        {
            "subset": "emotional_application",
            "language": "zh",
            "question_subtype": "",
            "dimension": ["emotional_application", "Social-Self", "Action"],
        },
        "EmoBench",
    )

    assert eu_en == "EU__complex_emotions__emotion_transition"
    assert eu_zh == "EU__personal_beliefs_and_experiences__persona__zh"
    assert ea_en == "EA__Personal-Others__Response"
    assert ea_zh == "EA__Social-Self__Action__zh"


def test_sombench_report_allocation_excludes_zero_share_qtypes():
    dim_counts = {
        "1.1.1__Q1__zh": 5,
        "1.1.2__Q2__zh": 20,
        "1.1.3__Q3__zh": 30,
        "1.1.4__Q4__zh": 50,
    }
    allocations = allocate_sombench_reports_by_qtype(
        dim_counts,
        total_reports=40,
        qtype_shares={"Q1": 0.15, "Q2": 0.35, "Q3": 0.50, "Q4": 0.0},
    )
    assert sum(allocations.values()) == 40
    assert "1.1.4__Q4__zh" not in allocations
    assert allocations["1.1.3__Q3__zh"] > allocations["1.1.2__Q2__zh"] > allocations["1.1.1__Q1__zh"]


def test_stage1_excludes_q4_q1_base_and_mislabeled_tombench_seeds(tmp_path):
    from feedback.stage1_load_predictions import load_bad_cases_from_predictions

    som_dir = tmp_path / "results" / "SoMBench" / "m1" / "exp_1"
    som_dir.mkdir(parents=True)
    som_rows = [
        {
            "sample_index": 0, "sample_id": "s0", "repeat": 0, "prompt_type": "mcq_single",
            "story": "s", "question": "q", "correct_answers": ["A"], "wrong_answers": ["B"],
            "correct_letters": ["A"], "raw_prediction": "\\boxed{B}",
            "meta": {"dim": "1.1.1", "qtype": "Q1", "variant": "base", "lang": "zh"},
        },
        {
            "sample_index": 1, "sample_id": "s1", "repeat": 0, "prompt_type": "mcq_single",
            "story": "s", "question": "q", "correct_answers": ["A"], "wrong_answers": ["B"],
            "correct_letters": ["A"], "raw_prediction": "\\boxed{B}",
            "meta": {"dim": "1.1.1", "qtype": "Q1", "variant": "varA", "lang": "zh"},
        },
        {
            "sample_index": 2, "sample_id": "s2", "repeat": 0, "prompt_type": "open",
            "story": "s", "question": "q", "correct_answers": ["ref"], "wrong_answers": [],
            "correct_letters": [], "raw_prediction": "wrong",
            "meta": {"dim": "1.1.1", "qtype": "Q4", "variant": "base", "lang": "zh", "q4_reference": ["ref"]},
        },
    ]
    (som_dir / "prediction.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in som_rows) + "\n", encoding="utf-8"
    )

    out_som = load_bad_cases_from_predictions(
        dataset_name="SoMBench",
        predictions_root=str(tmp_path / "results"),
        models=[{"name": "m1", "exp": "1"}],
        output_dir=str(tmp_path / "bad_cases"),
        exclude_qtypes=["Q4"],
        exclude_qtype_variants={"Q1": ["base"]},
    )
    loaded_som = [json.loads(line) for line in (out_som / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["sample_idx"] for c in loaded_som] == [1]
    som_stats = json.loads((out_som / "dim_stats.json").read_text(encoding="utf-8"))
    assert list(som_stats.keys()) == ["1.1.1__Q1__zh"]

    tom_dir = tmp_path / "results" / "ToMBench" / "m1" / "exp_1"
    tom_dir.mkdir(parents=True)
    tom_rows = [
        {
            "sample_index": 0, "sample_id": "t0", "repeat": 0, "prompt_type": "mcq_single",
            "story": "s", "question": "q", "correct_answers": ["A"], "wrong_answers": ["B"],
            "correct_letters": ["A"], "raw_prediction": "\\boxed{B}",
            "meta": {"ability": "Sequence false beliefs", "filename": "Unexpected-Outcome-Test.jsonl", "lang": "en"},
        },
        {
            "sample_index": 1, "sample_id": "t1", "repeat": 0, "prompt_type": "mcq_single",
            "story": "s", "question": "q", "correct_answers": ["A"], "wrong_answers": ["B"],
            "correct_letters": ["A"], "raw_prediction": "\\boxed{B}",
            "meta": {"ability": "Faux pas", "filename": "Faux-pas-Recognition-Test.jsonl", "lang": "en"},
        },
    ]
    (tom_dir / "prediction.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tom_rows) + "\n", encoding="utf-8"
    )
    out_tom = load_bad_cases_from_predictions(
        dataset_name="ToMBench",
        predictions_root=str(tmp_path / "results"),
        models=[{"name": "m1", "exp": "1"}],
        output_dir=str(tmp_path / "bad_cases"),
        clean_known_seed_defects=True,
    )
    loaded_tom = [json.loads(line) for line in (out_tom / "bad_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["sample_idx"] for c in loaded_tom] == [1]


def test_stage3_validator_supports_hard_sombench_emobench_and_fantom():
    from feedback.stage3_synthesis import FanToMQuestionFlat, SoMBenchQ3ContrastiveSet, SoMBenchQ3ContrastiveVariant

    # SoMBench Q1 / Q2 (1-correct) / Q3 pass under difficulty="hard" without target_moment
    assert _validate_synthesized_question({
        "story": "①林深在会议室看到日程表更新。②唐宁提前离开。",
        "question": "唐宁如何理解会议时间？",
        "answer": {"correct_answers": ["仍按旧时间准备"], "wrong_answers": ["按新时间准备", "取消会议", "提前离职"]},
        "meta": {"qtype": "Q1"},
    }, "SoMBench", difficulty="hard") is None

    assert _validate_synthesized_question({
        "story": "①周砚写下备忘。②白璐未查看白板。",
        "question": "以下哪些判断成立？（多选）",
        "answer": {"correct_answers": ["周砚知道调整方案"], "wrong_answers": ["白璐看到调整", "会议提前", "材料丢失", "全员同意"]},
        "meta": {"qtype": "Q2"},
    }, "SoMBench", difficulty="hard") is None

    assert _validate_synthesized_question({
        "story": "①陈屿把钥匙放进抽屉。",
        "question": "请判断：陈屿认为钥匙在抽屉。",
        "answer": {"correct_answers": ["是"], "wrong_answers": ["否", "无法确定"]},
        "meta": {"qtype": "Q3"},
    }, "SoMBench", difficulty="hard") is None

    assert _validate_synthesized_question({
        "story": "①故事",
        "question": "多选",
        "answer": {"correct_answers": ["对1", "对2"], "wrong_answers": ["错1", "错2"]},
        "meta": {"qtype": "Q2"},
    }, "SoMBench", difficulty="hard") == "sombench_q2_requires_5_options_with_1_to_4_correct"

    # EmoBench EU hard emotion requires 6 options (1+5); EA hard requires 4 options (1+3)
    assert _validate_synthesized_question({
        "story": "Miriam spent weeks preparing a prototype only for her teammate to claim credit.",
        "question": "How does Miriam feel?",
        "answer": {"correct_answers": ["Betrayed"], "wrong_answers": ["Angry", "Sad", "Ashamed", "Anxious", "Guilty"]},
        "meta": {"subset": "emotional_understanding", "question_subtype": "emotion"},
    }, "EmoBench", difficulty="hard") is None

    assert _validate_synthesized_question({
        "story": "Miriam spent weeks preparing a prototype.",
        "question": "How does Miriam feel?",
        "answer": {"correct_answers": ["Betrayed"], "wrong_answers": ["Angry", "Sad", "Ashamed"]},
        "meta": {"subset": "emotional_understanding", "question_subtype": "emotion"},
    }, "EmoBench", difficulty="hard") == "emobench_eu_emotion_hard_requires_6_options"

    # FanToM schema preserves fact_question/fact_answer and rejects out-of-story wrong_names
    fantom_item = FanToMQuestionFlat(
        reasoning_trap_plan="Jonah leaves before Nadia reveals the code.",
        story_full="Nadia: Welcome.\nJonah: Gotta step out.\n[Jonah leaves]\nNadia: The locker code is 4821.\nVictor: Got it.",
        fact_question="What is the locker code?",
        fact_answer="4821",
        question="List all participants who know the locker code.",
        correct_names=["Nadia", "Victor"],
        wrong_names=["Jonah"],
        meta_id="f1__infoAccessibilityQA_list__0",
        meta_question_type="infoAccessibilityQA_list",
    ).to_storage_dict()
    assert fantom_item["meta"]["fact_question"] == "What is the locker code?"
    assert fantom_item["meta"]["fact_answer"] == "4821"
    assert _validate_synthesized_question(fantom_item, "FanToM", difficulty="hard") is None

    bad_fantom = FanToMQuestionFlat(
        story_full="Nadia: The locker code is 4821.\nVictor: Got it.",
        fact_question="What is the locker code?",
        fact_answer="4821",
        question="List all participants who know the locker code.",
        correct_names=["Nadia", "Victor"],
        wrong_names=["GhostCharacter"],
        meta_id="f2__infoAccessibilityQA_list__0",
        meta_question_type="infoAccessibilityQA_list",
    ).to_storage_dict()
    assert _validate_synthesized_question(bad_fantom, "FanToM", difficulty="hard") == "fantom_list_option_name_absent_from_story"

    # SoMBench Q3 contrastive set produces counterfactual_group_id rows
    cset = SoMBenchQ3ContrastiveSet(
        variants=[
            SoMBenchQ3ContrastiveVariant(variant_tag="base", story="①原故事", question="判断", correct_verdict="是"),
            SoMBenchQ3ContrastiveVariant(variant_tag="varA", story="①改写故事", question="判断", correct_verdict="否"),
        ],
        meta_dim="1.1.1",
    )
    crows = cset.to_storage_rows()
    assert len(crows) == 2
    assert len({r["meta"]["counterfactual_group_id"] for r in crows}) == 1
    assert [r["answer"]["correct_answers"][0] for r in crows] == ["是", "否"]


def test_emobench_grouped_end_to_end_gate_reviewer_re_gate_and_lsh(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import feedback.stage3_synthesis as stage3
    from feedback.stage4_lsh_filter import deduplicate_internal, filter_candidates
    from tasks.EmoBench.prompt import prepare_samples

    gen_calls = 0

    class FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="auto", desc=""):
            nonlocal gen_calls
            gen_calls += 1
            item = EmoBenchGroupedQuestionFlat(
                reasoning_trap_plan="Conflicting social expectations.",
                story_full=f"Miriam stayed late to finish the report, only for her manager to credit Jonah in public (v{gen_calls}).",
                emotion_question="How does Miriam feel?",
                emotion_correct_answer="Resentful",
                emotion_wrong_answers=["Angry", "Sad", "Ashamed", "Anxious", "Guilty"],
                cause_question="Why does Miriam feel that way?",
                cause_correct_answer="Her manager credited Jonah for her late-night work.",
                cause_wrong_answers=[
                    "Her manager assigned her to another routine sprint.",
                    "Jonah thanked everyone else at the morning briefing.",
                    "The whole quarterly report was postponed to Friday.",
                ],
                meta_id="synthetic_0001",
                meta_coarse_category="complex_emotions",
                meta_finegrained_category="resentment",
                meta_dimension="emotion_recognition",
                meta_language="en",
            )
            return [SimpleNamespace(content=SimpleNamespace(questions=[item])) for _ in prompts]

    class FakeGroupedDifficultyGate:
        model_name = "ckpt-22"
        k = 4

        def __init__(self):
            self.eval_calls = 0

        def evaluate(self, rows, dataset_name):
            self.eval_calls += 1
            # Mimic real EmoBench prepare_samples merging paired_group_id -> sample_id
            samples = prepare_samples([row_to_sample(r) for r in rows])
            return {
                s["sample_id"]: {
                    "correct": 2,
                    "total": 4,
                    "solve_rate": 0.5,
                    "selected_option_counts": {"A": 2, "B": 2},
                    "solver_trace": {
                        "trace_mode": "anchor",
                        "is_correct": True,
                        "selected_letters": ["A"],
                        "selected_option_text": "Resentful",
                        "reasoning_tail": "trace",
                        "content": r"\boxed{A}\n\boxed{B}",
                    },
                    "rollout_traces": [],
                }
                for s in samples
            }

        def passes(self, stats):
            return stats is not None and 0.125 <= stats["solve_rate"] <= 0.75

    reviewed_payloads = []

    class FakeGroupedReviewer:
        model_name = "opus-reviewer"

        def __init__(self):
            self.calls = 0

        def review_batch(self, items, dataset_name):
            self.calls += 1
            reviewed_payloads.append(items)
            if self.calls == 1:
                return [{
                    "decision": "reject",
                    "defect_categories": ["competing_interpretation"],
                    "issues": ["Cause option slightly overlaps."],
                    "revision_guidance": "Tighten cause wording.",
                    "summary": "Needs revision.",
                } for _ in items]
            return [{
                "decision": "accept",
                "defect_categories": [],
                "issues": [],
                "revision_guidance": "",
                "summary": "Accepted.",
            } for _ in items]

    monkeypatch.setattr(stage3.runner, "create_llm_client", lambda cfg: FakeClient())
    gate = FakeGroupedDifficultyGate()
    reviewer = FakeGroupedReviewer()
    gate_log = tmp_path / "gate.jsonl"

    rows, stats = stage3.synthesize_from_reports(
        reports=[{
            "dimension": "EU__complex_emotions__resentment",
            "primary_cognitive_operation": "emotion_attribution",
            "_meta": {"dimension": "EU__complex_emotions__resentment", "lang": "en"},
        }],
        dataset_name="EmoBench",
        synthesis_llm_config={"model_name": "claude-opus-5-5"},
        samples_per_report=1,
        max_retries=3,
        target_difficulty="hard",
        difficulty_gate=gate,
        gate_log_file=gate_log,
        quality_reviewer=reviewer,
    )

    assert stats["succeeded"] == 2  # emotion + cause rows
    assert len({r["meta"]["paired_group_id"] for r in rows}) == 1
    assert rows[0]["meta"]["paired_group_id"] == "synthetic_emobench_000_0"
    # Reviewer saw both emotion and cause rows
    assert len(reviewed_payloads[0][0]["rows"]) == 2
    # Revised candidate went back through DifficultyGate after QualityReviewer rejection
    assert gate.eval_calls == 2
    entries = [json.loads(line) for line in gate_log.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert entries[0]["re_gated_after_review"] is False
    assert entries[1]["re_gated_after_review"] is True
    assert entries[1]["passed"] is True

    # Stage 4 LSH tests: use real datasketch if available, else a deterministic exact-Jaccard shim
    try:
        from datasketch import MinHashLSH  # type: ignore
    except ImportError:
        import sys
        import types

        class _FakeMinHash:
            def __init__(self, num_perm: int = 128):
                self.tokens = set()

            def update(self, b: bytes):
                self.tokens.add(b)

            def jaccard(self, other: "_FakeMinHash") -> float:
                union = len(self.tokens | other.tokens)
                return len(self.tokens & other.tokens) / union if union else 0.0

        class MinHashLSH:  # type: ignore
            def __init__(self, threshold: float = 0.6, num_perm: int = 128):
                self.threshold = threshold
                self.items = {}

            def insert(self, key, mh):
                self.items[key] = mh

            def query(self, mh):
                return [k for k, v in self.items.items() if mh.jaccard(v) >= self.threshold]

        fake_ds = types.ModuleType("datasketch")
        fake_ds.MinHash = _FakeMinHash
        fake_ds.MinHashLSH = MinHashLSH
        monkeypatch.setitem(sys.modules, "datasketch", fake_ds)

    # Stage 4 internal dedup preserves the same-story EU pair
    unique, dups = deduplicate_internal(rows, threshold=0.85)
    assert len(unique) == 2 and len(dups) == 0

    # Stage 4 internal dedup drops duplicate group atomically when an identical second group is appended
    dup_group = [
        {**rows[0], "meta": {**rows[0]["meta"], "id": "dup_e", "paired_group_id": "synthetic_emobench_001_0"}},
        {**rows[1], "meta": {**rows[1]["meta"], "id": "dup_c", "paired_group_id": "synthetic_emobench_001_0"}},
    ]
    unique2, dups2 = deduplicate_internal(rows + dup_group, threshold=0.85)
    assert len(unique2) == 2 and len(dups2) == 2

    # Stage 4 test leakage drops entire group if one member leaks
    from feedback.stage4_lsh_filter import _build_text, _char_ngrams, _make_minhash

    lsh = MinHashLSH(threshold=0.6, num_perm=128)
    leaked_text = _build_text(rows[0])
    lsh.insert("EmoBench::test_0", _make_minhash(leaked_text))
    grams_map = {"EmoBench::test_0": frozenset(_char_ngrams(leaked_text))}
    passed, dropped = filter_candidates(rows, lsh, grams_map, threshold=0.6)
    assert len(passed) == 0
    assert len(dropped) == 2
    assert "group_member_leaked" in dropped[1]["_drop_reason"]


def test_review_defect_category_accepts_dataset_specific_tags():
    from feedback.quality_reviewer import QualityReviewDecision, build_quality_review_prompt

    for dataset, tag in [
        ("EmoBench", "emobench_paired_and_valence"),
        ("SoMBench", "sombench_verdict_and_grounding"),
        ("FanToM", "fantom_participant_access"),
    ]:
        decision = QualityReviewDecision(
            decision="reject",
            defect_categories=[tag],
            issues=["Dataset-specific defect detected"],
            revision_guidance="Fix the dataset-specific defect",
            summary="Rejected due to dataset-specific defect.",
        )
        assert decision.defect_categories == [tag]
        prompt = build_quality_review_prompt({"question": "Q", "story": "S"}, {}, dataset)
        assert tag in prompt


def test_emobench_standalone_ea_clears_hallucinated_paired_group_id(monkeypatch):
    from types import SimpleNamespace
    from feedback.difficulty_gate import _format_trace_entry
    from feedback.stage3_synthesis import EmoBenchQuestionFlat, EmoBenchSynthesisOutput, synthesize_from_reports
    from tasks.EmoBench.prompt import prepare_samples

    def _make_ea(idx: int) -> EmoBenchQuestionFlat:
        return EmoBenchQuestionFlat(
            reasoning_trap_plan=f"Plan {idx}",
            story_full=(
                f"Story {idx}: Maya had promised Lucas to coordinate the community workshop tonight, "
                "but an urgent family clinic call arrived ten minutes before opening while Lucas was already downstairs."
            ),
            question=f"What should Maya do in scenario {idx}?",
            correct_answer="Talk to Lucas directly to rearrange coverage",
            wrong_answer_1="Ignore the issue and leave Lucas waiting",
            wrong_answer_2="Cancel the workshop without telling Maya or Lucas",
            wrong_answer_3="Delegate hosting to a stranger without briefing",
            meta_id=f"item_{idx}",
            meta_question_subtype="Action",
            meta_coarse_category="Social-Self",
            meta_finegrained_category="pressure",
            meta_dimension="Action",
            meta_subset="emotional_application",
            meta_language="en",
            meta_paired_group_id="synthetic_0001",
        )

    outputs = [EmoBenchSynthesisOutput(questions=[_make_ea(0)]), EmoBenchSynthesisOutput(questions=[_make_ea(1)])]

    class _FakeClient:
        def batch_generate_structure(self, prompts, schema, mode="create", desc=""):
            return [SimpleNamespace(content=out) for out in outputs[: len(prompts)]]

    monkeypatch.setattr("feedback.stage3_synthesis.runner.create_llm_client", lambda cfg: _FakeClient())

    reports = [
        {"_meta": {"dimension": "EA__Social-Self__Action", "lang": "en"}, "dimension": "EA__Social-Self__Action"},
        {"_meta": {"dimension": "EA__Personal-Self__Action__zh", "lang": "zh"}, "dimension": "EA__Personal-Self__Action__zh"},
    ]
    rows, _stats = synthesize_from_reports(
        reports=reports,
        dataset_name="EmoBench",
        synthesis_llm_config={"model_name": "fake", "api_key": "fake"},
        samples_per_report=1,
        max_retries=1,
    )
    assert len(rows) == 2
    assert all((r.get("meta") or {}).get("paired_group_id") == "" for r in rows)
    assert rows[1]["meta"]["lang"] == "zh"
    assert rows[1]["meta"]["language"] == "zh"

    prepared = prepare_samples([
        {"sample_id": r["meta"]["id"], "story": r["story"], "question": r["question"], "answer": r["answer"], "meta": r["meta"]}
        for r in rows
    ])
    assert len(prepared) == 2
    assert all((s.get("meta") or {}).get("prompt_type_override") != "mcq_grouped" for s in prepared)

    grouped_entry = _format_trace_entry(
        record={
            "prompt_type": "mcq_grouped",
            "options": None,
            "meta": {
                "sub_questions": [
                    {"options": {"A": "sadness", "B": "joy"}},
                    {"options": {"A": "lost gift", "B": "won prize"}},
                ]
            },
            "pred": {"content": "\\boxed{A}\\boxed{B}", "reasoning": ""},
        },
        result={"is_correct": True, "extracted": ["A", "B"]},
    )
    assert grouped_entry["selected_option_text"] == "sadness | won prize"
