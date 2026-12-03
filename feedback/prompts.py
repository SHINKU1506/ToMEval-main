"""
数据合成Prompt模板

包含：
1. 批量维度诊断 prompt（K 条 bad case → DimensionDiagnosisReport）
2. 从诊断报告合成数据的 prompt（DimensionDiagnosisReport → 新样本）
3. 推理链方法 prompt（7种理论框架，模型自主选择）
"""

import json
import re
from typing import Any, Dict, List, Optional


# ============ 数据集格式注册表 ============
# 每个数据集的格式规范，用于合成时约束输出格式

SYNTHESIS_FORMAT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ToMBench": {
        "story_structure": "string",
        "options_in_question": True,
        "n_correct": 1,
        "n_wrong": None,
        "answer_key": "Correct Answer",
        "schema": "MCQAnswer",
        "meta_ability_field": "ability",
        "meta_required_fields": ["ability", "id", "lang", "qa_index"],
        "description": "4-choice MCQ where options are embedded in the Question text. Answer is a single letter (A/B/C/D).",
        "complexity_hint": (
            "Story: medium uses 3-6 sentences; hard uses 5-8 sentences (100-500 words), "
            "at least 3 named agents, and an everyday social scenario. Hard stories must include "
            "at least two sequential information updates, one neutral intervening action/beat before target_moment, "
            "natural scene-driven access gaps (e.g. a departed agent, a partial message, or visual occlusion — "
            "NEVER meta-signposts like 'working completely alone' or 'without telling anyone', and NEVER narrator "
            "epistemic spoilers like 'assumed', 'mistook', 'unbeknownst to', '误以为', or '不知情'), "
            "one true misleading cue, and balanced single-claim distractors aligned with competing CoT reasoning failures. "
            "Covers: false beliefs, intentions, non-literal communication (faux pas/irony/white lies), second-order beliefs. "
            "Style: natural English prose with varied Western-style names (or natural Chinese prose/names when lang=zh). "
            "Question: asks about one agent's mental state, belief, or intention at one exact moment."
        ),
        "json_skeleton": {
            "questions": [{
                "reasoning_trap_plan": "<brief plan before drafting: (1) partial observation vs hidden updates, (2) why the partial cue points toward a distractor, (3) why each distractor stays physically live without convenience patches, and on retry (4) exact leak in rejected draft + new topological hop added; stripped before storage>",
                "target_moment": "<exact final sentence or utterance that the question targets; story must end with this text>",
                "story": "<complete story text>",
                "question": "<question with A. B. C. D. options embedded>",
                "correct_letter": "A",
                "meta_ability": "theory_of_mind",
                "meta_id": "synthetic_0001",
            }]
        },
    },
    "SocialIQA": {
        "story_structure": "dict_full_story",
        "options_in_question": False,
        "n_correct": 1,
        "n_wrong": 2,
        "answer_key": "Correct_Answer",
        "schema": "MCQAnswer3",
        "meta_ability_field": "dimension",
        "meta_required_fields": ["id", "dataset_source", "dimension", "task_type", "difficulty"],
        "description": "3-choice MCQ. Story is a dict with full_story field. Provide exactly 1 Correct_Answer and 2 Wrong_Answer.",
        "complexity_hint": (
            "SIMPLE everyday scenario. Story: 1-2 short sentences (20-50 words), typically 1-2 agents. "
            "NO formal institution names, NO multi-step information chains. "
            "Question: asks what someone would do/want/feel/react next (xWant/xNeed/xReact/xEffect/xAttr/oWant/oReact/oEffect). "
            "Style: casual commonsense, NOT belief-tracking or ToM. "
            "Wrong answers: plausible everyday alternatives, not absurd."
        ),
        "json_skeleton": {
            "questions": [{
                "story_full": "<story text>",
                "question": "<question text>",
                "correct_answer": "<correct answer>",
                "wrong_answer_1": "<wrong answer 1>",
                "wrong_answer_2": "<wrong answer 2>",
                "meta_id": "synthetic_0001",
                "meta_dimension": "xWant",
                "meta_difficulty": "medium",
            }]
        },
    },
    "BigToM": {
        "story_structure": "dict_full_story",
        "options_in_question": False,
        "n_correct": 1,
        "n_wrong": 1,
        "answer_key": "Correct_Answer",
        "schema": "MCQAnswer2",
        "meta_ability_field": "condition_type",
        "meta_required_fields": ["id", "dataset_source", "condition_type", "dimension"],
        "description": (
            "Binary choice. Story involves an agent's belief state. Provide 1 Correct_Answer and 1 Wrong_Answer. "
            "meta_condition_type MUST match the diagnosed condition type from the report: "
            "forward_belief / backward_belief / forward_action / percept_to_belief / true_belief / false_belief."
        ),
        "complexity_hint": (
            "Story: 3-6 sentences, exactly 2 agents, clear belief-state scenario. "
            "The condition_type determines the question structure:\n"
            "  - false_belief: agent A is absent when object-state changes; ask what A believes\n"
            "  - true_belief: agent A witnesses the change; ask what A believes (correct)\n"
            "  - forward_belief: given events, what will agent believe next\n"
            "  - backward_belief: given agent's current belief, what event caused it\n"
            "  - forward_action: given agent's belief, what action will they take\n"
            "  - percept_to_belief: given agent's perception, what do they believe\n"
            "Wrong answer: what a model outputs when it ignores the agent's perspective and uses world-state truth."
        ),
        "json_skeleton": {
            "questions": [{
                "story_full": "<story text>",
                "question": "<question about belief/action/perception>",
                "correct_answer": "<correct answer from agent's perspective>",
                "wrong_answer": "<wrong answer — uses world-state truth instead of agent's belief>",
                "meta_id": "synthetic_001__backward_belief",
                "meta_condition_type": "backward_belief",
                "meta_dimension": "first_order",
            }]
        },
    },
    "EmoBench": {
        "story_structure": "dict_full_story",
        "options_in_question": False,
        "n_correct": 1,
        "n_wrong": "variable",
        "answer_key": "Correct_Answer",
        "schema": "OpenAnswer",
        "meta_ability_field": "coarse_category",
        "meta_required_fields": ["id", "subset", "language", "question_subtype", "coarse_category", "finegrained_category", "dimension", "choice_texts"],
        "description": "EmoBench single question. Story is plain text. Correct_Answer and wrong answers are full answer texts; provide all choices in meta_choice_texts. For emotional_application, choices are actions or responses, not emotion words.",
        "complexity_hint": (
            "Story: 2-5 sentences (50-200 words), 1-2 agents. "
            "Describes a situation with a clear emotional trigger (goal blocked/achieved, social event, loss/gain). "
            "Question: asks about an emotion, its cause, or an appropriate action/response. "
            "Style: natural emotional narrative. "
            "For emotional_understanding, emotion questions use emotion labels and cause questions use complete causal statements. "
            "For emotional_application, choices are complete actions or responses. "
            "Wrong answers must be plausible but incorrect given the specific situation."
        ),
        "json_skeleton": {
            "questions": [{
                "story_full": "<story text>",
                "question": "<emotion question>",
                "correct_answer": "<correct emotion text>",
                "wrong_answer_1": "<wrong emotion 1>",
                "wrong_answer_2": "<wrong emotion 2>",
                "wrong_answer_3": "<wrong emotion 3 or empty string>",
                "wrong_answer_4": "<wrong emotion 4 or empty string>",
                "wrong_answer_5": "<wrong emotion 5 or empty string>",
                "meta_id": "synthetic_0001",
                "meta_question_subtype": "cause",
                "meta_subset": "emotional_understanding",
                "meta_coarse_category": "<emotion category>",
                "meta_finegrained_category": "<specific emotion>",
                "meta_dimension": "emotion_attribution",
                "meta_choice_texts": ["<correct choice>", "<wrong choice 1>", "<wrong choice 2>"],
            }]
        },
    },
    "EmoBenchGrouped": {
        "story_structure": "string",
        "options_in_question": False,
        "n_correct": 2,
        "n_wrong": "grouped",
        "answer_key": "Correct_Answer",
        "schema": "EmoBenchGrouped",
        "description": "EmoBench emotional_understanding EU pair: generate one 6-choice emotion subquestion (1 correct + 5 near-valence distractors) and one 4-choice cause subquestion (1 correct + 3 distractors) over the same story.",
        "complexity_hint": (
            "Generate two linked questions over one rich emotional scenario (50-200 words, 1-3 agents). "
            "The emotion subquestion MUST have 6 distinct options (1 correct + 5 plausible near-valence emotion labels such as guilt/shame/regret/embarrassment/disappointment) "
            "so the model cannot guess by coarse valence alone. The cause subquestion MUST have 4 distinct options (1 correct + 3 distractors) "
            "explaining the selected emotion without leaking the emotion label into the cause choices or vice versa."
        ),
        "json_skeleton": {"questions": [{
            "reasoning_trap_plan": "<brief plan: emotional trigger, appraisal conflict, and why near-valence emotion distractors stay plausible>",
            "story_full": "<story>",
            "emotion_question": "<emotion question>",
            "emotion_correct_answer": "<emotion>",
            "emotion_wrong_answers": ["<wrong emotion 1>", "<wrong emotion 2>", "<wrong emotion 3>", "<wrong emotion 4>", "<wrong emotion 5>"],
            "cause_question": "<cause question>",
            "cause_correct_answer": "<cause statement>",
            "cause_wrong_answers": ["<wrong cause 1>", "<wrong cause 2>", "<wrong cause 3>"],
            "meta_id": "synthetic_0001",
            "meta_coarse_category": "<emotion category>",
            "meta_finegrained_category": "<specific emotion>",
            "meta_dimension": "emotion_recognition",
            "meta_language": "en"
        }]}
    },
    "FanToM": {
        "story_structure": "dict_full_story",
        "options_in_question": False,
        "n_correct": "varies",
        "n_wrong": "varies",
        "answer_key": "Correct_Answer",
        "schema": "FanToMAnswer",
        "meta_ability_field": "question_type",
        "meta_required_fields": ["id", "question_type"],
        "description": (
            "Belief QA in multi-party conversation context. Story is dict with full_story and summary. "
            "question_type must be one of: beliefQAs, factQA, answerabilityQAs_binary, infoAccessibilityQAs_binary, "
            "answerabilityQA_list, infoAccessibilityQA_list. "
            "For answerability* types, provide fact_question; for infoAccessibility* types, provide BOTH fact_question and fact_answer. "
            "Answer structure depends on question_type:\n"
            "  - binary types (beliefQAs, factQA, answerabilityQAs_binary, infoAccessibilityQAs_binary): "
            "1 Correct_Answer + 1 Wrong_Answer.\n"
            "  - list types (answerabilityQA_list, infoAccessibilityQA_list): "
            "1-4 correct_names (participants IN the conversation who know/can answer) + "
            "1-4 wrong_names (other participants IN the conversation who did NOT hear/witness the target info)."
        ),
        "complexity_hint": (
            "Story: multi-party conversation (4-6 participants), 250-450 words (concise enough to stay under 1024 prompt tokens). "
            "Some participants join or leave mid-conversation, creating asymmetric information access. "
            "Question types:\n"
            "  - beliefQAs: what does character X believe about topic Y (binary answer)\n"
            "  - factQA: factual recall about conversation content (binary answer)\n"
            "  - answerabilityQAs_binary: can character X answer fact_question? (yes/no)\n"
            "  - infoAccessibilityQAs_binary: did character X hear/know fact_question + fact_answer? (yes/no)\n"
            "  - answerabilityQA_list: list ALL participants IN the story who can answer fact_question (multiple names)\n"
            "  - infoAccessibilityQA_list: list ALL participants IN the story who know fact_question + fact_answer (multiple names)\n"
            "Style: realistic dialogue with clear speaker turns and join/leave markers. "
            "CRITICAL for list types: EVERY name in both correct_names and wrong_names MUST be an active participant appearing in the conversation."
        ),
        "json_skeleton": {
            "questions": [
                {
                    "reasoning_trap_plan": "<brief plan: who joins/leaves at which turn and who misses the target fact>",
                    "story_full": "<full conversation story, 250-450 words>",
                    "story_summary": "<brief summary>",
                    "fact_question": "<specific target fact question>",
                    "fact_answer": "<target fact answer (required for infoAccessibility*)>",
                    "question": "<binary question, e.g. 'Does X know this info?'>",
                    "correct_answer": "<'yes' or 'no'>",
                    "wrong_answer": "<opposite: 'no' or 'yes'>",
                    "meta_id": "synthetic_001__infoAccessibilityQAs_binary__1",
                    "meta_question_type": "infoAccessibilityQAs_binary",
                },
                {
                    "reasoning_trap_plan": "<brief plan: who joins/leaves at which turn and who misses the target fact>",
                    "story_full": "<full conversation story, 250-450 words>",
                    "story_summary": "<brief summary>",
                    "fact_question": "<specific target fact question>",
                    "fact_answer": "<target fact answer (required for infoAccessibility*)>",
                    "question": "<list question, e.g. 'List all characters who know this info.'>",
                    "correct_names": ["<in-story participant 1>", "<in-story participant 2>"],
                    "wrong_names": ["<in-story participant 3>", "<in-story participant 4>"],
                    "meta_id": "synthetic_002__infoAccessibilityQA_list__1",
                    "meta_question_type": "infoAccessibilityQA_list",
                },
            ]
        },
    },
    "HiToM": {
        "story_structure": "dict_full_story",
        "options_in_question": False,
        "n_correct": 1,
        "n_wrong": 14,
        "answer_key": "Correct_Answer",
        "schema": "MCQAnswer15",
        "meta_ability_field": "order",
        "meta_required_fields": ["id", "order"],
        "description": "15-choice MCQ testing higher-order ToM. Story is dict with full_story. Provide exactly 1 correct_answer and 14 wrong options (wrong_1 through wrong_14). meta_order indicates ToM depth (1-4). Each answer option must be a plain location/state name with NO parentheses, NO explanations, and NO annotations. All 15 options must be DISTINCT strings. No wrong answer may equal the correct_answer.",
        "complexity_hint": (
            "Story: exactly 5 named agents, 10-20 numbered action steps (e.g. '1. Avery enters the room.'). "
            "Each step records who is present and who observes each object move. "
            "Object is moved multiple times; each agent's belief depends on which steps they witnessed. "
            "meta_order (1-4) = recursion depth of the belief question. "
            "Style: structured numbered narrative, NOT prose. "
            "15 answer options = all possible locations/states the object could be in from any agent's perspective. "
            "CRITICAL: Answer values must be bare location names (e.g. 'green_drawer', 'shelf', 'bathtub'). "
            "NEVER add parenthetical notes like '(what X believes)' or '(but X thinks...)'. "
            "All 15 options must be unique. No wrong answer may duplicate the correct_answer."
        ),
        "json_skeleton": {
            "questions": [{
                "story_full": "<story with multiple agents>",
                "question": "<higher-order belief question>",
                "correct_answer": "<correct answer>",
                "wrong_1": "<wrong option 1>",
                "wrong_2": "<wrong option 2>",
                "wrong_3": "<wrong option 3>",
                "wrong_4": "<wrong option 4>",
                "wrong_5": "<wrong option 5>",
                "wrong_6": "<wrong option 6>",
                "wrong_7": "<wrong option 7>",
                "wrong_8": "<wrong option 8>",
                "wrong_9": "<wrong option 9>",
                "wrong_10": "<wrong option 10>",
                "wrong_11": "<wrong option 11>",
                "wrong_12": "<wrong option 12>",
                "wrong_13": "<wrong option 13>",
                "wrong_14": "<wrong option 14>",
                "meta_id": "synthetic_0001",
                "meta_order": 2,
            }]
        },
    },
}


# ============ 数据集技能说明注册表 ============

DATASET_SKILL_REGISTRY: Dict[str, str] = {
    "SocialIQA": (
        "Commonsense social reasoning: what people do/want/feel/react in everyday situations. "
        "NOT belief-tracking or ToM. Focuses on single-agent causal/motivational inference "
        "(xWant, xNeed, xReact, xEffect, xAttr, oWant, oReact, oEffect)."
    ),
    "ToMBench": (
        "Multi-dimensional Theory of Mind: false beliefs, intentions, non-literal communication "
        "(faux pas, irony, white lies), second-order beliefs, knowledge attribution."
    ),
    "BigToM": (
        "First-order false belief vs true belief. Binary question: does Agent A believe "
        "object is in state X or state Y? Agent A's belief depends on whether they witnessed "
        "the state change."
    ),
    "EmoBench": (
        "Emotion attribution: identify the specific emotion an agent feels given a situation "
        "and their goal. Covers cause (why does X feel Y), reaction (how does X feel about Z), "
        "desire (what does X want after Y)."
    ),
    "HiToM": (
        "Higher-order recursive belief (order 1-4): A thinks B thinks C thinks D thinks... "
        "5 agents, each with partial observation of object movements. "
        "Must track nested belief chains across multiple steps."
    ),
    "FanToM": (
        "Belief tracking in multi-party conversation: who-knows-what after partial "
        "information sharing. Participants join/leave mid-conversation, creating "
        "asymmetric information access."
    ),
    "SoMBench": (
        "中文社会认知推理（三大能力）：①心智化（信念/欲望/意图/情绪/视角/共情）；"
        "②社会互动的策略性（沟通/协商/博弈/合作冲突/信任欺骗/群体动态）；"
        "③社会文化-规范的内化与动态平衡（规范内化/身份角色/权力制度/群体边界）。"
        "故事为多主体中文叙事，句子以 ①②③ 编号，常含信息不对称与多层心理状态。"
    ),
}


# ============ SoMBench 按题型的格式表 ============
# SoMBench 题型异构（Q1 单选 / Q2 多选 / Q3 判断三值 / Q4 开放），无法用单条
# dataset 级 format。按 qtype 路由（qtype 由诊断报告维度键 "dim__qtype__zh" 解析得到）。
# 仅 description / complexity_hint / json_skeleton / n_correct / n_wrong 会被消费。

SOMBENCH_FORMAT_BY_QTYPE: Dict[str, Dict[str, Any]] = {
    "Q1": {
        "n_correct": 1,
        "n_wrong": 3,
        "description": (
            "中文单选题（4 选项）：1 个正确答案 + 3 个干扰项，均为完整中文句子。"
        ),
        "complexity_hint": (
            "故事为多主体中文叙事，句子用 ①②③ 编号；长文本约 450-700 汉字、"
            "短文本约 250-400 汉字（严格控制在 700 汉字以内，避免超出训练 prompt 长度上限）。"
            "问题针对某一主体的心理状态/信念/意图。"
            "干扰项须是'跳过该认知操作时会选'的似是而非答案，不要明显荒谬。"
        ),
        "json_skeleton": {"questions": [{
            "reasoning_trap_plan": "<简要规划信息边界、反直觉线索与各干扰项陷阱>",
            "story": "<以①②③编号的完整中文故事>",
            "question": "<中文问题>",
            "correct_answer": "<正确答案中文句>",
            "wrong_answer_1": "<干扰项1>",
            "wrong_answer_2": "<干扰项2>",
            "wrong_answer_3": "<干扰项3>",
            "meta_dim": "1.1.1",
            "meta_perspective": "first_person",
            "meta_domain": "<场景领域，如 职场冲突>",
            "meta_length_mode": "long",
        }]},
    },
    "Q2": {
        "n_correct": "varies",
        "n_wrong": "variable",
        "description": (
            "中文多选题（共 5 选项）：1-4 个正确答案 + 1-4 个干扰项，选项总数=5。"
            "约 15%-20% 的题应设计为仅 1 个正确项，打破'多选必选多项'惯性。"
        ),
        "complexity_hint": (
            "故事风格同 Q1（①②③编号、多主体、450-700 汉字）。问题为多选，常考察多个主体的"
            "信念来源/视角差异等。每项都必须能独立根据原文句子唯一判定真假，"
            "干扰项要看似合理但严格在原文中缺少依据或与细节冲突，重点抑制过度多选（over-selection）。"
        ),
        "json_skeleton": {"questions": [{
            "reasoning_trap_plan": "<逐项列出每个选项在原文中的成立或不成立依据>",
            "story": "<以①②③编号的完整中文故事>",
            "question": "<中文问题（多选）>",
            "correct_answers": ["<正确1>", "<正确2>"],
            "wrong_answers": ["<干扰1>", "<干扰2>", "<干扰3>"],
            "meta_dim": "1.1.1",
            "meta_perspective": "first_person",
            "meta_domain": "<场景领域>",
            "meta_length_mode": "long",
        }]},
    },
    "Q3": {
        "n_correct": 1,
        "n_wrong": 2,
        "description": (
            "中文判断题：对一条陈述判定 是 / 否 / 无法确定。只需给出 correct_verdict，"
            "另两个判定自动作为干扰项。"
        ),
        "complexity_hint": (
            "故事风格同 Q1（①②③编号、多主体、450-700 汉字）。给出故事 + 一条待判断的陈述；"
            "正确答案是 是/否/无法确定 三者之一。判为'是/否'时必须结合在场、传播链或矛盾推导出确定结论（防过度保守误选'无法确定'）；"
            "判为'无法确定'时必须确实存在未封口信息渠道或隐藏动机（防过度脑补）。"
        ),
        "json_skeleton": {"questions": [{
            "reasoning_trap_plan": "<说明决定 是/否/无法确定 的关键证据闭合或未封口条件>",
            "story": "<以①②③编号的完整中文故事>",
            "question": "请判断下面这一陈述（是 / 否 / 无法确定）：\n<待判断陈述>",
            "correct_verdict": "否",
            "meta_dim": "1.1.1",
            "meta_perspective": "first_person",
            "meta_domain": "<场景领域>",
            "meta_length_mode": "long",
        }]},
    },
    "Q4": {
        "n_correct": 1,
        "n_wrong": 0,
        "description": (
            "中文开放分析题：给出 3-8 条参考答案要点（reference_points），无干扰项。"
        ),
        "complexity_hint": (
            "故事风格同 Q1（①②③编号、多主体）。问题要求开放分析（如构建信念图谱、"
            "多维剖析）；reference_points 为评分要点，每条一句、可独立判分。"
        ),
        "json_skeleton": {"questions": [{
            "story": "<以①②③编号的完整中文故事>",
            "question": "<开放分析问题>",
            "reference_points": ["<要点1>", "<要点2>", "<要点3>"],
            "meta_dim": "1.1.1",
            "meta_perspective": "first_person",
            "meta_domain": "<场景领域>",
            "meta_length_mode": "long",
        }]},
    },
}

SOMBENCH_Q3_CONTRASTIVE_FORMAT: Dict[str, Any] = {
    "n_correct": 1,
    "n_wrong": 2,
    "description": (
        "中文 Q3 反事实对照组：基于同一故事骨架生成 2-3 个最小修改变体（base / varA / varB），"
        "每个变体只改动一句关键在场/传话/证据封口条件，使同一待判断陈述分别对应不同的结论（是 / 否 / 无法确定）。"
    ),
    "complexity_hint": (
        "故事以 ①②③ 编号，450-700 汉字。variants 中至少包含 2 个不同结论（推荐 3 个变体分别对应 是、否、无法确定）；"
        "变体之间仅修改决定信息边界的 1-2 个句子，其余人物、背景与待判断陈述尽量保持一致。"
    ),
    "json_skeleton": {"questions": [{
        "reasoning_trap_plan": "<说明哪一句最小修改让答案在 是/否/无法确定 之间切换>",
        "variants": [
            {
                "variant_tag": "base",
                "story": "<以①②③编号的完整中文故事>",
                "question": "请判断下面这一陈述（是 / 否 / 无法确定）：\n<待判断陈述>",
                "correct_verdict": "是",
            },
            {
                "variant_tag": "varA",
                "story": "<仅修改关键信息边界后的故事>",
                "question": "请判断下面这一陈述（是 / 否 / 无法确定）：\n<待判断陈述>",
                "correct_verdict": "否",
            },
            {
                "variant_tag": "varB",
                "story": "<保留未封口信息渠道后的故事>",
                "question": "请判断下面这一陈述（是 / 否 / 无法确定）：\n<待判断陈述>",
                "correct_verdict": "无法确定",
            },
        ],
        "meta_dim": "1.1.1",
        "meta_perspective": "first_person",
        "meta_domain": "<场景领域>",
        "meta_length_mode": "long",
    }]},
}


def _sombench_parse_dim(dimension_str: str) -> tuple:
    """'1.1.1__Q1__zh' -> ('1.1.1', 'Q1')。先剥尾部 __zh/__en，再 rpartition('__')。
    dim 含点不含下划线，故 rpartition 不会误切。"""
    s = str(dimension_str or "")
    for suf in ("__zh", "__en"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    base, sep, qtype = s.rpartition("__")
    return (base, qtype) if sep else (s, "")


# ============ Stage 2: 批量维度诊断 Prompt ============

BATCH_DIMENSION_DIAGNOSIS_PROMPT = """You are an expert in Theory of Mind (ToM) cognitive science and systematic reasoning failure analysis.

A language model failed on the following {K} questions from the **{dimension}** dimension of the **{dataset_name}** dataset.

## Dataset Cognitive Skill
{dataset_skill}

## Failed Cases ({K} instances from the same dimension)

{bad_cases_section}

## Your Task: Cross-Case Pattern Analysis
## Output Requirements
1. Use ONLY abstract placeholders: "Agent A/B/C", "Object X/Y", "Location X/Y" — ZERO original names/content from the questions above
2. Describe COGNITIVE OPERATIONS and structural patterns, not surface features
3. recommended_synthesis_themes: general story settings or contexts (NOT specific question content)
4. difficulty_distribution values must sum to 1.0
5. failure_trigger must describe the de-identified reasoning trap, not copy the source question
6. required_distractor_logic must state which shortcut each important distractor should trigger
7. hard_constraints must list structural constraints for a hard variant
8. NEVER require or reward a confirming reaction: no constraint, trigger, distractor, or pattern may rely on another agent's subsequent response, reply, action, or nod that confirms or disambiguates the answer. New questions stop at the queried moment, so the answer must be inferable from evidence available BEFORE it
9. NEVER prescribe explicit narrator belief/mental-state verbs ("assumed", "mistook", "thought", "误以为", "不知情"), gaze/smile cues, forced "cannot tell / pick at random" meta-options, bundled dual-claim questions, or narrow constant arithmetic rules (e.g. "almost none = 1 or 2-3") in hard_constraints or required_distractor_logic
10. Generalize across the failed cases rather than over-fitting a single item's surface quirk; specify multi-agent timing, physical access, and perspective-conflict constraints that challenge CoT reasoning while keeping one unambiguous answer
11. For involuntary-error or misstatement items, NEVER prescribe making a prior forgetting/memory-failure action the correct answer while making the resulting false-belief state a distractor (they lie on the same causal chain and both remain true)

cognitive_operation options (choose the most specific match):
  belief_state_update    — failed to update an agent's belief after an unwitnessed event
  perspective_taking     — failed to simulate a specific agent's viewpoint
  emotion_attribution    — failed to infer an agent's emotional state from a situation
  recursive_belief       — failed to track nested belief chains (A thinks B thinks C...)
  information_access     — failed to track who has access to which information
  social_inference       — failed to infer social norms, intentions, or behavioral implications
  causal_reasoning       — failed to trace cause-effect chains in a narrative
  temporal_reference     — failed to resolve which event a temporal phrase refers to
  pragmatic_inference    — failed to infer implied meaning beyond literal text
  referent_resolution    — failed to resolve what a pronoun or deictic term refers to
  common_sense_normative — failed to apply social norms or appropriateness standards

Return ONLY the JSON (no markdown):
{{
  "dimension": "{dimension}",
  "common_error_patterns": ["<abstract pattern using Agent A/B/Object X/Location X placeholders>", ...],
  "primary_cognitive_operation": "<one of the 11 options above>",
  "secondary_cognitive_operations": ["<optional secondary op>", ...],
  "recommended_synthesis_themes": ["<story theme/setting 1>", "<story theme/setting 2>", "<story theme/setting 3>"],
  "difficulty_distribution": {{"easy": 0.2, "medium": 0.5, "hard": 0.3}},
  "failure_trigger": ["<de-identified reasoning trap>"],
  "required_distractor_logic": ["<required shortcut distractor>"],
  "hard_constraints": ["<structural hard-question constraint>"],
  "difficulty_policy": "weighted"
}}"""


def build_batch_diagnosis_prompt(
    bad_cases_batch: List[Dict[str, Any]],
    dimension: str,
    dataset_name: str,
) -> str:
    """构建批量维度诊断 prompt

    K 条来自同一维度的错误样本 → DimensionDiagnosisReport
    """
    dataset_skill = DATASET_SKILL_REGISTRY.get(dataset_name, "General Theory of Mind reasoning.")
    K = len(bad_cases_batch)

    cases_sections = []
    for i, case in enumerate(bad_cases_batch, 1):
        actual_prompt = str(case.get("_actual_prompt", "")).strip()
        wrong_reasoning = str(case.get("_wrong_reasoning", "")).strip()
        wrong_value = case.get("_wrong_answers", case.get("_wrong_answer", ""))
        gold_value = case.get("_gold_answers", case.get("_gold_answer", ""))
        wrong_answer = json.dumps(wrong_value, ensure_ascii=False) if isinstance(wrong_value, (list, dict)) else str(wrong_value).strip()
        gold = json.dumps(gold_value, ensure_ascii=False) if isinstance(gold_value, (list, dict)) else str(gold_value).strip()

        if len(actual_prompt) > 1500:
            actual_prompt = actual_prompt[:1300] + "\n...[truncated]"
        if wrong_reasoning and len(wrong_reasoning) > 1200:
            wrong_reasoning = (
                wrong_reasoning[:300]
                + "\n...[middle truncated]...\n"
                + wrong_reasoning[-800:]
            )

        section = f"### Case {i}\n**Prompt**:\n{actual_prompt or '(not available)'}\n\n"
        if wrong_reasoning:
            section += f"**Model Reasoning**:\n{wrong_reasoning}\n\n"
        section += f"**Model Answer**: {wrong_answer or '(unknown)'}\n**Correct Answer**: {gold or '(unknown)'}\n"
        cases_sections.append(section)

    bad_cases_section = "\n---\n".join(cases_sections)

    return BATCH_DIMENSION_DIAGNOSIS_PROMPT.format(
        K=K,
        dimension=dimension,
        dataset_name=dataset_name,
        dataset_skill=dataset_skill,
        bad_cases_section=bad_cases_section,
    )


# ============ Stage 3: 从诊断报告合成数据 Prompt ============

# 干扰项设计原则（按认知操作类型）
_DISTRACTOR_STRATEGY_BY_OPERATION: Dict[str, str] = {
    "belief_state_update": (
        "Primary trap: give the agent PARTIAL knowledge (e.g. seeing an intermediate move or ambiguous update) "
        "so a CoT solver that only tracks 0/1 absence or defaults to world truth picks the wrong intermediate or current state. "
        "Secondary trap (if multiple wrong answers): use a third agent's outdated belief state."
    ),
    "perspective_taking": (
        "Primary trap: create a preference/goal collision where Agent A acts on another agent's preference while "
        "unaware an upstream constraint changed; wrong answers include what IS omnisciently optimal, Agent A's own unused "
        "preference, and a third agent's unshared backup choice."
    ),
    "information_access": (
        "Primary trap: combine genuine partial cues (an overheard fragment, a routine reset, or an unattributed object) "
        "with ground-truth reality so a model confuses partial exposure with full knowledge. "
        "Secondary trap: what an informed insider would know. "
        "For numeric/proportion estimates: (a) state the total-count scope unambiguously across rooms/categories "
        "(e.g. specify whether 'total 40 boxes' covers all categories across both front hall and back storeroom), "
        "(b) NEVER add a redundant capacity/midpoint confirmation in the story alongside a vague quantifier "
        "(do NOT write 'nearly half' AND then explain 'so one 20-portion pot is enough'), "
        "(c) leave a clear structural margin (>= 4 units away from the midpoint) so qualitative comparisons ('more than' vs 'equal to') "
        "NEVER hinge on a +/-1 unit edge inside 'nearly half' / '几乎占一半', and keep ALL 4 options as bare comparable numbers/estimates "
        "with NO trailing fraction glosses (never write ', 略少于一半' / ', 恰好是一半' / ', just under half'). "
        "For attention/novelty items: NEVER reuse the 4-stage 'glass wall/door (visible) vs. kneeling under desk/cupboard or solid kitchen wall (occluded)' template, "
        "NEVER narrate 'watched X unwrap Y' directly, ensure the person addressed ('X, pass me that one') is physically beside the requested item, "
        "and NEVER place a seen distractor inside an opaque bag while leaving the unseen target uncovered in plain sight when asking 'What is that?'"
    ),
    "recursive_belief": (
        "Primary trap: answer one level shallower than asked OR rely on partial secondhand evidence that Agent A "
        "reasonably misreads about Agent B (not pure zero-exposure); secondary trap: the ground truth or A's own private belief."
    ),
    "emotion_attribution": (
        "Primary trap: pair a strong emotional trigger with a competing social/role duty so the model must weigh "
        "regulation vs outward display; distractors use same-valence emotion from the wrong trigger or unrestrained impulsive action. "
        "If the question asks both 'what emotion and why', NEVER start all 4 options with the same emotion prefix (e.g., all 4 starting with '心里发沉，因为...'); "
        "use a 2x2 orthogonal design (2 distinct plausible emotions x 2 distinct causal attributions). "
        "When options carry 'because ...' causal clauses, NEVER let 3 of 4 causal clauses be objectively false in the world state so a solver can eliminate them by fact-checking alone; "
        "and NEVER give the target agent an explicit overheard confession (e.g. 'I rewrote one of hers last night') that stays unaccounted for unless the target attributes the criticized item to that rewrite."
    ),
    "social_inference": (
        "Primary trap: set a conflict between literal courtesy/duty and an underlying personal tension or unstated constraint; "
        "wrong answers include the face-value routine response and an exaggerated reaction ignoring role constraints. "
        "For persuasion/request dilemmas: NEVER ask an omniscient effectiveness question ('what will get Agent B to agree?') after Agent B states their exact private objection aloud to a third party; "
        "instead lock the question onto the requester's partial/misled perspective ('based on what Agent A knows, what would Agent A expect to work?') OR keep Agent B's constraint implicit in earlier actions rather than spoken verbatim. "
        "Ensure at least TWO (ideally three) options match BOTH halves of any stated two-part persuasion framing, differing only in which target desire remains live via an implicit routine/handover cue rather than an explicit weekday calendar contrast (e.g. Tuesday vs. Wednesday)."
    ),
    "temporal_reference": (
        "Primary trap: answer 'what to do before/after the WRONG sub-event' — "
        "pick the low-level enabling step for the subsidiary action X rather than the prerequisite for main event Y. "
        "Secondary trap: use a semantically adjacent but chronologically displaced step."
    ),
    "pragmatic_inference": (
        "Primary trap: the LITERAL / face-value interpretation OR an over-read hint without stopping at the exact utterance; "
        "never narrate the speaker's follow-up execution after the utterance. "
        "NEVER use an early explicit self-disqualification line ('I only like the almond ones', 'Swimming, sorry', or handing away one's own tool right before asking) that kills the self-interest distractor in one sentence; "
        "exclude competing self-interest via implicit timing, resource, or role constraints instead, and keep any gap between a partial message preview and the queried utterance tight (1-2 minutes while hands are busy) so reading the rest later is ruled out."
    ),
    "causal_reasoning": (
        "Primary trap: indirect causal chain break — surface symptoms match an obvious local cause, while the true upstream "
        "cause lies in an earlier dependency; distractors include both the surface symptom fix and reversed cause-effect. "
        "NEVER reduce involuntary-error/misstatement items to a 0-hop physical-location lookup where the story explicitly shows the item abandoned on a seat/shelf (or adds a camera-closeup spoiler like 'screen on the bleachers turned off') while 3 distractors contradict the literal text; "
        "keep at least two causal explanations consistent with surface actions so the solver must reconcile epistemic access and belief update order."
    ),
    "referent_resolution": (
        "Primary trap: use a different syntactically and contextually plausible referent supported by an earlier recency cue."
    ),
    "common_sense_normative": (
        "Primary trap: pit procedural correctness against acute interpersonal distress or unspoken social norms; "
        "distractors include technically accurate rules that misjudge social appropriateness."
    ),
}

_DIFFICULTY_RULES: Dict[str, str] = {
    "easy": (
        "Easy difficulty rules:\n"
        "- Story: 1-3 sentences, minimal setup, clear and direct narrative\n"
        "- At most 2 agents, no nested information chains\n"
        "- Wrong options: must be the answer a model gives when it SKIPS the target cognitive operation. "
        "Do NOT use obviously absurd or unrelated distractors."
    ),
    "medium": (
        "Medium difficulty rules:\n"
        "- Story: 3-6 sentences, 2-3 agents, one key information gap or misdirection\n"
        "- Wrong options: at least one must exploit the specific cognitive shortcut described in DISTRACTOR DESIGN. "
        "At least one distractor should require reading two-thirds of the story to realize it is wrong."
    ),
    "hard": (
        "Hard difficulty rules (engineered against strong CoT reasoning models):\n"
        "- Story: 5-8 sentences, at least 3 agents, with overlapping and competing partial knowledge states\n"
        "- Partial Knowledge + Misleading Attribution: instead of giving the target agent zero access, give them a genuine partial observation or ambiguous secondhand cue that points toward a WRONG option (counter-directional cue) unless CoT reconciles event order and source limits — NEVER let the partial cue reinforce the correct answer\n"
        "- No Distractor-Killing Patches & No Front-Loaded Parables: NEVER add convenience sentences that make a strong distractor physically or factually impossible (e.g. an inspector cancelling the check, a rival driving away, or past recipients confirming daily use); keep distractors physically live so they fail ONLY by epistemic access or timing. Do NOT open the story with an explanatory prior-event parable that spells out the ending's causal mechanism\n"
        "- Competing Cross-Dimension Conflict: anchor the dilemma in at least one high-tension conflict — (a) preference/constraint collision, (b) indirect upstream causal link behind a misleading surface symptom, or (c) suppressed emotion / social-norm duty tested via concrete action rather than a bare label\n"
        "- Include at least two sequential updates where physical timing, departures, or truncated interactions leave different agents with asymmetric views, PLUS at least one brief neutral operational action or exchange before target_moment so the decisive cue is not isolated in the penultimate clause\n"
        "- NEVER write explicit boolean signposts such as 'working completely alone', 'without telling anyone', 'having spoken to neither', 'without mentioning', 'privately discovered', 'out of earshot', '独自一人', '没有告诉任何人', '未向任何人提起', or '毫不知情' — convey access boundaries implicitly through concrete actions and timing\n"
        "- NEVER narrate the queried mental state or misattribution directly with narrator spoiler verbs ('assumed', 'thought', 'believed', 'mistook', 'misread', 'unbeknownst to', 'did not know/realize', 'in reality', '误以为', '以为', '并没有看到', '并不知情', '却不知', '实际上', '事实上') — let the solver infer beliefs solely from physical presence, timing, object state, or dialogue\n"
        "- The question must target one primary cognitive operation at one exact moment, and stop the narrative right there without post-query spoilers\n"
        "- Wrong options: match length/detail (0.80x-1.20x) and syntactic structure across all options; test ONE clear claim per option (never bundle two independent claims), and include the omniscient truth, an intermediate/partial-cue trap, and another agent's competing belief\n"
        "{anti_template_rules}\n"
        "{grounded_distractor_rules}"
    ),
}

STAGE2_GENERATION_FROM_REPORT_PROMPT = """You are an expert at creating Theory of Mind (ToM) evaluation questions that consistently challenge language models.

## Dataset Format Specification
{format_description}

## Dataset Story Style (MUST FOLLOW)
{complexity_hint}

## Required JSON Structure
{json_skeleton}

## Dimension-Level Error Pattern Analysis
{report_summary}

The new question MUST target the following cognitive weakness:
**Primary Cognitive Operation**: {primary_cognitive_operation}

**Common Error Patterns (cross-case analysis)**:
{common_error_patterns}

**Failure Trigger (de-identified)**:
{failure_trigger}

**Required Distractor Logic**:
{required_distractor_logic}

**Hard Constraints**:
{hard_constraints}

**Recommended Story Themes/Contexts**:
{synthesis_themes}

## Complexity Specification (MUST FOLLOW — do NOT override)
- Target difficulty: **{difficulty}**
- Story style: follow the Dataset Story Style section above exactly

{difficulty_specific_rules}

## DISTRACTOR DESIGN [CRITICAL — this is why questions currently fail to challenge models]
Wrong answers must NOT be randomly wrong or obviously absurd. Each wrong answer must be
the answer a model produces when it SKIPS or SHORTCUTS the required cognitive operation.

Distractor strategy for **{primary_cognitive_operation}**:
{distractor_strategy}

Self-check every wrong answer before finalizing:
1. Would a model that skips {primary_cognitive_operation} plausibly pick this wrong answer? → must be YES
2. Is this wrong answer obviously, trivially incorrect? → must be NO
3. Does picking the CORRECT answer specifically require performing {primary_cognitive_operation}? → must be YES

If any check fails, revise the wrong answer until all three pass.

## [COGNITIVE OPERATION LOCK — HIGHEST PRIORITY]
The question you generate MUST test EXACTLY this cognitive operation: **{primary_cognitive_operation}**
Before submitting, verify: "Does solving this question specifically require {primary_cognitive_operation}?"
If the question accidentally tests a different cognitive operation, revise it.

## Generation Rules
0. [COGNITIVE OPERATION LOCK] See above — cognitive operation must be exactly {primary_cognitive_operation}
1. **{language_directive}**
2. Create a completely ORIGINAL question — all character names, locations, objects, and scenarios must be fresh
3. Do NOT reuse benchmark names (Alice/Bob/Maria/John) or overused synthetic defaults (Owen/Fiona/Theo/Priya/Declan/Felix/Hannah/Claire/Trevor/Nolan/林晓/林晓雯/周敏)
4. Strictly follow the JSON structure and story style shown above
5. Choose a story theme from the Recommended Story Themes if possible
6. {format_specific_rules}
7. Set meta_difficulty to "{difficulty}" (from the Complexity Specification above)
8. [NO SPOILER / STOP AT TARGET MOMENT] The story MUST end at or right before the target moment queried by the question. NEVER narrate any subsequent action, reply, execution, or clarification that spoils or executes the answer, and NEVER use narrator belief spoilers ('assumed', 'mistook', 'unbeknownst to', '误以为', '不知情') to hand over the queried mental state
9. [OPTION SYMMETRY & DETERMINACY] Keep all choices balanced in specificity, syntactic completeness, and approximate length (0.80x-1.20x across options; do NOT make the correct option noticeably longer or more detailed than distractors). Test a single clean claim per option without bundled dual-claim clauses, and avoid subjective moral/politeness tie-breakers or uncalibrated 'cannot tell / pick at random' meta-options; for compound 'emotion + reason' questions, use a 2x2 orthogonal layout (never identical leading emotion prefixes across all 4 options); for numeric/estimate options, give bare numbers/estimates without fraction-definition glosses
10. [PLAN FIRST] When the JSON schema includes `reasoning_trap_plan`, fill it first with the belief-conflict matrix and per-distractor CoT traps before drafting `target_moment`/`story`/`question` (planning text is stripped before storage; never echo it inside `story` or `question`)
11. [TARGET MOMENT CONTRACT] When the JSON schema includes `target_moment`, copy the exact final sentence or utterance that the question targets into that field. The story MUST end with that exact text. Do not write any action, reply, confirmation, or consequence after it.
12. After drafting, verify: (a) cognitive operation is {primary_cognitive_operation}, (b) `target_moment` is the exact story suffix, (c) story stops before any spoiler or narrator mental-state shortcut, (d) all options match in length/detail (0.80x-1.20x) and pass the DISTRACTOR DESIGN self-check

{retry_feedback}## Output
Generate {target_count} question(s) following the exact format above.
Return ONLY the JSON:

{{
  "questions": [
    <question 1 following the required structure>,
    ...
  ]
}}"""


# 合成内容的语言指令：en 保持原有英文限制；zh 用中文生成并覆盖英文风格提示。
_SYNTHESIS_LANGUAGE_DIRECTIVES = {
    "en": "LANGUAGE: Write ALL text (story, question, answers) in ENGLISH ONLY. No Chinese, no other languages.",
    "zh": (
        "LANGUAGE: Write ALL text (story, question, answers) in SIMPLIFIED CHINESE (简体中文) ONLY. "
        "Use natural Chinese names and locally plausible scenarios. "
        "Where the Dataset Story Style above mentions English prose or Western-style names, "
        "use natural Chinese prose and Chinese names instead. "
        "Keep all JSON keys and meta field values (e.g. ability/difficulty labels) in English."
    ),
}


# Report items that ask for a post-target confirming reaction contradict the
# STOP AT TARGET MOMENT rule and leak the answer into the story.
# Keep negated anti-spoiler guardrails (e.g. "No later reply may confirm",
# "other than glances or smiles", "不出现后续确认") and seed-defect caveats intact.
_SANITIZER_CLAUSE_SPLIT_RE = re.compile(r"(?:[.;?。；！？\n]|!(?!=))+")
_SANITIZER_PREFIX_NEGATION_RE = re.compile(
    r"(?:\b(?:no|not|never|nothing|neither|nor|without|omit\w*|avoid\w*|forbid\w*|prohibit\w*|prevent\w*|"
    r"exclud\w*|rule\s+out|rules\s+out|rather\s+than|instead\s+of|other\s+than|stop\w*\s+(?:at|before)|"
    r"end\w*\s+(?:at|before)|prior\s+to|before\s+any|free\s+of|lack\w*)\b|n['’]t\b|"
    r"不得|禁止|不要|切勿|严禁|不能|不可|避免|不依赖|而非|而不是|无需|没有|未|不同时|"
    r"不(?:出现|包含|加入|使用|设|提供|描写|写入|叙述|写|需要|应|得|询问)|停止|截止|混淆了|误将|误把)",
    re.IGNORECASE,
)
_SANITIZER_SUFFIX_PROHIBITION_RE = re.compile(
    r"(?:\b(?:must\s+not|may\s+not|cannot|can['’]t|should\s+not|shouldn['’]t|will\s+not|"
    r"(?:is|are)\s+not\s+(?:allowed|needed|used|permitted|required|diagnostic))\b|"
    r"避免复合|混淆了)",
    re.IGNORECASE,
)
_SANITIZER_SEED_CAVEAT_RE = re.compile(
    r"(?:^\s*(?:seed\s+(?:caveat|defect|answer|quality|note)|evidence\s+caveat|the\s+seed\s+answer|in\s+the\s+source\s+items|种子(?:缺陷|证据)|原始种子)|"
    r"\b(?:seed\s+(?:caveat|defect|defects|answer-key)|source\s+items)\b|种子证据存在缺陷|种子缺陷)",
    re.IGNORECASE,
)
_SPOILER_CONSTRAINT_PATTERNS = (
    re.compile(r"\b(?:respond\w*|react\w*|reply|replies)\b.{0,50}\b(?:confirm\w*|disambiguat\w*)\b", re.IGNORECASE),
    re.compile(r"\b(?:observable\s+action|subsequent\s+\w+|later\s+\w+)\b.{0,50}\b(?:confirm\w*|disambiguat\w*)\b", re.IGNORECASE),
    re.compile(r"\bsubsequent\s+(?:response|reply|replies|reaction|action|actions|behaviou?r)\b", re.IGNORECASE),
    re.compile(r"(?:随后|之后|后续)的?(?:回应|回复|反应|行动|动作|行为)|证实|确认了?(?:其|该|这一)?(?:意图|含义|答案)"),
    re.compile(r"\b(?:gaze|glanc\w*|eye\s+contact|smil\w*|grin\w*|wink\w*)\b", re.IGNORECASE),
    re.compile(r"\bpick\s+(?:one\s+)?at\s+random\b", re.IGNORECASE),
    re.compile(r"(?:\b(?:almost|nearly)\s+none\b.*?(?:!=|not\s+equal|never\s+zero)|\b(?:ensure|enforce)\b.{0,40}\b(?:almost|nearly)\s+none\b.{0,40}\bnon-?zero\b)", re.IGNORECASE),
)


def _sanitize_report_items(items: Any) -> List[str]:
    """Drop legacy positive spoiler directives while preserving negated anti-spoiler guardrails."""
    if not isinstance(items, list):
        return []
    kept: List[str] = []
    for raw_item in items:
        text = str(raw_item)
        if not text.strip():
            continue
        if _SANITIZER_SEED_CAVEAT_RE.search(text):
            kept.append(text)
            continue
        clauses = [c.strip() for c in _SANITIZER_CLAUSE_SPLIT_RE.split(text) if c.strip()]
        has_unnegated_spoiler = False
        for clause in clauses:
            for pattern in _SPOILER_CONSTRAINT_PATTERNS:
                match = pattern.search(clause)
                if match:
                    prefix = clause[:match.start()]
                    if _SANITIZER_PREFIX_NEGATION_RE.search(prefix) or _SANITIZER_SUFFIX_PROHIBITION_RE.search(clause):
                        continue
                    has_unnegated_spoiler = True
                    break
            if has_unnegated_spoiler:
                break
        if not has_unnegated_spoiler:
            kept.append(text)
    return kept


# Rotated per variant so sibling variants of one report differ in how the
# decisive evidence reaches the reader, instead of all using a gaze/smile cue.
_EVIDENCE_CHANNELS: List[str] = [
    "a written artifact (note, text message, label, or schedule) that one agent read only partly or before it was revised",
    "a physical object state (moved, emptied, swapped, or relabeled item) that agents inspected at different times",
    "a timing or ordering detail (who left or arrived when, what had already finished) that changes what each agent could know",
    "an overheard or relayed fragment of speech that omits a key qualifier",
    "a prior commitment, role, or routine that makes an otherwise neutral statement meaningful",
    "a conflict between two agents' stated preferences or constraints that only one agent fully knows",
    "a plain spoken exchange with no gesture, glance, or smile, where meaning comes from earlier events alone",
    "an action taken by mistake or interrupted midway, whose purpose must be reconstructed from the setup",
]

_NAME_POOL_HINTS: Dict[str, List[str]] = {
    "en": [
        "Beatrice, Mateo, Caleb, Ingrid",
        "Nadia, Jonah, Miriam, Victor",
        "Gideon, Simone, Arthur, Lydia",
        "Keiko, Darren, Renata, Malcolm",
        "Tessa, Warren, Sylvia, Damon",
        "Camille, Hector, Valerie, Samir",
        "Phoebe, Quentin, Denise, Omar",
        "Lucia, Roland, Esther, Tariq",
    ],
    "zh": [
        "沈舟、陆安、顾清、唐宁",
        "陈屿、许诺、白璐、苏澈",
        "宋知微、周砚、江篱、程野",
        "谢忱、温晴、梁宵、罗溪",
        "傅言、季安、方舒、魏岚",
        "叶蓁、韩朔、齐悦、蒋澄",
        "杜衡、严溪、林序、岑川",
        "徐行、姜梨、纪宁、段朗",
    ],
}

_VARIANT_TOPOLOGY_DIRECTIVES: List[str] = [
    "truncated or partially rolled-back written artifact + implicit institutional/household rule (target sees only a lock-screen prefix or pre-revision board, while an unstated role/handover convention flips which option is live)",
    "two-step container/label/sub-assembly swap + partial verification (two items, proofs, or sub-parts are separated or swapped and one subset is checked, without using a 4-stage glass-wall vs. under-desk/solid-wall physical occlusion table)",
    "second-order perspective / addressee-specific speech act (hinges on what Agent A believes Agent B knows, expects, or can act on, or why an indirect utterance is tailored to the listener's constraint)",
]

_ANTI_TEMPLATE_RULES = (
    "- Decisive evidence channel for THIS variant: {channel}. Build the story around this channel.\n"
    "- Assigned reasoning topology for THIS variant (variant slot #{variant_slot}): {topology_directive}. Do NOT reuse the same story skeleton, numeric total (e.g. '40 boxes, nearly half'), or occlusion trick across sibling variants.\n"
    "- Suggested fresh character names for THIS variant: {name_hint} (vary roles/occupations; avoid Owen/Fiona/Theo/Priya/Declan/Felix/Hannah/Claire/Trevor/Nolan/林晓/林晓雯/周敏)\n"
    "- Do NOT use the 'catches eye / glances toward X / smiles / asks a literal question' template, and do not make a gaze or smile the key cue\n"
    "- Do NOT add a whimsical decoy object (goofy, comical, or funny decoration, sticker, painting, umbrella) to support an 'amusement' distractor\n"
    "- Do NOT make the correct answer the only option that ties together every planted detail; at least one distractor must also be consistent with most of the story and fail on exactly one fact\n"
    "- Physical & quantitative determinacy: if the story includes a physical obstacle (e.g. heavy load, broken tool, towed vehicle), the correct option must resolve it rather than leaving it broken; if using approximate quantifiers ('nearly half', 'almost none', '将近一半', '几乎没有'), state total-count scope explicitly across rooms/categories, keep qualitative comparisons at least 4 units away from the midpoint so they never hinge on +/-1 rounding, never separate numeric options by ±1 or ±2 inside the vague interval unless a post-update recount uniquely closes the exact number, never add a redundant midpoint gloss in the story (like 'so one 20-portion pot is enough'), and give bare numeric estimates without fraction glosses in options; for persuasion scenarios, keep the target's constraint implicit or ask from the requester's partial perspective rather than omnisciently matching spoken objections"
)

_GROUNDED_DISTRACTOR_RULES = (
    "- Every option may mention ONLY people, objects, and events that appear in the story; never invent a new character, motive, defect, or event inside an option\n"
    "- Every option must be wrong because of a specific story fact, not because it introduces unsupported information (never let a distractor remain factually true under the narrative)\n"
    "- Match the certainty and hedging style across options: if one option expresses uncertainty, the others must use comparable epistemic framing\n"
    "- Do NOT use 'cannot tell / pick one at random / 无法确定' as a meta-option unless testing strict physical occlusion/indistinguishability (except SoMBench Q3 ternary verdict items where '无法确定' is a required verdict label), and even then all 4 options must share the exact same sentence frame and length (0.80x-1.20x); NEVER bundle two independent claims into one option\n"
    "- When synthesizing for a 4-choice MCQ dataset and a diagnosis report mentions binary ('Yes'/'No', 'True'/'False', '是'/'否') seed options, expand them into 4 distinct, parallel proposition/explanation options (1 correct answer + 3 distinct shortcut distractors) rather than outputting binary Yes/No choices"
)


def _build_interleaved_difficulty_schedule(
    weights: Optional[Dict[str, float]],
    total_slots: int = 20,
) -> List[str]:
    """Build a smoothly interleaved difficulty schedule from target weights.

    Avoids front-loading all 'hard' items into the first slots so small
    per-report sample counts still preserve the requested difficulty ratio.
    """
    raw = weights or {"hard": 0.70, "medium": 0.25, "easy": 0.05}
    clean = {
        label: max(0.0, float(raw.get(label, 0.0)))
        for label in ("hard", "medium", "easy")
    }
    total_weight = sum(clean.values())
    if total_weight <= 0:
        return ["medium"]

    normalized = {label: val / total_weight for label, val in clean.items()}
    counts = {label: round(normalized[label] * total_slots) for label in ("hard", "medium", "easy")}
    while sum(counts.values()) < total_slots:
        best = max(("hard", "medium", "easy"), key=lambda k: normalized[k] * total_slots - counts[k])
        counts[best] += 1
    while sum(counts.values()) > total_slots:
        candidates = [k for k in ("easy", "medium", "hard") if counts[k] > 0]
        if not candidates:
            break
        worst = max(candidates, key=lambda k: counts[k] - normalized[k] * total_slots)
        counts[worst] -= 1

    # Smooth weighted round-robin (deficit scheduling) over total_slots
    schedule: List[str] = []
    remaining = dict(counts)
    emitted = {k: 0 for k in ("hard", "medium", "easy")}
    for step in range(total_slots):
        active = [k for k in ("hard", "medium", "easy") if remaining[k] > 0]
        if not active:
            break
        chosen = max(
            active,
            key=lambda k: ((step + 1) * counts[k] / total_slots - emitted[k], remaining[k]),
        )
        schedule.append(chosen)
        emitted[chosen] += 1
        remaining[chosen] -= 1
    return schedule or ["medium"]


def resolve_variant_difficulty(
    report: Dict[str, Any],
    variant_index: int = 0,
    target_difficulty: str = "",
    difficulty_weights: Optional[Dict[str, float]] = None,
    schedule_index: Optional[int] = None,
    hard_dimension_error_rate: Optional[float] = None,
    hard_dimension_weight: Optional[float] = None,
) -> str:
    """Resolve the target difficulty label ('hard'|'medium'|'easy') for one variant."""
    difficulty_distribution = report.get("difficulty_distribution", {})
    policy = str(report.get("difficulty_policy") or "weighted")
    default_hard_mix = {"hard": 0.70, "medium": 0.25, "easy": 0.05}
    meta = report.get("_meta") or {}
    dim_err = float(meta.get("dim_error_rate", 0.0) or 0.0)
    err_threshold = (
        float(hard_dimension_error_rate)
        if hard_dimension_error_rate is not None
        else float(meta.get("hard_dimension_error_rate", 0.55) or 0.55)
    )
    boost_weight = (
        float(hard_dimension_weight)
        if hard_dimension_weight is not None
        else float(meta.get("hard_dimension_weight", 0.85) or 0.85)
    )
    weights = dict(difficulty_weights or default_hard_mix)
    sched_idx = variant_index if schedule_index is None else schedule_index
    effective_mode = target_difficulty or policy
    if effective_mode in ("hard", "hard_only"):
        return "hard"

    def _apply_high_error_boost(base_weights: Dict[str, Any]) -> Dict[str, float]:
        clean = {
            k: max(0.0, float(base_weights.get(k, 0.0)))
            for k in ("hard", "medium", "easy")
        }
        if dim_err >= err_threshold and clean["hard"] < boost_weight:
            remainder = max(0.0, 1.0 - boost_weight)
            non_hard = clean["medium"] + clean["easy"]
            if non_hard > 0:
                clean["medium"] = remainder * (clean["medium"] / non_hard)
                clean["easy"] = remainder * (clean["easy"] / non_hard)
            else:
                clean["medium"] = remainder
                clean["easy"] = 0.0
            clean["hard"] = boost_weight
        return clean

    if effective_mode == "hard_mix":
        schedule = _build_interleaved_difficulty_schedule(_apply_high_error_boost(weights))
        return schedule[sched_idx % len(schedule)]
    selected = difficulty_weights or difficulty_distribution or default_hard_mix
    schedule = _build_interleaved_difficulty_schedule(_apply_high_error_boost(selected))
    return schedule[sched_idx % len(schedule)]


def _format_solver_trace_section(previous_question: Dict[str, Any], primary_op: str) -> str:
    """Format de-shuffled solver rollout CoT tail and anti-drift instructions for retry prompts."""
    if not isinstance(previous_question, dict):
        return ""
    trace = previous_question.get("solver_trace")
    opt_counts = previous_question.get("selected_option_counts")
    if not trace and not opt_counts:
        return ""

    lines = ["### Target Solver's Reasoning Trace on the Rejected Draft"]
    if opt_counts:
        lines.append(
            f"- **Selected Option Distribution Across Rollouts**: {json.dumps(opt_counts, ensure_ascii=False)}"
        )
    if isinstance(trace, dict):
        trace_mode = trace.get("trace_mode")
        if trace_mode:
            lines.append(f"- **Trace Mode**: `{trace_mode}`")
        option_map = trace.get("option_map") or {}
        if option_map:
            mapping_str = " | ".join(f"{k}: {v}" for k, v in sorted(option_map.items()))
            lines.append(
                f"- **Shuffled Option Mapping for This Rollout** (letters in the trace below refer to THIS mapping): {mapping_str}"
            )
        selected_text = trace.get("selected_option_text") or ""
        selected_letters = trace.get("selected_letters") or []
        if selected_text or selected_letters:
            lines.append(f"- **Chosen Option**: {selected_letters} -> {selected_text}")
        summary = str(trace.get("summary") or "").strip()
        if summary:
            lines.append(f"- **Solver Explicit Summary**: {summary}")
        reasoning_tail = str(trace.get("reasoning_tail") or "").strip()
        if reasoning_tail:
            lines.append(f"- **Solver CoT Tail**:\n```text\n{reasoning_tail}\n```")
        content = str(trace.get("content") or "").strip()
        if content:
            lines.append(f"- **Solver Final Output**: `{content}`")

    lines.extend([
        "- **How to Use This Trace (Anti-Drift Rules)**:",
        "  1. Pinpoint the exact shortcut or distractor-eliminating sentence in the solver trace above.",
        "  2. Do NOT play whack-a-mole by deleting necessary premises or making wording vague/ambiguous; remove any distractor-killing convenience patch the solver used and flip supporting cues counter-directional.",
        f"  3. Verify the upgraded question still uniquely tests `{primary_op}` with one objectively determinable answer.",
        "",
    ])
    return "\n".join(lines) + "\n"


def _format_quality_review_section(previous_question: Dict[str, Any]) -> str:
    """Format content quality reviewer defects and revision guidance for retry prompts."""
    if not isinstance(previous_question, dict):
        return ""
    review = previous_question.get("quality_review")
    if not isinstance(review, dict) or not review:
        return ""

    lines = ["### Content Quality Review Findings on the Rejected Candidate"]
    cats = [str(c).strip() for c in (review.get("defect_categories") or []) if str(c).strip()]
    if cats:
        lines.append(f"- **Defect Categories**: `{', '.join(cats)}`")
    summary = str(review.get("summary") or "").strip()
    if summary:
        lines.append(f"- **Summary**: {summary}")
    issues = [str(i).strip() for i in (review.get("issues") or []) if str(i).strip()]
    if issues:
        lines.append("- **Specific Defects Found**:")
        for issue in issues:
            lines.append(f"  - {issue}")
    guidance = str(review.get("revision_guidance") or "").strip()
    if guidance:
        lines.append(f"- **Required Revision Guidance**: {guidance}")
    return "\n".join(lines) + "\n\n"


def _format_sibling_variants_section(sibling_questions: Optional[List[Dict[str, Any]]]) -> str:
    """Summarize already accepted sibling variants so the next variant uses a distinct structure."""
    if not sibling_questions:
        return ""
    lines = [
        "### Sibling Variants Already Generated for This Report (MUST Differentiate Structure)",
        "Use a DIFFERENT narrative setup, numeric scale/setting, access boundary mechanism, and question framing from the sibling variant(s) below:",
    ]
    for idx, sib in enumerate(sibling_questions, 1):
        if not isinstance(sib, dict):
            continue
        q_text = str(sib.get("question") or "").strip()
        plan_text = str(sib.get("_reasoning_trap_plan") or "").strip()
        story_text = str(sib.get("story") or "").strip()
        lines.append(f"- **Sibling #{idx} Question**: {q_text[:180]}")
        if plan_text:
            lines.append(f"  - Sibling Trap Plan: {plan_text[:240]}")
        elif story_text:
            lines.append(f"  - Sibling Story Opening: {story_text[:180]}")
    return "\n".join(lines) + "\n\n" if len(lines) > 2 else ""


def build_stage2_generation_from_report_prompt(
    report: Dict[str, Any],
    dataset_name: str,
    target_count: int = 1,
    previous_question: Optional[Dict[str, Any]] = None,
    lang: str = "en",
    variant_index: int = 0,
    target_difficulty: str = "",
    difficulty_weights: Optional[Dict[str, float]] = None,
    schedule_index: Optional[int] = None,
    sibling_questions: Optional[List[Dict[str, Any]]] = None,
    sombench_q3_contrastive: bool = False,
) -> str:
    """构建从维度诊断报告合成新样本的 prompt

    取代旧的 build_stage2_generation_prompt（后者基于逐条 ErrorDiagnosisOutput）。
    新方法基于 DimensionDiagnosisReport，每份报告代表一个维度的系统性弱点。

    Args:
        report: DimensionDiagnosisReport dict
        dataset_name: 数据集名称
        target_count: 生成数量
        previous_question: 上一轮生成但未通过验证的题目（retry feedback）
        lang: 合成内容语言（"en"/"zh"，来自诊断报告 _meta.lang）
    """
    # SoMBench 按 qtype 路由（qtype 从报告维度键 "dim__qtype__zh" 解析）。
    # 用 _meta.dimension（stage2 程序化写入、权威）而非顶层 dimension（LLM 回显、可能被改写）。
    sm_qtype = ""
    sm_dim = ""
    if dataset_name == "SoMBench":
        _sm_key = str((report.get("_meta") or {}).get("dimension") or report.get("dimension", ""))
        sm_dim, sm_qtype = _sombench_parse_dim(_sm_key)
        if sm_qtype == "Q3" and sombench_q3_contrastive:
            fmt = SOMBENCH_Q3_CONTRASTIVE_FORMAT
        else:
            fmt = SOMBENCH_FORMAT_BY_QTYPE.get(sm_qtype, SOMBENCH_FORMAT_BY_QTYPE["Q1"])
    else:
        fmt = SYNTHESIS_FORMAT_REGISTRY.get(dataset_name)
        if dataset_name == "EmoBench":
            _emobench_key = str((report.get("_meta") or {}).get("dimension") or report.get("dimension", ""))
            if _emobench_key.startswith("EU__"):
                fmt = SYNTHESIS_FORMAT_REGISTRY["EmoBenchGrouped"]
        if fmt is None:
            fmt = SYNTHESIS_FORMAT_REGISTRY["SocialIQA"]

    # Difficulty is scheduled explicitly. The old max(distribution) behavior
    # made every variant inherit the modal label and often produced easy data.
    # Also avoid front-loading 'hard' slots when indexing by per-report variant_index.
    difficulty_distribution = report.get("difficulty_distribution", {})
    policy = str(report.get("difficulty_policy") or "weighted")
    difficulty = resolve_variant_difficulty(
        report=report,
        variant_index=variant_index,
        target_difficulty=target_difficulty,
        difficulty_weights=difficulty_weights,
        schedule_index=schedule_index,
    )

    primary_op = str(report.get("primary_cognitive_operation", "belief_state_update"))

    n_wrong = fmt["n_wrong"]
    if n_wrong == 0:
        format_specific_rules = "This is open-ended — do NOT include Wrong_Answer field."
    elif n_wrong == "variable":
        format_specific_rules = "Put all answer options (including correct) in meta_choice_texts. Correct_Answer must exactly match one of the choice_texts values. Do not assume the choices are single emotion words."
    elif n_wrong == "grouped":
        format_specific_rules = "Generate both linked EU subquestions. Keep separate answer lists for emotion and cause, and make the cause answer explain the emotion answer."
    elif n_wrong is None:
        format_specific_rules = "Embed all answer options (A/B/C/D) inside the Question text."
    else:
        format_specific_rules = f"Provide exactly {fmt['n_correct']} Correct_Answer and {n_wrong} Wrong_Answer item(s)."

    difficulty_specific_rules = _DIFFICULTY_RULES.get(difficulty, _DIFFICULTY_RULES["medium"])
    if difficulty == "hard":
        channel_idx = schedule_index if schedule_index is not None else variant_index
        channel = _EVIDENCE_CHANNELS[channel_idx % len(_EVIDENCE_CHANNELS)]
        name_pool = _NAME_POOL_HINTS.get(lang, _NAME_POOL_HINTS["en"])
        name_hint = name_pool[channel_idx % len(name_pool)]
        variant_slot = variant_index % len(_VARIANT_TOPOLOGY_DIRECTIVES)
        topology_directive = _VARIANT_TOPOLOGY_DIRECTIVES[variant_slot]
        difficulty_specific_rules = difficulty_specific_rules.format(
            anti_template_rules=_ANTI_TEMPLATE_RULES.format(
                channel=channel,
                name_hint=name_hint,
                variant_slot=variant_slot,
                topology_directive=topology_directive,
            ),
            grounded_distractor_rules=_GROUNDED_DISTRACTOR_RULES,
        )
    else:
        difficulty_specific_rules += "\n" + _GROUNDED_DISTRACTOR_RULES
    distractor_strategy = _DISTRACTOR_STRATEGY_BY_OPERATION.get(
        primary_op,
        "Wrong answers must be the answer a model gives when it shortcuts the required cognitive operation. "
        "Do NOT use obviously absurd or unrelated distractors.",
    )

    if previous_question is not None:
        is_prev_dict = isinstance(previous_question, dict)
        failure_reason = previous_question.get("_failure_reason") if is_prev_dict else None
        failure_detail = previous_question.get("_failure_detail") if is_prev_dict else None
        failed_draft = previous_question.get("_failed_draft") if is_prev_dict else None
        gate_reason = previous_question.get("gate_reason") if is_prev_dict else None
        prev_for_dump = (
            {
                k: v
                for k, v in previous_question.items()
                if k not in (
                    "solver_trace",
                    "selected_option_counts",
                    "quality_review",
                    "_failure_reason",
                    "_failure_detail",
                    "_failed_draft",
                )
            }
            if is_prev_dict
            else previous_question
        )
        prev_str = json.dumps(prev_for_dump, indent=2, ensure_ascii=False)
        trace_section = _format_solver_trace_section(previous_question, primary_op)
        review_section = _format_quality_review_section(previous_question)
        if gate_reason == "quality_review_rejected":
            solver_result = previous_question.get("solver_result") or "within target difficulty band"
            retry_feedback = (
                "## ⚠ RETRY — Previous Candidate Failed Content Quality Review\n"
                f"The candidate below passed the difficulty gate ({solver_result}) but was REJECTED by the content quality reviewer. "
                "Fix EVERY defect listed below while keeping the item genuinely challenging for a CoT solver.\n\n"
                "### Previous Candidate (rejected by quality review)\n"
                f"```json\n{prev_str}\n```\n\n"
                f"{review_section}"
                f"{trace_section}"
                "### Mandatory Quality & Anti-Shortcut Fixes\n"
                "- **Eliminate Competing Interpretations**: Close any pragmatic or spatial loophole (e.g. a sub-zone sign that still allows watching from outside, or an utterance equally plausible as self-interest) using hard, implicit operational constraints.\n"
                "- **Override +/-1 Fuzzy Quantifier Edges**: NEVER pit 'almost none / nearly half / 几乎没有 / 将近一半' (>0) against '=0' across a +/-1 boundary even if the diagnosis report mentions it; keep numeric gaps >= 4 units away from the midpoint or close counts via an explicit post-update check, and close any intermediate sales/transfers so CoT cannot bypass stale-artifact reasoning.\n"
                "- **Align De Re / De Dicto Perspective**: When labels or lids were swapped without an agent's knowledge, never phrase 'what X has in mind' options with omniscient descriptors ('currently capped with...') that make both physical and mental targets defensible.\n"
                "- **Eliminate CoT Shortcuts & Old Templates**: Do NOT use front-loaded prior-event parables, 4-stage occlusion tables, or child generic-rule permission templates; verify the solver must traverse the intended reasoning hop rather than a surface phrasing shortcut, and differentiate from any accepted sibling variants.\n\n"
            )
        elif gate_reason == "too_hard_or_unanswerable":
            solver_result = previous_question.get("solver_result") or "0 times"
            retry_feedback = (
                "## ⚠ RETRY — Previous Attempt Was Unanswerable / Broken (0% Solve Rate)\n"
                "The question below was rejected because the solver model solved it below the minimum "
                f"answerability band ({solver_result}), indicating a likely premise gap, physical contradiction, "
                "overlapping numeric estimate, or factually true distractor.\n\n"
                "### Previous Question (rejected)\n"
                f"```json\n{prev_str}\n```\n\n"
                f"{trace_section}"
                "### How to fix answerability while keeping genuine ToM difficulty\n"
                "- Ensure every premise needed for the correct option is explicitly observable or inferable before target_moment\n"
                "- Ensure NO distractor remains factually true or practically superior under the story constraints\n"
                "- If using approximate quantifiers ('nearly half', 'almost none', '将近一半', '几乎没有'), state total-count scope explicitly and keep qualitative comparisons at least 4 units away from the midpoint (never separated by +/-1 rounding)\n"
                "- Do NOT leave an overheard confession (e.g. 'I rewrote one of hers last night') unaccounted for if the target agent is supposed to believe the criticized work is her own\n"
                "- Avoid genuine cultural/moral ties; anchor the target emotion/norm in explicit prior commitments\n\n"
            )
        elif gate_reason == "too_easy" or (gate_reason is None and not failure_reason):
            solver_result = previous_question.get("solver_result") if is_prev_dict else None
            retry_feedback = (
                "## ⚠ RETRY — Previous Attempt Was Too Easy\n"
                "The question below was generated for this same error pattern but rejected because "
                f"the target model answered it correctly too often ({solver_result or 'every time'}). "
                "Do NOT do a 1-to-1 re-skinning (merely swapping character names, props, or settings while keeping the same causal graph). "
                "You MUST upgrade the reasoning topology so a 32k CoT solver cannot trivially track it.\n\n"
                "### Previous Question (rejected)\n"
                f"```json\n{prev_str}\n```\n\n"
                f"{trace_section}"
                "### Mandatory Structural Escalation Rules (NOT mere surface re-skinning)\n"
                "- **No Structural Isomorphism**: Keep or change the setting as needed, but ADD a new reasoning hop — e.g., escalate a 1st-order unobserved swap into a 2nd-order belief-about-belief question ('What does A think B expects/intends...'), OR replace a single update with two sequential updates where an intermediate partial rollback/re-labeling creates a competing stale belief.\n"
                "- **Counter-Directional Partial Cue**: Make the target agent's partial observation (overheard fragment, text, label, or visible trace) point toward a WRONG option so naive CoT trusts it, while ONLY reconciling earlier timing/access boundaries proves the correct option. NEVER let the partial cue reinforce the correct answer.\n"
                "- **No Distractor-Killing Patches**: NEVER insert convenience sentences in the story that render a strong distractor physically/factually impossible (e.g., do NOT write that an inspector left/cancelled the check, that a rival drove away, or that prior users confirmed daily use) and NEVER add early explicit self-disqualifications ('I only like X', 'Swimming, sorry', or giving away one's own tool before asking). Keep every distractor physically live so it fails ONLY on epistemic access or timing.\n"
                "- **No Front-Loaded Explanatory Parables & No 0-Hop Spoilers**: Do NOT open with a prior-event story that explicitly explains the ending's causal trick, and NEVER add camera-closeup spoilers on abandoned objects; plant clues as incidental operational facts inside the current scene.\n"
                "- **Rule Conflict Resolution**: If a surface phrasing or template constraint in the Dimension-Level Error Pattern report above forces a 1-option template match (e.g. only 1 option matching a two-part message) or a 0-hop physical-location lookup (e.g. asking only why a statement disagrees with objective position when the object's location is literally narrated), OVERRIDE that surface constraint: make at least two options match the two-part framing (differing only on implicit desire/routine cues, not explicit Tuesday vs. Wednesday calendars), ensure distractor 'because' clauses are not objectively false in the world state, and ask at the epistemic belief/handover level while still testing "
                f"`{primary_op}`.\n"
                "- **Explicit Retry Delta in `reasoning_trap_plan`**: Inside `reasoning_trap_plan`, first state (1) the exact leak/shortcut that made the rejected draft too easy, (2) the new topological hop or counter-directional cue added here, and (3) why the strongest distractor stays physically live without a distractor-killing patch. Make at least one wrong answer match what a model outputs if it skips "
                f"{primary_op} and stays consistent with all but one decisive fact.\n\n"
            )
        elif gate_reason in ("missing_eval_stats", "quality_review_error") and not failure_reason:
            retry_feedback = (
                "## RETRY — Previous Attempt Could Not Be Scored or Reviewed\n"
                "The gate/reviewer did not return a complete usable result, so there is no "
                "valid verdict for this attempt. Generate another question for the same "
                "diagnosis and requested difficulty without inferring that the previous draft "
                "was too easy, too hard, or flawed.\n\n"
            )
        else:
            detail_line = (
                f"Offending detail: `{failure_detail}` (introduce it explicitly in the story or remove/rephrase it in options).\n"
                if failure_detail
                else ""
            )
            retry_feedback = (
                "## RETRY — Previous Attempt Failed Structured Validation\n"
                f"The previous generation failed because: {str(failure_reason).replace('_', ' ')}.\n"
                f"{detail_line}"
                "Return a complete object matching the schema exactly. Do not omit required fields.\n\n"
                f"Previous attempt metadata: {prev_str}\n\n"
            )

        if failure_reason and gate_reason in ("too_easy", "too_hard_or_unanswerable", "quality_review_rejected"):
            validation_note = (
                "### ⚠ Additional Structural Validation Failure on Intermediate Rewrite\n"
                f"Your previous rewrite attempt was rejected by structural validation for: `{str(failure_reason).replace('_', ' ')}`.\n"
            )
            if failure_detail:
                validation_note += (
                    f"- **Offending Token / Detail**: `{failure_detail}` "
                    "(introduce it explicitly in the story or remove/rephrase it in options).\n"
                )
            if isinstance(failed_draft, dict) and failed_draft:
                validation_note += (
                    "- **Rejected Intermediate Draft** (fix the validation error while keeping the difficulty escalation above):\n"
                    f"```json\n{json.dumps(failed_draft, indent=2, ensure_ascii=False)}\n```\n"
                )
            retry_feedback += validation_note + "\n"
    else:
        retry_feedback = ""

    retry_feedback += _format_sibling_variants_section(sibling_questions)

    common_patterns = _sanitize_report_items(report.get("common_error_patterns", []))
    failure_trigger = _sanitize_report_items(report.get("failure_trigger", []))
    required_distractor_logic = _sanitize_report_items(report.get("required_distractor_logic", []))
    hard_constraints = _sanitize_report_items(report.get("hard_constraints", []))
    synthesis_themes = report.get("recommended_synthesis_themes", [])
    dimension = report.get("dimension", "unknown")

    # 对 BigToM：dimension 字段即 condition_type，在 format_specific_rules 里额外强调
    if dataset_name == "BigToM" and dimension and dimension != "unknown":
        format_specific_rules = (
            f"{format_specific_rules} "
            f"IMPORTANT: set meta_condition_type to exactly \"{dimension}\" "
            f"(this is the condition type diagnosed from the bad cases)."
        )

    # 对 SoMBench：按 qtype 给精确的字段规则，并强制 meta_dim 等于诊断出的真实 dim
    # （Q4 的 rubric 评分按 meta.dim 取，dim 必须命中 q4_judge_prompts.json 的键）。
    if dataset_name == "SoMBench":
        _sm_dim = sm_dim  # 来自上面 _meta.dimension 的权威解析
        _SM_RULES = {
            "Q1": "输出 story/question + correct_answer + wrong_answer_1/2/3（共 4 选项，1 正 3 误）。",
            "Q2": "输出 correct_answers（1-4 个正确）+ wrong_answers（1-4 个干扰），选项总数=5；其中允许并鼓励约 15%-20% 的题恰好只有 1 个正确项。",
            "Q3": (
                "输出 variants（2-3 个同骨架反事实变体，分别对应不同的 correct_verdict：是/否/无法确定）。"
                if sombench_q3_contrastive
                else "只输出 correct_verdict（是/否/无法确定 之一），另两个判定自动作为干扰项，不要给 wrong_answer。"
            ),
            "Q4": "只输出 reference_points（3-8 条参考要点列表），不要任何 wrong_answer。",
        }
        format_specific_rules = _SM_RULES.get(sm_qtype, _SM_RULES["Q1"])
        if _sm_dim:
            format_specific_rules += f" 必须把 meta_dim 设为精确的 \"{_sm_dim}\"（诊断出的维度，不得改写）。"

    report_summary = json.dumps({
        "dimension": dimension,
        "common_error_patterns": common_patterns,
        "primary_cognitive_operation": primary_op,
        "secondary_cognitive_operations": report.get("secondary_cognitive_operations", []),
        "recommended_synthesis_themes": synthesis_themes,
        "difficulty_distribution": difficulty_distribution,
        "failure_trigger": failure_trigger,
        "required_distractor_logic": required_distractor_logic,
        "hard_constraints": hard_constraints,
        "difficulty_policy": policy,
    }, indent=2, ensure_ascii=False)

    if dataset_name == "SoMBench" and sm_qtype == "Q3" and not sombench_q3_contrastive:
        verdict = ("是", "否", "无法确定")[variant_index % 3]
        skeleton = json.loads(json.dumps(fmt["json_skeleton"], ensure_ascii=False))
        skeleton["questions"][0]["correct_verdict"] = verdict
        fmt = dict(fmt)
        fmt["json_skeleton"] = skeleton
        format_specific_rules += f" 本变体必须构造证据支持的正确判定：{verdict}。不要把示例值当作固定答案。"

    return STAGE2_GENERATION_FROM_REPORT_PROMPT.format(
        format_description=fmt["description"],
        complexity_hint=fmt.get("complexity_hint", "Follow the dataset format specification."),
        json_skeleton=json.dumps(fmt["json_skeleton"], indent=2, ensure_ascii=False),
        report_summary=report_summary,
        primary_cognitive_operation=primary_op,
        common_error_patterns="\n".join(f"- {p}" for p in common_patterns) or "- failed to perform required cognitive operation",
        failure_trigger="\n".join(f"- {p}" for p in failure_trigger) or "- preserve the diagnosed reasoning trap",
        required_distractor_logic="\n".join(f"- {p}" for p in required_distractor_logic) or "- include a distractor for the diagnosed shortcut",
        hard_constraints="\n".join(f"- {p}" for p in hard_constraints) or "- include at least one information-boundary constraint",
        synthesis_themes="\n".join(f"- {t}" for t in synthesis_themes) or "- everyday social scenarios",
        difficulty=difficulty,
        format_specific_rules=format_specific_rules,
        target_count=target_count,
        difficulty_specific_rules=difficulty_specific_rules,
        distractor_strategy=distractor_strategy,
        retry_feedback=retry_feedback,
        language_directive=_SYNTHESIS_LANGUAGE_DIRECTIVES.get(lang, _SYNTHESIS_LANGUAGE_DIRECTIVES["en"]),
    )


