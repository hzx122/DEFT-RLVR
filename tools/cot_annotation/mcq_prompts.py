"""Phase 3: blind multiple-choice CoT prompt for the trajectory-token teacher.

Unlike the legacy ``cot_prompts.get_cot_reasoning_prompt`` (which LEAKS the GT action as a
hint and asks the model to rationalize it), this prompt gives the teacher ONLY the scene
inputs (multi-view frames, ego state, route/instruction) plus a set of candidate 5s
trajectories expanded as waypoints + a derived action label. The teacher does not see the
GT trajectory and does not know which option is the oracle. It must reason about road
structure, key agents, risk, and route compliance, then pick exactly one option.
"""

from __future__ import annotations

from typing import Any

MCQ_SYSTEM_PROMPT = (
    "You are an expert autonomous-driving planner. You are shown the recent multi-view "
    "camera history and the ego vehicle's state, plus several candidate 5-second future "
    "trajectories. You must choose the single best trajectory: the one that is safe, "
    "collision-free, comfortable, and compliant with the driving route/command. "
    "You are NOT told which candidate is correct. Reason only from what you observe."
)

# Coordinate convention matches the unified schema / codebook waypoints.
_FRAME_NOTE = (
    "Trajectory coordinates are in meters in the ego frame: +x is forward, +y is to the "
    "left. Each candidate lists 10 waypoints at t = 0.5s .. 5.0s (0.5s apart)."
)
# Same coordinate convention, but for the two-turn Part-1 where NO candidates are in context yet
# (the ego trajectory itself is what is being planned over t = 0.5s .. 5.0s).
_FRAME_NOTE_NO_CAND = (
    "Trajectory coordinates are in meters in the ego frame: +x is forward, +y is to the "
    "left. Plan the ego's 5-second future motion (t = 0.5s .. 5.0s)."
)


def _format_candidate(cand: dict[str, Any], include_action_label: bool = False) -> str:
    pts = ", ".join(f"({x:.2f},{y:.2f})" for x, y in cand["waypoints_xy"])
    # 默认只给 waypoint 轨迹本身，让 teacher 直接从几何推理；
    # 规则派生的 action_label 仅保留在数据/viewer 里，不注入 prompt（避免“信标签”而非“读几何”、规则误标带偏）。
    head = f"Option {cand['letter']}"
    if include_action_label:
        head += f" [derived action: {cand['action_label']}]"
    return f"{head}\n  waypoints xy: [{pts}]"


def _scene_block(state_text: str, mention_candidates: bool = True) -> str:
    """Scene + ego-state + frame-convention preamble (everything before the candidates).
    ``mention_candidates=False`` for the two-turn Part-1, where no candidates exist yet."""
    return (
        "Multiple forward-facing camera streams are mounted on the ego vehicle; the frames "
        "above are ordered from oldest to newest.\n\n"
        f"{state_text}\n\n"
        f"{_FRAME_NOTE if mention_candidates else _FRAME_NOTE_NO_CAND}\n\n"
    )


def _candidates_block(mcq: dict[str, Any], include_action_label: bool) -> str:
    return "\n".join(_format_candidate(c, include_action_label) for c in mcq["candidates"])


def _mcq_header(state_text: str, mcq: dict[str, Any], include_action_label: bool) -> tuple[str, str]:
    """Shared scene + candidate block reused by the option-coupled (direct) styles; returns
    (block, letters)."""
    letters = ", ".join(mcq["option_letters"])
    header = (
        f"{_scene_block(state_text)}"
        "Below are the candidate future trajectories. Exactly one is the best choice.\n"
        f"{_candidates_block(mcq, include_action_label)}\n\n"
    )
    return header, letters


def build_mcq_user_prompt(state_text: str, mcq: dict[str, Any], include_action_label: bool = False) -> str:
    """AutoVLA-style CoT: flat scene/agents/risk/route decomposition (the default)."""
    header, letters = _mcq_header(state_text, mcq, include_action_label)
    return (
        f"{header}"
        "Analyze the scene and decide. Think step by step about:\n"
        "1. Scene & road structure (lanes, intersections, signals, markings).\n"
        "2. Critical agents (vehicles, pedestrians, cyclists) and what they will do.\n"
        "3. Risk factors and which candidates would be unsafe or cause a collision.\n"
        "4. Route/command compliance (does the candidate follow the intended direction?).\n"
        "5. Compare the remaining candidates and pick the single best one.\n\n"
        "Write your reasoning for each of the five aspects above, then end your answer with a "
        "final line in EXACTLY this format (nothing after it):\n"
        f"FINAL_CHOICE: <one letter from [{letters}]>\n"
    )


def build_mcq_user_prompt_causal(state_text: str, mcq: dict[str, Any], include_action_label: bool = False) -> str:
    """Causal CoT: one explicit cause->effect chain that derives the required maneuver, then
    maps it onto the candidates. Reasons about consequences, not a flat checklist; keeps the
    SAME FINAL_CHOICE footer so the verifier is unchanged."""
    header, letters = _mcq_header(state_text, mcq, include_action_label)
    return (
        f"{header}"
        "Analyze the scene and decide. Reason CAUSALLY rather than listing observations: build "
        "one explicit cause->effect chain from what you observe to the single choice you commit "
        "to. Use only what is visible; never cite unseen future events.\n"
        "1. Evidence: the few facts that actually constrain the decision (road structure, the "
        "critical agent(s) and what they are about to do).\n"
        "2. Causal chain: visible change / key constraint -> its likely consequence (collision, "
        "route deviation, or infeasibility) -> the high-level maneuver the scene requires "
        "(direction, and whether to keep speed, slow, or stop). Treat route/command compliance "
        "as one of these constraints, e.g. 'pedestrian stepping off the curb ahead -> holding "
        "speed would hit them -> must brake and stay in lane'.\n"
        "3. Decision: map that required maneuver onto the candidates and pick the single one "
        "whose waypoints best realize it; the rest fail because they violate one of the causes "
        "above.\n\n"
        "Write the three points above, then end your answer with a final line in EXACTLY this "
        "format (nothing after it):\n"
        f"FINAL_CHOICE: <one letter from [{letters}]>\n"
    )


MCQ_SYSTEM_PROMPT_CAUSAL = (
    MCQ_SYSTEM_PROMPT
    + " Reason causally: connect what you observe to your choice through explicit "
    "cause-and-effect, not a flat list of observations."
)

# Style registry: --cot-style selects HOW to reason (flat vs causal). This is the
# option-coupled (direct) path -- the model reasons about the candidates directly.
MCQ_SYSTEM_PROMPTS = {"autovla": MCQ_SYSTEM_PROMPT, "causal": MCQ_SYSTEM_PROMPT_CAUSAL}
MCQ_USER_BUILDERS = {"autovla": build_mcq_user_prompt, "causal": build_mcq_user_prompt_causal}
COT_STYLES = tuple(MCQ_USER_BUILDERS)


# --------------------------------------------------------------------------------------
# Orthogonal axis: --cot-mode. "direct" = the option-coupled styles above (current behavior).
# "isolated" = option-INDEPENDENT reasoning: the model first plans as if no options existed
# and commits to a HIGH_LEVEL_DECISION, then (Part 2) matches that decision onto the
# candidates. SFT keeps only Part 1 (general reasoning + decision); Part 2 is teacher-only
# scaffolding used for the oracle-verified FINAL_CHOICE. The Part-1 reasoning body is taken
# from the chosen --cot-style, so the two axes compose.
# --------------------------------------------------------------------------------------

# Anchors for downstream SFT truncation: keep up to and including the line that starts with
# ISOLATED_DECISION_TAG; drop everything from the ISOLATED_PART2_TAG header onward.
ISOLATED_DECISION_TAG = "HIGH_LEVEL_DECISION:"
ISOLATED_PART2_TAG = "PART 2 — OPTION MATCH"

# Per-style option-blind Part-1 reasoning body (must not reference the candidates).
# The "causal" body is iterated (see CAUSAL_ISOLATED_PLAN_VERSIONS below); _PLAN_BODY only
# holds the non-iterated styles. autovla is the FIXED baseline reference -- never edit it.
_PLAN_BODY = {
    "autovla": (
        "1. Scene & road structure (lanes, intersections, signals, markings).\n"
        "2. Critical agents (vehicles, pedestrians, cyclists) and what they will do; the "
        "risks to avoid.\n"
        "3. Route/command compliance (which direction and maneuver the route requires).\n"
        "4. The speed/curvature profile the ego should follow.\n"
    ),
}

# ----------------------------------------------------------------------------------------
# Versioned (causal, isolated) Part-1 reasoning guidance. THIS is the only thing the prompt-
# iteration experiment edits. Rules: (a) option-blind -- never reference candidates/options/
# letters; (b) never leak the oracle or any answer hint; (c) must not harm already-correct
# cases. APPEND a new integer-keyed version each round; NEVER delete or mutate an old one
# (we keep the full history for provenance + regression comparison). v1 == the original
# body that shipped with build_mcq_user_prompt_isolated.
# ----------------------------------------------------------------------------------------
CAUSAL_ISOLATED_PLAN_VERSIONS: dict[int, str] = {
    1: (
        "1. Evidence: the few history-visible facts that actually constrain the motion (road "
        "structure, the critical agent(s) and what they are about to do).\n"
        "2. Causal chain: visible change / key constraint -> its likely consequence "
        "(collision, route deviation, or infeasibility) -> the high-level maneuver it forces "
        "(direction, and whether to keep speed, slow, or stop).\n"
    ),
    2: (
        # v2: high-level, scenario-agnostic. The dominant v1 failure was the const-velocity "
        # prior leaking back through reasoning -- the model used the ego's CURRENT motion (its "
        # speed / small acceleration) and an assumed-clear scene as evidence to keep going. v2 "
        # states one principle that covers all of it (current motion is an initial condition, "
        # not a justification; the scene's causal constraints decide the maneuver) without "
        # enumerating any specific scene type. Also forces a single reading (anti-loop / brevity).
        "1. Evidence: from the history-visible scene, identify only the few facts that causally "
        "constrain the future motion -- the road/route structure and any element whose state "
        "changes what the ego can safely, legally, or feasibly do next. Commit to a SINGLE "
        "reading of the scene; do not enumerate competing interpretations or compute "
        "trajectories here.\n"
        "2. Causal chain: for each constraint reason  scene -> consequence (what becomes unsafe, "
        "illegal, infeasible, or off-route) -> the maneuver it forces (direction, and whether to "
        "keep speed, slow, or stop). Treat the ego's CURRENT motion (its speed and acceleration) "
        "as only the starting condition to be acted upon, NEVER as evidence that the motion "
        "should continue unchanged: the plan follows from the scene, not from the current "
        "velocity. Unless the scene positively shows that continuing unchanged is safe and "
        "on-route, let the constraints -- not the momentum -- decide the maneuver.\n"
    ),
    3: (
        # v3: v2's causal principle plus an explicit anti-enumeration / anti-oscillation bullet.
        # Designed to pair with cot_mode="twoturn" (Part 1 generated with NO candidates in
        # context), where the dominant truncation cause -- per-candidate waypoint arithmetic and
        # self-overturning loops in the think phase -- is structurally removed; the bullet hardens
        # against the model inventing option-like trajectories anyway.
        "1. Evidence: from the history-visible scene, identify only the few facts that causally "
        "constrain the future motion -- the road/route structure and any element whose state "
        "changes what the ego can safely, legally, or feasibly do next. Commit to a SINGLE "
        "reading of the scene; do not enumerate competing interpretations.\n"
        "2. Causal chain: for each constraint reason  scene -> consequence (what becomes unsafe, "
        "illegal, infeasible, or off-route) -> the maneuver it forces (direction, and whether to "
        "keep speed, slow, or stop). Treat the ego's CURRENT motion (its speed and acceleration) "
        "as only the starting condition to be acted upon, NEVER as evidence that the motion "
        "should continue unchanged: the plan follows from the scene, not from the current "
        "velocity. Unless the scene positively shows that continuing unchanged is safe and "
        "on-route, let the constraints -- not the momentum -- decide the maneuver.\n"
        "3. Be decisive and brief: you have NOT been shown any answer options, so do not invent, "
        "enumerate, score, or compute hypothetical trajectories or their coordinates/speeds. "
        "State your reading of the scene in a few sentences and commit; do not loop back to "
        "recompute or second-guess a reading you have already made.\n"
    ),
    4: (
        # v4: decouple the SPEED axis from the DIRECTION axis of the plan. Motivated by the
        # v0(sees-options) vs v3(blind) flip isolation: the cases v3 lost vs the option-seeing
        # baseline ("A-class") were route-AMBIGUOUS scenes (road may go straight or curve into a
        # side road / turn) where blind planning, forced to commit a single direction, defaulted
        # to "go straight + hold speed" -- dragging the speed decision wrong too and falling into
        # the const-velocity trap. v4 keeps v3's anti-momentum principle verbatim (protects the
        # strong-causal decel/stop cases, "B-class"), but (a) forces the SPEED decision firmly
        # from hazards INDEPENDENTLY of direction, and (b) allows DIRECTION to stay tentative
        # (name 1-2 plausible directions) when the route geometry is genuinely unsettleable from
        # history alone, deferring that one axis to the candidate geometry in Part 2.
        "1. Evidence: from the history-visible scene, identify only the few facts that causally "
        "constrain the future motion -- the road/route structure and any element whose state "
        "changes what the ego can safely, legally, or feasibly do next.\n"
        "2. Causal chain: for each constraint reason  scene -> consequence (what becomes unsafe, "
        "illegal, infeasible, or off-route) -> the maneuver it forces. Treat the ego's CURRENT "
        "motion (its speed and acceleration) as only the starting condition to be acted upon, "
        "NEVER as evidence that the motion should continue unchanged: the plan follows from the "
        "scene, not from the current velocity. Unless the scene positively shows that continuing "
        "unchanged is safe and on-route, let the constraints -- not the momentum -- decide the "
        "maneuver.\n"
        "3. SPEED first, and firmly: decide whether to keep speed, slow, or stop from the hazards "
        "alone (signals, a lead or stopped vehicle, a crossing agent, a stop line, a tight curve "
        "or intersection). This decision holds REGARDLESS of which way the road goes -- never "
        "default to holding speed just because the path looks clear or because you are unsure "
        "where the road leads.\n"
        "4. DIRECTION only as far as the evidence supports: if the route geometry is genuinely "
        "ambiguous -- the road may continue straight OR curve / turn / lead into a side road and "
        "the history alone cannot settle which -- do NOT force a single guess; name the 1-2 "
        "plausible directions and leave the final pick to the candidate geometry in Part 2. Do "
        "not invent or compute hypothetical trajectories here; just state which directions are in "
        "play. When the evidence DOES settle the direction, commit to it.\n"
    ),
}

# Default version used when --prompt-version is not given. Bump as new versions are added.
CAUSAL_ISOLATED_PLAN_LATEST = max(CAUSAL_ISOLATED_PLAN_VERSIONS)


def causal_isolated_plan_body(version: int | None = None) -> str:
    """Return the versioned (causal, isolated) Part-1 body. None -> latest."""
    v = CAUSAL_ISOLATED_PLAN_LATEST if version is None else int(version)
    if v not in CAUSAL_ISOLATED_PLAN_VERSIONS:
        raise ValueError(
            f"unknown causal-isolated prompt version {v!r}; "
            f"available: {sorted(CAUSAL_ISOLATED_PLAN_VERSIONS)}"
        )
    return CAUSAL_ISOLATED_PLAN_VERSIONS[v]

_ISOLATED_INTRO = {
    "autovla": (
        "This is a multiple-choice problem, but solve it in TWO option-independent parts. In "
        "Part 1 reason as if you must plan the ego trajectory yourself; ignore that options "
        "exist until Part 2."
    ),
    "causal": (
        "This is a multiple-choice problem, but solve it in TWO option-independent parts. In "
        "Part 1 reason CAUSALLY, as if you must plan the ego trajectory yourself; ignore that "
        "options exist until Part 2. Use only history-visible evidence; never cite unseen "
        "future events."
    ),
}

_DECISION_LINE = (
    "Then commit to a high-level decision on its own line in EXACTLY this format:\n"
    "HIGH_LEVEL_DECISION: <direction (e.g. go straight / turn left / change lane left) + "
    "speed profile (e.g. hold ~Xm/s / decelerate to a stop / accelerate gently), one "
    "sentence, with the main cause>\n"
)

# v4 variant: speed must still be committed firmly, but direction may stay tentative (1-2
# options) when the route geometry is genuinely ambiguous -- to be resolved by candidate
# geometry in Part 2. Only used for the (causal, version>=4) plan body.
_DECISION_LINE_V4 = (
    "Then commit to a high-level decision on its own line in EXACTLY this format:\n"
    "HIGH_LEVEL_DECISION: <speed profile, committed firmly (e.g. decelerate to a stop / hold "
    "~Xm/s / slow then proceed) + direction: either a single direction if the evidence settles "
    "it, or '<dir A> or <dir B> (resolve in Part 2)' if the route geometry is genuinely "
    "ambiguous; one sentence, with the main cause>\n"
)


def _decision_line(style: str, version: int | None) -> str:
    """Pick the HLD decision line. v4+ (causal) decouples a firmly-committed speed from a
    possibly-tentative direction; all earlier versions keep the single-direction format."""
    v = CAUSAL_ISOLATED_PLAN_LATEST if version is None else int(version)
    return _DECISION_LINE_V4 if (style == "causal" and v >= 4) else _DECISION_LINE

_ISOLATED_SYSTEM_ADDENDUM = (
    "Work in two stages: FIRST decide what the ego vehicle should do using ONLY the scene and "
    "ego state, as if no options existed; THEN match that decision against the candidates. "
    "Never revise your decision to fit an option."
)


def _part2_match(candidates_block: str, letters: str, v4: bool = False) -> str:
    if v4:
        # v4 Part-1 may leave DIRECTION tentative (1-2 options) while the SPEED profile is firmly
        # committed. Tell Part-2 to honor the committed speed and use the candidate geometry to
        # settle the direction among the ones Part-1 flagged.
        match_instr = (
            "Pick the candidate that realizes your HIGH_LEVEL_DECISION. Your committed SPEED "
            "profile (keep speed / slow / stop) is binding: rule out any candidate inconsistent "
            "with it. If Part 1 left the DIRECTION tentative, use the candidate waypoint geometry "
            "to settle which of the directions you flagged is correct; if Part 1 settled the "
            "direction, keep it. Do not revise Part 1's speed decision to fit an option.\n"
        )
    else:
        match_instr = (
            "Pick the candidate whose waypoint geometry best realizes your HIGH_LEVEL_DECISION "
            "(direction and speed/curvature); rule out the rest as inconsistent. Do not revise "
            "Part 1 to fit an option.\n"
        )
    return (
        f"\n{ISOLATED_PART2_TAG} (only now use the options)\n"
        "Below are the candidate future trajectories. Exactly one is the best choice.\n"
        f"{candidates_block}\n\n"
        f"{match_instr}"
        "End your answer with a final line in EXACTLY this format (nothing after it):\n"
        f"FINAL_CHOICE: <one letter from [{letters}]>\n"
    )


def build_mcq_user_prompt_isolated(
    state_text: str, mcq: dict[str, Any], include_action_label: bool = False, style: str = "autovla",
    version: int | None = None,
) -> str:
    """Option-isolated CoT: Part 1 plans without the candidates and ends in a
    HIGH_LEVEL_DECISION; Part 2 matches that decision onto the candidates -> FINAL_CHOICE.
    The Part-1 body follows ``style`` so this composes with --cot-style. For style="causal"
    the Part-1 body is the versioned guidance (``version``, default latest); ``version`` is
    ignored for other styles."""
    letters = ", ".join(mcq["option_letters"])
    plan_body = causal_isolated_plan_body(version) if style == "causal" else _PLAN_BODY[style]
    return (
        f"{_scene_block(state_text)}"
        f"{_ISOLATED_INTRO[style]}\n\n"
        "PART 1 — PLAN (reason WITHOUT the options)\n"
        "In 1-2 concise sentences each:\n"
        f"{plan_body}"
        f"{_decision_line(style, version)}"
        f"{_part2_match(_candidates_block(mcq, include_action_label), letters, style == 'causal' and (CAUSAL_ISOLATED_PLAN_LATEST if version is None else int(version)) >= 4)}"
    )


def build_mcq_part1_prompt(
    state_text: str, mcq: dict[str, Any], style: str = "causal", version: int | None = None,
) -> str:
    """Two-turn Part-1 (turn 1): plan the maneuver from the scene with NO candidates in context
    at all. Identical Part-1 wording to the isolated mode, minus the Part-2 candidate block --
    so the model physically cannot peek at / compute the options during the plan (the dominant
    truncation cause). Ends at HIGH_LEVEL_DECISION; the candidates arrive only in turn 2."""
    plan_body = causal_isolated_plan_body(version) if style == "causal" else _PLAN_BODY[style]
    return (
        f"{_scene_block(state_text, mention_candidates=False)}"
        f"{_ISOLATED_INTRO[style]}\n\n"
        "PART 1 — PLAN (no options are shown to you; plan the ego maneuver from the scene alone)\n"
        "In 1-2 concise sentences each:\n"
        f"{plan_body}"
        f"{_decision_line(style, version)}"
    )


def build_mcq_part2_prompt(mcq: dict[str, Any], include_action_label: bool = False,
                           style: str = "causal", version: int | None = None) -> str:
    """Two-turn Part-2 (turn 2): a short follow-up that finally reveals the candidates and asks
    the teacher to match its already-committed HIGH_LEVEL_DECISION onto them -> FINAL_CHOICE.
    Text-only (no images; the scene is in the turn-1 history)."""
    letters = ", ".join(mcq["option_letters"])
    v = CAUSAL_ISOLATED_PLAN_LATEST if version is None else int(version)
    v4 = (style == "causal" and v >= 4)
    return _part2_match(_candidates_block(mcq, include_action_label), letters, v4).lstrip("\n")


# Mode axis registry + composed dispatchers used by the entry point.
COT_MODES = ("direct", "isolated", "twoturn")


def mcq_system_prompt(style: str, mode: str = "direct") -> str:
    """Compose the system prompt from the orthogonal (style, mode) axes."""
    sys = MCQ_SYSTEM_PROMPTS[style]
    if mode in ("isolated", "twoturn"):
        return sys + " " + _ISOLATED_SYSTEM_ADDENDUM
    if mode == "direct":
        return sys
    raise ValueError(f"unknown cot-mode: {mode!r} (expected one of {COT_MODES})")


def mcq_user_prompt(
    style: str, mode: str, state_text: str, mcq: dict[str, Any], include_action_label: bool = False,
    version: int | None = None,
) -> str:
    """Compose the user prompt from the orthogonal (style, mode) axes. ``version`` selects the
    causal-isolated Part-1 guidance version (only used when style=="causal" and mode=="isolated")."""
    if mode == "direct":
        return MCQ_USER_BUILDERS[style](state_text, mcq, include_action_label)
    if mode == "isolated":
        return build_mcq_user_prompt_isolated(state_text, mcq, include_action_label, style, version)
    if mode == "twoturn":
        # For display/reconstruction only: show both turns concatenated. The live annotator
        # sends these as two separate API turns (see annotate_vllm_mcq.py).
        return (
            "[TURN 1 — PLAN]\n"
            + build_mcq_part1_prompt(state_text, mcq, style, version)
            + "\n[TURN 2 — OPTION MATCH]\n"
            + build_mcq_part2_prompt(mcq, include_action_label)
        )
    raise ValueError(f"unknown cot-mode: {mode!r} (expected one of {COT_MODES})")
