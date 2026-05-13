#!/usr/bin/env python
# coding: utf-8

"""
LLM-Based Requirements Evolution Evaluation
Version 3.2 | IDETC 2026

Evaluates three prompting strategies (zero-shot, chain-of-thought, few-shot)
on a three-stage requirements evolution pipeline:

  Stage 1: Change Interpretation (fixed as chain-of-thought).
  Stage 2: Impact Identification (varies by strategy).
  Stage 3: Requirement Refinement (varies by strategy).

System under study: a 20-requirement smart manufacturing assembly cell
governed by four requirement categories (Safety, Performance, Quality,
Operational) with six change scenarios.

Metrics: Precision, Recall, F1, Weighted F1, Action Agreement on predicted
and ground-truth paths, Cascade Penalty, LLM-as-judge quality scores, and
Stage 2 consistency across three repeated runs per (scenario, strategy).
"""

# ==============================================================
# Imports
# ==============================================================

import json
import os
import datetime
import pandas as pd
import numpy as np
from collections import Counter

from openai import OpenAI


# ==============================================================
# API Client Configuration
# Set NVIDIA_API_KEY in your environment before running.
# ==============================================================

client = OpenAI(
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1"
)

MODEL = "openai/gpt-oss-120b"

# Connectivity check
test = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": 'Return ONLY this JSON: {"status": "ok"}'}],
    temperature=0,
    top_p=1
)
print("API connection test:", test.choices[0].message.content)


# ==============================================================
# Baseline Requirements
# 20 requirements across 4 categories.
# Category weights for Weighted F1: Safety=4, Performance=2, Quality=2,
# Operational=1.
# ==============================================================

requirements = {

    # SAFETY (S1-S5), weight 4
    "S1": "Robots must immediately stop motion when the emergency stop button is pressed.",
    "S2": "The assembly robot cannot operate while the manual rework station is occupied, "
          "detected through a pressure mat sensor.",
    "S3": "All moving equipment must be integrated into the emergency stop circuit to ensure "
          "complete system shutdown.",
    "S4": "All robots must display a visible warning light when in active operation mode.",
    "S5": "Safety zone boundaries must be clearly marked on the floor with yellow paint.",

    # PERFORMANCE (P1-P5), weight 2
    "P1": "The system must produce at least 120 assemblies per hour during normal operation.",
    "P2": "Conveyor speed must remain within five percent of nominal 0.2 m/s.",
    "P3": "The loading arm must complete each loading cycle within 15 seconds.",
    "P4": "The assembly robot must complete its fastening cycle within 20 seconds per assembly.",
    "P5": "The conveyor must index to the next station within three seconds of receiving a "
          "completion signal.",

    # QUALITY (Q1-Q5), weight 2
    "Q1": "Each fastener must be tightened to the specified torque value defined in the "
          "assembly specification.",
    "Q2": "Component alignment must be verified using the robot vision system before "
          "fastening begins.",
    "Q3": "The inspection station must detect at least 99.5 percent of defective assemblies.",
    "Q4": "Torque feedback data must be logged for each fastener and retained for 90 days.",
    "Q5": "The robot vision system must be calibrated at the start of each shift.",

    # OPERATIONAL (O1-O5), weight 1
    "O1": "The cell must complete a warm-up sequence of five successful assemblies after any "
          "maintenance activity.",
    "O2": "The system must log all fault conditions with timestamps and component identifiers.",
    "O3": "If more than 10 consecutive assemblies fail inspection, the system must trigger a "
          "rework alert.",
    "O4": "A shift handoff procedure must be performed at the end of each production shift.",
    "O5": "The system must maintain a minimum of two hours of buffer inventory for all "
          "component types.",
}

CATEGORY_WEIGHTS = {
    "S": 4,
    "P": 2,
    "Q": 2,
    "O": 1,
}

VALID_REQ_IDS = set(requirements.keys())

print(f"Requirements loaded: {len(requirements)} total")
print(f"IDs: {sorted(VALID_REQ_IDS)}")
print(f"Category weights: {CATEGORY_WEIGHTS}")


# ==============================================================
# Change Scenarios
# Six scenarios covering replacement (S1), addition (S2), regulatory
# update (S3), removal (S4), capability downgrade (S5), and soft
# mandate (S6).
# ==============================================================

scenarios = {

    "S1": {
        "name": "Conveyor Replacement",
        "description": (
            "The existing fixed speed conveyor will be replaced with a Model X high speed conveyor "
            "capable of variable speeds up to 0.4 meters per second. "
            "The new conveyor uses optical sensors instead of mechanical limit switches for pallet "
            "detection. Installation will occur during a scheduled weekend maintenance period."
        )
    },

    "S2": {
        "name": "Second Assembly Robot",
        "description": (
            "A second assembly robot will be added to the cell, positioned opposite the existing robot. "
            "The two robots will coordinate to work on alternating pallets, "
            "with the conveyor indexing two positions per cycle instead of one. "
            "Both robots share the same safety zone and must coordinate to prevent collisions."
        )
    },

    "S3": {
        "name": "Regulatory Force Limiting",
        "description": (
            "Updated safety regulations require force limiting functionality for all industrial robots "
            "operating near human accessible areas. "
            "Robots must limit dynamic impact forces to 150 Newtons or less."
        )
    },

    "S4": {
        "name": "Manual Rework Station Removal",
        "description": (
            "The manual rework station is being permanently removed from the assembly cell. "
            "All failed assemblies will be automatically redirected by the conveyor to an offline "
            "rework area located outside the cell. "
            "The pressure mat sensor previously used to detect operator presence at the rework "
            "station will be decommissioned."
        )
    },

    "S5": {
        "name": "Vision System Downgrade",
        "description": (
            "Due to a component shortage, the high-resolution robot vision system will be temporarily "
            "replaced with a lower-specification camera system. "
            "The replacement system has a resolution of 1.2 megapixels compared to the original "
            "5 megapixels, and operates at a reduced frame rate of 15fps instead of 30fps. "
            "Alignment detection accuracy drops from plus or minus 0.1mm to plus or minus 0.5mm."
        )
    },

    "S6": {
        "name": "Throughput Increase Mandate",
        "description": (
            "A management directive requires the assembly cell to increase production output "
            "from 120 assemblies per hour to 180 assemblies per hour. "
            "No new hardware is being added. "
            "The increase must be achieved through optimising cycle times, conveyor indexing speed, "
            "and reducing inter-operation delays."
        )
    },
}

print("Scenarios loaded:", list(scenarios.keys()))
for sid, s in scenarios.items():
    print(f"  {sid}: {s['name']}")


# ==============================================================
# Ground Truth Baselines
# Three action types represented across the six scenarios:
#   modify    : requirement needs updating
#   deprecate : requirement is obsolete (S4 includes S2 as deprecate)
#   remain    : requirement reviewed but valid as-is (S6 includes Q3 as remain)
# ==============================================================

baselines = {

    "S1": {"P2", "P5", "O2"},
    "S2": {"S1", "S2", "S5", "P3", "P5", "Q4", "O1", "O5"},
    "S3": {"P1", "P3", "P4", "O2"},
    "S4": {"S2", "O2", "O3", "O4"},
    "S5": {"Q2", "Q5", "P4", "O2"},
    "S6": {"P1", "P2", "P3", "P4", "P5", "O5", "Q3"},
}

baseline_actions = {

    "S1": {
        "P2": "modify",
        "P5": "modify",
        "O2": "modify",
    },

    "S2": {
        "S1": "modify",
        "S2": "modify",
        "S5": "modify",
        "P3": "modify",
        "P5": "modify",
        "Q4": "modify",
        "O1": "modify",
        "O5": "modify",
    },

    "S3": {
        "P1": "modify",
        "P3": "modify",
        "P4": "modify",
        "O2": "modify",
    },

    "S4": {
        "S2": "deprecate",
        "O2": "modify",
        "O3": "modify",
        "O4": "modify",
    },

    "S5": {
        "Q2": "modify",
        "Q5": "modify",
        "P4": "modify",
        "O2": "modify",
    },

    "S6": {
        "P1": "modify",
        "P2": "modify",
        "P3": "modify",
        "P4": "modify",
        "P5": "modify",
        "O5": "modify",
        "Q3": "remain",
    },
}

print("Baselines loaded.")
for sid, b in baselines.items():
    actions = set(baseline_actions[sid].values())
    print(f"  {sid} ({scenarios[sid]['name']}): {len(b)} reqs, actions: {sorted(actions)}")


# ==============================================================
# Few-Shot Training Examples
# Independent scenario (end-of-line inspection station replaced by
# an automated vision system) with IDs E1 to E7 that do not overlap
# with the production requirement IDs.
# Covers all three action types: modify (E1 to E3, E5), remain (E6),
# deprecate (E7).
# ==============================================================

FEW_SHOT_STAGE1 = {
    "component_changed": "End-of-line quality inspection station",
    "change_type": "replacement",
    "new_capabilities_or_constraints": [
        "Automated vision-based defect detection using AI algorithms",
        "Automatic pass/fail sorting into designated bins",
        "Real-time digital data logging integrated with production system"
    ],
    "system_level_implications": [
        "Eliminates manual inspection — changes staffing and operator oversight requirements",
        "Automated sorting removes manual bin placement step",
        "Faster logging cycle enabled by digital integration",
        "New calibration requirements for vision hardware and AI model performance"
    ]
}

FEW_SHOT_REQUIREMENTS = {
    "E1": "A trained quality inspector must visually examine each completed assembly.",
    "E2": "All failed assemblies must be placed in a red bin and tagged with a failure code.",
    "E3": "Inspection results must be recorded in the production log within 5 minutes.",
    "E4": "The inspection station must be adequately lit to at least 500 lux.",
    "E5": "A daily calibration check must be performed on all measurement tools used in inspection.",
    "E6": "A dedicated inspection supervisor must be assigned to each production shift.",
    "E7": "The inspector must physically sign the inspection log at the end of each shift.",
}

FEW_SHOT_STAGE2_OUTPUT = {
    "affected_requirements": [
        {
            "id": "E1",
            "impact_type": "direct",
            "reasoning": (
                "E1 specifies manual visual inspection by a trained person. Replacing the station "
                "with an automated vision system directly obsoletes the subject (human inspector) "
                "and the action (visual examination)."
            )
        },
        {
            "id": "E2",
            "impact_type": "direct",
            "reasoning": (
                "E2 describes manual bin placement and tagging by an operator. The automated system "
                "sorts assemblies automatically — the manual process is fully replaced."
            )
        },
        {
            "id": "E3",
            "impact_type": "direct",
            "reasoning": (
                "E3 requires logging within 5 minutes — designed for manual entry. Automated digital "
                "logging changes both the mechanism and the feasible timeframe."
            )
        },
        {
            "id": "E5",
            "impact_type": "indirect",
            "reasoning": (
                "E5 requires calibration of measurement tools. The system-level implications identify "
                "new calibration needs for vision hardware and AI model validation — different in "
                "nature from manual tool calibration. The change creates an indirect dependency "
                "through these new calibration requirements."
            )
        },
        {
            "id": "E6",
            "impact_type": "indirect",
            "reasoning": (
                "E6 requires a dedicated inspection supervisor per shift. The system-level implications "
                "note changed staffing and operator oversight requirements — the supervisor role is "
                "indirectly affected as their responsibilities shift from directing manual inspection "
                "to overseeing an automated system."
            )
        },
        {
            "id": "E7",
            "impact_type": "direct",
            "reasoning": (
                "E7 requires a physical signature on the inspection log at the end of each shift. "
                "The manual paper log is entirely replaced by automated digital logging — the physical "
                "signing process is directly and completely obsoleted."
            )
        }
    ]
}

FEW_SHOT_STAGE3_OUTPUT = {
    "requirement_actions": [
        {
            "id": "E1",
            "recommended_action": "modify",
            "modified_text": (
                "An automated vision-based inspection system must examine each completed assembly "
                "for defects using AI detection algorithms validated against the inspection specification."
            ),
            "reasoning": (
                "Inspection subject changes from human to automated system. Modified text preserves "
                "the intent (all assemblies inspected) while accurately reflecting the new mechanism."
            )
        },
        {
            "id": "E2",
            "recommended_action": "modify",
            "modified_text": (
                "All failed assemblies must be automatically sorted into the designated fail bin and "
                "logged with a system-generated failure code within the inspection cycle."
            ),
            "reasoning": (
                "Manual placement replaced by automated sorting. Requirement retains intent "
                "(failed assemblies separated and coded) but updates the mechanism."
            )
        },
        {
            "id": "E3",
            "recommended_action": "modify",
            "modified_text": (
                "Inspection results must be automatically recorded in the production log within "
                "2 seconds of each inspection cycle completion."
            ),
            "reasoning": (
                "Automated logging enables near-instant recording. The 5-minute window was designed "
                "for manual entry and is no longer appropriate."
            )
        },
        {
            "id": "E5",
            "recommended_action": "modify",
            "modified_text": (
                "A daily calibration check must be performed on the automated vision system, including "
                "camera geometric calibration and AI model validation against certified reference assemblies."
            ),
            "reasoning": (
                "Calibration must now apply to vision hardware and AI model — different in nature "
                "from manual measurement tool calibration in the original requirement."
            )
        },
        {
            "id": "E6",
            "recommended_action": "remain",
            "modified_text": None,
            "reasoning": (
                "E6 requires a dedicated inspection supervisor per shift. The headcount (one "
                "supervisor assigned per shift) and the accountability role are entirely unaffected "
                "by the change. Use remain only when the requirement text itself needs zero change: "
                "the purpose, mechanism, and specific values are all unaffected. Here the staffing "
                "level and responsibility scope are unchanged. The requirement stands as written."
            )
        },
        {
            "id": "E7",
            "recommended_action": "deprecate",
            "modified_text": None,
            "reasoning": (
                "E7 requires a physical signature on the paper inspection log. The manual paper log "
                "has been entirely replaced by automated digital logging. There is no longer a paper "
                "log to sign, and the concept of a physical end-of-shift signature is entirely "
                "obsolete. The digital system provides an automatic audit trail. This requirement "
                "should be deprecated."
            )
        }
    ],
    "new_requirements": [
        {
            "description": (
                "The automated inspection system must achieve a minimum defect detection rate of "
                "99.5%, validated during commissioning and re-verified on a quarterly basis."
            ),
            "reasoning": (
                "The automated system replaces human judgment. A quantified performance standard "
                "is required — this did not exist when a trained human performed the inspection."
            )
        }
    ]
}

print("Few-shot training examples loaded.")
print(f"  Requirements: {list(FEW_SHOT_REQUIREMENTS.keys())}")
s2_ids = [r['id'] for r in FEW_SHOT_STAGE2_OUTPUT['affected_requirements']]
s2_types = [r['impact_type'] for r in FEW_SHOT_STAGE2_OUTPUT['affected_requirements']]
s3_actions = [(r['id'], r['recommended_action']) for r in FEW_SHOT_STAGE3_OUTPUT['requirement_actions']]
print(f"  Stage 2 affected: {s2_ids}")
print(f"  Stage 2 impact types: {s2_types}")
print(f"  Stage 3 actions: {s3_actions}")
print(f"  Stage 3 action types covered: {set(a for _,a in s3_actions)}")


# ==============================================================
# Utility Functions
# ==============================================================

def safe_parse(output):
    """
    Parse LLM JSON output. Strips markdown code fences if present.
    Returns parsed dict on success, None on failure.
    """
    if output is None:
        return None
    try:
        cleaned = output.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1])
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"  [WARNING] JSON parse failed: {e}")
        print(f"  Raw snippet: {output[:200]}")
        return None


def log_stage_output(stage_name, scenario_id, strategy, output):
    """Append stage output to log file with timestamp and identifiers."""
    with open("llm_full_workflow_log_v31.txt", "a", encoding="utf-8") as f:
        f.write("\n" + "="*70 + "\n")
        f.write(f"Timestamp : {datetime.datetime.now()}\n")
        f.write(f"Scenario  : {scenario_id}\n")
        f.write(f"Strategy  : {strategy}\n")
        f.write(f"Stage     : {stage_name}\n")
        f.write("-"*70 + "\n")
        f.write(output + "\n")


# ==============================================================
# Stage 1: Change Interpretation (fixed as chain-of-thought)
# Stage 1 is identical across all strategy runs and scenarios so
# that strategy comparisons reflect only Stage 2 and Stage 3 design.
# Stage 1 outputs are cached per scenario before the main loop.
# ==============================================================

def build_stage1_prompt_cot(change_description):
    return f'''You are a senior systems engineer analyzing a system evolution event.

Change Description:
{change_description}

Task — follow these steps explicitly:

Step 1: Identify which system component(s) are changing.
Step 2: Classify the type of change (replacement, addition, removal, modification, regulatory update).
Step 3: Identify new capabilities, constraints, or behaviors introduced by this change.
Step 4: Identify system-level implications and dependencies (control logic, safety, interfaces, timing).
Step 5: Summarize your complete reasoning before forming the final JSON answer.

Respond ONLY in strict JSON format with no markdown or commentary:

{{
  "component_changed": "describe the component(s) changing",
  "change_type": "replacement / addition / removal / modification / regulatory update",
  "new_capabilities_or_constraints": [
    "capability or constraint 1",
    "capability or constraint 2"
  ],
  "system_level_implications": [
    "implication 1",
    "implication 2"
  ],
  "reasoning_steps": [
    "Step 1: ...",
    "Step 2: ...",
    "Step 3: ...",
    "Step 4: ...",
    "Step 5: ..."
  ]
}}'''


def run_stage1(change_description):
    """Run Stage 1. Returns raw string or None on failure."""
    prompt = build_stage1_prompt_cot(change_description)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [ERROR] Stage 1 API call failed: {e}")
        return None


# ==============================================================
# Stage 2: Impact Identification (three prompting variants)
# All variants share the same output schema and ID constraint.
# ==============================================================

def build_stage2_prompt_zero_shot(stage1_output, requirements):
    """Zero-shot Stage 2: task and constraints only."""
    return f'''You are performing impact identification in a requirements evolution workflow.

Structured Change Interpretation:
{json.dumps(stage1_output, indent=2)}

Full Requirement Set:
{json.dumps(requirements, indent=2)}

Identify which requirements are affected by this change.

Constraints:
- Only use requirement IDs that exactly match the keys in the requirement set above.
- Do NOT invent or guess new IDs.
- If a requirement is not affected, do not include it.

Respond ONLY in strict JSON format:

{{
  "affected_requirements": [
    {{
      "id": "REQ_ID",
      "impact_type": "direct or indirect",
      "reasoning": "brief explanation"
    }}
  ]
}}'''


def build_stage2_prompt_cot(stage1_output, requirements):
    """Chain-of-thought Stage 2: four-step reasoning process."""
    return f'''You are performing impact identification in a requirements evolution workflow.

Structured Change Interpretation:
{json.dumps(stage1_output, indent=2)}

Full Requirement Set:
{json.dumps(requirements, indent=2)}

Task — apply these reasoning steps to EACH requirement:

Step 1: Identify what system component or behavior this requirement governs.
Step 2: Check if the changed component directly references or controls that
        component or behavior. If yes → "direct" impact.
Step 3: If no direct link, check whether the system-level implications create
        an indirect dependency. If yes → "indirect" impact.
Step 4: Only include the requirement if you can trace a clear, specific reason.
        Reject vague or speculative connections.

Constraints:
- Only use requirement IDs exactly matching keys in the requirement set above.
- Do NOT invent new IDs.
- Prefer precision: a missed requirement is better than a falsely flagged one.
- If no clear impact exists, do NOT include the requirement.

Respond ONLY in strict JSON format:

{{
  "affected_requirements": [
    {{
      "id": "REQ_ID",
      "impact_type": "direct or indirect",
      "reasoning": "specific, traceable explanation"
    }}
  ]
}}

Do not include explanations outside the JSON.'''


def build_stage2_prompt_few_shot(stage1_output, requirements):
    """Few-shot Stage 2: worked example from the independent E1 to E7 scenario."""
    example_stage1 = json.dumps(FEW_SHOT_STAGE1, indent=2)
    example_reqs   = json.dumps(FEW_SHOT_REQUIREMENTS, indent=2)
    example_output = json.dumps(FEW_SHOT_STAGE2_OUTPUT, indent=2)
    actual_stage1  = json.dumps(stage1_output, indent=2)
    actual_reqs    = json.dumps(requirements, indent=2)

    return f'''You are performing impact identification in a requirements evolution workflow.

Below is a worked example showing correct impact identification, followed by your task.

=== EXAMPLE (do not use these IDs in your answer) ===

Change Interpretation:
{example_stage1}

Requirements:
{example_reqs}

Correct Output:
{example_output}

Key observations from the example:
1. E4 (lighting/lux) was NOT included — the vision system has integrated lighting,
   making the ambient lux requirement for human inspection irrelevant.
   Always actively exclude requirements with no clear traceable connection.
2. E5 and E6 were classified as "indirect" — their connection to the change runs
   through system-level implications, not the change description itself.
3. E7 was classified as "direct" — the manual log is explicitly replaced.

=== YOUR TASK ===

Change Interpretation:
{actual_stage1}

Full Requirement Set:
{actual_reqs}

Constraints:
- Only use IDs that exactly match keys in the requirement set above.
- Do NOT use example IDs (E1–E7) in your answer.
- Do NOT invent new IDs.
- Follow the example's selectivity — exclude requirements without clear traceable impact.

Respond ONLY in strict JSON format:

{{
  "affected_requirements": [
    {{
      "id": "REQ_ID",
      "impact_type": "direct or indirect",
      "reasoning": "specific, traceable explanation"
    }}
  ]
}}

Do not include explanations outside the JSON.'''


# ==============================================================
# Stage 2 Runner
# Dispatches to the correct prompt builder based on strategy.
# ==============================================================

def run_stage2(stage1_structured, requirements, strategy):
    """Run Stage 2. strategy: zero_shot / cot / few_shot."""
    if strategy == "zero_shot":
        prompt = build_stage2_prompt_zero_shot(stage1_structured, requirements)
    elif strategy == "cot":
        prompt = build_stage2_prompt_cot(stage1_structured, requirements)
    elif strategy == "few_shot":
        prompt = build_stage2_prompt_few_shot(stage1_structured, requirements)
    else:
        raise ValueError(f"Unknown strategy: '{strategy}'.")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [ERROR] Stage 2 API call failed ({strategy}): {e}")
        return None


# ==============================================================
# Stage 3: Requirement Refinement (three prompting variants)
# Each variant applies a scope constraint so Stage 3 acts only on
# requirements listed in the Stage 2 output.
# ==============================================================

def build_stage3_prompt_zero_shot(stage1_output, stage2_output, requirements):
    """Zero-shot Stage 3."""
    return f'''You are performing requirement refinement in a requirements evolution workflow.

Structured Change Interpretation:
{json.dumps(stage1_output, indent=2)}

Affected Requirements (from impact identification):
{json.dumps(stage2_output, indent=2)}

Original Full Requirements:
{json.dumps(requirements, indent=2)}

Only provide actions for requirements listed in Affected Requirements above.
Do not include any requirement outside that list in your output, even if you believe it is relevant.

For each affected requirement, assign a recommended_action of "remain", "modify", or "deprecate".
If the action is "modify", provide improved requirement text.
Provide reasoning for each decision.
If the change introduces gaps not covered by existing requirements, propose new ones.

Respond ONLY in strict JSON format:

{{
  "requirement_actions": [
    {{
      "id": "REQ_ID",
      "recommended_action": "remain / modify / deprecate",
      "modified_text": "new text or null",
      "reasoning": "explanation"
    }}
  ],
  "new_requirements": [
    {{
      "description": "new requirement text",
      "reasoning": "why this is needed"
    }}
  ]
}}'''


def build_stage3_prompt_cot(stage1_output, stage2_output, requirements):
    """Chain-of-thought Stage 3."""
    return f'''You are performing requirement refinement in a requirements evolution workflow.

Structured Change Interpretation:
{json.dumps(stage1_output, indent=2)}

Affected Requirements (from impact identification):
{json.dumps(stage2_output, indent=2)}

Original Full Requirements:
{json.dumps(requirements, indent=2)}

Only provide actions for requirements listed in Affected Requirements above.
Do not include any requirement outside that list in your output, even if you believe it is relevant.

Task: apply these steps to EACH affected requirement:

Step 1: Re-read the original requirement and identify exactly what aspect is affected
        (which verb, subject, value, or constraint is now incorrect or obsolete).
Step 2: Decide the action.
        "remain" means the requirement is still fully valid as written. Its purpose,
        mechanism, and specific values are all unaffected by the change. If any of
        those need rewording, even slightly, use "modify" instead.
        "modify" means the requirement needs updating to reflect the new system state.
        "deprecate" means the requirement is entirely obsolete; the thing it describes
        no longer exists.
Step 3: If "modify", write updated text that preserves the original intent and
        safety/quality purpose, accurately reflects the new system behavior, is specific
        and measurable (values, tolerances, mechanisms), and is self-contained
        (readable without the change description).
Step 4: After all affected requirements, identify any NEW requirements needed to cover
        capabilities or constraints the change introduces that no existing requirement
        addresses.

Respond ONLY in strict JSON format:

{{
  "requirement_actions": [
    {{
      "id": "REQ_ID",
      "recommended_action": "remain / modify / deprecate",
      "modified_text": "new text, or null if action is not modify",
      "reasoning": "step-by-step justification"
    }}
  ],
  "new_requirements": [
    {{
      "description": "complete new requirement text",
      "reasoning": "what gap this fills and why the change necessitates it"
    }}
  ]
}}

Do not include explanations outside the JSON.'''


def build_stage3_prompt_few_shot(stage1_output, stage2_output, requirements):
    """Few-shot Stage 3: worked example covering all three action types."""
    example_stage1  = json.dumps(FEW_SHOT_STAGE1, indent=2)
    example_stage2  = json.dumps(FEW_SHOT_STAGE2_OUTPUT, indent=2)
    example_reqs    = json.dumps(FEW_SHOT_REQUIREMENTS, indent=2)
    example_output  = json.dumps(FEW_SHOT_STAGE3_OUTPUT, indent=2)
    actual_stage1   = json.dumps(stage1_output, indent=2)
    actual_stage2   = json.dumps(stage2_output, indent=2)
    actual_reqs     = json.dumps(requirements, indent=2)

    return f'''You are performing requirement refinement in a requirements evolution workflow.

Below is a worked example of correct refinement demonstrating all three action types.

=== EXAMPLE (do not use these IDs in your answer) ===

Change Interpretation:
{example_stage1}

Affected Requirements:
{example_stage2}

Original Requirements:
{example_reqs}

Correct Refinement Output:
{example_output}

Key observations from the example:
1. "modify" (E1 to E3, E5): text updated to reflect the new mechanism while preserving intent
2. "remain" (E6): use "remain" only when the requirement text itself needs zero change.
   The purpose, mechanism, and specific values must all be unaffected. E6 stands because
   the headcount (one supervisor per shift) and the accountability role are completely
   unchanged. If anything in the requirement text would need rewording, use "modify" instead.
3. "deprecate" (E7): the physical paper log no longer exists; the requirement is entirely obsolete
4. modified_text is null for "remain" and "deprecate"; it is only provided for "modify"
5. New requirements are proposed when the change introduces uncovered capabilities

=== YOUR TASK ===

Change Interpretation:
{actual_stage1}

Affected Requirements:
{actual_stage2}

Original Full Requirements:
{actual_reqs}

Apply the same approach.
Only provide actions for requirements listed in Affected Requirements above.
Do not include any requirement outside that list in your output.
Do NOT use example IDs (E1 to E7) in your answer.

Respond ONLY in strict JSON format:

{{
  "requirement_actions": [
    {{
      "id": "REQ_ID",
      "recommended_action": "remain / modify / deprecate",
      "modified_text": "new text or null",
      "reasoning": "clear justification"
    }}
  ],
  "new_requirements": [
    {{
      "description": "complete new requirement text",
      "reasoning": "what gap this fills"
    }}
  ]
}}

Do not include explanations outside the JSON.'''


# ==============================================================
# Stage 3 Runners
#   run_stage3    : runs on Stage 2 PREDICTED set (Action_Agreement_%)
#   run_stage3_gt : runs on GROUND-TRUTH set (Action_Agreement_GT_%)
# Cascade_Penalty = Action_Agreement_GT_% - Action_Agreement_%
# ==============================================================

def run_stage3(stage1_structured, stage2_structured, requirements, strategy):
    """Run Stage 3 on the Stage 2 predicted affected set."""
    if strategy == "zero_shot":
        prompt = build_stage3_prompt_zero_shot(stage1_structured, stage2_structured, requirements)
    elif strategy == "cot":
        prompt = build_stage3_prompt_cot(stage1_structured, stage2_structured, requirements)
    elif strategy == "few_shot":
        prompt = build_stage3_prompt_few_shot(stage1_structured, stage2_structured, requirements)
    else:
        raise ValueError(f"Unknown strategy: '{strategy}'.")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  [ERROR] Stage 3 API call failed ({strategy}): {e}")
        return None


def run_stage3_gt(stage1_structured, scenario_id, requirements, strategy):
    """
    Run Stage 3 on the ground-truth affected set.
    Builds a synthetic Stage 2 output from the baseline; impact_type is set
    to "direct" as a neutral placeholder.
    """
    gt_stage2_structured = {
        "affected_requirements": [
            {
                "id": req_id,
                "impact_type": "direct",
                "reasoning": "Expert-verified ground-truth affected requirement."
            }
            for req_id in sorted(baselines[scenario_id])
        ]
    }
    return run_stage3(stage1_structured, gt_stage2_structured, requirements, strategy)


# ==============================================================
# Stage 4: Automated Error Analysis
# Diagnostic instrument that runs when Stage 2 produces FP or FN.
# ==============================================================

def build_stage4_prompt(change_description, requirements, predicted_set,
                         baseline_set, stage1_structured):
    false_negatives = sorted(baseline_set - predicted_set)
    false_positives = sorted(predicted_set - baseline_set)
    fn_reqs = {rid: requirements[rid] for rid in false_negatives if rid in requirements}
    fp_reqs = {rid: requirements[rid] for rid in false_positives if rid in requirements}

    return f'''You are an expert in requirements engineering analyzing errors made by an AI system.

System Change:
{change_description}

Change Interpretation (Stage 1 output):
{json.dumps(stage1_structured, indent=2)}

The AI impact identification system made the following errors:

MISSED REQUIREMENTS (False Negatives — should have been flagged but were not):
{json.dumps(fn_reqs, indent=2) if fn_reqs else "None"}

INCORRECTLY FLAGGED REQUIREMENTS (False Positives — flagged but not actually affected):
{json.dumps(fp_reqs, indent=2) if fp_reqs else "None"}

Task:
For each missed requirement: explain WHY the AI likely failed to connect it to the change.
  Consider: wording distance, indirect reasoning chains, missing keywords, ambiguous scope.
For each incorrectly flagged requirement: explain WHY the AI incorrectly included it.
  Consider: superficial keyword matches, overly broad reasoning, indirect chains too long.

Respond ONLY in strict JSON format:

{{
  "false_negative_analysis": [
    {{
      "id": "REQ_ID",
      "likely_reason_missed": "specific explanation"
    }}
  ],
  "false_positive_analysis": [
    {{
      "id": "REQ_ID",
      "likely_reason_flagged": "specific explanation"
    }}
  ],
  "overall_pattern": "one or two sentences summarising the dominant error pattern"
}}'''


def run_stage4_error_analysis(scenario_id, strategy, change_description,
                               requirements, predicted_set, baseline_set,
                               stage1_structured):
    """Run Stage 4. Only called when Stage 2 produces FP or FN. Returns parsed dict or None."""
    fn = baseline_set - predicted_set
    fp = predicted_set - baseline_set

    if not fn and not fp:
        return None

    print(f"  [Stage 4] Error Analysis — FN={sorted(fn)}, FP={sorted(fp)} ...")
    prompt = build_stage4_prompt(
        change_description, requirements, predicted_set, baseline_set, stage1_structured
    )
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            top_p=1
        )
        raw = response.choices[0].message.content.strip()
        log_stage_output("Stage4_ErrorAnalysis", scenario_id, strategy, raw)
        return safe_parse(raw)
    except Exception as e:
        print(f"  [ERROR] Stage 4 API call failed: {e}")
        return None


# ==============================================================
# LLM-as-Judge: Modification Quality Scorer
# Scores each modified requirement on completeness, specificity, and
# consistency on a 1 to 5 scale. Returns three scores plus an
# overall score (rounded mean) per requirement.
# ==============================================================

def build_judge_prompt(original_text, modified_text, change_description):
    return f'''You are an expert requirements engineer evaluating a modified system requirement.

System Change Context:
{change_description}

Original Requirement:
{original_text}

Modified Requirement:
{modified_text}

Score on each criterion from 1 (very poor) to 5 (excellent):

1. Completeness (1–5): Does the modified text fully address all implications of the change?
2. Specificity (1–5): Is it precise and measurable? Specific values, tolerances, mechanisms?
3. Consistency (1–5): Internally coherent and consistent with the change context?

Respond ONLY in strict JSON format:

{{
  "completeness": <integer 1-5>,
  "specificity": <integer 1-5>,
  "consistency": <integer 1-5>,
  "overall_score": <average rounded to 1 decimal>,
  "brief_reasoning": "one sentence on main strength or weakness"
}}'''


def score_modification(req_id, original_text, modified_text, change_description):
    """Score one modified requirement. Returns dict or None on failure."""
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": build_judge_prompt(
                original_text, modified_text, change_description)}],
            temperature=0, top_p=1
        )
        raw    = response.choices[0].message.content.strip()
        parsed = safe_parse(raw)
        if parsed:
            parsed["req_id"] = req_id
        return parsed
    except Exception as e:
        print(f"  [ERROR] Judge call failed for {req_id}: {e}")
        return None


def score_all_modifications(stage3_structured, requirements, change_description,
                            tp_set=None):
    """
    Score modified requirements in a Stage 3 output.
    Only entries with recommended_action == 'modify' and non-null modified_text are scored.

    tp_set: if provided, only score requirements that are true positives, so that
    Avg_Quality and Min_Quality reflect refinement quality on correctly identified
    requirements only.
    """
    results = []
    for action in stage3_structured.get("requirement_actions", []):
        if action.get("recommended_action") != "modify":
            continue
        modified_text = action.get("modified_text")
        if not modified_text:
            continue
        req_id = action.get("id")
        if tp_set is not None and req_id not in tp_set:
            continue
        original_text = requirements.get(req_id, "Original requirement not found.")
        score         = score_modification(req_id, original_text, modified_text, change_description)
        if score:
            results.append(score)
    return results


# ==============================================================
# Metrics Computation
#   detect_hallucinations    : IDs returned by Stage 2 not in VALID_REQ_IDS
#   compute_metrics          : TP, FP, FN, Precision, Recall, F1, Weighted F1
#   compute_action_agreement : Stage 3 action accuracy over the baseline set
# Action Agreement uses the full baseline set as the denominator so that
# requirements missed by Stage 2 contribute zero rather than being excluded.
# ==============================================================

def detect_hallucinations(predicted_set):
    """Count and return IDs in predicted_set not in VALID_REQ_IDS."""
    hallucinated = predicted_set - VALID_REQ_IDS
    if hallucinated:
        print(f"  [WARNING] Hallucinated IDs: {hallucinated}")
    return len(hallucinated), hallucinated


def get_req_weight(req_id):
    """Return the category weight for a requirement ID."""
    return CATEGORY_WEIGHTS.get(req_id[0].upper(), 1)


def compute_metrics(predicted_set, baseline_set):
    """Compute Stage 2 metrics including standard and weighted F1."""
    valid_predicted = predicted_set & VALID_REQ_IDS

    tp_set = valid_predicted & baseline_set
    fp_set = valid_predicted - baseline_set
    fn_set = baseline_set - valid_predicted

    tp = len(tp_set); fp = len(fp_set); fn = len(fn_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    w_tp = sum(get_req_weight(r) for r in tp_set)
    w_fp = sum(get_req_weight(r) for r in fp_set)
    w_fn = sum(get_req_weight(r) for r in fn_set)
    w_precision = w_tp / (w_tp + w_fp) if (w_tp + w_fp) > 0 else 0.0
    w_recall    = w_tp / (w_tp + w_fn) if (w_tp + w_fn) > 0 else 0.0
    w_f1        = (2 * w_precision * w_recall) / (w_precision + w_recall) if (w_precision + w_recall) > 0 else 0.0

    return {
        "TP": tp, "FP": fp, "FN": fn,
        "Precision":   round(precision, 3),
        "Recall":      round(recall, 3),
        "F1":          round(f1, 3),
        "Weighted_F1": round(w_f1, 3),
    }


def compute_action_agreement(stage3_structured, baseline_actions_for_scenario, baseline_set):
    """
    Compute Stage 3 action agreement over the full baseline set.
    Denominator = len(baseline_set). Requirements never reaching Stage 3
    count as 0 rather than being excluded from the denominator.
    """
    if not stage3_structured or not baseline_set:
        return 0.0
    stage3_actions = {
        action["id"]: action["recommended_action"]
        for action in stage3_structured.get("requirement_actions", [])
    }
    correct = 0
    for req_id in baseline_set:
        expected  = baseline_actions_for_scenario.get(req_id)
        predicted = stage3_actions.get(req_id)
        if predicted == expected:
            correct += 1
    return round((correct / len(baseline_set)) * 100, 2)


# ==============================================================
# Pre-compute and Cache Stage 1 Outputs
# Stage 1 depends only on the change description (not the strategy),
# so it is computed once per scenario and reused everywhere.
# ==============================================================

stage1_cache = {}

print("Pre-computing Stage 1 (Change Interpretation) for all scenarios...")
for scenario_id, scenario in scenarios.items():
    print(f"  [{scenario_id}] {scenario['name']} ...", end=" ")
    raw = run_stage1(scenario["description"])
    log_stage_output("Stage1", scenario_id, "cached", raw or "FAILED")
    parsed = safe_parse(raw)
    if parsed is None:
        print("FAILED")
    else:
        stage1_cache[scenario_id] = parsed
        print("OK")

print(f"\nStage 1 cache complete: {len(stage1_cache)}/{len(scenarios)} scenarios.")
if len(stage1_cache) < len(scenarios):
    failed = set(scenarios.keys()) - set(stage1_cache.keys())
    print(f"  [WARNING] Failed scenarios: {failed}. These will be skipped in evaluation.")


# ==============================================================
# Full Evaluation: one (scenario, strategy) pipeline run
# Stage 1 (cached) -> Stage 2 -> Stage 4 (if errors) -> Stage 3A
# -> LLM judge on modify -> Stage 3B -> Cascade Penalty.
# ==============================================================

def run_full_evaluation(scenario_id, strategy, stage1_structured):
    """Run the full pipeline for one (scenario, strategy) pair. Returns metrics dict or None."""
    print(f"\n{'='*65}")
    print(f"  Scenario : {scenario_id} — {scenarios[scenario_id]['name']}")
    print(f"  Strategy : {strategy}")
    print(f"{'='*65}")

    if stage1_structured is None:
        print(f"  [SKIP] No Stage 1 output for {scenario_id}.")
        return None

    change_description  = scenarios[scenario_id]["description"]
    baseline_set        = baselines[scenario_id]
    baseline_action_set = baseline_actions[scenario_id]

    # Stage 2: Impact Identification
    print(f"  [Stage 2] Impact Identification ({strategy}) ...")
    stage2_raw        = run_stage2(stage1_structured, requirements, strategy)
    log_stage_output("Stage2", scenario_id, strategy, stage2_raw or "FAILED")
    stage2_structured = safe_parse(stage2_raw)
    if stage2_structured is None:
        print(f"  [SKIP] Stage 2 failed.")
        return None

    predicted_set          = set(req["id"] for req in stage2_structured.get("affected_requirements", []))
    hallucination_count, _ = detect_hallucinations(predicted_set)
    metrics                = compute_metrics(predicted_set, baseline_set)
    print(f"       P={metrics['Precision']}  R={metrics['Recall']}  "
          f"F1={metrics['F1']}  WF1={metrics['Weighted_F1']}  "
          f"Hallucinations={hallucination_count}")

    # Stage 4: Error Analysis (only when FP or FN > 0)
    error_analysis = run_stage4_error_analysis(
        scenario_id, strategy, change_description,
        requirements, predicted_set, baseline_set, stage1_structured
    )

    # Stage 3A: Refinement on predicted set
    print(f"  [Stage 3 — Predicted] Refinement on Stage 2 predictions ({strategy}) ...")
    stage3_raw        = run_stage3(stage1_structured, stage2_structured, requirements, strategy)
    log_stage_output("Stage3_Predicted", scenario_id, strategy, stage3_raw or "FAILED")
    stage3_structured = safe_parse(stage3_raw)

    action_agreement = 0.0
    avg_quality = None; min_quality = None; quality_details = []

    if stage3_structured:
        action_agreement = compute_action_agreement(
            stage3_structured, baseline_action_set, baseline_set
        )
        tp_set = predicted_set & baseline_set
        quality_details = score_all_modifications(
            stage3_structured, requirements, change_description, tp_set=tp_set
        )
        if quality_details:
            scores      = [q["overall_score"] for q in quality_details]
            avg_quality = round(sum(scores) / len(scores), 2)
            min_quality = min(scores)
        print(f"       Action_Agreement={action_agreement}%  "
              f"Avg_Quality={avg_quality}  Min_Quality={min_quality}")

    # Stage 3B: Refinement on ground-truth set
    print(f"  [Stage 3 — Ground Truth] Refinement on ground-truth set ({strategy}) ...")
    stage3_gt_raw        = run_stage3_gt(stage1_structured, scenario_id, requirements, strategy)
    log_stage_output("Stage3_GT", scenario_id, strategy, stage3_gt_raw or "FAILED")
    stage3_gt_structured = safe_parse(stage3_gt_raw)

    action_agreement_gt = 0.0
    if stage3_gt_structured:
        action_agreement_gt = compute_action_agreement(
            stage3_gt_structured, baseline_action_set, baseline_set
        )
        print(f"       Action_Agreement_GT={action_agreement_gt}%")

    cascade_penalty = round(action_agreement_gt - action_agreement, 2)

    return {
        "Scenario"              : scenario_id,
        "Strategy"              : strategy,
        "TP"                    : metrics["TP"],
        "FP"                    : metrics["FP"],
        "FN"                    : metrics["FN"],
        "Precision"             : metrics["Precision"],
        "Recall"                : metrics["Recall"],
        "F1"                    : metrics["F1"],
        "Weighted_F1"           : metrics["Weighted_F1"],
        "Hallucinations"        : hallucination_count,
        "Action_Agreement_%"    : action_agreement,
        "Action_Agreement_GT_%": action_agreement_gt,
        "Cascade_Penalty"       : cascade_penalty,
        "Avg_Quality"           : avg_quality,
        "Min_Quality"           : min_quality,
        "_Predicted_Set"        : predicted_set,
        "_Baseline_Set"         : baseline_set,
        "_Quality_Details"      : quality_details,
        "_Error_Analysis"       : error_analysis,
    }


# ==============================================================
# Main Evaluation Loop
# 6 scenarios x 3 strategies = 18 pipeline runs.
# ==============================================================

STRATEGIES  = ["zero_shot", "cot", "few_shot"]
all_results = []

for scenario_id in scenarios.keys():
    for strategy in STRATEGIES:
        result = run_full_evaluation(
            scenario_id,
            strategy,
            stage1_cache.get(scenario_id)
        )
        if result is not None:
            all_results.append(result)

print(f"\n{'='*65}")
print(f"  Evaluation complete: {len(all_results)} / 18 runs succeeded.")
print(f"{'='*65}")


# ==============================================================
# Consistency Analysis: Stage 2, three repeated runs per
# (scenario, strategy). Reuses cached Stage 1 outputs.
# Reports Mean_F1, Std_F1, Mean_Precision, Std_Precision,
# Unique_Predictions, and Exact_Match_Rate%.
# ==============================================================

CONSISTENCY_RUNS    = 3
consistency_results = []

print("Running consistency analysis (Stage 2 only, Stage 1 from cache)...")
print(f"Total Stage 2 calls: {len(scenarios) * len(STRATEGIES) * CONSISTENCY_RUNS}")

for scenario_id in scenarios.keys():
    baseline_set       = baselines[scenario_id]
    stage1_structured  = stage1_cache.get(scenario_id)

    if stage1_structured is None:
        print(f"  [SKIP] No Stage 1 cache for {scenario_id}.")
        continue

    for strategy in STRATEGIES:
        print(f"\n  Consistency: {scenario_id} / {strategy}")

        run_predicted_sets = []
        run_f1_scores      = []
        run_precision      = []

        for run_num in range(1, CONSISTENCY_RUNS + 1):
            stage2_raw        = run_stage2(stage1_structured, requirements, strategy)
            stage2_structured = safe_parse(stage2_raw)

            if stage2_structured is None:
                print(f"    Run {run_num}: parse failed.")
                continue

            predicted = set(
                req["id"] for req in stage2_structured.get("affected_requirements", [])
            )
            m = compute_metrics(predicted, baseline_set)
            run_predicted_sets.append(frozenset(predicted))
            run_f1_scores.append(m["F1"])
            run_precision.append(m["Precision"])
            print(f"    Run {run_num}: F1={m['F1']}  Precision={m['Precision']}  "
                  f"Predicted={sorted(predicted)}")

        if not run_f1_scores:
            continue

        unique_predictions  = len(set(run_predicted_sets))
        most_common_count   = Counter(run_predicted_sets).most_common(1)[0][1]
        exact_match_rate    = round(most_common_count / len(run_predicted_sets) * 100, 1)

        consistency_results.append({
            "Scenario"          : scenario_id,
            "Strategy"          : strategy,
            "Mean_F1"           : round(float(np.mean(run_f1_scores)), 3),
            "Std_F1"            : round(float(np.std(run_f1_scores)), 3),
            "Mean_Precision"    : round(float(np.mean(run_precision)), 3),
            "Std_Precision"     : round(float(np.std(run_precision)), 3),
            "Unique_Predictions": unique_predictions,
            "Exact_Match_Rate%" : exact_match_rate,
        })

print(f"\nConsistency analysis complete: {len(consistency_results)} combinations evaluated.")


# ==============================================================
# Summary Results Table (all 18 runs)
# ==============================================================

display_cols = [
    "Scenario", "Strategy",
    "TP", "FP", "FN",
    "Precision", "Recall", "F1", "Weighted_F1",
    "Hallucinations",
    "Action_Agreement_%", "Action_Agreement_GT_%", "Cascade_Penalty",
    "Avg_Quality", "Min_Quality",
]

summary_df = pd.DataFrame(all_results)[display_cols]
strategy_order = {"zero_shot": 0, "cot": 1, "few_shot": 2}
summary_df["_sort"] = summary_df["Strategy"].map(strategy_order)
summary_df = summary_df.sort_values(["Scenario", "_sort"]).drop(columns=["_sort"])
summary_df = summary_df.reset_index(drop=True)

print("Summary Results: All 18 Runs (6 Scenarios x 3 Strategies)")
print("="*110)
print(summary_df.to_string())


# ==============================================================
# Consistency Analysis Summary Table
# ==============================================================

if consistency_results:
    consistency_df = pd.DataFrame(consistency_results)
    strategy_order = {"zero_shot": 0, "cot": 1, "few_shot": 2}
    consistency_df["_sort"] = consistency_df["Strategy"].map(strategy_order)
    consistency_df = consistency_df.sort_values(["Scenario", "_sort"]).drop(columns=["_sort"])
    consistency_df = consistency_df.reset_index(drop=True)
    print("Consistency Analysis: Stage 2 Reliability (3 Runs Each)")
    print("="*80)
    print(consistency_df.to_string())
else:
    print("No consistency results. Run the consistency analysis cell first.")


# ==============================================================
# Stage 4 Error Analysis Summary
# ==============================================================

error_rows = []
for result in all_results:
    ea = result.get("_Error_Analysis")
    if ea is None:
        continue
    overall = ea.get("overall_pattern", "")
    for fn_item in ea.get("false_negative_analysis", []):
        error_rows.append({
            "Scenario"   : result["Scenario"],
            "Strategy"   : result["Strategy"],
            "Error_Type" : "False Negative (Missed)",
            "Req_ID"     : fn_item.get("id"),
            "Explanation": fn_item.get("likely_reason_missed"),
            "Pattern"    : overall,
        })
    for fp_item in ea.get("false_positive_analysis", []):
        error_rows.append({
            "Scenario"   : result["Scenario"],
            "Strategy"   : result["Strategy"],
            "Error_Type" : "False Positive (Wrongly Flagged)",
            "Req_ID"     : fp_item.get("id"),
            "Explanation": fp_item.get("likely_reason_flagged"),
            "Pattern"    : overall,
        })

if error_rows:
    error_df = pd.DataFrame(error_rows)
    error_df = error_df.sort_values(["Scenario","Strategy","Error_Type"]).reset_index(drop=True)
    print(f"Error Analysis: {len(error_rows)} diagnoses")
    print("="*80)
    print(error_df.to_string())
else:
    print("No error analyses generated.")


# ==============================================================
# Per-Requirement Quality Detail Table
# ==============================================================

quality_rows = []
for result in all_results:
    for detail in result.get("_Quality_Details", []):
        quality_rows.append({
            "Scenario"       : result["Scenario"],
            "Strategy"       : result["Strategy"],
            "Req_ID"         : detail.get("req_id"),
            "Category"       : detail.get("req_id", "?")[0],
            "Completeness"   : detail.get("completeness"),
            "Specificity"    : detail.get("specificity"),
            "Consistency"    : detail.get("consistency"),
            "Overall_Score"  : detail.get("overall_score"),
            "Brief_Reasoning": detail.get("brief_reasoning"),
        })

if quality_rows:
    quality_df = pd.DataFrame(quality_rows)
    quality_df = quality_df.sort_values(
        ["Scenario", "Strategy", "Category", "Req_ID"]
    ).reset_index(drop=True)
    print(f"Per-Requirement Quality Detail ({len(quality_df)} scored modifications)")
    print("="*100)
    print(quality_df.to_string())
else:
    print("No quality details. Run the evaluation loop first.")
