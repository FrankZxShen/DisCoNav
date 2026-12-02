"""Discussion variants and refuter protocols.

Every variant is selected explicitly (``--discussion_mode`` or
``--refuter_protocol``). With the defaults (``critique`` and ``random``) the
coordinator follows the original procedure and none of these helpers is used.
"""

from __future__ import annotations

import json

from src.SystemPrompt import Devil_Prompt


# Self-reassessment control (R2-1): the critique template
# ``R2_Decision_Update_Prompt`` with the rebuttal block removed. The input block
# and the Output Format are identical to the critique template, so the thinker
# answers in the same format and the A-D scores come from the same position.
SELF_REASSESS_PROMPT = '''
Given the following information: 
- Your Choice:
  Target: {MY_TARGET}
  Confidence: {MY_CONFIDENCE}
  Reason: **"{MY_REASON}"**

Re-examine your initial frontier target choice on your own and **re-evaluate all frontiers {AVAILABLE_TARGETS}**. Your reflection must: 

1. **Check your original rationale**:  
   - Restate the evidence behind {MY_TARGET} (exploration direction/proximity)  
   - Identify any part of that evidence that the current map does not support  

2. **Re-assess ALL options**:  
   - Use this lens: *"Is my original distance-based logic still sufficient given the current map?"*  
   - Compare **{MY_TARGET}** with the other frontiers on accessibility, proximity, and exploration value.  

3. **Determine the optimal choice**:  
   - Only switch away from {MY_TARGET} if the evidence **materially invalidates** your original reasoning  
   - Declare **one** target {AVAILABLE_TARGETS}.  

**Output Format:**
Your choice MUST in {AVAILABLE_TARGETS} **WITHOUT ANY OTHER DESCRIPTION**. You don't need to add punctuation at the end. You don't need to add space at the beginning. 
'''


def form_self_reassess_prompt(agent_id, agent_data):
    """Neutral re-examination prompt: the robot's own proposal only, no critique
    and no other robot's proposal."""
    my = agent_data['your_previous_proposal']
    return SELF_REASSESS_PROMPT.format(
        MY_TARGET=my['target'],
        MY_CONFIDENCE=round(my['confidence'], 4),
        MY_REASON=my['reason'].replace('\n', ' ').strip(),
        AVAILABLE_TARGETS=agent_data['available_targets'],
    )


# Random + abstention protocol: the refuter prompt with the forced
# rebuttal replaced by a three-way decision. Input analysis and the JSON output
# fields are the same as ``Devil_Prompt``; a ``decision`` field is added.
_FORCED = Devil_Prompt[Devil_Prompt.index('2. FORCE REBUTTAL REQUIREMENT:'):Devil_Prompt.index('**OUTPUT FORMAT (STRICT JSON)**')]
_DECISION = '''2. DECISION:
   - Choose exactly one decision for OTHER robots' TARGET:
        • "challenge": the semantic map shows that another robot's target is inaccessible or inconsistent with the goal.
        • "confirm": the other proposals are well supported by the semantic map.
        • "abstain": the evidence is insufficient to judge.
   - Only if you challenge:
        • Propose a rebuttal, taking into account the distribution of semantic information and frontier targets in the semantic map.
        • Modify Robot {AGENT_ID}'s target to new target [X] and give a recommendation.
        • Ensure that the modified new target **CANNOT be consistent** with YOUR PRIOR PROPOSAL's target.
   - If you confirm or abstain, leave "rebuttal_reason", "new_target" and "recommendation" empty.
'''
ABSTENTION_DEVIL_PROMPT = Devil_Prompt.replace(_FORCED, _DECISION).replace(
    'You are tasked with:** Presenting rebuttals** for other robots\' reasons for choosing targets.',
    'You are tasked with:** Reviewing** other robots\' reasons for choosing targets.').replace(
    '**OUTPUT FORMAT (STRICT JSON)**\n{{\n',
    '**OUTPUT FORMAT (STRICT JSON)**\n{{\n  "decision": "<challenge|confirm|abstain>",\n')


def form_abstention_prompt(agent_id, agent_data):
    other_proposals_text = ""
    for proposal in agent_data['other_agents_proposals']:
        other_proposals_text += (
            f"Robot: {proposal['agent']} | Target: {proposal['target']}\n"
            f"Confidence: {proposal['confidence']:.4f}\n"
            f"Reason: *\"{proposal['reason']}\"*\n\n"
        )
    my_reason = agent_data['your_previous_proposal']['reason'].replace('\n', ' ').strip()
    return ABSTENTION_DEVIL_PROMPT.format(
        AGENT_ID=agent_id,
        TARGET=agent_data['your_previous_proposal']['target'],
        CONFIDENCE=round(agent_data['your_previous_proposal']['confidence'], 4),
        OTHER_PROPOSAL=other_proposals_text.strip(),
        MY_REASON=my_reason,
        AVAILABLE_TARGETS=agent_data['available_targets'],
        CRITICAL_FOCUS=agent_data['critical_focus'],
    )


def load_critique_pool(path):
    """Load a JSONL critique pool built by ``scripts/build_critique_pool.py``.

    Each line: {"episode": ..., "rebuttal_reason": ..., "recommendation": ...}.
    """
    pool = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                continue
            if not entry.get('rebuttal_reason') or not entry.get('recommendation'):
                continue
            pool.append(entry)
    if not pool:
        raise ValueError(f'critique pool {path!r} is empty')
    return pool


def sample_critique(pool, rng, available_targets, exclude_episode=None):
    """Sample one critique from an episode other than ``exclude_episode``.

    ``rebuttal_reason`` and ``recommendation`` come from the sampled entry;
    ``new_target`` is drawn uniformly from ``available_targets``.
    """
    candidates = [e for e in pool if e.get('episode') != exclude_episode]
    if not candidates:
        candidates = pool
    if not candidates:
        raise ValueError('critique pool is empty')
    entry = rng.choice(candidates)
    if not available_targets:
        raise ValueError('no available targets for random_critique')
    return {
        'rebuttal_reason': entry['rebuttal_reason'],
        'recommendation': entry['recommendation'],
        'new_target': rng.choice(list(available_targets)),
    }
