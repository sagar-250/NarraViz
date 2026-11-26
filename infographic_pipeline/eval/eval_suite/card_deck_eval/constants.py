"""Field-name constants shared across the card-deck evaluators.

Field keys are defined once here and imported everywhere else, instead of
being repeated as string literals throughout the prompt-building and
response-parsing code.
"""

# --- prompt-template field keys ---------------------------------------------
# NOTE: these must match the literal {PLACEHOLDER} tokens in prompts/*.txt
# exactly (str.format is case-sensitive), so they're upper-case here.
USER_GOAL = 'USER_GOAL'
CARD_TYPE = 'CARD_TYPE'
CAPTION = 'CAPTION'
REQUESTED_LAYOUT = 'REQUESTED_LAYOUT'
REQUESTED_ICONS = 'REQUESTED_ICONS'
REQUESTED_TEXT = 'REQUESTED_TEXT'
CARD_PAIRS = 'CARD_PAIRS'
NUM_CARDS = 'NUM_CARDS'
RUBRIC_BLOCK = 'RUBRIC_BLOCK'
FEW_SHOT_BLOCK = 'FEW_SHOT_BLOCK'

# --- LLM response field keys -------------------------------------------------
SCORE = 'score'
CATEGORY = 'category'
REASONING = 'reasoning'
MISSING_ASPECTS = 'missing_aspects'
HALLUCINATED_ASPECTS = 'hallucinated_aspects'

# --- default category when the model omits/garbles the field ---------------
DEFAULT_CATEGORY = 'Undecided'
