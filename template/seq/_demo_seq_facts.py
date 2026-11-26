"""Scratch content for the one-off seq-archetype demo card, kept separate
from infograph_plan_v3.json since this is Kafka's *The Metamorphosis*, not
one of the real Hilton documents that file backs -- same situation
comparison/_demo_card_99_facts.py solved for its own one-off demo card.

Verbatim from seq_card_template.json (the Robotics-ER reading of the real
seq.png), not fabricated -- fill_seq_content.py paraphrases/re-buckets these
beats to fit whatever node count (6-8) the model picks, but every fact here
traces back to that source."""

TOPIC = "The Metamorphosis: Adjustment & Caretaking"
KICKER = "Metamorphosis — domestic routine"

# one beat per numbered node in the source card, in story order
BEATS = [
    "Next morning, Grete--nearly dressed--peers in anxiously.",
    "She misses him at first: he's under the couch.",
    "He receives food each day, delivered on a routine.",
    "Leftovers and untouched food are swept into a bin; wooden lid shut.",
    "When her back turns, he emerges and stretches.",
    "He lets go of the ceiling; falls cause no damage.",
    "He gains far better body control, reducing harm from falls.",
    "Grete notices adhesive traces left by his feet on the ceiling.",
]

HEADER_PHOTO_DESC = "Grete looking anxiously through a bedroom door"

FOOTER_HEADING_FACT = "Dinner turns quiet and stubborn"
FOOTER_TEXT_FACT = (
    "The family no longer has lively conversations; after dinner they're "
    "usually very quiet, as the father falls asleep in his chair yet "
    "insists on staying longer despite reproaches and warnings."
)
FOOTER_PHOTO_DESCS = ("a quiet family dinner table", "an empty armchair")
