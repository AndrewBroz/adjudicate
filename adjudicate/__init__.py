"""adjudicate: bounded, auditable text edits chosen by a language model.

A detector proposes a span and a short list of candidate replacements; the
model picks one (or KEEP) from the sentence and a rule of thumb; the applier
splices the choice in. The toolkit behind stylefix and proofix.
"""

from .apply import Edit, apply_edits, line_offsets, match_case, to_offsets  # noqa: F401
from .context import (FENCE, FRONT_MATTER, HTML_ENTITY, WIKILINK,  # noqa: F401
                      OBSIDIAN_COMMENT, TAG, BLOCK_ID, CALLOUT, MATH_BLOCK,
                      MATH_INLINE, CITATION, FOOTNOTE, at_sentence_start, emphasis_spans,
                      foreign_spans, inside_quotes, map_prose,
                      paragraph_bounds, prose_regions, protected_spans,
                      sentence_context)
from .changes import (Annotation, Change, ReviewItem, Skipped, apply_changes,  # noqa: F401
                      compose, derive_changes)
from .core import (Cache, Decision, Item, adjudicate, decide_batch, parse_response,  # noqa: F401
                   render_batch, system_prompt, DEFAULT_KEEP_RULE, match_choice, question)
from .llm import ConfigError, Endpoint, LLMError, resolve_endpoint, strip_thinking  # noqa: F401
from .setup import check_endpoint, run_setup  # noqa: F401
from .dictionary import known, known_anywhere  # noqa: F401

__version__ = "0.3.10"
