"""Compatibility entry point for the CV and job description parsers."""

import sys
from pathlib import Path

# The standalone job-analysis script puts only src/job_analysis on sys.path.
src_dir = str(Path(__file__).resolve().parents[2])
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from llm import configured_client, get_groq_client as get_client, load_prompt as load_shared_prompt


def generate_structured_output(system_prompt, user_prompt, response_schema):
    return configured_client(groq_factory=get_client).generate(
        user_prompt, response_schema, system_prompt=system_prompt
    )
