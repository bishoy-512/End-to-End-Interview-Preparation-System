from schemas.job import JobDescription
from services.groq_client import generate_structured_output, load_shared_prompt


def load_jd_prompt() -> str:
    return load_shared_prompt("jd_extraction")


class JDParser:

    @staticmethod
    def parse_text(jd_text: str) -> JobDescription:
        if not jd_text or not jd_text.strip():
            raise ValueError("Job Description text is empty.")

        prompt = load_jd_prompt()

        return generate_structured_output(
            system_prompt=prompt,
            user_prompt=(
                "Extract the job information from this Job Description:\n\n"
                f"{jd_text}"
            ),
            response_schema=JobDescription
        )
