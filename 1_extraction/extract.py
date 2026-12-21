"""Stage 1: convert each FOI response to markdown and extract the questionnaire
answers with an LLM into one JSON per organisation.

    python 1_extraction/extract.py [raw_dir] [json_dir] [--markdown-dir DIR]

Reads raw_responses/, writes markdown/ and json/ (all in 1_extraction/ by
default) and skips organisations that already have a JSON. Files of one
response (21a and 21b, or 21-2) are combined into one document. Needs
OPENAI_API_KEY in the environment or in .env at the repository root.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from markitdown import MarkItDown
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

HERE = Path(__file__).resolve().parent
MODEL = "gpt-5-2025-08-07"


# Extraction schema: one field per questionnaire item. Field descriptions carry
# the questions and are sent to the LLM with the schema; the types constrain
# the answers (e.g. `int | None` makes the model give a count, or null).
class AISystemInfo(BaseModel):
    # Saved records sometimes give a bare year (2025) for a date.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    model_name: str | None = Field(None, description="What is the name of the AI model?")
    model_purpose: str | None = Field(None, description="In simple terms, what is the purpose of the AI model?")
    usage_type: str | None = Field(None, description="Is the AI model being used operationally, clinically, or for another purpose?")
    status: str | None = Field(None, description="What is the status of the AI system: in development or deployed?")
    departments: str | None = Field(None, description="What department(s) is the AI system being used in?")
    deployment_date: str | None = Field(None, description="What month and year was the AI system first deployed? ('dev' if in development).")
    creator_organization: str | None = Field(None, description="Was the AI system created by a commercial entity, university, in-house, or within another NHS trust? Please give the name of the organisation.")
    architecture: str | None = Field(None, description="What is the AI systems architecture? (e.g. deep neural network, random forest, logistic regression, large language model).")
    coding_language_and_packages: str | None = Field(None, description="Which coding language and packages are used to deploy the AI system? (e.g. python - scikit-learn, pytorch, tensorflow)")
    input_nature: str | None = Field(None, description="What is the nature of the input of the AI system? (e.g. a medical scan, free text notes, tables of lab results).")
    output_nature: str | None = Field(None, description="What is the nature of the output of the AI system? (e.g. a masked image, a risk score, natural text).")
    validation_method: str | None = Field(None, description="How was the AI system validated in the target population before deployment?")
    monitoring_measures: str | None = Field(None, description="What measures are in place to monitor for degradation in the performance of the AI system post-deployment?")
    cost_information: str | None = Field(None, description="What was the cost to procure the AI model and what is the ongoing cost of use?")
    budget_source: str | None = Field(None, description="Which departmental budget is the cost paid from?")
    regulation_and_certification: str | None = Field(None, description="What is the regulation and certification of the AI model under the European Union Medical Device Directive and/or United Kingdom Medicines and Healthcare products Regulatory Agency (MHRA)?")


# The whole questionnaire. Field names are the keys of the JSON files in 1_extraction/json/.
class QuestionnaireAnswer(BaseModel):
    # AI system information
    q1_1_how_many_ai_systems_in_development: int | None = Field(None, description="AI system information	How many artificial intelligence (AI) systems does your trust/health board currently have in development?")
    q1_1_how_many_ai_systems_in_development_extra: str | None = Field(None, description="AI system information	If specified, what are the names of the AI systems in development?")
    q1_2_how_many_ai_systems_deployed: int | None = Field(None, description="AI system information	How many AI systems are currently deployed within your trust/health board?")
    q1_2_how_many_ai_systems_deployed_extra: str | None = Field(None, description="AI system information	If specified, what are the names of the AI systems deployed?")
    q1_3_ai_system_info: list[AISystemInfo] | None = Field(None, description="AI system information	For every AI model currently being used or developed in your trust, please provide the following information:")
    # Data management
    q2_1_was_any_local_patient_data_used_for_training: bool | None = Field(None, description="Data management	Was any local patient data used for training or fine tuning the AI system?")
    q2_1_was_any_local_patient_data_used_for_training_extra: str | None = Field(None, description="Data management	Was any local patient data used for training or fine tuning the AI system? Please include the text of the response from the questionnaire.")
    q2_2_is_any_patient_data_collected_specifically_for_training: str | bool | None = Field(None, description="Data management	Is any patient data collected specifically for the purpose of training any of the AI systems currently in development or deployment?")
    q2_2_is_any_patient_data_collected_specifically_for_training_extra: str | None = Field(None, description="Data management	If provided, please provide details of the patient data collected specifically for the purpose of training any of the AI systems currently in development or deployment. Include the text of the response from the questionnaire.")
    q2_3_do_you_share_or_plan_to_share_any_patient_data_with_third_party_developers: str | bool | None = Field(None, description="Data management	Do you share, or plan to share, any patient data with third-party developers for AI-related purposes? If yes, please provide details of the data-sharing agreement or relevant policy.")
    q2_3_do_you_share_or_plan_to_share_any_patient_data_with_third_party_developers_extra: str | None = Field(None, description="Data management	If provided, please provide details of the patient data shared with third-party developers for AI-related purposes. Include the text of the response from the questionnaire.")
    # Patient/public involvement
    q4_1_was_any_patient_public_engagement_undertaken_before_deployment_of_the_ai_system: str | bool | None = Field(None, description="Patient/public involvement	Was any patient/public engagement undertaken before deployment of the AI system?")
    q4_1_was_any_patient_public_engagement_undertaken_before_deployment_of_the_ai_system_extra: str | None = Field(None, description="Patient/public involvement	If provided, please provide details of the patient/public engagement undertaken before deployment of the AI system. Include the text of the response from the questionnaire.")
    q4_2_is_there_any_ongoing_patient_public_engagement_input_into_the_use_of_ai_within_your_organisation: str | bool | None = Field(None, description="Patient/public involvement	Is there any ongoing patient/public engagement input into the use of AI within your organisation?")
    q4_2_is_there_any_ongoing_patient_public_engagement_input_into_the_use_of_ai_within_your_organisation_extra: str | None = Field(None, description="Patient/public involvement	If provided, please provide details of the ongoing patient/public engagement input into the use of AI within your organisation. Include the text of the response from the questionnaire.")
    # Governance
    q5_1_who_has_responsibility_for_the_ai_systems_being_using: str | None = Field(None, description="Governance	Who has responsibility for the AI systems being using?")
    q5_2_governance_policy_for_use_of_ai: str | bool | None = Field(None, description="Governance	Does your organisation have a governance policy that covers: Use of AI systems within your organisation?")
    q5_2_governance_policy_for_use_of_ai_extra: str | None = Field(None, description="Governance	If provided, please provide details of the governance policy that covers the use of AI systems within your organisation. Include the text of the response from the questionnaire.")
    q5_3_governance_policy_for_ongoing_evaluation_of_ai_model_performance: str | bool | None = Field(None, description="Governance	Does your organisation have a governance policy that covers: Ongoing evaluation of an AI model's performance after deployment?")
    q5_3_governance_policy_for_ongoing_evaluation_of_ai_model_performance_extra: str | None = Field(None, description="Governance	If provided, please provide details of the governance policy that covers the ongoing evaluation of an AI model's performance after deployment. Include the text of the response from the questionnaire.")
    q5_4_governance_policy_for_monitoring_for_bias_in_ai_system: str | bool | None = Field(None, description="Governance	Does your organisation have a governance policy that covers: How to monitor for bias in the AI system and how to mitigate against this?")
    q5_4_governance_policy_for_monitoring_for_bias_in_ai_system_extra: str | None = Field(None, description="Governance	If provided, please provide details of the governance policy that covers the how to monitor for bias in the AI system and how to mitigate against this. Include the text of the response from the questionnaire.")


PROMPT = """
You're a helpful assistant that will parse responses to a questionnaire about AI usage in healthcare in hospitals and trusts. Your output will be used for data analysis and reporting.
The goal is not to copy the questionnaire 1:1, but to extract the meaning, e.g. if a response refers to another response (e.g. see above), give the actual value/meaning as the answer.
You will be given a schema of questionnaire answers, where descriptions of the fields contain the questions to answer.
Fill in each rubric on the basis of the markdown file that follows.
Respond with JSON matching the schema after the triple backticks.
If the questionnaire provides an empty response or "N/A" or similar, respond with null for that field.

Important:
- Do not output anything else besides the JSON

Schema:
```json
{schema_json}
```

File markdown:
```
{text_md}
```
"""


def api_key() -> str | None:
    """OPENAI_API_KEY from the environment, else from .env at the repository root."""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env = HERE.parent / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        key, _, value = line.partition("=")
        if key.strip() == "OPENAI_API_KEY":
            return value.strip().strip("\"'")
    return None


def response_stem(path: Path) -> str:
    """The organisation's stem: 21a or 21-2 -> 21, so related files are combined."""
    m = re.match(r"^(\d+)(?:[a-z]|-\d+)(\.\s*.+)$", path.stem, flags=re.IGNORECASE)
    return f"{m.group(1)}{m.group(2)}" if m else path.stem


def to_markdown(files: list[Path], converter: MarkItDown) -> str:
    """Convert each file to markdown and join them, each headed by its name."""
    chunks = []
    for f in files:
        text = converter.convert(str(f)).text_content
        if text:
            chunks.append(f"\n\n--- SOURCE FILE: {f.name} ---\n\n{text.strip()}\n")
    return "\n".join(chunks).strip()


async def extract(text_md: str, agent: Agent) -> QuestionnaireAnswer:
    schema_json = json.dumps(QuestionnaireAnswer.model_json_schema(), indent=2)
    result = await agent.run(PROMPT.format(schema_json=schema_json, text_md=text_md),
                             output_type=QuestionnaireAnswer)
    return result.output


async def run(raw_dir: Path, json_dir: Path, markdown_dir: Path) -> None:
    json_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(p for p in raw_dir.iterdir() if p.is_file()):
        groups[response_stem(f)].append(f)
    todo = {s: fs for s, fs in sorted(groups.items(), key=lambda x: x[0].lower())
            if not (json_dir / f"{s}.json").exists()}
    print(f"{len(groups)} responses, {len(groups) - len(todo)} already extracted, {len(todo)} to do")
    if not todo:
        return

    key = api_key()
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set (environment or .env)")
    converter = MarkItDown(enable_plugins=False)
    agent = Agent(model=OpenAIResponsesModel(MODEL, provider=OpenAIProvider(api_key=key)), retries=3)
    failed = []
    for i, (stem, files) in enumerate(todo.items(), 1):
        print(f"[{i}/{len(todo)}] {stem}")
        try:
            text_md = to_markdown(files, converter)
            if not text_md:
                raise ValueError("no text extracted")
            (markdown_dir / f"{stem}.md").write_text(text_md, encoding="utf-8")
            answer = await extract(text_md, agent)
            (json_dir / f"{stem}.json").write_text(json.dumps(answer.model_dump(), indent=2), encoding="utf-8")
        except Exception as e:  # report and carry on with the next response
            failed.append((stem, e))
    for stem, e in failed:
        print(f"FAILED {stem}: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw_dir", nargs="?", type=Path, default=HERE / "raw_responses")
    ap.add_argument("json_dir", nargs="?", type=Path, default=HERE / "json")
    ap.add_argument("--markdown-dir", type=Path, default=HERE / "markdown")
    a = ap.parse_args()
    asyncio.run(run(a.raw_dir, a.json_dir, a.markdown_dir))
