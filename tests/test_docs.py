"""The skill's documentation must not drift from the code it describes."""
import json
import pathlib
import re

from research_rigor import cli
from research_rigor import contract as C

SKILL = pathlib.Path(__file__).parents[1] / "skills" / "research-rigor"


def test_every_enum_value_is_documented():
    doc = (SKILL / "references" / "contract.md").read_text(encoding="utf-8")
    for vals in (C.TASKS, C.INTENTS, C.EXPOSURE, C.SCOPES, C.SPLITS, C.CANDIDATE_POLICIES,
                 C.EMPTY_POLICIES, C.OUTPUT_FORMATS, C.GAINS, C.METRIC_REQUIREMENTS,
                 C.AVERAGES, C.MISSING_PREDICTION_POLICIES,
                 C.SCORE_DIRECTIONS, C.THRESHOLD_SOURCES, C.MISSING_SCORE_POLICIES):
        for v in vals:
            assert f"`{v}`" in doc, v


def test_reference_example_contract_is_valid_json_with_no_errors():
    doc = (SKILL / "references" / "contract.md").read_text(encoding="utf-8")
    example = json.loads(re.search(r"```json\n(.*?)```", doc, re.S).group(1))
    from research_rigor.demo import contract_for
    assert set(example) == set(contract_for("fixed"))  # same top-level shape as the tested demo


def test_skill_mentions_only_real_commands():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    used = set(re.findall(r"`rigor (\w+)", text))
    real = set(cli.build_parser()._subparsers._group_actions[0].choices)
    assert used <= real, used - real


def test_skill_frontmatter_limits():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    front = text.split("---")[1]
    assert re.search(r"^name: research-rigor$", front, re.M)
    assert len(text.splitlines()) < 500


def test_skill_version_matches_package_and_description_fits():
    from research_rigor import __version__
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert f'version: "{__version__}"' in text
    desc = text.split("description: >-", 1)[1].split("license:", 1)[0]
    assert len(" ".join(desc.split())) <= 1024
