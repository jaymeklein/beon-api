"""The only source of truth for questions about BEON.tech.

Answers must come from these documents alone. To add knowledge, add an entry here:
both retrievers (list and vector) index this list at startup.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    text: str


DOCUMENTS: list[Document] = [
    Document(
        id="mission",
        text=(
            "BEON.tech mission is to place the brightest tech talent in the most "
            "disruptive and innovative U.S. companies."
        ),
    ),
    Document(
        id="services",
        text=(
            "BEON.tech offer IT staff augmentation services for every modern tech need, "
            "from backend and frontend to AI, machine learning, DevOps and QA."
        ),
    ),
    Document(
        id="culture",
        text=(
            "At BEON.tech, building software means far more than just filling roles — it's "
            "about creating strong relationships, empowering careers and helping people grow."
        ),
    ),
]
