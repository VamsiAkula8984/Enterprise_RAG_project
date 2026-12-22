from typing import Literal
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.models.chat_model import get_chat_model

class GradeDocument(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document is relevant to the question."
    )

llm = get_chat_model()

parser = PydanticOutputParser(
    pydantic_object=GradeDocument
)

grading_prompt = ChatPromptTemplate.from_template(
    """
    You are evaluating the relevance of a retrieved document.

    Determine whether the document contains information that is
    useful for answering the user's question.

    Question:
    {question}

    Document:
    {document}

    Return yes if the document is relevant.
    Return no if the document is irrelevant.

    {format_instructions}
    """
)

grading_chain = grading_prompt | llm | parser