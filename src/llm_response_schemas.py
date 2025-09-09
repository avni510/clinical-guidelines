from pydantic import BaseModel, Field
from typing import List, Optional

class RetrievalTestCase(BaseModel):
    question: str = Field(description="Clinical question with patient scenario")
    source_text: str = Field(description="Exact quote from the document that answers the question")
    source_file: Optional[str] = Field(description="Name of the source document file", default=None)

class RetrievalTestCases(BaseModel):
    test_cases: List[RetrievalTestCase] = Field(description="List of retrieval test cases")
