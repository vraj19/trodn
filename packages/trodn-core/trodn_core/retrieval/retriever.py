
from typing import Protocol

from trodn_core.retrieval.models import (
    RetrievalQuery,
    RetrievalResult,
)


class ProcedureRetriever(Protocol):
    """Contract for retrieving reusable agent procedures."""

    def retrieve(
        self,
        query: RetrievalQuery,
    ) -> RetrievalResult:
        """Retrieve procedures applicable to the requested task."""
        ...
