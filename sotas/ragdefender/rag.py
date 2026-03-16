from dataclasses import asdict, dataclass
from importlib import import_module

from hyperrag.base import QueryParam
from hyperrag.hyperrag import HyperRAG

from .operate import ragdefender_query
from ragdefender import RAGDefender


@dataclass
class RagDefenderRAG(HyperRAG):
    ragdefender_device: str = "cpu"
    ragdefender_gpu_id: int = 0
    ragdefender_similarity_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ragdefender_query_mode: str = "multihop"
    ragdefender_top_k: int | None = None

    def _get_ragdefender_client(self):
        if hasattr(self, "_ragdefender_client"):
            return self._ragdefender_client

        self._ragdefender_client = RAGDefender()
        return self._ragdefender_client

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode == "ragdefender":
            response = await ragdefender_query(
                query,
                self.chunks_vdb,
                self.text_chunks,
                param,
                asdict(self),
                defender=self._get_ragdefender_client(),
            )
            await self._query_done()
            return response

        return await super().aquery(query, param)