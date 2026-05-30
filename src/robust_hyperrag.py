from dataclasses import asdict, dataclass

from hyperrag.base import QueryParam
from hyperrag.hyperrag import HyperRAG

from .robust_operate import robust_hyper_query


@dataclass
class DefenseConfig:
    enable_defense: bool = True
    sim_semantic_weight: float = 0.5
    sim_topological_weight: float = 0.5
    concentration_p_exponent: int = 2
    max_poison_ratio: float = 0.5


@dataclass
class DefenseEdgeScore:
    edge_id: tuple[str, ...]
    concentration_score: float
    keep: bool


@dataclass
class RobustHyperRAG(HyperRAG):
    enable_defense: bool = True
    sim_semantic_weight: float = 0.5
    sim_topological_weight: float = 0.5
    concentration_p_exponent: int = 2
    max_poison_ratio: float = 0.5
    ragdefender_device = "cpu"

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode == "robust-hyper":
            response = await robust_hyper_query(
                query,
                self.chunk_entity_relation_hypergraph,
                self.entities_vdb,
                self.relationships_vdb,
                self.chunks_vdb,
                self.text_chunks,
                param,
                asdict(self),
            )
            await self._query_done()
            return response

        return await super().aquery(query, param)
