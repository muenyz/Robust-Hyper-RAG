from dataclasses import asdict, dataclass

from hyperrag.base import QueryParam
from hyperrag.hyperrag import HyperRAG

from .robust_operate import robust_hyper_query


@dataclass
class LLMAuditConfig:
    threshold: float = 0.55
    concurrency: int = 16
    temperature: float = 0.0
    top_logprobs: int = 5
    audit_label_safe: str = "A"
    audit_label_poison: str = "B"
    enable_in_diffusion_audit: bool = True
    enable_final_cross_validate: bool = True


@dataclass
class LLMEdgeScore:
    edge_id: tuple[str, ...]
    risk_score: float
    keep: bool
    logprob_safe: float | None = None
    logprob_poison: float | None = None


@dataclass
class RobustHyperRAG(HyperRAG):
    audit_threshold: float = 0.55
    audit_concurrency: int = 16
    audit_temperature: float = 0.0
    audit_top_logprobs: int = 5
    audit_label_safe: str = "A"
    audit_label_poison: str = "B"
    enable_in_diffusion_audit: bool = True
    enable_final_cross_validate: bool = True

    audit_model: str = "gpt-4o-mini"
    audit_api_key: str = ""
    audit_base_url: str | None = None

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode == "robust-hyper":
            response = await robust_hyper_query(
                query,
                self.chunk_entity_relation_hypergraph,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                param,
                asdict(self),
            )
            await self._query_done()
            return response

        return await super().aquery(query, param)
