"""The experiment runner: a config in, a scored, reproducible result out.

For each dataset item it runs the real query pipeline — the same code path
`arip query` uses, not a reimplementation — and scores what came back.
Using the production path is the point: a laboratory that measures a
separate evaluation-only pipeline measures the evaluation-only pipeline.

Two things it records that are easy to leave out and expensive to add
later:

- **Resolved component versions**, not just the configured names. `chunker:
  recursive` is a name; `recursive/1/512/64` is what was measured.
- **Unsatisfiable expectations.** ADR 007's accepted failure mode: a
  chunker that splits a ground-truth span mid-sentence makes a correct
  retrieval unscoreable. Counting them turns a mysterious quality drop into
  an explicit warning.

Per-item detail is kept alongside the aggregate. An experiment that reports
only means tells you a configuration is worse without telling you which
queries got worse, and the second is the actionable half.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from agents.baseline.pipeline import BaselineQueryPipeline, QueryOutcome
from agents.generation.grounded import GroundedGenerator
from core.config import Settings, get_settings
from core.schemas.answer import GroundedAnswer
from core.schemas.common import AccessScope
from core.schemas.enums import FailureLabel
from core.telemetry import get_logger
from evaluation.datasets.schema import Dataset, DatasetItem
from evaluation.experiments.config import ExperimentConfig
from evaluation.failure_analysis.labeler import label_failures, summarize_labels
from evaluation.metrics import answers as answer_metrics
from evaluation.metrics import retrieval as retrieval_metrics
from evaluation.metrics import system as system_metrics
from evaluation.metrics.retrieval import RetrievedItem
from evaluation.registries import CHUNKERS, EMBEDDINGS, RERANKERS, resolve_branches
from models.llm import build_llm_provider
from storage.database import repositories
from storage.vector import build_vector_store

logger = get_logger(__name__)

# `method.txt` asks for Recall@5/10/20 and NDCG@5/10.
RECALL_CUTOFFS = (5, 10, 20)
NDCG_CUTOFFS = (5, 10)

#: Metrics averaged over every dataset item. Everything else is averaged
#: over answerable items only — see `_aggregate`.
ALL_ITEM_METRICS = frozenset({"abstention_correct"})


@dataclass
class ItemResult:
    item_id: str
    query: str
    answer: GroundedAnswer
    retrieved: list[RetrievedItem]
    packet: list[RetrievedItem]
    metrics: dict[str, float]
    failure_labels: tuple[FailureLabel, ...]
    unsatisfiable: int
    latency_ms: float
    latency_breakdown: dict[str, float]

    @property
    def failed(self) -> bool:
        return bool(self.failure_labels)


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    dataset_name: str
    dataset_version: str
    component_versions: dict[str, str]
    metrics: dict[str, float]
    latency: dict[str, float]
    failure_counts: dict[str, int]
    items: list[ItemResult] = field(default_factory=list)
    #: How many items the retrieval metrics were averaged over. Lower than
    #: `len(items)` whenever the dataset contains unanswerable queries.
    answerable_items: int = 0
    unsatisfiable_expectations: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    duration_ms: float = 0.0
    cost_usd: float | None = None

    @property
    def experiment_id(self) -> str:
        return self.config.id


class ExperimentRunner:
    def __init__(
        self,
        session: Session,
        access: AccessScope,
        settings: Settings | None = None,
    ) -> None:
        self._session = session
        self._access = access
        self._settings = settings or get_settings()

    async def run(self, config: ExperimentConfig, dataset: Dataset) -> ExperimentResult:
        started = time.perf_counter()

        embeddings = EMBEDDINGS.create(config.embedding, settings=self._settings)
        reranker = (
            RERANKERS.create(config.reranker, settings=self._settings) if config.reranker else None
        )
        chunker = CHUNKERS.create(config.chunker, settings=self._settings)
        branches = resolve_branches(config.retriever)

        pipeline = BaselineQueryPipeline(
            session=self._session,
            embeddings=embeddings,
            vector_store=build_vector_store(self._settings),
            generator=GroundedGenerator(build_llm_provider(self._settings), self._settings),
            reranker=reranker,
            # No trajectory store: a benchmark sweep would flood the
            # learning ledger with synthetic traffic and skew every future
            # training set. Evaluation observes the system; it is not part
            # of the traffic the system learns from.
            trajectory_store=None,
            settings=self._settings,
            branches=branches,
        )

        corpus_texts = [
            chunk.content for chunk in repositories.iter_chunks(self._session, self._access)
        ]

        # Warm-up, discarded. The BM25 artifact and the tokenizer load on
        # first use and stay cached for the process, so without this the
        # first configuration in a suite is charged a one-time cost the
        # later ones inherit for free — and the benchmark would be ranking
        # configurations partly by the order they happened to run in.
        await pipeline.run(dataset.items[0].query, self._access)

        results: list[ItemResult] = []
        for item in dataset.items:
            results.append(await self._run_item(pipeline, item, corpus_texts))

        return self._aggregate(
            config=config,
            dataset=dataset,
            results=results,
            component_versions={
                "chunker": chunker.version,
                "embedding": embeddings.version,
                "retriever": "+".join(branches),
                "reranker": reranker.name if reranker else "none",
                "controller": config.controller,
                "llm": self._settings.resolved_llm_model,
                "vector_store": self._settings.vector_store,
            },
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    async def _run_item(
        self,
        pipeline: BaselineQueryPipeline,
        item: DatasetItem,
        corpus_texts: list[str],
    ) -> ItemResult:
        outcome = await pipeline.run(item.query, self._access)
        retrieved = _retrieved_from(outcome)
        packet = _packet_from(outcome)

        unsatisfiable = retrieval_metrics.unsatisfiable(item, corpus_texts)
        metrics = _score_item(item, retrieved, packet, outcome.answer)

        return ItemResult(
            item_id=item.id,
            query=item.query,
            answer=outcome.answer,
            retrieved=retrieved,
            packet=packet,
            metrics=metrics,
            failure_labels=label_failures(
                item,
                retrieved=retrieved,
                packet=packet,
                answer=outcome.answer,
                unsatisfiable_count=len(unsatisfiable),
            ),
            unsatisfiable=len(unsatisfiable),
            latency_ms=outcome.answer.latency.total_ms,
            latency_breakdown=outcome.answer.latency.as_dict(),
        )

    def _aggregate(
        self,
        *,
        config: ExperimentConfig,
        dataset: Dataset,
        results: list[ItemResult],
        component_versions: dict[str, str],
        duration_ms: float,
    ) -> ExperimentResult:
        keys: set[str] = set()
        for result in results:
            keys.update(result.metrics)

        unanswerable_ids = {item.id for item in dataset.items if item.unanswerable}
        answerable = [r for r in results if r.item_id not in unanswerable_ids]

        # Retrieval and grounding metrics are averaged over *answerable*
        # items only. An unanswerable item has nothing to retrieve, so
        # including it caps Recall below 1.0 permanently and by an amount
        # that depends on how many such items the dataset happens to hold —
        # which makes the number uninterpretable and incomparable across
        # datasets. Abstention is the opposite: it is only meaningful when
        # both kinds of item are present.
        #
        # Mean over items rather than over expectations, so one elaborate
        # query cannot dominate the headline number.
        metrics: dict[str, float] = {}
        for key in sorted(keys):
            population = results if key in ALL_ITEM_METRICS else answerable
            if not population:
                continue
            metrics[key] = sum(r.metrics.get(key, 0.0) for r in population) / len(population)

        latency = system_metrics.summarize([r.latency_ms for r in results]).as_dict("total_")
        for component, percentiles in system_metrics.summarize_breakdowns(
            [r.latency_breakdown for r in results]
        ).items():
            latency[f"{component}_p95"] = percentiles.p95

        return ExperimentResult(
            config=config,
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            answerable_items=len(answerable),
            component_versions=component_versions,
            metrics=metrics,
            latency=latency,
            failure_counts=summarize_labels([r.failure_labels for r in results]),
            items=results,
            unsatisfiable_expectations=sum(r.unsatisfiable for r in results),
            duration_ms=duration_ms,
        )


def _retrieved_from(outcome: QueryOutcome) -> list[RetrievedItem]:
    """The ranked candidate list, with its real text.

    Scored against the candidates rather than the answer's citations, which
    would measure citation behaviour and call it recall: an item retrieved
    at rank 1 and never cited is a *generation* failure, and conflating the
    two hides which stage to fix.
    """

    return [
        RetrievedItem(
            source_uri=candidate.provenance.source_uri,
            content=candidate.content,
            rank=rank,
        )
        for rank, candidate in enumerate(outcome.candidates, start=1)
    ]


def _packet_from(outcome: QueryOutcome) -> list[RetrievedItem]:
    """What actually reached the model, after dedupe and the token budget.

    Distinct from the candidate list on purpose: the gap between the two is
    precisely what the context optimizer did, and `CONTEXT_LOSS` is only
    detectable by comparing them.
    """

    if outcome.packet is None:
        return []
    return [
        RetrievedItem(source_uri=item.source_uri, content=item.content, rank=rank)
        for rank, item in enumerate(outcome.packet.items, start=1)
    ]


def _score_item(
    item: DatasetItem,
    retrieved: list[RetrievedItem],
    packet: list[RetrievedItem],
    answer: GroundedAnswer,
) -> dict[str, float]:
    scores: dict[str, float] = {}

    for k in RECALL_CUTOFFS:
        scores[f"recall@{k}"] = retrieval_metrics.recall_at_k(item, retrieved, k)
    for k in NDCG_CUTOFFS:
        scores[f"ndcg@{k}"] = retrieval_metrics.ndcg_at_k(item, retrieved, k)
    scores["mrr"] = retrieval_metrics.reciprocal_rank(item, retrieved, max(RECALL_CUTOFFS))
    scores["hit_rate"] = retrieval_metrics.hit_rate(item, retrieved, max(RECALL_CUTOFFS))

    context = answer_metrics.context_scores(item, packet)
    scores["context_precision"] = context.precision
    scores["context_recall"] = context.recall

    scores["citation_accuracy"] = answer_metrics.citation_accuracy(item, answer)
    scores["citation_completeness"] = answer_metrics.citation_completeness(item, answer)
    scores["abstention_correct"] = float(answer_metrics.abstention_correct(item, answer))

    return scores
