"""
Tier 3: Bi-Temporal Knowledge Graph + HippoRAG 2 Associative PPR
================================================================
Combines two 2025 SOTA memory architectures:
  1. Zep / Graphiti Bi-Temporal Edges:
     Every fact edge `(subject, predicate, object)` carries:
       - `valid_from` / `valid_to`   (real-world validity window)
       - `created_at` / `expired_at` (system transaction timeline)
     Single-valued predicates (e.g. `works_at`, `lives_in`, `role`)
     automatically close `valid_to` & `expired_at` on superseded facts,
     eliminating biographical lag while preserving full point-in-time history.

  2. HippoRAG 2 Dual-Node Passage-Phrase Graph + Personalized PageRank (PPR):
     Connects Entity/Phrase nodes and Passage/Episode nodes in a single
     heterogeneous graph. PPR propagates activation from query seed nodes
     in one mathematical pass, solving multi-hop associative recall across
     distant sessions without iterative LLM loops.
"""

import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


# Predicates where a new distinct object supersedes the previous active edge
FUNCTIONAL_PREDICATES: Set[str] = {
    "works_at",
    "lives_in",
    "located_in",
    "job_title",
    "role",
    "current_mood",
    "relationship_status",
    "major",
    "studies_at",
}


@dataclass
class TemporalEdge:
    """A bi-temporal semantic relation edge."""

    subject: str
    predicate: str
    object: str
    valid_from: float
    valid_to: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    expired_at: Optional[float] = None
    episode_id: str = ""
    confidence: float = 1.0

    def is_active(self, as_of: Optional[float] = None) -> bool:
        """Check whether this edge is valid at `as_of` (default: currently active)."""
        if as_of is None:
            return self.valid_to is None and self.expired_at is None
        started = self.valid_from <= as_of
        not_ended = self.valid_to is None or self.valid_to > as_of
        return started and not_ended


@dataclass
class PassageNode:
    """An episodic passage anchored into the dual-node HippoRAG 2 graph."""

    episode_id: str
    text: str
    timestamp: float
    emotional_state: str = "neutral"
    entities: List[str] = field(default_factory=list)


class TemporalKnowledgeGraph:
    """
    Thread-safe, JSON-persisted Bi-Temporal KG + HippoRAG 2 PPR Retriever.
    """

    def __init__(self, persist_path: str = "./data/knowledge_graph.json"):
        self.persist_path = persist_path
        self._lock = threading.RLock()
        self.edges: List[TemporalEdge] = []
        self.passages: Dict[str, PassageNode] = {}
        # Adjacency list over unified node IDs: "ent:<norm>" and "pas:<ep_id>"
        self._adj: Dict[str, Dict[str, float]] = {}
        self._load()

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    @classmethod
    def _ent_id(cls, name: str) -> str:
        return f"ent:{cls._norm(name)}"

    @staticmethod
    def _pas_id(ep_id: str) -> str:
        return f"pas:{ep_id}"

    def _add_undirected_link(self, u: str, v: str, weight: float = 1.0) -> None:
        self._adj.setdefault(u, {})
        self._adj.setdefault(v, {})
        self._adj[u][v] = self._adj[u].get(v, 0.0) + weight
        self._adj[v][u] = self._adj[v].get(u, 0.0) + weight

    def _rebuild_adj(self) -> None:
        self._adj.clear()
        for e in self.edges:
            if e.is_active():
                u = self._ent_id(e.subject)
                v = self._ent_id(e.object)
                self._add_undirected_link(u, v, weight=1.0)
                if e.episode_id and e.episode_id in self.passages:
                    p = self._pas_id(e.episode_id)
                    self._add_undirected_link(u, p, weight=0.8)
                    self._add_undirected_link(v, p, weight=0.8)
        for ep_id, pnode in self.passages.items():
            p = self._pas_id(ep_id)
            for ent in pnode.entities:
                self._add_undirected_link(self._ent_id(ent), p, weight=0.7)

    def _load(self) -> None:
        if not os.path.exists(self.persist_path):
            return
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.edges = [TemporalEdge(**e) for e in data.get("edges", [])]
            self.passages = {
                k: PassageNode(**v) for k, v in data.get("passages", {}).items()
            }
            self._rebuild_adj()
        except Exception:
            pass

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            payload = {
                "edges": [asdict(e) for e in self.edges],
                "passages": {k: asdict(v) for k, v in self.passages.items()},
            }
            with open(self.persist_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------ #
    # WRITE / BI-TEMPORAL CONTRADICTION RESOLUTION                         #
    # ------------------------------------------------------------------ #

    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        valid_from: Optional[float] = None,
        episode_id: str = "",
        confidence: float = 1.0,
        supersede_functional: bool = True,
    ) -> Tuple[TemporalEdge, List[TemporalEdge]]:
        """
        Insert a semantic triple with bi-temporal contradiction resolution.

        Returns `(new_edge, invalidated_edges)`.
        """
        now = time.time()
        vf = valid_from if valid_from is not None else now
        subj_n = self._norm(subject)
        pred_n = self._norm(predicate).replace(" ", "_")
        obj_n = self._norm(obj)

        invalidated: List[TemporalEdge] = []
        with self._lock:
            # Check existing active edges for same (subject, predicate)
            for edge in self.edges:
                if not edge.is_active():
                    continue
                if self._norm(edge.subject) == subj_n and self._norm(edge.predicate) == pred_n:
                    if self._norm(edge.object) == obj_n:
                        # Fact already active — refresh confidence/episode link
                        edge.confidence = max(edge.confidence, confidence)
                        if episode_id:
                            edge.episode_id = episode_id
                        self._rebuild_adj()
                        return edge, []
                    if supersede_functional or pred_n in FUNCTIONAL_PREDICATES:
                        if pred_n in FUNCTIONAL_PREDICATES:
                            edge.valid_to = vf
                            edge.expired_at = now
                            invalidated.append(edge)

            new_edge = TemporalEdge(
                subject=subject.strip(),
                predicate=pred_n,
                object=obj.strip(),
                valid_from=vf,
                valid_to=None,
                created_at=now,
                expired_at=None,
                episode_id=episode_id,
                confidence=confidence,
            )
            self.edges.append(new_edge)
            self._rebuild_adj()
        return new_edge, invalidated

    def add_passage(
        self,
        episode_id: str,
        text: str,
        entities: Optional[List[str]] = None,
        timestamp: Optional[float] = None,
        emotional_state: str = "neutral",
    ) -> None:
        """Anchor an episodic passage node to extracted entity/phrase nodes."""
        with self._lock:
            self.passages[episode_id] = PassageNode(
                episode_id=episode_id,
                text=text,
                timestamp=timestamp or time.time(),
                emotional_state=emotional_state,
                entities=entities or [],
            )
            self._rebuild_adj()

    # ------------------------------------------------------------------ #
    # QUERY & HIPPORAG 2 PERSONALIZED PAGERANK                           #
    # ------------------------------------------------------------------ #

    def query_facts(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        as_of: Optional[float] = None,
    ) -> List[TemporalEdge]:
        """Query semantic edges valid at `as_of` (None = currently active)."""
        with self._lock:
            out = []
            for e in self.edges:
                if not e.is_active(as_of=as_of):
                    continue
                if subject is not None and self._norm(e.subject) != self._norm(subject):
                    continue
                if predicate is not None and self._norm(e.predicate) != self._norm(predicate):
                    continue
                out.append(e)
            return out

    def ppr_retrieve(
        self,
        query: str,
        top_k_passages: int = 5,
        top_k_facts: int = 6,
        alpha: float = 0.25,
        iterations: int = 20,
    ) -> Dict[str, Any]:
        """
        HippoRAG 2 Personalized PageRank over dual-node (Entity + Passage) graph.

        1. Match query tokens/substrings against Entity and Passage nodes to form
           the personalization (seed) vector `p` (phrase weight 1.0, passage 0.4).
        2. Run power-iteration PPR: `r = alpha * p + (1 - alpha) * P^T r`.
        3. Return top-scoring PassageNodes and active TemporalEdges.
        """
        with self._lock:
            if not self._adj:
                return {"passages": [], "facts": []}

            q_norm = self._norm(query)
            q_tokens = set(re.findall(r"[a-z0-9_]+", q_norm))

            # Build seed personalization vector
            seeds: Dict[str, float] = {}
            for node_id in self._adj:
                if node_id.startswith("ent:"):
                    label = node_id[4:]
                    if label in q_norm or (q_tokens and label in q_tokens):
                        seeds[node_id] = 1.0
                    else:
                        label_toks = set(re.findall(r"[a-z0-9_]+", label))
                        overlap = len(q_tokens & label_toks)
                        if overlap > 0:
                            seeds[node_id] = 0.6 * (overlap / max(1, len(label_toks)))
                elif node_id.startswith("pas:"):
                    ep_id = node_id[4:]
                    pnode = self.passages.get(ep_id)
                    if pnode:
                        p_toks = set(re.findall(r"[a-z0-9_]+", self._norm(pnode.text)))
                        overlap = len(q_tokens & p_toks)
                        if overlap > 0:
                            seeds[node_id] = 0.4 * (overlap / max(1, len(q_tokens)))

            if not seeds:
                return {"passages": [], "facts": []}

            total_seed = sum(seeds.values())
            p_vec = {k: v / total_seed for k, v in seeds.items()}
            r_vec = dict(p_vec)

            # Power iteration
            for _ in range(iterations):
                next_r: Dict[str, float] = {k: alpha * v for k, v in p_vec.items()}
                for u, score_u in r_vec.items():
                    neighbors = self._adj.get(u)
                    if not neighbors:
                        continue
                    deg = sum(neighbors.values())
                    if deg <= 0:
                        continue
                    share = (1.0 - alpha) * score_u / deg
                    for v, w in neighbors.items():
                        next_r[v] = next_r.get(v, 0.0) + share * w
                r_vec = next_r

            # Extract top passages
            pas_scores = [
                (nid[4:], sc)
                for nid, sc in r_vec.items()
                if nid.startswith("pas:") and nid[4:] in self.passages
            ]
            pas_scores.sort(key=lambda x: x[1], reverse=True)
            top_passages = [
                (self.passages[ep_id], sc) for ep_id, sc in pas_scores[:top_k_passages]
            ]

            # Extract top active facts involving high-ranked entities
            ent_scores = {
                nid[4:]: sc for nid, sc in r_vec.items() if nid.startswith("ent:")
            }
            scored_facts = []
            for e in self.edges:
                if not e.is_active():
                    continue
                s_sc = ent_scores.get(self._norm(e.subject), 0.0)
                o_sc = ent_scores.get(self._norm(e.object), 0.0)
                if s_sc > 0 or o_sc > 0:
                    scored_facts.append((e, s_sc + o_sc))
            scored_facts.sort(key=lambda x: x[1], reverse=True)

            return {
                "passages": top_passages,
                "facts": [f for f, _ in scored_facts[:top_k_facts]],
            }
