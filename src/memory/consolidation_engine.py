"""
Sleep-Time Memory Consolidation Engine (Phase 2 — Cognitive Memory)
==================================================================
Inspired by:
  - Complementary Learning Systems (McClelland et al.)
  - Letta Sleep-time Compute (Apr 2025): offline episodic -> semantic
    consolidation cuts test-time compute and boosts stateful reasoning.

Runs at session end (`flush_session()`) or offline:
  1. Extracts durable `(subject, predicate, object)` triples + user profile updates
     from session episodes (Groq LLM with deterministic regex fallback).
  2. Upserts facts into `TemporalKnowledgeGraph` (resolving contradictions).
  3. Anchors episodes into the dual-node HippoRAG 2 graph.
  4. Scores episode importance with emotional amplification.
"""

import json
import re
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.memory.working_memory import WorkingMemory

if TYPE_CHECKING:
    from src.rag.knowledge_graph import TemporalKnowledgeGraph


EMOTIONAL_WEIGHTS = {
    "distressed": 1.0,
    "anxious": 0.9,
    "excited": 0.85,
    "frustrated": 0.8,
    "happy": 0.7,
    "neutral": 0.3,
}


class MemoryConsolidator:
    """Offline / session-end Episodic -> Semantic consolidation engine."""

    def __init__(
        self,
        knowledge_graph: "TemporalKnowledgeGraph",
        working_memory: Optional[WorkingMemory] = None,
        groq_client: Any = None,
        model: str = "llama-3.3-70b-versatile",
    ):
        self.kg = knowledge_graph
        self.working_memory = working_memory
        self.groq = groq_client
        self.model = model

    @staticmethod
    def score_episode_importance(
        emotional_state: str,
        timestamp: float,
        reference_count: int = 1,
        now: Optional[float] = None,
    ) -> float:
        """Score importance = 0.4*emotion + 0.3*recency + 0.3*frequency."""
        now_ts = now or time.time()
        emo_score = EMOTIONAL_WEIGHTS.get(emotional_state, 0.35)
        age_days = max(0.0, (now_ts - timestamp) / 86400.0)
        recency_score = max(0.0, 1.0 / (1.0 + 0.1 * age_days))
        freq_score = min(1.0, reference_count / 5.0)
        return round(0.4 * emo_score + 0.3 * recency_score + 0.3 * freq_score, 4)

    def _extract_triples_llm(self, turns_text: str) -> Dict[str, Any]:
        if self.groq is None:
            return {}
        prompt = f"""Extract durable personal facts from this conversation into JSON.
Return ONLY valid JSON:
{{
  "profile": {{"name": null, "location": null, "occupation": null}},
  "triples": [{{"subject": "User", "predicate": "works_at", "object": "..."}}],
  "topics": ["topic1"]
}}
Use snake_case predicates like: works_at, lives_in, has_pet, sibling_of, likes, dislikes, planning_to, friends_with.

Conversation:
{turns_text}"""
        try:
            resp = self.groq.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=350,
                temperature=0.1,
            )
            raw = resp.choices[0].message.content.strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group())
        except Exception:
            pass
        return {}

    @staticmethod
    def _extract_triples_heuristic(text: str) -> List[Dict[str, str]]:
        """Lightweight offline fallback when no LLM API is available."""
        triples: List[Dict[str, str]] = []
        patterns = [
            (r"\bmy name is ([A-Z][a-z]+)", "User", "name"),
            (r"\bi live in ([A-Z][A-Za-z ]+?)(?:[.,!?]|$)", "User", "lives_in"),
            (r"\bi moved to ([A-Z][A-Za-z ]+?)(?:[.,!?]|$)", "User", "lives_in"),
            (r"\bi work at ([A-Z][A-Za-z0-9 &]+?)(?:[.,!?]|$)", "User", "works_at"),
            (r"\bi joined ([A-Z][A-Za-z0-9 &]+?)(?:[.,!?]|$)", "User", "works_at"),
            (r"\bmy dog(?:'s name is| named) ([A-Z][a-z]+)", "User", "has_pet"),
            (r"\bmy sister ([A-Z][a-z]+)", "User", "has_sister"),
        ]
        for pat, subj, pred in patterns:
            for match in re.finditer(pat, text, flags=re.IGNORECASE):
                obj = match.group(1).strip()
                if obj:
                    triples.append({"subject": subj, "predicate": pred, "object": obj})
        return triples

    def consolidate(self, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Consolidate a list of episode dicts `{id, speaker, text, timestamp, emotional_state}`.
        Returns summary stats: `{facts_added, facts_superseded, passages_linked}`.
        """
        if not episodes:
            return {"facts_added": 0, "facts_superseded": 0, "passages_linked": 0}

        facts_added = 0
        facts_superseded = 0
        passages_linked = 0

        user_lines = [
            f"{ep.get('speaker', 'user')}: {ep.get('text', '')}"
            for ep in episodes
        ]
        extracted = self._extract_triples_llm("\n".join(user_lines[-20:]))

        triples = extracted.get("triples", [])
        if not triples:
            # Fallback to heuristic extraction per user episode
            for ep in episodes:
                if ep.get("speaker", "user") == "user":
                    for t in self._extract_triples_heuristic(ep.get("text", "")):
                        t["_ep_id"] = ep.get("id", "")
                        t["_ts"] = ep.get("timestamp", time.time())
                        triples.append(t)

        for t in triples:
            subj = t.get("subject", "").strip()
            pred = t.get("predicate", "").strip()
            obj = t.get("object", "").strip()
            if not (subj and pred and obj):
                continue
            ep_id = t.get("_ep_id") or episodes[-1].get("id", "")
            ts = t.get("_ts") or episodes[-1].get("timestamp", time.time())
            _, invalidated = self.kg.add_fact(
                subject=subj,
                predicate=pred,
                obj=obj,
                valid_from=ts,
                episode_id=ep_id,
            )
            facts_added += 1
            facts_superseded += len(invalidated)

        # Anchor episodes as passage nodes in the dual-node KG
        for ep in episodes:
            ep_id = ep.get("id") or f"ep_{int(ep.get('timestamp', time.time()) * 1000)}"
            text = ep.get("text", "")
            entities = [
                t["object"] for t in triples if t.get("object") and t["object"].lower() in text.lower()
            ]
            self.kg.add_passage(
                episode_id=ep_id,
                text=text,
                entities=entities,
                timestamp=ep.get("timestamp", time.time()),
                emotional_state=ep.get("emotional_state", "neutral"),
            )
            passages_linked += 1

        # Update Tier 1 Working Memory if present
        if self.working_memory is not None:
            prof = extracted.get("profile") or {}
            self.working_memory.update_profile(
                name=prof.get("name"),
                location=prof.get("location"),
                occupation=prof.get("occupation"),
            )
            for topic in extracted.get("topics", []):
                self.working_memory.push_topic(topic)

        self.kg.save()
        return {
            "facts_added": facts_added,
            "facts_superseded": facts_superseded,
            "passages_linked": passages_linked,
        }
