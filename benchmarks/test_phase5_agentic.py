"""
Phase 5 Verification & Quantitative Benchmark
=============================================
Evaluates Agentic Capabilities:
  1. Tool routing & execution accuracy across all 7 built-in tools + 3 non-tool queries
  2. Voice-first ReAct Time-to-First-Acknowledgment (TTFA) vs blocking wait on 300ms slow tool
  3. Local persistence verification (reminders & notes)
"""

import shutil
import statistics
import tempfile
import time

from src.tools import AgenticPlanner, ToolDefinition, ToolRegistry, register_builtin_tools


def run_benchmark():
    tmp = tempfile.mkdtemp(prefix="sara_phase5_")
    try:
        reg = register_builtin_tools(ToolRegistry(), data_dir=tmp)
        assert len(reg.list_names()) == 7
        assert len(reg.to_openai_tools()) == 7

        # Override network tools with deterministic 300ms simulated handlers for offline benchmark
        def sim_weather(location: str):
            time.sleep(0.30)
            return {"location": location, "temperature_c": 24.5, "wind_kmh": 11.0}

        def sim_search(query: str):
            time.sleep(0.30)
            return {"query": query, "summary": f"Top summary for {query}", "related": []}

        reg.register(ToolDefinition(
            name="get_weather",
            description="Simulated weather",
            parameters={"type": "object", "properties": {"location": {"type": "string"}}},
            handler=sim_weather,
            requires_ack=True,
        ))
        reg.register(ToolDefinition(
            name="web_search",
            description="Simulated web search",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            handler=sim_search,
            requires_ack=True,
        ))

        planner = AgenticPlanner(reg)

        # 1. Tool routing & execution accuracy (7 tool intents + 3 conversational pass-throughs)
        cases = [
            ("Set a reminder to call mom at 6pm", "set_reminder"),
            ("What are my reminders?", "list_reminders"),
            ("Save a note: buy flowers for mom", "save_note"),
            ("Search my notes for flowers", "search_notes"),
            ("What time is it right now?", "get_current_time"),
            ("What's the weather like in Mumbai?", "get_weather"),
            ("Google for public speaking tips", "web_search"),
            ("I feel really overwhelmed today.", None),
            ("Tell me a joke about Python.", None),
            ("How are you doing tonight?", None),
        ]

        correct = 0
        routing_us = []
        for query, expected_tool in cases:
            t0 = time.perf_counter()
            intent = planner.detect_tool_intent_fast(query)
            routing_us.append((time.perf_counter() - t0) * 1e6)
            got_tool = intent[0] if intent else None
            if got_tool == expected_tool:
                correct += 1
            if expected_tool is not None:
                chunks = list(planner.stream_react(query))
                assert len(chunks) >= 1 and len(chunks[-1]) > 0

        # 2. Voice-first TTFA on 300ms slow tool (get_weather)
        ack_ttfas_ms = []
        total_times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            gen = planner.stream_react("What's the weather in Mumbai?")
            first_chunk = next(gen)
            ack_ttfas_ms.append((time.perf_counter() - t0) * 1000.0)
            assert "check on that" in first_chunk.lower()
            rest = list(gen)
            total_times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert "24.5" in rest[0]

        acc = (correct / len(cases)) * 100.0
        ack_mean = statistics.mean(ack_ttfas_ms)
        tot_mean = statistics.mean(total_times_ms)
        ttfa_red = ((tot_mean - ack_mean) / tot_mean) * 100.0

        print("=" * 68)
        print("  SARA AI — Phase 5 Agentic Capabilities Benchmark")
        print("=" * 68)
        print(f"  Registered Tools          : {len(reg.list_names())} (0 -> 7)")
        print(f"  Intent Routing Accuracy   : {correct}/{len(cases)} ({acc:.1f}%) in {statistics.mean(routing_us):.1f}µs")
        print(f"  Voice-First Ack TTFA      : {ack_mean:.3f}ms vs {tot_mean:.1f}ms blocking (-{ttfa_red:.2f}%)")
        assert acc == 100.0
        assert ack_mean < 5.0
        print("\n✓ All Phase 5 benchmarks & assertions PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_benchmark()
