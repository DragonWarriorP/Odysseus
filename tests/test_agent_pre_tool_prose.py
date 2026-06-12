"""Issue #3992 — the agent must not persist pre-tool prose as a final answer.

When a single assistant round emits prose AND an executable tool call, the
prose precedes the real tool result, so it is *ungrounded*: the grounded answer
only arrives in a later round after the tool output is fed back. `stream_agent_loop`
used to append that pre-tool prose to `round_texts` unconditionally
(`src/agent_loop.py`), and `round_texts` is exactly what `chatRenderer.js`'s
agentic multi-bubble reconstruction replays on reload — so a guessed/fabricated
answer rendered as its own bubble right next to the real, tool-grounded answer.

The fix quarantines the visible pre-tool prose for any round that resolved to an
executable tool call, while preserving `<think>` blocks (so the thinking section
still renders on reload). Rounds with no tool call keep their prose unchanged.

These tests drive the real `stream_agent_loop` end-to-end with a mocked LLM
stream (mirroring tests/test_fenced_example_not_executed_for_native_models.py)
and assert on the `round_texts` carried in the final metrics event — the same
artifact the reporter's fake-stream probe inspected.
"""
import asyncio
import json

import src.agent_loop as al


def _collect(gen):
    async def _run():
        return [c async for c in gen]
    return asyncio.run(_run())


def _events(chunks):
    out = []
    for c in chunks:
        if c.startswith("data: ") and not c.startswith("data: [DONE]"):
            try:
                out.append(json.loads(c[6:]))
            except Exception:
                pass
    return out


def _round_texts(events):
    for e in events:
        if e.get("type") == "metrics":
            return e.get("data", {}).get("round_texts")
    return None


def _patch_common(monkeypatch, exec_calls):
    monkeypatch.setattr(al, "get_setting", lambda key, default=None: default, raising=False)
    monkeypatch.setattr(al, "get_mcp_manager", lambda: None, raising=False)
    monkeypatch.setattr(al, "estimate_tokens", lambda *a, **k: 10, raising=False)

    async def _fake_exec(block, *a, **k):
        exec_calls.append(block)
        return ("bash", {"output": "Real A and Real B", "exit_code": 0})
    monkeypatch.setattr(al, "execute_tool_block", _fake_exec, raising=False)


def _run_loop(monkeypatch, model, round1_deltas, round2_text="The real inbox has 2 emails: Real A and Real B.",
              max_rounds=3, endpoint_url="http://192.168.1.50:8000/v1"):
    """Drive stream_agent_loop: round 1 streams `round1_deltas`, round 2 (and
    later) streams a plain grounded answer with no tool call so the loop ends.
    Defaults to a non-native model/host so the fenced tool channel is active."""
    call_count = {"n": 0}

    async def _fake_stream(_candidates, messages, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            for d in round1_deltas:
                yield f'data: {json.dumps({"delta": d})}\n\n'
            yield "data: [DONE]\n\n"
        else:
            yield f'data: {json.dumps({"delta": round2_text})}\n\n'
            yield "data: [DONE]\n\n"

    monkeypatch.setattr(al, "stream_llm_with_fallback", _fake_stream, raising=False)

    gen = al.stream_agent_loop(
        endpoint_url, model,
        [{"role": "user", "content": "List my latest emails."}],
        max_rounds=max_rounds,
        relevant_tools={"bash"},
    )
    return _events(_collect(gen))


# ---------------------------------------------------------------------------
# 1. Pre-tool prose (a fabricated answer) emitted in the same round as an
#    executable tool call must NOT survive in round_texts; the later
#    tool-grounded answer must.
# ---------------------------------------------------------------------------
def test_pre_tool_prose_not_persisted_when_round_has_tool_call(monkeypatch):
    exec_calls = []
    _patch_common(monkeypatch, exec_calls)
    round1 = (
        "Here are your latest emails:\n\n"
        "| From | Subject |\n|---|---|\n| Alice | FAKE-GUESSED-ROW |\n\n"
        "```bash\necho fetch-inbox\n```"
    )
    events = _run_loop(monkeypatch, "llama-2-7b-chat", [round1])

    assert len(exec_calls) == 1, f"the fenced tool call should have executed: {exec_calls}"
    rt = _round_texts(events)
    assert rt is not None, "metrics should carry round_texts when tools ran"
    # The fabricated pre-tool answer must not be persisted in any round slot.
    assert all("FAKE-GUESSED-ROW" not in t for t in rt), rt
    # The real, tool-grounded answer survives.
    assert any("Real A and Real B" in t for t in rt), rt


# ---------------------------------------------------------------------------
# 2. <think> reasoning in a quarantined tool round is preserved (so the
#    thinking section still renders on reload), but the ungrounded prose is not.
# ---------------------------------------------------------------------------
def test_think_blocks_preserved_in_quarantined_tool_round(monkeypatch):
    exec_calls = []
    _patch_common(monkeypatch, exec_calls)
    round1 = (
        "<think>I should fetch the inbox before answering.</think>"
        "Your inbox has FAKE-GUESSED-ANSWER.\n\n"
        "```bash\necho fetch-inbox\n```"
    )
    events = _run_loop(monkeypatch, "llama-2-7b-chat", [round1])

    assert len(exec_calls) == 1, exec_calls
    rt = _round_texts(events)
    assert rt is not None and rt, rt
    first = rt[0]
    assert "I should fetch the inbox" in first, f"think block should be kept: {first!r}"
    assert "FAKE-GUESSED-ANSWER" not in first, f"ungrounded prose should be dropped: {first!r}"


# ---------------------------------------------------------------------------
# 2b. Multiple/interleaved <think> blocks in a quarantined tool round: every
#     think block is kept, and every stretch of ungrounded prose between/around
#     them is dropped.
# ---------------------------------------------------------------------------
def test_interleaved_think_blocks_all_kept_prose_all_dropped(monkeypatch):
    exec_calls = []
    _patch_common(monkeypatch, exec_calls)
    round1 = (
        "<think>First, decide.</think>"
        "FAKE-PROSE-A in the middle.\n"
        "<think>Now fetch.</think>"
        "FAKE-PROSE-B at the end.\n\n"
        "```bash\necho fetch-inbox\n```"
    )
    events = _run_loop(monkeypatch, "llama-2-7b-chat", [round1])

    assert len(exec_calls) == 1, exec_calls
    rt = _round_texts(events)
    assert rt is not None and rt, rt
    first = rt[0]
    assert "First, decide." in first and "Now fetch." in first, f"all think blocks kept: {first!r}"
    assert "FAKE-PROSE-A" not in first and "FAKE-PROSE-B" not in first, f"all prose dropped: {first!r}"


# ---------------------------------------------------------------------------
# 3. A round with no tool call keeps its prose verbatim (regression): the
#    grounded answer that arrives after the tool result is preserved in full.
# ---------------------------------------------------------------------------
def test_prose_kept_in_round_without_tool_call(monkeypatch):
    exec_calls = []
    _patch_common(monkeypatch, exec_calls)
    round1 = "Let me look that up.\n\n```bash\necho fetch-inbox\n```"
    events = _run_loop(
        monkeypatch, "llama-2-7b-chat", [round1],
        round2_text="Grounded answer: KEEP-THIS-FULL-TEXT from the real result.",
    )

    assert len(exec_calls) == 1, exec_calls
    rt = _round_texts(events)
    assert rt is not None, rt
    assert any("KEEP-THIS-FULL-TEXT" in t for t in rt), rt


# ---------------------------------------------------------------------------
# 4. Terminal ask_user round (RaresKeY review on PR #4015): ask_user ENDS the
#    turn, so its round is terminal — there is no later grounded round to
#    supersede the prose. The blanket tool-round quarantine wrongly blanked it,
#    and reload reconstruction reads round_texts, so the question disappeared on
#    reload. The terminal round's question (and visible prose) must survive in
#    round_texts.
# ---------------------------------------------------------------------------
def test_terminal_ask_user_question_survives_in_round_texts(monkeypatch):
    exec_calls = []

    monkeypatch.setattr(al, "get_setting", lambda key, default=None: default, raising=False)
    monkeypatch.setattr(al, "get_mcp_manager", lambda: None, raising=False)
    monkeypatch.setattr(al, "estimate_tokens", lambda *a, **k: 10, raising=False)

    async def _fake_exec(block, *a, **k):
        exec_calls.append(block)
        if getattr(block, "tool_type", None) == "ask_user":
            return "ask_user: which inbox", {
                "ask_user": {
                    "question": "ASK-QUESTION-KEEPME which inbox should I check?",
                    "options": [{"label": "Work"}, {"label": "Personal"}],
                    "multi": False,
                },
                "output": "Asked the user. Awaiting their selection.",
                "exit_code": 0,
            }
        return ("bash", {"output": "ignored", "exit_code": 0})

    monkeypatch.setattr(al, "execute_tool_block", _fake_exec, raising=False)

    round1 = (
        "I can do that, but I need one detail first.\n\n"
        '```ask_user\n{"question": "ASK-QUESTION-KEEPME which inbox should I check?", '
        '"options": [{"label": "Work"}, {"label": "Personal"}]}\n```'
    )
    events = _run_loop(monkeypatch, "llama-2-7b-chat", [round1])

    assert len(exec_calls) == 1, f"ask_user should have executed once: {exec_calls}"
    rt = _round_texts(events)
    assert rt is not None and rt, f"metrics should carry round_texts: {rt}"
    # The terminal ask_user question must persist so it renders on reload.
    assert any("ASK-QUESTION-KEEPME" in t for t in rt), f"ask_user question lost on reload: {rt}"


def _clean_response(events):
    for e in events:
        if e.get("type") == "metrics":
            return e.get("data", {}).get("clean_response")
    return None


def _accumulated_deltas(events):
    """Mirror the chat route: concatenate every non-thinking delta the way
    routes/chat_routes.py builds the saved `full_response`."""
    out = ""
    for e in events:
        if "delta" in e and not e.get("thinking"):
            out += e["delta"]
    return out


# ---------------------------------------------------------------------------
# 5. Gap A (RaresKeY review on PR #4015): quarantining only round_texts is not
#    enough — the chat route saves the delta-accumulated full_response as the
#    canonical assistant message, which is replayed to the model and fed to
#    export/webhook/extraction. That saved body must ALSO drop the fabricated
#    pre-tool prose while keeping the grounded answer. agent_loop now emits a
#    sanitized `clean_response` in the metrics event for the route to save.
# ---------------------------------------------------------------------------
def test_clean_response_excludes_pre_tool_prose_for_saved_body(monkeypatch):
    exec_calls = []
    _patch_common(monkeypatch, exec_calls)
    round1 = (
        "Here are your latest emails:\n\n"
        "| From | Subject |\n|---|---|\n| Alice | FAKE-GUESSED-ROW |\n\n"
        "```bash\necho fetch-inbox\n```"
    )
    events = _run_loop(monkeypatch, "llama-2-7b-chat", [round1])

    assert len(exec_calls) == 1, exec_calls
    # The raw delta accumulation (what the route used to save) DOES carry the
    # fabricated answer — this is the bug surface.
    assert "FAKE-GUESSED-ROW" in _accumulated_deltas(events)
    # The sanitized body the route will actually save must NOT.
    clean = _clean_response(events)
    assert clean is not None, "metrics should carry clean_response on an agentic turn"
    assert "FAKE-GUESSED-ROW" not in clean, f"saved body still has fabricated prose: {clean!r}"
    assert "Real A and Real B" in clean, f"grounded answer missing from saved body: {clean!r}"


# ---------------------------------------------------------------------------
# 5b. Gap A — grace synthesis: when the model burns its budget and writes no
#     final prose, agent_loop synthesizes the answer (force-answer path) and
#     adds it only to full_response, NOT round_texts. clean_response must still
#     include that synthesized answer (else join(round_texts) would lose it).
# ---------------------------------------------------------------------------
def test_clean_response_keeps_grace_synthesis_answer(monkeypatch):
    exec_calls = []

    monkeypatch.setattr(al, "get_setting", lambda key, default=None: default, raising=False)
    monkeypatch.setattr(al, "get_mcp_manager", lambda: None, raising=False)
    monkeypatch.setattr(al, "estimate_tokens", lambda *a, **k: 10, raising=False)

    async def _fake_exec(block, *a, **k):
        exec_calls.append(block)
        return ("bash", {"output": "raw data rows", "exit_code": 0})
    monkeypatch.setattr(al, "execute_tool_block", _fake_exec, raising=False)

    async def _fake_synth(*a, **k):
        return "SYNTH-FINAL-ANSWER assembled from the gathered data."
    monkeypatch.setattr("src.llm_core.llm_call_async", _fake_synth, raising=False)

    # Every round emits the SAME tool call and no final prose. After enough
    # identical no-progress rounds the loop-breaker trips and forces one
    # tool-free round, where the grace synthesis salvages a final answer.
    _step_delta = "```bash\necho step\n```"

    async def _fake_stream(_candidates, messages, **kwargs):
        yield f'data: {json.dumps({"delta": _step_delta})}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(al, "stream_llm_with_fallback", _fake_stream, raising=False)
    gen = al.stream_agent_loop(
        "http://192.168.1.50:8000/v1", "llama-2-7b-chat",
        [{"role": "user", "content": "Summarize my inbox."}],
        max_rounds=8, relevant_tools={"bash"},
    )
    events = _events(_collect(gen))
    clean = _clean_response(events)
    assert clean is not None, "metrics should carry clean_response on an agentic turn"
    assert "SYNTH-FINAL-ANSWER" in clean, f"grace-synthesized answer missing: {clean!r}"
