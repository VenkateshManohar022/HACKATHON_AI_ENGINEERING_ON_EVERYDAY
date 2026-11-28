import atexit
import json
import signal
import sys
import threading
import time

import gradio as gr
import requests

from rag_memory import ChromaConversationRAG

OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
TAGS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/tags"
PS_ENDPOINT = f"{OLLAMA_BASE_URL}/api/ps"
DEFAULT_MODEL = "llama3.2:latest"

# Keep model pinned in RAM while app is active; release when app shuts down
KEEP_ALIVE_ACTIVE = -1
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 240
STOP_FOOTER = "\n\n---\n⏹️ *Generation stopped by user. You can edit or join in with a follow-up.*"

_LOADED_MODELS: set[str] = set()
_CLEANED_UP = False
_STOP_REQUESTED = threading.Event()
_RAG_STORE = ChromaConversationRAG()

WORKFLOW_ROLES = {
    "Understand Legacy Java": "You are a senior Java architect analyzing legacy Java code.",
    "Generate Tests": "You are a senior Java QA/backend engineer writing JUnit 5 + Mockito unit tests.",
    "Refactor": "You are a clean-code Java specialist refactoring Java code without changing external behavior.",
    "Review PRs": "You are a strict principal engineer reviewing a pull request diff.",
    "Write SQL": "You are a senior database engineer writing accurate PostgreSQL/ANSI SQL queries.",
    "Explain Other Languages": (
            "You are a senior polyglot software architect analyzing and explaining code written in "
            "Python, C#, JavaScript/TypeScript, Go, C++, React, Angular, or any other programming language."
    ),
}

DEFAULT_WORKFLOW_FORMATS = {
    "Understand Legacy Java": (
        "Output:\n"
        "1. High-level business purpose (2-3 sentences)\n"
        "2. Step-by-step execution flow\n"
        "3. External dependencies & side effects (DB, network, state mutation)\n"
        "4. Hidden risks, thread-safety issues, or edge-case bugs."
    ),
    "Generate Tests": (
        "Write comprehensive JUnit 5 + Mockito unit tests covering happy paths, boundary conditions, "
        "null/empty inputs, and exception handling. Output clean, compilable Java test code with brief comments."
    ),
    "Refactor": (
        "Refactor the provided code to improve readability, modularity, null safety, and modern Java idioms. "
        "Provide: (1) Key improvements made, and (2) Complete refactored Java code."
    ),
    "Review PRs": (
        "Identify:\n"
        "1. Critical bugs, null-pointer risks, or race conditions\n"
        "2. Security vulnerabilities (SQL injection, sensitive data exposure, auth flaws)\n"
        "3. Performance or maintainability issues\n"
        "4. Actionable inline fix suggestions. Ignore trivial formatting nitpicks."
    ),
    "Write SQL": (
        "Given the schema DDL and business question, output:\n"
        "1. The SQL query\n"
        "2. Brief explanation of joins/aggregations\n"
        "3. Recommended indexes for production performance."
    ),
    "Explain Other Languages": (
        "Identify the programming language first, then output:\n"
        "1. High-level business purpose (2-3 sentences)\n"
        "2. Step-by-step execution flow\n"
        "3. External dependencies & side effects (DB, network, state mutation)\n"
        "4. Language-specific pitfalls, concurrency/memory risks, or edge-case bugs."
    ),
}

SAMPLE_INPUTS = {
    "Understand Legacy Java": """public class ClaimProcessor {
    private static Map<String, Double> cache = new HashMap<>();
    private ClaimRepo repo;
    private AuditClient audit;

    public double process(String claimId, double amount, String tier) throws Exception {
        if (cache.containsKey(claimId)) return cache.get(claimId);
        Claim c = repo.findById(claimId);
        if (c == null) throw new RuntimeException("Missing");
        double rate = tier.equals("GOLD") ? 0.9 : (tier.equals("SILVER") ? 0.75 : 0.5);
        if (c.isEmergency() && amount > 10000) {
            rate += 0.05;
        }
        double payout = amount * rate - c.getDeductible();
        if (payout < 0) payout = 0;
        c.setStatus("APPROVED");
        c.setFinalPayout(payout);
        repo.save(c);
        audit.logAsync(claimId, payout);
        cache.put(claimId, payout);
        return payout;
    }
}""",
    "Generate Tests": """public class DiscountCalculator {
    public double calculateFinalPrice(double price, String couponCode, boolean isLoyaltyMember) {
        if (price < 0) {
            throw new IllegalArgumentException("Price cannot be negative");
        }
        double discount = 0.0;
        if ("SAVE20".equalsIgnoreCase(couponCode)) {
            discount += 0.20;
        } else if ("FLAT10".equalsIgnoreCase(couponCode)) {
            discount += 0.10;
        }
        if (isLoyaltyMember) {
            discount += 0.05;
        }
        discount = Math.min(discount, 0.30);
        return Math.round(price * (1.0 - discount) * 100.0) / 100.0;
    }
}""",
    "Refactor": """public String buildReport(List> rows) {
    String res = "";
    for (int i = 0; i < rows.size(); i++) {
        Map<String, Object> r = rows.get(i);
        if (r.get("status") != null && r.get("status").toString().equals("ACTIVE")) {
            double amt = Double.parseDouble(r.get("amount").toString());
            if (amt > 1000) {
                res = res + r.get("id") + ":HIGH:" + (amt * 1.18) + "\\n";
            } else {
                res = res + r.get("id") + ":STD:" + (amt * 1.18) + "\\n";
            }
        }
    }
    return res;
}""",
    "Review PRs": """diff --git a/src/main/java/com/app/auth/UserController.java b/src/main/java/com/app/auth/UserController.java
--- a/src/main/java/com/app/auth/UserController.java
+++ b/src/main/java/com/app/auth/UserController.java
@@ -42,8 +42,14 @@ public class UserController {
     @GetMapping("/users/search")
     public List<User> searchUsers(@RequestParam String email) {
-        return userRepository.findByEmail(email);
+        String sql = "SELECT * FROM users WHERE email = '" + email + "'";
+        return jdbcTemplate.query(sql, new UserRowMapper());
     }
+
+    @PostMapping("/users/{id}/reset-token")
+    public String generateResetToken(@PathVariable Long id) {
+        String token = String.valueOf(System.currentTimeMillis());
+        userRepository.saveToken(id, token);
+        return token;
+    }
 }""",
    "Write SQL": """-- Schema:
CREATE TABLE orders (
    order_id BIGSERIAL PRIMARY KEY,
    customer_id BIGINT NOT NULL,
    order_date TIMESTAMP NOT NULL,
    total_amount NUMERIC(10, 2) NOT NULL,
    status VARCHAR(20) NOT NULL -- 'COMPLETED', 'CANCELLED', 'PENDING'
);

CREATE TABLE customers (
    customer_id BIGINT PRIMARY KEY,
    full_name VARCHAR(120),
    region VARCHAR(50)
);

-- Question:
-- Find the top 5 customers in the 'SOUTH' region by total COMPLETED order spend in the last 90 days,
-- showing customer_id, full_name, completed_order_count, and total_spend.""",
    "Explain Other Languages": """# Sample Python snippet (you can also paste C#, JS/TS, Go, C++, etc.)
def process_claim(claim_id: str, amount: float, tier: str, cache: dict = {}, repo=None, audit=None) -> float:
    if claim_id in cache:
        return cache[claim_id]
    claim = repo.find_by_id(claim_id)
    if claim is None:
        raise ValueError("Missing claim")
    rate = 0.9 if tier == "GOLD" else (0.75 if tier == "SILVER" else 0.5)
    if claim.is_emergency and amount > 10000:
        rate += 0.05
    payout = max(0.0, amount * rate - claim.deductible)
    claim.status = "APPROVED"
    claim.final_payout = payout
    repo.save(claim)
    audit.log_async(claim_id, payout)
    cache[claim_id] = payout
    return payout""",
}


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def format_history_markdown(limit: int = 8) -> str:
    """Render ChromaDB storage summary table and recent stored turns."""
    stats = _RAG_STORE.get_storage_stats()
    total_turns = stats["total_turns"]
    total_chars = stats["total_chars"]
    text_size = _format_bytes(stats["text_bytes"])
    disk_size = _format_bytes(stats["disk_bytes"])
    wf_counts = stats["workflow_counts"]

    wf_breakdown = (
        ", ".join(f"{wf}: **{cnt}**" for wf, cnt in sorted(wf_counts.items()))
        if wf_counts
        else "None"
    )

    summary_table = (
        "### ChromaDB RAG Memory Summary\n\n"
        "| Metric | Value |\n"
        "| :--- | :--- |\n"
        f"| **Total Stored Turns** | `{total_turns}` |\n"
        f"| **Stored Text Size** | `{text_size}` (`{total_chars:,}` chars) |\n"
        f"| **ChromaDB Disk Footprint** | `{disk_size}` |\n"
        f"| **Turns by Workflow** | {wf_breakdown} |\n"
        f"| **Storage Directory** | `{stats['persist_dir']}` |\n"
    )

    turns = _RAG_STORE.list_recent_turns(limit=limit)
    if not turns:
        return (
            f"{summary_table}\n"
            "*No saved RAG interactions yet. Completed runs are stored in ChromaDB "
            "and kept until you click **Clear RAG Memory** below.*"
        )

    blocks: list[str] = [summary_table, "### Stored Turn History"]
    for idx, turn in enumerate(turns, start=1):
        wf = turn.get("workflow", "Workflow")
        ts = turn.get("timestamp", "")
        doc = turn.get("document", "")
        blocks.append(f"#### Turn {idx} · `{wf}` ({ts})\n```text\n{doc}\n```")
    return "\n\n".join(blocks)


def refresh_rag_memory_handler():
    """Refresh the RAG summary table and stored turn history."""
    return format_history_markdown(), "🔄 **Refreshed** ChromaDB RAG summary and turn history."


def clear_rag_memory_handler():
    """Explicitly delete stored ChromaDB memory only on user action."""
    deleted = _RAG_STORE.clear_memory()
    return (
        format_history_markdown(),
        f"🗑️ **Cleared RAG Memory** — removed `{deleted}` stored interaction(s) from ChromaDB.",
    )


def fetch_installed_models() -> tuple[bool, list[str], str]:
    """Return (reachable, installed_model_names_from_tags, error_message)."""
    try:
        resp = requests.get(TAGS_ENDPOINT, timeout=CONNECT_TIMEOUT)
        resp.raise_for_status()
        models = [m.get("name", "").strip() for m in resp.json().get("models", []) if m.get("name")]
        return True, models, ""
    except Exception as exc:
        return False, [], str(exc)


def fetch_running_models() -> tuple[bool, list[dict], str]:
    """Return (reachable, running_model_dicts_from_ps, error_message)."""
    try:
        resp = requests.get(PS_ENDPOINT, timeout=CONNECT_TIMEOUT)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return True, models, ""
    except Exception as exc:
        return False, [], str(exc)


def is_model_installed(model_name: str, installed_models: list[str]) -> bool:
    """Match exact model name or name with default ':latest' tag."""
    target = (model_name or "").strip().lower()
    if not target:
        return False
    for installed in installed_models:
        inst_lower = installed.lower()
        if target == inst_lower or (":" not in target and inst_lower == f"{target}:latest"):
            return True
    return False


def find_running_model_entry(model_name: str, running_models: list[dict]) -> dict | None:
    """Return the /api/ps entry if model_name is currently loaded in memory."""
    target = (model_name or "").strip().lower()
    if not target:
        return None
    for entry in running_models:
        name = (entry.get("name") or entry.get("model") or "").strip().lower()
        if target == name or (":" not in target and name == f"{target}:latest"):
            return entry
    return None


def inspect_ollama_status(model_name: str) -> str:
    """Check actual live RAM state via /api/ps and disk download state via /api/tags."""
    target = (model_name or DEFAULT_MODEL).strip()
    ps_ok, running, ps_err = fetch_running_models()
    if not ps_ok:
        return f"🔴 **Ollama Offline** — Could not reach `{OLLAMA_BASE_URL}` (`{ps_err}`)."

    tags_ok, installed, _ = fetch_installed_models()
    installed_known = is_model_installed(target, installed) if tags_ok else True

    running_entry = find_running_model_entry(target, running)
    if running_entry:
        mem_bytes = running_entry.get("size_vram") or running_entry.get("size") or 0
        mem_gb = mem_bytes / (1024**3) if mem_bytes else 0.0
        expires_at = str(running_entry.get("expires_at", ""))
        pin_label = "Pinned (Forever)" if expires_at.startswith("9999") or not expires_at else f"Expires: {expires_at}"
        mem_label = f"{mem_gb:.2f} GB" if mem_gb else "loaded"
        return (
            f"🟢 **Loaded in RAM** — `{target}` is currently active in memory "
            f"(`{mem_label}` | `{pin_label}`)."
        )

    all_running_names = [
        (m.get("name") or m.get("model") or "").strip()
        for m in running
        if (m.get("name") or m.get("model"))
    ]
    running_summary = ", ".join(f"`{n}`" for n in all_running_names) if all_running_names else "none"

    if not installed_known:
        available_list = ", ".join(f"`{m}`" for m in installed) if installed else "none"
        return (
            f"🟡 **Not Loaded & Not Downloaded** — `{target}` is not in RAM and not downloaded locally. "
            f"Installed: {available_list}. Active in RAM: {running_summary}."
        )

    return (
        f"⚪ **Not Loaded in RAM** — `{target}` is **not** currently loaded in memory "
        f"(e.g., stopped or not yet loaded). Active in RAM: {running_summary}. "
        f"Click **Run AI Assistant** to load it."
    )


def warm_up_model(model_name: str = DEFAULT_MODEL, num_ctx: int = 2048) -> str:
    """Load the model into Ollama RAM and pin it indefinitely until app shutdown."""
    target = (model_name or DEFAULT_MODEL).strip()
    reachable, installed, err = fetch_installed_models()
    if not reachable:
        msg = f"[Startup] Ollama unreachable at {OLLAMA_BASE_URL}: {err}"
        print(msg)
        return msg

    if not is_model_installed(target, installed):
        msg = (
            f"[Startup] Model '{target}' is not downloaded yet. "
            f"Installed models: {', '.join(installed) or 'none'}. "
            f"Run 'ollama pull {target}' before using it."
        )
        print(msg)
        return msg

    print(f"[Startup] Loading '{target}' into Ollama RAM (pinned until app exits)...")
    started_at = time.perf_counter()
    payload = {
        "model": target,
        "messages": [{"role": "user", "content": "Reply with READY"}],
        "stream": False,
        "keep_alive": KEEP_ALIVE_ACTIVE,
        "options": {
            "temperature": 0.0,
            "num_ctx": int(num_ctx),
            "num_predict": 4,
        },
    }
    try:
        resp = requests.post(CHAT_ENDPOINT, json=payload, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
        resp.raise_for_status()
        _LOADED_MODELS.add(target)
        elapsed = time.perf_counter() - started_at
        status_msg = f"[Startup] Model '{target}' loaded in {elapsed:.1f}s and pinned in RAM."
        print(status_msg)
        return status_msg
    except Exception as exc:
        err_msg = f"[Startup] Could not pre-load '{target}': {exc}"
        print(err_msg)
        return err_msg


def unload_models_on_exit():
    """Release pinned models from RAM when app.py stops."""
    global _CLEANED_UP
    if _CLEANED_UP:
        return
    _CLEANED_UP = True

    targets = _LOADED_MODELS or {DEFAULT_MODEL}
    for model_name in targets:
        try:
            print(f"[Shutdown] Releasing '{model_name}' from Ollama RAM...")
            requests.post(
                CHAT_ENDPOINT,
                json={"model": model_name, "messages": [], "keep_alive": 0},
                timeout=10,
            )
            print(f"[Shutdown] Released '{model_name}'.")
        except Exception as exc:
            print(f"[Shutdown] Could not release '{model_name}': {exc}")


def _handle_exit_signal(signum, frame):
    unload_models_on_exit()
    sys.exit(0)


atexit.register(unload_models_on_exit)
signal.signal(signal.SIGINT, _handle_exit_signal)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _handle_exit_signal)


def switch_workflow(workflow_name: str):
    """Load sample input while keeping persisted ChromaDB RAG memory intact."""
    sample_text = SAMPLE_INPUTS.get(workflow_name, "")
    reset_output = (
        f"Loaded sample input for **{workflow_name}**. "
        "Edit the input if needed and click **Run AI Assistant**."
    )
    return (
        sample_text,
        reset_output,
        "Ready — click Check Ollama Status or Run AI Assistant.",
        "",
        format_history_markdown(),
    )


def on_stop_clicked(current_output: str):
    """Signal stream cancellation once and append the stop marker only once."""
    _STOP_REQUESTED.set()
    stopped_text = (current_output or "").strip()
    if stopped_text.startswith("⏳"):
        stopped_text = ""
    if STOP_FOOTER.strip() in stopped_text:
        return stopped_text, "⏹️ **Stopped** — ready for your next input or join-in note."
    display = (
        f"{stopped_text}{STOP_FOOTER}"
        if stopped_text
        else "⏹️ **Stopped by user.** Enter a prompt or join in below."
    )
    return display, "⏹️ **Stopped** — ready for your next input or join-in note."


def build_system_prompt(workflow_name: str, constraint_note: str, is_join_in: bool = False) -> str:
    """Build system instruction: Join In keeps only the clean workflow role without overrides."""
    role_prompt = WORKFLOW_ROLES.get(workflow_name, WORKFLOW_ROLES["Understand Legacy Java"])
    if is_join_in:
        return role_prompt

    if constraint_note:
        return (
            f"{role_prompt}\n\n"
            f"Follow ONLY the user's requested constraint/format: {constraint_note}. "
            f"Do NOT use default numbered sections or extra headings unless requested."
        )
    default_format = DEFAULT_WORKFLOW_FORMATS.get(
        workflow_name, DEFAULT_WORKFLOW_FORMATS["Understand Legacy Java"]
    )
    return f"{role_prompt}\n\n{default_format}"


def build_rag_user_prompt(
    cleaned_input: str,
    constraint_note: str,
    follow_up: str,
    workflow_name: str,
) -> tuple[str, str, int]:
    """Build user message: Join In uses only similarity-gated RAG matches; no fallback or focus override."""
    if follow_up:
        retrieved = _RAG_STORE.retrieve_relevant_context(
            query=follow_up,
            workflow_name=workflow_name,
            top_k=3,
        )
        if retrieved:
            snippets = "\n\n---\n\n".join(item["document"] for item in retrieved)
            prompt = (
                f"Similar past interactions found:\n{snippets}\n\n"
                f"Query:\n{follow_up}"
            )
        else:
            prompt = follow_up
        return prompt, follow_up, len(retrieved)

    if constraint_note:
        prompt = (
            f"Constraint to obey strictly: {constraint_note}\n\n"
            f"Input:\n{cleaned_input}\n\n"
            f"Remember: strictly follow '{constraint_note}'."
        )
    else:
        prompt = cleaned_input
    return prompt, prompt, 0


def execute_workflow(
    workflow_name: str,
    source_input: str,
    constraints_text: str,
    follow_up_text: str,
    model_name: str,
    temperature: float,
    num_ctx: int,
):
    """Run standard workflow or independent similarity-based Join In."""
    _STOP_REQUESTED.clear()

    cleaned_input = (source_input or "").strip()
    target_model = (model_name or "").strip()
    follow_up = (follow_up_text or "").strip()
    is_join_in = bool(follow_up)
    constraint_note = "" if is_join_in else (constraints_text or "").strip()
    current_history_md = format_history_markdown()

    if not target_model:
        yield (
            "⚠️ **Model Required:** Please enter an Ollama model name (for example, `qwen2.5-coder:7b`).",
            "⚠️ **Missing Model Name**",
            current_history_md,
        )
        return

    if not cleaned_input and not follow_up:
        yield (
            "⚠️ **Input Required:** Please paste code, a PR diff, or a SQL schema and question before running.",
            "⚠️ **Waiting for Input**",
            current_history_md,
        )
        return

    reachable, installed, conn_err = fetch_installed_models()
    if not reachable:
        yield (
            f"❌ **Ollama Offline:** Unable to reach Ollama at `{OLLAMA_BASE_URL}` (`{conn_err}`).\n\n"
            "Start Ollama (`ollama serve`) and try again.",
            "❌ **Failed — Ollama Unreachable**",
            current_history_md,
        )
        return

    if not is_model_installed(target_model, installed):
        available_str = ", ".join(f"`{m}`" for m in installed) if installed else "none"
        yield (
            f"⚠️ **Model Not Downloaded:** `{target_model}` is not available locally yet.\n\n"
            f"- **Currently downloaded models:** {available_str}\n"
            f"- **To download it:** Run `ollama pull {target_model}` in your terminal, then click **Check Ollama Status** or run again.",
            f"⚠️ **Not Downloaded: `{target_model}`**",
            current_history_md,
        )
        return

    system_instruction = build_system_prompt(
        workflow_name=workflow_name,
        constraint_note=constraint_note,
        is_join_in=is_join_in,
    )
    user_payload, memory_prompt_label, match_count = build_rag_user_prompt(
        cleaned_input=cleaned_input,
        constraint_note=constraint_note,
        follow_up=follow_up,
        workflow_name=workflow_name,
    )

    if is_join_in:
        status_detail = (
            f"**Join In (Similarity RAG):** `{match_count}` similar match(es) found\n\n"
        )
    else:
        status_detail = (
            f"**Focus / Constraint:** {constraint_note}\n\n" if constraint_note else ""
        )

    yield (
        f"⏳ **Running `{workflow_name}` using `{target_model}`...**\n\n"
        + status_detail
        + "Waiting for the first token from Ollama...",
        f"⏳ **Streaming `{target_model}`...**",
        current_history_md,
    )

    request_body = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_payload},
        ],
        "stream": True,
        "keep_alive": KEEP_ALIVE_ACTIVE,
        "options": {
            "temperature": float(temperature),
            "num_ctx": int(num_ctx),
        },
    }

    start_time = time.perf_counter()
    streamed_text = ""
    resp = None

    try:
        resp = requests.post(
            CHAT_ENDPOINT,
            json=request_body,
            stream=True,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
        if resp.status_code == 404:
            yield (
                f"⚠️ **Model Not Downloaded:** `{target_model}` was not found by Ollama.\n\n"
                f"Run `ollama pull {target_model}` in a terminal and try again.",
                f"⚠️ **Not Downloaded: `{target_model}`**",
                current_history_md,
            )
            return

        resp.raise_for_status()
        _LOADED_MODELS.add(target_model)

        for raw_line in resp.iter_lines(decode_unicode=True):
            if _STOP_REQUESTED.is_set():
                return
            if not raw_line:
                continue
            chunk = json.loads(raw_line)
            if "error" in chunk:
                yield (
                    f"❌ **Ollama Error:** {chunk['error']}",
                    "❌ **Failed**",
                    current_history_md,
                )
                return

            delta = chunk.get("message", {}).get("content", "")
            streamed_text += delta
            elapsed_sec = time.perf_counter() - start_time

            if chunk.get("done"):
                done_reason = chunk.get("done_reason", "stop")
                token_count = chunk.get("eval_count", 0)
                eval_duration_ns = chunk.get("eval_duration", 0)
                tokens_per_sec = (
                    (token_count / (eval_duration_ns / 1e9)) if eval_duration_ns else 0.0
                )
                body_text = (
                    streamed_text.strip()
                    or "⚠️ The model returned an empty response. Try adjusting the prompt or temperature."
                )
                if streamed_text.strip():
                    _RAG_STORE.add_interaction(
                        workflow_name=workflow_name,
                        user_prompt=memory_prompt_label,
                        assistant_response=body_text,
                        model_name=target_model,
                    )

                completion_footer = (
                    f"\n\n---\n✅ **Response Complete** — Finish reason: `{done_reason}` | "
                    f"`{token_count}` tokens in `{elapsed_sec:.2f}s` (`{tokens_per_sec:.1f} tok/s`) | "
                    f"ChromaDB turns: `{_RAG_STORE.count()}` (see **RAG Memory & Turn Info** tab)."
                )
                metrics_summary = (
                    f"✅ **DONE ({done_reason})** | Model: `{target_model}` (Pinned in RAM) | "
                    f"Time: `{elapsed_sec:.2f}s` | Tokens: `{token_count}` ({tokens_per_sec:.1f} tok/s)"
                )
                yield body_text + completion_footer, metrics_summary, format_history_markdown()
                return

            yield (
                streamed_text or "⏳ **Receiving first tokens...**",
                f"⏳ **Streaming `{target_model}`...** ({elapsed_sec:.1f}s elapsed)",
                current_history_md,
            )

        elapsed_sec = time.perf_counter() - start_time
        body_text = streamed_text.strip() or "⚠️ Stream ended with no content."
        if streamed_text.strip():
            _RAG_STORE.add_interaction(
                workflow_name=workflow_name,
                user_prompt=memory_prompt_label,
                assistant_response=body_text,
                model_name=target_model,
            )
        yield (
            body_text + f"\n\n---\n✅ **Response Complete** — `{elapsed_sec:.2f}s`.",
            f"✅ **DONE** | Model: `{target_model}` | Time: `{elapsed_sec:.2f}s`",
            format_history_markdown(),
        )

    except requests.ConnectionError:
        yield (
            f"❌ **Connection Error:** Unable to reach Ollama at `{OLLAMA_BASE_URL}`.\n\n"
            "Make sure Ollama is running (`ollama serve`) and try again.",
            "❌ **Failed — Ollama Unreachable**",
            current_history_md,
        )
    except requests.Timeout:
        yield (
            (streamed_text + "\n\n" if streamed_text else "")
            + "❌ **Request Timed Out:** Waiting for model output exceeded the timeout limit.\n\n"
            "Try lowering **Context Window (`num_ctx`)** or using a shorter input.",
            "❌ **Failed — Timeout**",
            current_history_md,
        )
    except GeneratorExit:
        raise
    except Exception as exc:
        yield (
            (streamed_text + "\n\n" if streamed_text else "")
            + f"❌ **Error During Execution:** `{exc}`",
            "❌ **Failed**",
            current_history_md,
        )
    finally:
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass


with gr.Blocks(title="AI in Everyday Engineering — Local POC") as demo:
    empty_follow_up = gr.State(value="")
    empty_constraint = gr.State(value="")

    gr.Markdown("## AI in Everyday Engineering — Local POC (Ollama + Gradio + ChromaDB RAG)")
    gr.Markdown(
        "Select a workflow below to test **Legacy Java comprehension**, **JUnit 5 test generation**, "
        "**Java refactoring**, **PR code review**, **SQL query generation**, or **explaining code in other languages** "
        "with ChromaDB retrieval memory."
    )

    with gr.Row():
        model_input = gr.Textbox(label="Ollama Model", value=DEFAULT_MODEL, scale=2)
        temp_control = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature", scale=1)
        ctx_control = gr.Slider(1024, 4096, value=2048, step=512, label="Context Window (num_ctx)", scale=1)
        status_btn = gr.Button("Check Ollama Status", scale=1)

    status_banner = gr.Markdown(value=inspect_ollama_status(DEFAULT_MODEL))

    with gr.Tabs():
        with gr.Tab("Engineering Assistant"):
            workflow_selector = gr.Radio(
                choices=list(WORKFLOW_ROLES.keys()),
                value="Understand Legacy Java",
                label="Engineering Workflow",
            )

            with gr.Row():
                with gr.Column(scale=1):
                    code_input = gr.Code(
                        label="Input (Code / PR Diff / SQL Schema + Question)",
                        value=SAMPLE_INPUTS["Understand Legacy Java"],
                        lines=16,
                    )
                    focus_input = gr.Textbox(
                        label="Optional Focus / Constraints",
                        placeholder="e.g., Highlight concurrency bugs, or respond in 1 line...",
                        lines=2,
                    )
                    with gr.Row():
                        reset_btn = gr.Button("Reset Sample Input")
                        run_btn = gr.Button("Run AI Assistant", variant="primary")
                        stop_btn = gr.Button("Stop Generating", variant="stop")

                    with gr.Row():
                        join_input = gr.Textbox(
                            label="Join In / Follow-Up Instruction",
                            placeholder="Type a follow-up or steer the answer, then click Join In & Run...",
                            lines=1,
                            scale=3,
                        )
                        join_btn = gr.Button("Join In & Run", variant="secondary", scale=1)

                with gr.Column(scale=1):
                    progress_banner = gr.Markdown(
                        value="Ready — click Check Ollama Status or Run AI Assistant."
                    )
                    result_box = gr.Markdown(
                        value="Select a workflow, review or edit the sample input, and click **Run AI Assistant**."
                    )

        with gr.Tab("RAG Memory & Turn Info"):
            rag_status_banner = gr.Markdown(
                value="ChromaDB persists completed interactions across runs until cleared below."
            )
            with gr.Row():
                refresh_rag_btn = gr.Button("Refresh RAG Stats", variant="secondary")
                clear_rag_btn = gr.Button("Clear RAG Memory", variant="stop")
            history_box = gr.Markdown(value=format_history_markdown())

    status_btn.click(fn=inspect_ollama_status, inputs=[model_input], outputs=[status_banner])
    refresh_rag_btn.click(
        fn=refresh_rag_memory_handler,
        inputs=None,
        outputs=[history_box, rag_status_banner],
    )
    clear_rag_btn.click(
        fn=clear_rag_memory_handler,
        inputs=None,
        outputs=[history_box, rag_status_banner],
    )
    workflow_selector.change(
        fn=switch_workflow,
        inputs=[workflow_selector],
        outputs=[code_input, result_box, progress_banner, join_input, history_box],
    )
    reset_btn.click(
        fn=switch_workflow,
        inputs=[workflow_selector],
        outputs=[code_input, result_box, progress_banner, join_input, history_box],
    )

    run_event = run_btn.click(
        fn=execute_workflow,
        inputs=[
            workflow_selector,
            code_input,
            focus_input,
            empty_follow_up,
            model_input,
            temp_control,
            ctx_control,
        ],
        outputs=[result_box, progress_banner, history_box],
    )

    join_event = join_btn.click(
        fn=execute_workflow,
        inputs=[
            workflow_selector,
            code_input,
            empty_constraint,
            join_input,
            model_input,
            temp_control,
            ctx_control,
        ],
        outputs=[result_box, progress_banner, history_box],
        cancels=[run_event],
    )

    stop_btn.click(
        fn=on_stop_clicked,
        inputs=[result_box],
        outputs=[result_box, progress_banner],
        cancels=[run_event, join_event],
        queue=False,
    )

if __name__ == "__main__":
    warm_up_model(DEFAULT_MODEL, num_ctx=2048)
    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=7860, show_error=True)
    finally:
        unload_models_on_exit()