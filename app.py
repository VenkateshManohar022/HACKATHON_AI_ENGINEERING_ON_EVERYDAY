import os
import threading
import time

import gradio as gr
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from rag_memory import ChromaConversationRAG

load_dotenv()

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
MODEL_CHOICES = [
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
]

CACHE_DIR = os.getenv("HF_HOME", "./hf_cache")
STOP_FOOTER = "\n\n---\n⏹️ *Generation stopped by user. You can edit or join in with a follow-up.*"

_STOP_REQUESTED = threading.Event()
_RAG_STORE = ChromaConversationRAG()
_MODEL_LOCK = threading.Lock()
_LOADED_MODEL_ID: str | None = None
_LOADED_TOKENIZER = None
_LOADED_MODEL = None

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


def _get_hf_token() -> str | None:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    return token or None


def _get_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def load_local_hf_model(model_name: str):
    """Download if needed and cache tokenizer + model in memory."""
    global _LOADED_MODEL_ID, _LOADED_TOKENIZER, _LOADED_MODEL
    target = (model_name or DEFAULT_MODEL).strip()
    token = _get_hf_token()

    with _MODEL_LOCK:
        if _LOADED_MODEL is not None and _LOADED_TOKENIZER is not None and _LOADED_MODEL_ID == target:
            return _LOADED_TOKENIZER, _LOADED_MODEL

        device, dtype = _get_device_and_dtype()
        tokenizer = AutoTokenizer.from_pretrained(
            target,
            cache_dir=CACHE_DIR,
            token=token,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            target,
            cache_dir=CACHE_DIR,
            token=token,
            torch_dtype=dtype,
        )
        model.to(device)
        model.eval()

        _LOADED_MODEL_ID = target
        _LOADED_TOKENIZER = tokenizer
        _LOADED_MODEL = model
        return tokenizer, model


def inspect_model_status(model_name: str) -> str:
    """Show whether the model is already loaded in memory or cached on disk."""
    target = (model_name or DEFAULT_MODEL).strip()
    device, dtype = _get_device_and_dtype()
    if _LOADED_MODEL is not None and _LOADED_MODEL_ID == target:
        return (
            f"🟢 **Loaded in Memory** — `{target}` is ready on `{device}` (`{str(dtype).replace('torch.', '')}`)."
        )
    return (
        f"⚪ **Ready to Download / Load** — `{target}` will download (if not cached) and run on `{device}` "
        f"when you click **Run AI Assistant**."
    )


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
        "Ready — click Check Model Status or Run AI Assistant.",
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


def _format_chat_prompt(tokenizer, system_instruction: str, user_payload: str) -> str:
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_payload},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System:\n{system_instruction}\n\nUser:\n{user_payload}\n\nAssistant:\n"


def execute_workflow(
    workflow_name: str,
    source_input: str,
    constraints_text: str,
    follow_up_text: str,
    model_name: str,
    temperature: float,
    max_new_tokens: int,
):
    """Download/load Hugging Face model locally and stream response with RAG memory."""
    _STOP_REQUESTED.clear()

    cleaned_input = (source_input or "").strip()
    target_model = (model_name or "").strip()
    follow_up = (follow_up_text or "").strip()
    is_join_in = bool(follow_up)
    constraint_note = "" if is_join_in else (constraints_text or "").strip()
    current_history_md = format_history_markdown()

    if not target_model:
        yield (
            "⚠️ **Model Required:** Please select or enter a Hugging Face model ID (for example, `HuggingFaceTB/SmolLM2-1.7B-Instruct`).",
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

    status_detail = (
        f"**Join In (Similarity RAG):** `{match_count}` similar match(es) found\n\n"
        if is_join_in
        else (f"**Focus / Constraint:** {constraint_note}\n\n" if constraint_note else "")
    )

    yield (
        f"⏳ **Loading/downloading `{target_model}` for `{workflow_name}`...**\n\n"
        + status_detail
        + "First run downloads model weights and may take a moment.",
        f"⏳ **Preparing `{target_model}`...**",
        current_history_md,
    )

    start_time = time.perf_counter()
    streamed_text = ""

    try:
        tokenizer, model = load_local_hf_model(target_model)
        prompt_str = _format_chat_prompt(tokenizer, system_instruction, user_payload)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        temp_val = float(temperature)
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temp_val > 0.0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temp_val > 0.0:
            gen_kwargs["temperature"] = temp_val

        worker = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
        worker.start()

        for token_piece in streamer:
            if _STOP_REQUESTED.is_set():
                return
            streamed_text += token_piece
            elapsed_sec = time.perf_counter() - start_time
            yield (
                streamed_text or "⏳ **Generating tokens...**",
                f"⏳ **Streaming `{target_model}`...** ({elapsed_sec:.1f}s elapsed)",
                current_history_md,
            )

        worker.join()
        elapsed_sec = time.perf_counter() - start_time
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
            f"\n\n---\n✅ **Response Complete** — Elapsed: `{elapsed_sec:.2f}s` | "
            f"ChromaDB turns: `{_RAG_STORE.count()}` (see **RAG Memory & Turn Info** tab)."
        )
        metrics_summary = (
            f"✅ **DONE** | Model: `{target_model}` | Time: `{elapsed_sec:.2f}s`"
        )
        yield body_text + completion_footer, metrics_summary, format_history_markdown()

    except GeneratorExit:
        raise
    except Exception as exc:
        yield (
            (streamed_text + "\n\n" if streamed_text else "")
            + f"❌ **Error During Execution:** `{exc}`",
            "❌ **Failed**",
            current_history_md,
        )


with gr.Blocks(title="AI in Everyday Engineering — Hugging Face Local Weights + RAG") as demo:
    empty_follow_up = gr.State(value="")
    empty_constraint = gr.State(value="")

    gr.Markdown("## AI in Everyday Engineering — Local HF Model + Gradio + ChromaDB RAG")
    gr.Markdown(
        "Select a workflow below to test **Legacy Java comprehension**, **JUnit 5 test generation**, "
        "**Java refactoring**, **PR code review**, **SQL query generation**, or **explaining code in other languages** "
        "using downloaded Hugging Face models with ChromaDB retrieval memory."
    )

    with gr.Row():
        model_input = gr.Dropdown(
            choices=MODEL_CHOICES,
            value=DEFAULT_MODEL,
            allow_custom_value=True,
            label="Hugging Face Model ID",
            scale=2,
        )
        temp_control = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature", scale=1)
        max_tokens_control = gr.Slider(128, 1536, value=768, step=64, label="Max New Tokens", scale=1)
        status_btn = gr.Button("Check Model Status", scale=1)

    status_banner = gr.Markdown(value=inspect_model_status(DEFAULT_MODEL))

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
                        value="Ready — click Check Model Status or Run AI Assistant."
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

    status_btn.click(fn=inspect_model_status, inputs=[model_input], outputs=[status_banner])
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

    run_inputs = [
        workflow_selector,
        code_input,
        focus_input,
        empty_follow_up,
        model_input,
        temp_control,
        max_tokens_control,
    ]
    run_outputs = [result_box, progress_banner, history_box]

    run_btn.click(fn=execute_workflow, inputs=run_inputs, outputs=run_outputs)
    stop_btn.click(
        fn=on_stop_clicked,
        inputs=[result_box],
        outputs=[result_box, progress_banner],
        queue=False,
    )

    join_inputs = [
        workflow_selector,
        code_input,
        empty_constraint,
        join_input,
        model_input,
        temp_control,
        max_tokens_control,
    ]
    join_btn.click(fn=execute_workflow, inputs=join_inputs, outputs=run_outputs)

if __name__ == "__main__":
    demo.queue()
    demo.launch()