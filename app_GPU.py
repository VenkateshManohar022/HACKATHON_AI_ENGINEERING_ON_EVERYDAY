import os
import threading
import time

import spaces
import gradio as gr
import torch
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from rag_memory import ChromaConversationRAG

load_dotenv()

# Models that are loaded once at startup. Remove entries you do not need to start faster.
# NOTE: meta-llama/* is gated: accept the license on Hugging Face and set HF_TOKEN in the Space secrets.
DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
MODEL_CHOICES = [
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]

CACHE_DIR = os.getenv("HF_HOME", "./hf_cache")
STOP_FOOTER = "\n\n---\n⏹️ *Generation stopped by user. You can edit or join in with a follow-up.*"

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
    "Refactor": """public String buildReport(List<Map<String, Object>> rows) {
    StringBuilder sb = new StringBuilder();
    for (Map<String, Object> r : rows) {
        if (r.get("status") != null && "ACTIVE".equals(r.get("status").toString())) {
            double amt = Double.parseDouble(r.get("amount").toString());
            String tier = amt > 1000 ? "HIGH" : "STD";
            sb.append(r.get("id")).append(":").append(tier).append(":").append(amt * 1.18).append("\\n");
        }
    }
    return sb.toString();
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


# ──────────────────────────────────────────────────────────────────────────────
# Model loading — ZeroGPU rules:
#   * Load every model ONCE at startup, at global scope, on CPU.
#   * `.to("cuda")` at global scope is fine on ZeroGPU: it only records the device.
#   * Never probe or touch CUDA in request handlers. Real GPU work happens only inside
#     the single @spaces.GPU function (gpu_stream) that Gradio calls directly.
# ──────────────────────────────────────────────────────────────────────────────
def _get_hf_token() -> str | None:
    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or "").strip()
    return token or None


# HF sets SPACES_ZERO_GPU on ZeroGPU Spaces. On a Space we do not probe CUDA at all.
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").strip().lower() in {"1", "true"}


def _get_device_and_dtype() -> tuple[str, torch.dtype]:
    if ON_ZEROGPU:
        return "cuda", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


DEVICE, DTYPE = _get_device_and_dtype()
MODELS: dict = {}   # model id -> (tokenizer, model)


def _preload_models() -> None:
    token = _get_hf_token()
    for name in MODEL_CHOICES:
        try:
            tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=CACHE_DIR, token=token)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                name,
                cache_dir=CACHE_DIR,
                token=token,
                dtype=DTYPE,
                low_cpu_mem_usage=True,
            )
            model.to(DEVICE)
            model.eval()
            MODELS[name] = (tokenizer, model)
            print(f"[startup] Loaded {name} (device={DEVICE})")
        except Exception as exc:  # gated model without token, download error, etc.
            print(f"[startup] Skipping {name}: {exc}")
    if not MODELS:
        raise RuntimeError("No model could be loaded. Check HF_TOKEN and the model IDs in MODEL_CHOICES.")


if os.getenv("SKIP_MODEL_PRELOAD") != "1":   # the flag exists only so tests can import this file
    _preload_models()

MODEL_IDS = list(MODELS) or list(MODEL_CHOICES)
START_MODEL = DEFAULT_MODEL if DEFAULT_MODEL in MODEL_IDS else MODEL_IDS[0]


class _StopOnEvent(StoppingCriteria):
    """Lets generation end early when the GPU generator is closed (Stop button)."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)


def inspect_model_status(model_name: str) -> str:
    """Show whether the model was preloaded and which device it uses."""
    target = (model_name or START_MODEL).strip()
    if target in MODELS:
        return f"🟢 **Preloaded** — `{target}` is ready (`{DEVICE}`, `{str(DTYPE).replace('torch.', '')}`)."
    return f"⚠️ `{target}` is not preloaded. Choose one of: {', '.join(MODEL_IDS)}."


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def format_history_markdown(limit: int = 8) -> str:
    """Render session RAG summary table and recent turns (clearable on demand)."""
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
        "### Session RAG Memory (Clear Anytime)\n\n"
        "| Metric | Value |\n"
        "| :--- | :--- |\n"
        f"| **Active Turns** | `{total_turns}` |\n"
        f"| **Text Size** | `{text_size}` (`{total_chars:,}` chars) |\n"
        f"| **Store Footprint** | `{disk_size}` |\n"
        f"| **Turns by Workflow** | {wf_breakdown} |\n"
    )

    turns = _RAG_STORE.list_recent_turns(limit=limit)
    if not turns:
        return (
            f"{summary_table}\n"
            "*No active RAG turns yet. Runs in this session are available for retrieval "
            "until you click **Clear RAG Memory**.*"
        )

    blocks: list[str] = [summary_table, "### Active Turn History"]
    for idx, turn in enumerate(turns, start=1):
        wf = turn.get("workflow", "Workflow")
        ts = turn.get("timestamp", "")
        doc = turn.get("document", "")
        blocks.append(f"#### Turn {idx} · `{wf}` ({ts})\n```text\n{doc}\n```")
    return "\n\n".join(blocks)


def refresh_rag_memory_handler():
    """Refresh the RAG summary table and active turn history."""
    return format_history_markdown(), "🔄 **Refreshed** session RAG view."


def clear_rag_memory_handler():
    """Clear stored RAG memory whenever the user clicks Clear."""
    deleted = _RAG_STORE.clear_memory()
    return (
        format_history_markdown(),
        f"🗑️ **Cleared RAG Memory** — removed `{deleted}` turn(s).",
    )


def switch_workflow(workflow_name: str):
    """Load sample input while keeping current session RAG turns unless cleared."""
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


# ──────────────────────────────────────────────────────────────────────────────
# Run pipeline: prepare (CPU) -> gpu_stream (GPU) -> finalize (CPU)
# Only plain strings/numbers cross into the GPU function; no tensors, models or streamers.
# ──────────────────────────────────────────────────────────────────────────────
def prepare_run(workflow_name, source_input, constraints_text, follow_up_text, model_name):
    """Validate input, run RAG retrieval and build prompts. CPU only."""
    _STOP_REQUESTED.clear()

    cleaned_input = (source_input or "").strip()
    target_model = (model_name or "").strip()
    follow_up = (follow_up_text or "").strip()
    is_join_in = bool(follow_up)
    constraint_note = "" if is_join_in else (constraints_text or "").strip()

    if target_model not in MODELS:
        return (
            None,
            f"⚠️ **Model not available.** Choose one of: {', '.join(MODEL_IDS)}",
            "⚠️ **Model not preloaded**",
        )
    if not cleaned_input and not follow_up:
        return (
            None,
            "⚠️ **Input Required:** Please paste code, a PR diff, or a SQL schema and question before running.",
            "⚠️ **Waiting for Input**",
        )

    system_instruction = build_system_prompt(workflow_name, constraint_note, is_join_in)
    user_payload, memory_label, match_count = build_rag_user_prompt(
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
    job = {
        "workflow": workflow_name,
        "model": target_model,
        "system": system_instruction,
        "user": user_payload,
        "label": memory_label,
    }
    return (
        job,
        f"⏳ **Running `{workflow_name}` on `{target_model}`...**\n\n{status_detail}Waiting for a GPU slot.",
        f"⏳ **Queued for GPU (`{target_model}`)...**",
    )


@spaces.GPU(duration=90)
def gpu_stream(job, temperature, max_new_tokens):
    """The ONLY GPU step. Gradio calls this directly; it yields text as it is generated."""
    if not job:
        return

    tokenizer, model = MODELS[job["model"]]
    prompt_str = _format_chat_prompt(tokenizer, job["system"], job["user"])
    inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)   # tensors created inside the GPU call

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60)
    stop_event = threading.Event()
    temp_val = float(temperature)
    gen_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": temp_val > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "stopping_criteria": StoppingCriteriaList([_StopOnEvent(stop_event)]),
    }
    if temp_val > 0.0:
        gen_kwargs["temperature"] = temp_val

    worker = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    worker.start()

    start_time = time.perf_counter()
    text = ""
    try:
        for piece in streamer:
            text += piece
            elapsed = time.perf_counter() - start_time
            yield (
                text or "⏳ **Generating tokens...**",
                f"⏳ **Streaming `{job['model']}`...** ({elapsed:.1f}s elapsed)",
                {"text": text, "elapsed": elapsed},
            )
        worker.join()
        elapsed = time.perf_counter() - start_time
        yield (
            text or "⏳ **Generating tokens...**",
            f"⏳ **Finishing `{job['model']}`...** ({elapsed:.1f}s elapsed)",
            {"text": text, "elapsed": elapsed},
        )
    except Exception as exc:
        yield (
            (text + "\n\n" if text else "") + f"❌ **Error During Execution:** `{exc}`",
            "❌ **Failed**",
            None,
        )
    finally:
        stop_event.set()   # also ends generation early if the Stop button closed this generator


def finalize_run(job, answer):
    """Save the turn to ChromaDB and add the completion footer. CPU only."""
    if not job or not answer or _STOP_REQUESTED.is_set():
        return gr.update(), gr.update(), format_history_markdown()

    body_text = (
        (answer.get("text") or "").strip()
        or "⚠️ The model returned an empty response. Try adjusting the prompt or temperature."
    )
    if (answer.get("text") or "").strip():
        _RAG_STORE.add_interaction(
            workflow_name=job["workflow"],
            user_prompt=job["label"],
            assistant_response=body_text,
            model_name=job["model"],
        )

    elapsed = answer.get("elapsed", 0.0)
    completion_footer = (
        f"\n\n---\n✅ **Response Complete** — Elapsed: `{elapsed:.2f}s` | "
        f"Active RAG turns: `{_RAG_STORE.count()}` (see **RAG Memory & Turn Info** tab)."
    )
    metrics_summary = f"✅ **DONE** | Model: `{job['model']}` | Time: `{elapsed:.2f}s`"
    return body_text + completion_footer, metrics_summary, format_history_markdown()


with gr.Blocks(title="AI in Everyday Engineering — ZeroGPU SLM + RAG") as demo:
    empty_follow_up = gr.State(value="")
    empty_constraint = gr.State(value="")
    job_state = gr.State(None)
    answer_state = gr.State(None)

    gr.Markdown("## AI in Everyday Engineering — Gradio + ChromaDB RAG")
    gr.Markdown(
        "Select a workflow below to test **Legacy Java comprehension**, **JUnit 5 test generation**, "
        "**Java refactoring**, **PR code review**, **SQL query generation**, or **explaining code in other languages** "
        "with clearable session RAG memory."
    )

    with gr.Row():
        model_input = gr.Dropdown(
            choices=MODEL_IDS,
            value=START_MODEL,
            allow_custom_value=False,   # only preloaded models can run on ZeroGPU
            label="Hugging Face Model ID",
            scale=2,
        )
        temp_control = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature", scale=1)
        max_tokens_control = gr.Slider(128, 1024, value=384, step=64, label="Max New Tokens", scale=1)
        status_btn = gr.Button("Check Model Status", scale=1)

    status_banner = gr.Markdown(value=inspect_model_status(START_MODEL))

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
                value="Active session RAG memory — click **Clear RAG Memory** anytime to reset turns."
            )
            with gr.Row():
                refresh_rag_btn = gr.Button("Refresh RAG View", variant="secondary")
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

    def wire_run(button, inputs):
        """prepare (CPU) -> gpu_stream (GPU) -> finalize (CPU). Returns the GPU event so Stop can cancel it."""
        prep = button.click(
            fn=prepare_run,
            inputs=inputs,
            outputs=[job_state, result_box, progress_banner],
        )
        gen = prep.then(
            fn=gpu_stream,
            inputs=[job_state, temp_control, max_tokens_control],
            outputs=[result_box, progress_banner, answer_state],
        )
        gen.then(
            fn=finalize_run,
            inputs=[job_state, answer_state],
            outputs=[result_box, progress_banner, history_box],
        )
        return gen

    run_gen = wire_run(
        run_btn,
        [workflow_selector, code_input, focus_input, empty_follow_up, model_input],
    )
    join_gen = wire_run(
        join_btn,
        [workflow_selector, code_input, empty_constraint, join_input, model_input],
    )

    stop_btn.click(
        fn=on_stop_clicked,
        inputs=[result_box],
        outputs=[result_box, progress_banner],
        cancels=[run_gen, join_gen],
        queue=False,
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch()