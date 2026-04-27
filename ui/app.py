"""
AgentForge Streamlit UI.
Real-time agent activity feed, document upload, human-in-loop approval.
Deploy on Streamlit Cloud for free.
"""

import asyncio
import time
import json
import os
from pathlib import Path
from typing import Optional

import streamlit as st
import requests
from dotenv import load_dotenv

load_dotenv()

# ---- config ----

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
POLL_INTERVAL = 2  # seconds between status polls

# ---- page setup ----

st.set_page_config(
    page_title="AgentForge",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- styling ----

st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }
    
    /* Agent log cards */
    .agent-log {
        background: #1a1d27;
        border-left: 3px solid #4f8ef7;
        padding: 8px 12px;
        margin: 4px 0;
        border-radius: 0 6px 6px 0;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85em;
    }
    .agent-log.planner { border-color: #a78bfa; }
    .agent-log.researcher { border-color: #34d399; }
    .agent-log.coder { border-color: #fb923c; }
    .agent-log.critic { border-color: #f87171; }
    .agent-log.executor { border-color: #60a5fa; }
    .agent-log.orchestrator { border-color: #fbbf24; }
    
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75em;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .status-running { background: #1d4ed8; color: white; }
    .status-done { background: #065f46; color: #6ee7b7; }
    .status-failed { background: #7f1d1d; color: #fca5a5; }
    .status-pending { background: #374151; color: #9ca3af; }
    .status-awaiting_approval { background: #78350f; color: #fcd34d; }
    
    /* Cards */
    .result-card {
        background: #1a1d27;
        border: 1px solid #2d3147;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #13151f; }
    
    /* Title */
    h1 { font-size: 2rem !important; font-weight: 800 !important; }
</style>
""", unsafe_allow_html=True)


# ---- helpers ----

def api_get(path: str) -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Is the backend running? (`make run` or `uvicorn api.main:app`)")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, data: dict = None, files=None) -> Optional[dict]:
    try:
        kwargs = {"timeout": 30}
        if files:
            r = requests.post(f"{API_BASE}{path}", files=files, **kwargs)
        else:
            r = requests.post(f"{API_BASE}{path}", json=data, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_delete(path: str) -> Optional[dict]:
    try:
        r = requests.delete(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def status_badge(status: str) -> str:
    return f'<span class="status-badge status-{status}">{status.replace("_", " ")}</span>'


def agent_color(sender: str) -> str:
    colors = {
        "planner": "🟣",
        "researcher": "🟢",
        "coder": "🟠",
        "critic": "🔴",
        "executor": "🔵",
        "orchestrator": "🟡",
    }
    return colors.get(sender.lower(), "⚪")


def render_messages(messages: list) -> None:
    for msg in messages:
        sender = msg.get("sender", "unknown")
        content = msg.get("content", "")
        msg_type = msg.get("type", "")

        if msg_type in ("status", "log"):
            emoji = agent_color(sender)
            if isinstance(content, dict):
                content = content.get("summary", json.dumps(content, indent=2))
            st.markdown(
                f'<div class="agent-log {sender}">{emoji} <b>[{sender}]</b> {content}</div>',
                unsafe_allow_html=True,
            )


# ---- sidebar ----

with st.sidebar:
    st.markdown("## ⚡ AgentForge")
    st.markdown("*Autonomous multi-agent AI*")
    st.divider()

    # health check
    health = api_get("/health")
    if health:
        st.success("✅ Backend connected")
        indexed = health.get("indexed_docs", 0)
        st.caption(f"📚 {indexed} chunks indexed")
    else:
        st.error("❌ Backend offline")

    st.divider()

    # document management
    st.markdown("### 📁 Knowledge Base")

    uploaded_file = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md"],
        help="Add documents for the Researcher agent to query",
    )

    if uploaded_file:
        if st.button("📤 Index Document", use_container_width=True):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                result = api_post(
                    "/documents/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                )
                if result:
                    st.success(f"✅ {result.get('message', 'Indexed!')}")
                    st.rerun()

    # show indexed sources
    docs = api_get("/documents")
    if docs and docs.get("sources"):
        st.markdown(f"**Indexed sources** ({docs['total_chunks']} chunks):")
        for source in docs["sources"]:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.caption(f"📄 {source}")
            with col2:
                if st.button("🗑", key=f"del_{source}", help=f"Remove {source}"):
                    api_delete(f"/documents/{source}")
                    st.rerun()

        if st.button("🗑 Clear All", use_container_width=True):
            api_delete("/documents")
            st.rerun()
    else:
        st.caption("No documents indexed yet. Upload some above.")

    st.divider()

    # settings
    st.markdown("### ⚙️ Settings")
    human_in_loop = st.toggle("Human approval required", value=True)
    st.caption("When on, you'll review output before it's finalized.")


# ---- main content ----

st.markdown("# ⚡ AgentForge")
st.markdown("**Autonomous multi-agent AI orchestration** — 100% free, no paid APIs")

tab_run, tab_history = st.tabs(["🚀 Run Task", "📋 Task History"])


# ---- Tab 1: Run Task ----

with tab_run:
    st.markdown("### What do you want the agents to figure out?")

    # example queries
    examples = [
        "Research the latest trends in renewable energy and write a summary report",
        "Analyze the pros and cons of microservices vs monolithic architecture",
        "Write a Python script to calculate compound interest and explain the math",
        "Compare transformer and RNN architectures for NLP tasks",
    ]

    example_choice = st.selectbox("Or try an example:", ["(type your own)"] + examples)

    query_default = "" if example_choice == "(type your own)" else example_choice
    query = st.text_area(
        "Your query:",
        value=query_default,
        height=100,
        placeholder="e.g., Research the latest trends in renewable energy and write a summary...",
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        run_button = st.button("⚡ Run Agents", use_container_width=True, type="primary", disabled=not query.strip())
    with col2:
        st.caption(f"Provider: {os.getenv('LLM_PROVIDER', 'groq').upper()}")

    if run_button and query.strip():
        payload = {"query": query.strip(), "human_in_loop": human_in_loop}
        result = api_post("/tasks", data=payload)

        if result:
            task_id = result["task_id"]
            st.session_state["active_task_id"] = task_id
            st.success(f"Task submitted! ID: `{task_id}`")
            st.rerun()

    # ---- active task monitoring ----
    if "active_task_id" in st.session_state:
        task_id = st.session_state["active_task_id"]
        st.divider()
        st.markdown(f"### Task: `{task_id}`")

        task = api_get(f"/tasks/{task_id}")

        if task:
            # status
            status = task.get("status", "unknown")
            st.markdown(f"**Status:** {status_badge(status)}", unsafe_allow_html=True)

            # progress visual
            status_steps = {
                "pending": 0, "running": 40, "awaiting_approval": 70, "done": 100, "failed": 100,
            }
            st.progress(status_steps.get(status, 0) / 100)

            # subtasks
            if task.get("subtasks"):
                with st.expander("📋 Planned Subtasks", expanded=True):
                    for st_item in task["subtasks"]:
                        if isinstance(st_item, dict):
                            priority_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                                st_item.get("priority", "medium"), "⚪"
                            )
                            st.markdown(
                                f"{priority_icon} **{st_item.get('agent', '?').title()}**: "
                                f"{st_item.get('description', st_item)}"
                            )
                        else:
                            st.markdown(f"• {st_item}")

            # agent messages
            messages_data = api_get(f"/tasks/{task_id}/messages")
            if messages_data and messages_data.get("messages"):
                with st.expander("🔄 Agent Activity", expanded=status == "running"):
                    render_messages(messages_data["messages"])

            # ---- human approval gate ----
            if status == "awaiting_approval":
                st.warning("⏳ Waiting for your approval before generating final output.")

                ctx = task.get("results", {})
                critic_feedback = task.get("critic_feedback", "")

                if critic_feedback:
                    with st.expander("🔍 Critic's Evaluation"):
                        st.markdown(critic_feedback)

                col_approve, col_reject = st.columns(2)
                with col_approve:
                    if st.button("✅ Approve & Finalize", use_container_width=True, type="primary"):
                        api_post(f"/tasks/{task_id}/approve", data={"approved": True})
                        st.rerun()
                with col_reject:
                    if st.button("❌ Reject", use_container_width=True):
                        api_post(f"/tasks/{task_id}/approve", data={"approved": False})
                        st.session_state.pop("active_task_id", None)
                        st.rerun()

            # ---- final output ----
            elif status == "done" and task.get("final_output"):
                st.success("✅ Task complete!")

                with st.expander("📝 Final Output", expanded=True):
                    st.markdown(task["final_output"])

                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            "⬇️ Download as Markdown",
                            data=task["final_output"],
                            file_name=f"agentforge_{task_id}.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )

                if task.get("results", {}).get("researcher"):
                    with st.expander("🔬 Research Details"):
                        st.markdown(task["results"]["researcher"])

                if task.get("results", {}).get("coder"):
                    with st.expander("💻 Code Output"):
                        st.markdown(task["results"]["coder"])

                if task.get("critic_feedback"):
                    with st.expander("🔍 Critic's Notes"):
                        st.markdown(task["critic_feedback"])

                if st.button("🆕 Start New Task"):
                    st.session_state.pop("active_task_id", None)
                    st.rerun()

            elif status == "failed":
                st.error("❌ Task failed. Check the agent activity log above for details.")
                if st.button("🔄 Clear & Retry"):
                    api_delete(f"/tasks/{task_id}")
                    st.session_state.pop("active_task_id", None)
                    st.rerun()

            # auto-refresh while running
            if status in ("running", "pending", "awaiting_approval"):
                time.sleep(POLL_INTERVAL)
                st.rerun()


# ---- Tab 2: History ----

with tab_history:
    st.markdown("### Task History")

    if st.button("🔄 Refresh"):
        st.rerun()

    all_tasks = api_get("/tasks")
    if all_tasks and all_tasks.get("tasks"):
        tasks = sorted(all_tasks["tasks"], key=lambda t: t.get("created_at", ""), reverse=True)

        for task in tasks:
            tid = task["task_id"]
            status = task.get("status", "?")
            query_preview = task.get("original_query", "")[:80]

            status_icon = {"done": "✅", "failed": "❌", "running": "⏳", "pending": "⏸"}.get(status, "❓")

            with st.expander(f"{status_icon} `{tid}` — {query_preview}..."):
                st.markdown(f"**Status:** {status_badge(status)}", unsafe_allow_html=True)
                st.caption(f"Query: {task.get('original_query', '')}")

                col1, col2, col3 = st.columns(3)
                with col1:
                    if st.button("📋 Load", key=f"load_{tid}"):
                        st.session_state["active_task_id"] = tid
                        st.rerun()
                with col2:
                    if task.get("final_output"):
                        st.download_button(
                            "⬇️ Download",
                            data=task["final_output"],
                            file_name=f"agentforge_{tid}.md",
                            mime="text/markdown",
                            key=f"dl_{tid}",
                        )
                with col3:
                    if st.button("🗑 Delete", key=f"del_task_{tid}"):
                        api_delete(f"/tasks/{tid}")
                        st.rerun()
    else:
        st.info("No tasks yet. Run your first task above!")

# ---- footer ----
st.divider()
st.markdown(
    "<center><small>AgentForge • 100% Free • "
    "<a href='https://github.com/yourusername/agentforge' style='color:#4f8ef7'>GitHub</a> • "
    "<a href='http://localhost:8000/docs' style='color:#4f8ef7'>API Docs</a></small></center>",
    unsafe_allow_html=True,
)
