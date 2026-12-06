import streamlit as st

from graph import (
    create_new_thread,
    get_portfolio,
    get_trade_history,
    get_threads,
    load_thread_messages,
    invoke_marketmind,
    resume_marketmind,
)


st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide",
)


# =========================================================
# Session state
# =========================================================

if "thread_id" not in st.session_state:
    st.session_state.thread_id = create_new_thread()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_trade" not in st.session_state:
    st.session_state.pending_trade = None


# =========================================================
# Sidebar
# =========================================================

with st.sidebar:
    st.title("📈 MarketMind AI")
    st.caption("Financial Multi-Agent Orchestration")

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.thread_id = create_new_thread()
        st.session_state.messages = []
        st.session_state.pending_trade = None
        st.rerun()

    st.markdown(f"**Thread ID:** `{st.session_state.thread_id}`")

    st.divider()
    st.subheader("💼 Portfolio")

    portfolio = get_portfolio()
    if portfolio:
        for item in portfolio:
            st.write(
                f"**{item['symbol']}** — {item['quantity']} shares  "
                f"@ ₹{float(item['average_price']):,.2f}"
            )
    else:
        st.info("Portfolio is empty.")

    if st.button("🔄 Refresh Portfolio", use_container_width=True):
        st.rerun()

    st.divider()
    st.subheader("🕘 Chats")
    threads = get_threads()
    for thread in threads[:15]:
        if st.button(
            thread["thread_id"],
            key=f"thread_{thread['thread_id']}",
            use_container_width=True,
        ):
            st.session_state.thread_id = thread["thread_id"]
            st.session_state.messages = load_thread_messages(thread["thread_id"])
            st.session_state.pending_trade = None
            st.rerun()


# =========================================================
# Main UI
# =========================================================

st.title("📈 MarketMind AI")
st.caption(
    "Indian Stock Market • RAG-ready Multi-Agent Research • Virtual Portfolio"
)
st.caption(f"Current chat: `{st.session_state.thread_id}`")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =========================================================
# Human approval
# =========================================================

if st.session_state.pending_trade:
    pending = st.session_state.pending_trade
    st.warning("⚠️ Human approval required before the virtual trade.")
    st.markdown(pending.get("trade_preview", ""))

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approve Trade", use_container_width=True):
            with st.spinner("Updating virtual portfolio..."):
                result = resume_marketmind(
                    st.session_state.thread_id,
                    True,
                    "",
                )
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
            })
            st.session_state.pending_trade = None
            st.rerun()

    with col2:
        if st.button("❌ Reject Trade", use_container_width=True):
            result = resume_marketmind(
                st.session_state.thread_id,
                False,
                "Trade rejected by user.",
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
            })
            st.session_state.pending_trade = None
            st.rerun()


# =========================================================
# Chat
# =========================================================

query = st.chat_input(
    "Ask about a stock, compare companies, analyze risk, or BUY/SELL..."
)

if query:
    st.session_state.messages.append({
        "role": "user",
        "content": query,
    })

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("MarketMind is analyzing..."):
            try:
                result = invoke_marketmind(
                    query,
                    st.session_state.thread_id,
                )
                answer = result["answer"]
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                })

                if result.get("requires_approval"):
                    st.session_state.pending_trade = result
                    st.rerun()

            except Exception as exc:
                error = f"MarketMind error: {exc}"
                st.error(error)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error,
                })


# =========================================================
# Trade history
# =========================================================

with st.expander("📊 Trade History"):
    history = get_trade_history()
    if history:
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.info("No virtual trades yet.")