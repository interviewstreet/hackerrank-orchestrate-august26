import streamlit as st
import pandas as pd
import os
import json

st.set_page_config(
    page_title="WhatsApp Message Notification Router",
    page_icon="📱",
    layout="wide"
)

st.title("📱 WhatsApp Message Notification Router")
st.subheader("HackerRank Orchestrate — Personalised Multimodal Routing Dashboard")

output_path = os.path.join("dataset", "output.csv")
messages_path = os.path.join("dataset", "messages.csv")
cache_path = os.path.join("code", "multimodal_cache.json")

multimodal_cache = {"images": {}, "audio": {}}
if os.path.exists(cache_path):
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            multimodal_cache = json.load(f)
    except Exception:
        pass

if not os.path.exists(output_path):
    st.error("Predictions file `dataset/output.csv` not found! Please run `python code/main.py` first.")
else:
    output_df = pd.read_csv(output_path)
    messages_df = pd.read_csv(messages_path)

    merged_df = pd.merge(output_df, messages_df, on="message_id", how="left")
    
    # Fill NaN / None values cleanly
    merged_df = merged_df.fillna({
        'message_text': '',
        'media_type': 'text',
        'media_id': 'none',
        'group_id': 'none',
        'business_id': 'none',
        'sender_user_id': 'none',
        'evidence_message_ids': 'none'
    })

    # Construct Smart Display Content Column
    def get_display_content(row):
        raw = str(row['message_text']).strip()
        m_type = str(row['media_type']).strip().lower()
        m_id = str(row['media_id']).strip()

        if m_type == 'voice' and m_id in multimodal_cache['audio']:
            transcription = multimodal_cache['audio'][m_id]
            prefix = f"🎤 [Voice Note {m_id}]"
            return f"{prefix}: {transcription}" if raw == '' or raw.lower() == 'nan' else f"{raw} ({prefix}: {transcription})"
        elif m_type == 'image' and m_id in multimodal_cache['images']:
            ocr_txt = multimodal_cache['images'][m_id]
            prefix = f"🖼️ [Image {m_id}]"
            return f"{prefix}: {ocr_txt}" if raw == '' or raw.lower() == 'nan' else f"{raw} ({prefix}: {ocr_txt})"
        elif raw == '' or raw.lower() == 'nan':
            return f"[{m_type.upper()} {m_id}] (No text content)"
        return raw

    merged_df['full_content'] = merged_df.apply(get_display_content, axis=1)

    # Metrics Summary Bar
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Messages", len(merged_df))
    col2.metric("🔔 Notify", len(merged_df[merged_df['action'] == 'notify']))
    col3.metric("📥 Digest", len(merged_df[merged_df['action'] == 'digest']))
    col4.metric("🔇 Mute", len(merged_df[merged_df['action'] == 'mute']))

    st.markdown("---")

    # Sidebar Filters
    st.sidebar.header("Filter Predictions")
    actions_available = list(merged_df['action'].unique())
    types_available = list(merged_df['message_type'].unique())

    selected_action = st.sidebar.multiselect(
        "Action",
        options=actions_available,
        default=actions_available
    )
    
    selected_type = st.sidebar.multiselect(
        "Message Type",
        options=types_available,
        default=types_available
    )

    filtered_df = merged_df[
        (merged_df['action'].isin(selected_action)) &
        (merged_df['message_type'].isin(selected_type))
    ]

    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Prediction Table & Details", "📈 Distribution Analytics", "🖼️ Multimodal Evidence Viewer"])

    with tab1:
        st.subheader("Routing Decisions")
        if filtered_df.empty:
            st.warning("No messages match the current filter selection. Please adjust your filters on the sidebar.")
        else:
            df_display = filtered_df[['message_id', 'user_id', 'action', 'message_type', 'confidence', 'reason', 'media_type', 'media_id', 'full_content', 'evidence_message_ids']]
            try:
                st.dataframe(
                    df_display,
                    column_config={
                        "message_id": "ID",
                        "user_id": "User",
                        "action": st.column_config.SelectboxColumn("Action", options=["notify", "digest", "mute"]),
                        "message_type": "Category",
                        "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                        "reason": "Explanation",
                        "media_type": "Media",
                        "media_id": "Media ID",
                        "full_content": "Message / Transcribed Content",
                        "evidence_message_ids": "Evidence IDs"
                    },
                    width="stretch",
                    hide_index=True
                )
            except Exception:
                st.dataframe(
                    df_display,
                    column_config={
                        "message_id": "ID",
                        "user_id": "User",
                        "action": st.column_config.SelectboxColumn("Action", options=["notify", "digest", "mute"]),
                        "message_type": "Category",
                        "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                        "reason": "Explanation",
                        "media_type": "Media",
                        "media_id": "Media ID",
                        "full_content": "Message / Transcribed Content",
                        "evidence_message_ids": "Evidence IDs"
                    },
                    use_container_width=True,
                    hide_index=True
                )

    with tab2:
        if filtered_df.empty:
            st.warning("No messages match the current filter selection to display analytics.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### Action Breakdown")
                st.bar_chart(filtered_df['action'].value_counts())
            with c2:
                st.markdown("### Message Type Breakdown")
                st.bar_chart(filtered_df['message_type'].value_counts())

            st.markdown("### Confidence Distribution")
            st.area_chart(filtered_df['confidence'])

    with tab3:
        st.subheader("Inspect Specific Multimodal Message")
        if filtered_df.empty:
            st.warning("No messages available for inspection. Please adjust your sidebar filters.")
        else:
            msg_options = list(filtered_df['message_id'].unique())
            msg_id_select = st.selectbox("Select Message ID to Inspect:", msg_options)
            
            if msg_id_select:
                matches = filtered_df[filtered_df['message_id'] == msg_id_select]
                if not matches.empty:
                    selected_row = matches.iloc[0]

                    m_type = str(selected_row.get('media_type', 'none'))
                    m_id = str(selected_row.get('media_id', 'none'))

                    st.json({
                        "Message ID": str(selected_row.get('message_id', '')),
                        "User ID": str(selected_row.get('user_id', '')),
                        "Conversation Type": str(selected_row.get('conversation_type', '')),
                        "Action": str(selected_row.get('action', '')),
                        "Message Type": str(selected_row.get('message_type', '')),
                        "Confidence": float(selected_row.get('confidence', 0.0)),
                        "Reason": str(selected_row.get('reason', '')),
                        "Evidence IDs": str(selected_row.get('evidence_message_ids', '')),
                        "Media Type": m_type,
                        "Media ID": m_id,
                        "Raw Message Text": str(selected_row.get('message_text', '')),
                        "Transcribed / Full Content": str(selected_row.get('full_content', ''))
                    })

st.markdown("---")
st.caption("Message Notification Router • HackerRank Orchestrate 2026")
