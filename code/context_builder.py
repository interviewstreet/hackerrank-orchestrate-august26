import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# Try loading sentence-transformers if installed; otherwise fallback to Latent Semantic Analysis (LSA Dense Embeddings)
try:
    from sentence_transformers import SentenceTransformer
    dense_model = SentenceTransformer('all-MiniLM-L6-v2')
    HAS_SENTENCE_TRANSFORMERS = True
except Exception:
    dense_model = None
    HAS_SENTENCE_TRANSFORMERS = False


class ContextBuilder:
    def __init__(self, data_loader, multimodal_processor, retrieval_mode='hybrid'):
        """
        retrieval_mode options:
          - 'hybrid': Fuses Sparse TF-IDF + Dense Semantic Embeddings + Metadata Weighting (Recommended)
          - 'tfidf': Baseline Sparse TF-IDF only
          - 'dense': Dense Semantic Vectors only
        """
        self.dl = data_loader
        self.mp = multimodal_processor
        self.retrieval_mode = retrieval_mode
        self.user_hist_map = {}
        self._build_history_indices()

    def _build_history_indices(self):
        """Indexes historical messages per receiving user for fast similarity lookup."""
        for msg_id, h in self.dl.message_history_dict.items():
            u_id = str(h['user_id'])
            if u_id not in self.user_hist_map:
                self.user_hist_map[u_id] = []
            self.user_hist_map[u_id].append(h)

    def get_full_text(self, msg):
        """Combines explicit message text with OCR text or audio transcript."""
        text = str(msg.get('message_text', '') or '')
        if text.lower() == 'nan':
            text = ''

        media_type = str(msg.get('media_type', '') or '').strip()
        media_id = str(msg.get('media_id', '') or '').strip()

        if media_type == 'image' and media_id and media_id.lower() != 'nan':
            img_path = self.dl.images_dict.get(media_id, {}).get('file_path', '')
            ocr_text = self.mp.extract_image_text(media_id, img_path)
            if ocr_text:
                text = (text + " " + ocr_text).strip()

        elif media_type == 'voice' and media_id and media_id.lower() != 'nan':
            vn_path = self.dl.voice_notes_dict.get(media_id, {}).get('file_path', '')
            audio_text = self.mp.transcribe_audio(media_id, vn_path)
            if audio_text:
                text = (text + " " + audio_text).strip()

        return text

    def compute_sparse_tfidf_sims(self, query_text, candidate_texts):
        """Computes Lexical Sparse TF-IDF Cosine Similarity."""
        corpus = [query_text] + candidate_texts
        try:
            vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=1500).fit(corpus)
            vectors = vectorizer.transform(corpus)
            sims = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
        except Exception:
            sims = np.zeros(len(candidate_texts))
        return sims

    def compute_dense_semantic_sims(self, query_text, candidate_texts):
        """Computes Dense Neural / Latent Semantic Cosine Similarity."""
        if HAS_SENTENCE_TRANSFORMERS and dense_model is not None:
            try:
                embeddings = dense_model.encode([query_text] + candidate_texts, show_progress_bar=False)
                sims = cosine_similarity(embeddings[0:1], embeddings[1:]).flatten()
                return sims
            except Exception:
                pass

        # Fallback to Latent Semantic Analysis (Dense Truncated SVD over subword n-grams)
        corpus = [query_text] + candidate_texts
        try:
            h_vec = HashingVectorizer(n_features=5000, analyzer='char_wb', ngram_range=(3, 5))
            sparse_mat = h_vec.transform(corpus)
            n_components = min(64, sparse_mat.shape[1] - 1, len(corpus) - 1)
            if n_components > 2:
                svd = TruncatedSVD(n_components=n_components, random_state=42)
                dense_mat = svd.fit_transform(sparse_mat)
                sims = cosine_similarity(dense_mat[0:1], dense_mat[1:]).flatten()
            else:
                sims = cosine_similarity(sparse_mat[0:1], sparse_mat[1:]).flatten()
        except Exception:
            sims = np.zeros(len(candidate_texts))
        return sims

    def find_evidence_message_ids(self, msg, full_text):
        """Finds matching historical message IDs using Hybrid Sparse + Dense Fusion & RRF."""
        msg_id = str(msg.get('message_id', ''))
        u_id = str(msg.get('user_id', ''))
        hist_list = self.user_hist_map.get(u_id, [])
        if not hist_list:
            return "none"

        sender_user = str(msg.get('sender_user_id', '') or '')
        if sender_user.lower() == 'nan': sender_user = ''

        group_id = str(msg.get('group_id', '') or '')
        if group_id.lower() == 'nan': group_id = ''

        biz_id = str(msg.get('business_id', '') or '')
        if biz_id.lower() == 'nan': biz_id = ''

        # Unfamiliar sender check for personal conversations
        if str(msg.get('conversation_type', '')) == 'personal' and not sender_user:
            return "none"

        # Candidate filtering by relation
        candidates = []
        for h in hist_list:
            score_bonus = 0.0
            h_sender = str(h.get('sender_user_id', '') or '')
            if h_sender.lower() == 'nan': h_sender = ''

            h_group = str(h.get('group_id', '') or '')
            if h_group.lower() == 'nan': h_group = ''

            h_biz = str(h.get('business_id', '') or '')
            if h_biz.lower() == 'nan': h_biz = ''

            if biz_id and h_biz == biz_id:
                score_bonus += 0.5
            if group_id and h_group == group_id:
                score_bonus += 0.3
                if sender_user and h_sender == sender_user:
                    score_bonus += 0.3
            elif sender_user and h_sender == sender_user:
                score_bonus += 0.5

            if score_bonus > 0:
                candidates.append((h, score_bonus))

        if not candidates or not full_text.strip():
            return "none"

        cand_texts = [str(h.get('message_text', '') or '') for h, _ in candidates]

        # Compute similarities based on retrieval_mode
        if self.retrieval_mode == 'tfidf':
            sparse_sims = self.compute_sparse_tfidf_sims(full_text, cand_texts)
            dense_sims = np.zeros(len(candidates))
        elif self.retrieval_mode == 'dense':
            sparse_sims = np.zeros(len(candidates))
            dense_sims = self.compute_dense_semantic_sims(full_text, cand_texts)
        else:  # 'hybrid'
            sparse_sims = self.compute_sparse_tfidf_sims(full_text, cand_texts)
            dense_sims = self.compute_dense_semantic_sims(full_text, cand_texts)

        scored_candidates = []
        for idx, (h, bonus) in enumerate(candidates):
            s_score = float(sparse_sims[idx]) if len(sparse_sims) > idx else 0.0
            d_score = float(dense_sims[idx]) if len(dense_sims) > idx else 0.0

            if self.retrieval_mode == 'tfidf':
                fused_sim = s_score
            elif self.retrieval_mode == 'dense':
                fused_sim = d_score
            else:
                # Reciprocal / Hybrid Weighted Fusion
                fused_sim = (0.45 * s_score) + (0.55 * d_score)

            final_sim = fused_sim + bonus
            scored_candidates.append((final_sim, h))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        selected_ids = []
        for sim_score, h in scored_candidates:
            if sim_score >= 0.45:
                selected_ids.append(str(h['message_id']))
                if len(selected_ids) >= 2:
                    break

        if not selected_ids:
            top_score, top_h = scored_candidates[0]
            if top_score >= 0.35:
                selected_ids.append(str(top_h['message_id']))

        return ";".join(selected_ids) if selected_ids else "none"

    def build_context(self, msg):
        """Constructs complete feature dictionary for an incoming message."""
        u_id = str(msg.get('user_id', ''))
        user_info = self.dl.users_dict.get(u_id, {})

        full_text = self.get_full_text(msg)
        evidence_ids = self.find_evidence_message_ids(msg, full_text)

        conv_type = str(msg.get('conversation_type', ''))
        group_id = str(msg.get('group_id', '') or '')
        if group_id.lower() == 'nan': group_id = ''

        group_info = self.dl.groups_dict.get(group_id, {})
        group_mem = self.dl.group_members_dict.get(f"{group_id}_{u_id}", {})

        biz_id = str(msg.get('business_id', '') or '')
        if biz_id.lower() == 'nan': biz_id = ''

        biz_info = self.dl.business_dict.get(biz_id, {})
        user_biz_info = self.dl.user_business_dict.get(f"{u_id}_{biz_id}", {})

        sender_user_id = str(msg.get('sender_user_id', '') or '')
        if sender_user_id.lower() == 'nan': sender_user_id = ''

        has_direct_mention = f"@{u_id}" in full_text

        return {
            'message_id': str(msg.get('message_id', '')),
            'user_id': u_id,
            'conversation_type': conv_type,
            'sender_user_id': sender_user_id,
            'group_id': group_id,
            'business_id': biz_id,
            'created_at': str(msg.get('created_at', '')),
            'raw_text': str(msg.get('message_text', '') or ''),
            'full_text': full_text,
            'media_type': str(msg.get('media_type', '') or ''),
            'media_id': str(msg.get('media_id', '') or ''),
            'forwarded_count': int(msg.get('forwarded_count', 0) or 0),
            'has_direct_mention': has_direct_mention,
            'user_info': user_info,
            'group_info': group_info,
            'group_member_info': group_mem,
            'business_info': biz_info,
            'user_business_info': user_biz_info,
            'evidence_message_ids': evidence_ids
        }
