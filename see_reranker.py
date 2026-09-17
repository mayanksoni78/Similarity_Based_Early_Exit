import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from utils.text_utils import split_doc_metadata, prefilter_candidates

class SEEReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-12-v2"):
        print(f"Loading model {model_name}...")
        
        # Optimize PyTorch CPU thread allocation & disable autograd overhead
        torch.set_grad_enabled(False)
        if not torch.cuda.is_available():
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(min(8, max(2, cpu_count)))
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Fast warmup to eliminate cold-start execution latency on first query
        self._warmup()
        print(f"Model loaded and warmed up on {self.device}")

    def _warmup(self):
        """Warm up PyTorch engine & tokenizer graphs to ensure instant first-query response."""
        try:
            dummy_query = "warmup search query"
            dummy_doc = "warmup passage text for neural reranker initialization."
            with torch.inference_mode():
                inputs = self.tokenizer([[dummy_query, dummy_doc]], return_tensors="pt", max_length=64, truncation=True).to(self.device)
                outputs = self.model(**inputs, output_hidden_states=False)
                _ = outputs.logits
        except Exception:
            pass

    def _compute_maxsim(self, hidden_states, input_ids, attention_mask=None):
        """
        Computes calibrated Average Token MaxSim between Query and Document.
        Optimized with batch-vectorized L2 normalization and fast tensor similarity.
        """
        batch_size, seq_len, dim = hidden_states.shape
        raw_sims = []
        
        # Batch-vectorized L2 Normalization across hidden representation dimension
        norm_hidden = torch.nn.functional.normalize(hidden_states, p=2, dim=-1)
        
        for i in range(batch_size):
            if attention_mask is not None:
                valid_len = int(attention_mask[i].sum().item())
            else:
                valid_len = seq_len
                
            row_ids = input_ids[i, :valid_len]
            sep_positions = (row_ids == 102).nonzero(as_tuple=False)
            if len(sep_positions) > 0:
                sep_idx = int(sep_positions[0].item())
            else:
                sep_idx = valid_len // 2
                
            q_emb = norm_hidden[i, 1:sep_idx, :]
            d_emb = norm_hidden[i, sep_idx+1:valid_len, :]
            
            if q_emb.shape[0] == 0 or d_emb.shape[0] == 0:
                raw_sims.append(0.0)
                continue
                
            # Pairwise Cosine Similarity: [q_len, d_len]
            sim_matrix = torch.matmul(q_emb, d_emb.T)
            max_sims, _ = torch.max(sim_matrix, dim=-1)
            
            raw_avg_sim = torch.mean(max_sims).item()
            raw_sims.append(raw_avg_sim)

        # Dynamic per-query min-max score normalization to ensure robust thresholding across all query types
        min_s = min(raw_sims) if raw_sims else 0.0
        max_s = max(raw_sims) if raw_sims else 1.0
        range_s = max_s - min_s
        
        sims = []
        for s in raw_sims:
            if range_s > 0.05:
                norm_s = (s - min_s) / range_s
            else:
                norm_s = max(0.0, min(1.0, (s - 0.15) / 0.35))
            sims.append(norm_s)
            
        return sims

    def rank_standard(self, query, documents, batch_size=32):
        """Standard full 12-layer Cross-Encoder Ranking with batching and BM25 candidate pre-filtering."""
        start_time = time.time()
        scores = []
        
        if not documents:
            return [], 0.0
            
        # Fast BM25 candidate pre-filtering for large (30MB+) document collections (> 50 passages)
        candidate_docs = prefilter_candidates(query, documents, max_candidates=50)
            
        with torch.inference_mode():
            for i in range(0, len(candidate_docs), batch_size):
                batch_docs = candidate_docs[i:i+batch_size]
                # Extract clean body text without metadata header to prevent tokenizer bias
                clean_bodies = [split_doc_metadata(doc)[2][:400] for doc in batch_docs]
                pairs = [[query, body] for body in clean_bodies]
                inputs = self.tokenizer(
                    pairs, padding=True, truncation=True, max_length=128, return_tensors="pt"
                ).to(self.device)
                
                outputs = self.model(**inputs)
                logits = outputs.logits.squeeze(-1)
                if logits.ndim == 0:
                    batch_scores = [logits.item()]
                else:
                    batch_scores = logits.tolist()
                    if isinstance(batch_scores, float):
                        batch_scores = [batch_scores]
                scores.extend(batch_scores)
                
        results = sorted(zip(candidate_docs, scores), key=lambda x: x[1], reverse=True)
        end_time = time.time()
        return results, max(end_time - start_time, 0.0001)

    def rank_with_cascading_see(self, query, documents, exit_layers_thresholds, batch_size=32):
        """
        Ultra-Low Latency Cascading Early Exit Pipeline:
        1. BM25 Lexical Pre-filtering (for 30MB+ PDFs with 1000+ passages).
        2. Gate T0 Token Embedding Filter (Layer 0).
        3. Fast PyTorch Tensor Slicing ONLY on surviving candidate document tensors.
        4. Gate T6 Contextual Filter (Layer 6).
        """
        start_time = time.time()
        logs = []
        
        if not documents:
            return [], 0.0, [], 1.0

        # Fast BM25 candidate pre-filtering for large (30MB+) document collections (> 50 passages)
        candidate_docs = prefilter_candidates(query, documents, max_candidates=50)

        t0_threshold = exit_layers_thresholds.get(0, 0.15)
        t6_threshold = exit_layers_thresholds.get(6, 0.20)
        need_t0 = 0 in exit_layers_thresholds
        need_t6 = 6 in exit_layers_thresholds

        total_possible_layers = len(candidate_docs) * 13
        total_layers_processed = 0

        final_results = []

        with torch.inference_mode():
            for i in range(0, len(candidate_docs), batch_size):
                batch_indices = list(range(i, min(i + batch_size, len(candidate_docs))))
                batch_docs = [candidate_docs[idx] for idx in batch_indices]
                clean_bodies = [split_doc_metadata(doc)[2][:400] for doc in batch_docs]
                batch_pairs = [[query, body] for body in clean_bodies]
                
                # Fast single batch tokenization (max_length=128 for 4x faster self-attention)
                inputs = self.tokenizer(
                    batch_pairs, padding=True, truncation=True, max_length=128, return_tensors="pt"
                ).to(self.device)
                
                # Step 1: Compute Layer 0 (Embedding level) for all batch candidates
                token_type_ids = inputs.get("token_type_ids", None)
                emb_hidden = self.model.bert.embeddings(inputs["input_ids"], token_type_ids=token_type_ids)
                total_layers_processed += len(batch_docs)
                
                # Step 2: Gate T0 Evaluation (Embedding Level)
                if need_t0:
                    sims_t0 = self._compute_maxsim(emb_hidden, inputs["input_ids"], inputs["attention_mask"])
                    t0_survivor_local_indices = []
                    for local_idx, sim in enumerate(sims_t0):
                        global_idx = batch_indices[local_idx]
                        source, page, _ = split_doc_metadata(candidate_docs[global_idx])
                        doc_label = f"{source} {page}" if source else candidate_docs[global_idx][:35]
                        if sim >= t0_threshold:
                            t0_survivor_local_indices.append(local_idx)
                        else:
                            logs.append(f"Dropped at T0: '{doc_label}' (MaxSim: {sim:.2f} < {t0_threshold:.2f})")
                else:
                    t0_survivor_local_indices = list(range(len(batch_docs)))

                if not t0_survivor_local_indices:
                    continue

                # Step 3: Zero-copy tensor slicing for T0 surviving candidates ONLY
                surv_indices_tensor = torch.tensor(t0_survivor_local_indices, dtype=torch.long, device=self.device)
                surv_inputs = {k: torch.index_select(v, 0, surv_indices_tensor) for k, v in inputs.items()}

                # Step 4: Run 12-layer Transformer ONLY on surviving document tensors!
                outputs = self.model(**surv_inputs, output_hidden_states=need_t6)
                total_layers_processed += len(t0_survivor_local_indices) * 12
                
                logits = outputs.logits.squeeze(-1)
                if logits.ndim == 0:
                    batch_scores = [logits.item()]
                else:
                    batch_scores = logits.tolist()
                    if isinstance(batch_scores, float):
                        batch_scores = [batch_scores]

                # Step 5: Gate T6 Evaluation (Layer 6 Contextual Level)
                if need_t6:
                    layer6_hidden = outputs.hidden_states[6]
                    surv_input_ids = surv_inputs["input_ids"]
                    surv_att_mask = surv_inputs["attention_mask"]
                    sims_t6 = self._compute_maxsim(layer6_hidden, surv_input_ids, surv_att_mask)
                    
                    for idx_in_surv, local_idx in enumerate(t0_survivor_local_indices):
                        global_idx = batch_indices[local_idx]
                        sim = sims_t6[idx_in_surv]
                        score = batch_scores[idx_in_surv]
                        source, page, _ = split_doc_metadata(candidate_docs[global_idx])
                        doc_label = f"{source} {page}" if source else candidate_docs[global_idx][:35]
                        if sim >= t6_threshold:
                            final_results.append((candidate_docs[global_idx], score))
                        else:
                            logs.append(f"Dropped at T6: '{doc_label}' (MaxSim: {sim:.2f} < {t6_threshold:.2f})")
                else:
                    for idx_in_surv, local_idx in enumerate(t0_survivor_local_indices):
                        global_idx = batch_indices[local_idx]
                        score = batch_scores[idx_in_surv]
                        final_results.append((candidate_docs[global_idx], score))

        end_time = time.time()
        elapsed_time = max(end_time - start_time, 0.0001)
        
        final_results = sorted(final_results, key=lambda x: x[1], reverse=True)
        estimated_speedup = total_possible_layers / max(total_layers_processed, 1)
        
        return final_results, elapsed_time, logs, estimated_speedup



