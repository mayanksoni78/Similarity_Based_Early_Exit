import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SEEReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-12-v2"):
        print(f"Loading model {model_name}...")
        
        # Optimize PyTorch CPU thread allocation
        if not torch.cuda.is_available():
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(min(8, max(1, cpu_count)))
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")

    def _compute_maxsim(self, hidden_states, input_ids, attention_mask=None):
        """Vectorized MaxSim between Query and Document tokens."""
        batch_size, seq_len, dim = hidden_states.shape
        sims = []
        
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
                
            q_emb = hidden_states[i, 1:sep_idx, :]
            d_emb = hidden_states[i, sep_idx+1:valid_len, :]
            
            if q_emb.shape[0] == 0 or d_emb.shape[0] == 0:
                sims.append(0.0)
                continue
                
            # L2 Normalize
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=-1)
            d_emb = torch.nn.functional.normalize(d_emb, p=2, dim=-1)
            
            # Pairwise Cosine Similarity: [q_len, d_len]
            sim_matrix = torch.matmul(q_emb, d_emb.T)
            max_sims, _ = torch.max(sim_matrix, dim=-1)
            sims.append(torch.sum(max_sims).item())
            
        return sims

    def rank_standard(self, query, documents, batch_size=32):
        """Standard full 12-layer Cross-Encoder Ranking with batching."""
        start_time = time.time()
        scores = []
        
        with torch.inference_mode():
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i+batch_size]
                pairs = [[query, doc[:500]] for doc in batch_docs]
                inputs = self.tokenizer(
                    pairs, padding=True, truncation=True, max_length=256, return_tensors="pt"
                ).to(self.device)
                
                outputs = self.model(**inputs)
                batch_scores = outputs.logits.squeeze(-1).tolist()
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                scores.extend(batch_scores)
                
        results = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        end_time = time.time()
        return results, end_time - start_time

    def rank_with_cascading_see(self, query, documents, exit_layers_thresholds, batch_size=32):
        """
        Batched Cascading Early Exit Pipeline for large document datasets:
        1. Batched T0 Filter on Raw Embeddings (Layer 0).
        2. Batched Transformer Execution & T6 Filter ONLY on survivors.
        """
        start_time = time.time()
        logs = []
        total_layers_processed = 0
        
        t0_threshold = exit_layers_thresholds.get(0, 0.0)
        t6_threshold = exit_layers_thresholds.get(6, 0.0)

        # Step 1: Batched T0 Embeddings Filter
        t0_survivors = []
        with torch.inference_mode():
            for i in range(0, len(documents), batch_size):
                batch_indices = list(range(i, min(i + batch_size, len(documents))))
                batch_docs = [documents[idx][:500] for idx in batch_indices]
                batch_pairs = [[query, doc] for doc in batch_docs]
                
                inputs = self.tokenizer(
                    batch_pairs, padding=True, truncation=True, max_length=256, return_tensors="pt"
                ).to(self.device)
                
                token_type_ids = inputs.get("token_type_ids", None)
                curr_hidden = self.model.bert.embeddings(inputs["input_ids"], token_type_ids=token_type_ids)
                total_layers_processed += len(batch_docs)
                
                if 0 in exit_layers_thresholds:
                    sims = self._compute_maxsim(curr_hidden, inputs["input_ids"], inputs["attention_mask"])
                    if sims:
                        min_s, max_s = min(sims), max(sims)
                        sims_norm = [(s - min_s) / (max_s - min_s) if max_s > min_s else 1.0 for s in sims]
                    else:
                        sims_norm = [1.0] * len(batch_docs)
                        
                    for local_idx, sim in enumerate(sims_norm):
                        global_idx = batch_indices[local_idx]
                        if sim >= t0_threshold:
                            t0_survivors.append(global_idx)
                        else:
                            logs.append(f"Dropped at T0: Doc '{documents[global_idx][:35]}...' (Score: {sim:.2f} < {t0_threshold})")
                else:
                    t0_survivors.extend(batch_indices)

            if not t0_survivors:
                end_time = time.time()
                return [], end_time - start_time, logs, len(documents) * 13 / max(total_layers_processed, 1)

            # Step 2: Batched Transformer Execution & T6 Filter on Survivors
            final_survivors = []
            final_scores = []
            
            for i in range(0, len(t0_survivors), batch_size):
                batch_surv_indices = t0_survivors[i:i + batch_size]
                batch_docs = [documents[idx][:500] for idx in batch_surv_indices]
                batch_pairs = [[query, doc] for doc in batch_docs]
                
                surv_inputs = self.tokenizer(
                    batch_pairs, padding=True, truncation=True, max_length=256, return_tensors="pt"
                ).to(self.device)
                
                outputs = self.model(**surv_inputs, output_hidden_states=True)
                all_hidden_states = outputs.hidden_states
                batch_final_scores = outputs.logits.squeeze(-1).tolist()
                if isinstance(batch_final_scores, float):
                    batch_final_scores = [batch_final_scores]
                    
                total_layers_processed += len(batch_docs) * 12
                
                if 6 in exit_layers_thresholds:
                    layer6_hidden = all_hidden_states[6]
                    layer6_ids = surv_inputs["input_ids"]
                    sims = self._compute_maxsim(layer6_hidden, layer6_ids, surv_inputs["attention_mask"])
                    if sims:
                        min_s, max_s = min(sims), max(sims)
                        sims_norm = [(s - min_s) / (max_s - min_s) if max_s > min_s else 1.0 for s in sims]
                    else:
                        sims_norm = [1.0] * len(batch_docs)
                        
                    for local_idx, sim in enumerate(sims_norm):
                        global_idx = batch_surv_indices[local_idx]
                        if sim >= t6_threshold:
                            final_survivors.append(global_idx)
                            final_scores.append(batch_final_scores[local_idx])
                        else:
                            logs.append(f"Dropped at T6: Doc '{documents[global_idx][:35]}...' (Score: {sim:.2f} < {t6_threshold})")
                else:
                    final_survivors.extend(batch_surv_indices)
                    final_scores.extend(batch_final_scores)

        end_time = time.time()
        
        results = [(documents[idx], score) for idx, score in zip(final_survivors, final_scores)]
        results = sorted(results, key=lambda x: x[1], reverse=True)
        
        total_possible_layers = len(documents) * 13
        estimated_speedup = total_possible_layers / max(total_layers_processed, 1)
        
        return results, end_time - start_time, logs, estimated_speedup
