import torch
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SEEReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-12-v2"):
        print(f"Loading model {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")

    def _compute_maxsim(self, hidden_states, input_ids):
        """Computes MaxSim between Query and Document tokens for a batch."""
        batch_size, seq_len, dim = hidden_states.shape
        sims = []
        
        for i in range(batch_size):
            tokens = input_ids[i].tolist()
            try:
                # 102 is the SEP token in BERT which separates Query and Document
                sep_idx = tokens.index(102) 
            except ValueError:
                sep_idx = seq_len // 2
                
            q_emb = hidden_states[i, 1:sep_idx, :] # Query tokens (skip CLS)
            d_emb = hidden_states[i, sep_idx+1:, :] # Document tokens
            
            if q_emb.shape[0] == 0 or d_emb.shape[0] == 0:
                sims.append(0.0)
                continue
                
            # L2 Normalize
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=1)
            d_emb = torch.nn.functional.normalize(d_emb, p=2, dim=1)
            
            # Compute pairwise cosine similarity: [q_len, d_len]
            sim_matrix = torch.matmul(q_emb, d_emb.T)
            
            # MaxSim logic: max over doc tokens, then sum over query tokens
            max_sims, _ = torch.max(sim_matrix, dim=1)
            score = torch.sum(max_sims).item()
            sims.append(score)
            
        return sims

    def rank_standard(self, query, documents):
        """Standard full 12-layer Cross-Encoder Ranking."""
        start_time = time.time()
        pairs = [[query, doc] for doc in documents]
        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = outputs.logits.squeeze(-1).tolist()
            if isinstance(scores, float):
                scores = [scores]
                
        results = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        end_time = time.time()
        return results, end_time - start_time

    def rank_with_see(self, query, documents, t0_threshold, t6_threshold):
        """Custom Forward Pass with Early Exit at T0 and T6."""
        start_time = time.time()
        pairs = [[query, doc] for doc in documents]
        inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors="pt").to(self.device)
        
        logs = []
        surviving_indices = list(range(len(documents)))
        
        with torch.no_grad():
            # T0 Filter: Initial Embeddings (Before Transformer Layer 0)
            hidden_states = self.model.bert.embeddings(inputs["input_ids"], token_type_ids=inputs.get("token_type_ids", None))
            t0_sims = self._compute_maxsim(hidden_states, inputs["input_ids"])
            
            # Min-Max Normalize T0 similarities
            if t0_sims:
                min_s, max_s = min(t0_sims), max(t0_sims)
                range_s = max_s - min_s if max_s > min_s else 1.0
                t0_sims_norm = [(s - min_s) / range_s for s in t0_sims]
            else:
                t0_sims_norm = []
                
            # Execute T0 Exit Decision
            passed_t0 = []
            for idx, sim in zip(surviving_indices, t0_sims_norm):
                if sim >= t0_threshold:
                    passed_t0.append(idx)
                else:
                    logs.append(f"Dropped at T0: Doc {idx} (Score: {sim:.2f} < {t0_threshold})")
            
            if not passed_t0:
                return [], time.time() - start_time, logs
                
            # Filter Inputs for T1-T6 (Re-batching)
            curr_input_ids = inputs["input_ids"][passed_t0]
            curr_attention_mask = inputs["attention_mask"][passed_t0]
            curr_hidden = hidden_states[passed_t0]
            
            # Calculate Extended Attention Mask
            extended_attention_mask = self.model.get_extended_attention_mask(curr_attention_mask, curr_input_ids.size())
            
            # Pass through layers 0 to 5 (T1 to T6)
            for i in range(6):
                layer_module = self.model.bert.encoder.layer[i]
                layer_outputs = layer_module(curr_hidden, attention_mask=extended_attention_mask)
                curr_hidden = layer_outputs[0]
                
            # T6 Filter: Contextual Embeddings (After Layer 6)
            t6_sims = self._compute_maxsim(curr_hidden, curr_input_ids)
            
            if t6_sims:
                min_s, max_s = min(t6_sims), max(t6_sims)
                range_s = max_s - min_s if max_s > min_s else 1.0
                t6_sims_norm = [(s - min_s) / range_s for s in t6_sims]
            else:
                t6_sims_norm = []
                
            # Execute T6 Exit Decision
            passed_t6 = []
            passed_t6_global_idx = []
            for local_idx, (global_idx, sim) in enumerate(zip(passed_t0, t6_sims_norm)):
                if sim >= t6_threshold:
                    passed_t6.append(local_idx)
                    passed_t6_global_idx.append(global_idx)
                else:
                    logs.append(f"Dropped at T6: Doc {global_idx} (Score: {sim:.2f} < {t6_threshold})")
                    
            if not passed_t6:
                return [], time.time() - start_time, logs
                
            # Re-batch for final layers
            curr_hidden = curr_hidden[passed_t6]
            curr_attention_mask = curr_attention_mask[passed_t6]
            extended_attention_mask = self.model.get_extended_attention_mask(curr_attention_mask, curr_hidden.size()[:2])
            
            # Pass remaining through layers 6 to 11
            for i in range(6, 12):
                layer_module = self.model.bert.encoder.layer[i]
                layer_outputs = layer_module(curr_hidden, attention_mask=extended_attention_mask)
                curr_hidden = layer_outputs[0]
                
            # Final scoring (Pooler + Classifier)
            if self.model.bert.pooler is not None:
                pooled_output = self.model.bert.pooler(curr_hidden)
            else:
                pooled_output = curr_hidden[:, 0]
                
            logits = self.model.classifier(pooled_output)
            scores = logits.squeeze(-1).tolist()
            if isinstance(scores, float):
                scores = [scores]
                
            # Re-map results to original documents
            results = []
            for i, global_idx in enumerate(passed_t6_global_idx):
                results.append((documents[global_idx], scores[i]))
                
            results = sorted(results, key=lambda x: x[1], reverse=True)
            
        end_time = time.time()
        return results, end_time - start_time, logs
