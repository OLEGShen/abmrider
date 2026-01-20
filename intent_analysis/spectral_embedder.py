from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

class SpectralEmbedder:
    def __init__(self, 
                 model_name: str = 'sentence-transformers/all-MiniLM-L6-v2', 
                 gamma: float = 0.9, 
                 k_eig: int = 10, 
                 device: str = 'cpu', 
                 local_files_only: bool = True,
                 max_length: int = 256,
                 batch_size: int = 32,
                 amp_dtype: Optional[str] = None,
                 use_fixed_intuition: bool = True,
                 intuition_scale: float = 1.0,
                 enable_text_cache: bool = False,
                 text_cache_path: Optional[str] = None):
        self.device = device
        self.gamma = gamma
        self.k_eig = k_eig
        self.max_length = max_length
        self.batch_size = batch_size
        self.amp_dtype = amp_dtype
        self.use_fixed_intuition = use_fixed_intuition
        self.intuition_scale = intuition_scale
        self.enable_text_cache = enable_text_cache
        self.text_cache_path = text_cache_path
        self.text_cache: Dict[Tuple[str, int], torch.Tensor] = {}
        self.dummy_mode = False
        
        print(f"Loading model: {model_name}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device)
            self.model.eval()
            self.hidden_size = self.model.config.hidden_size
            print(f"Model loaded. Hidden size: {self.hidden_size}")
        except Exception as e:
            print(f"Warning: Failed to load model '{model_name}': {e}")
            print("Falling back to DUMMY mode for testing/offline usage.")
            self.dummy_mode = True
            self.hidden_size = 384

        self._zero_gram = torch.zeros((self.hidden_size, self.hidden_size), dtype=torch.float32, device=self.device)

        if self.enable_text_cache and self.text_cache_path:
            self.load_text_cache(self.text_cache_path)

    def _amp_context(self):
        if not torch.cuda.is_available():
            return nullcontext()
        if not str(self.device).startswith("cuda"):
            return nullcontext()
        if self.amp_dtype is None:
            return nullcontext()
        dtype_map = {"float16": torch.float16, "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}
        dtype = dtype_map.get(self.amp_dtype)
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=dtype)

    def save_text_cache(self, path: str) -> None:
        payload = {}
        for (text, max_length), gram in self.text_cache.items():
            payload[(text, max_length)] = gram.detach().cpu().numpy()
        torch.save(payload, path)

    def load_text_cache(self, path: str) -> None:
        try:
            payload = torch.load(path, map_location="cpu")
        except Exception:
            return
        restored = {}
        for (text, max_length), gram_np in payload.items():
            restored[(text, int(max_length))] = torch.tensor(gram_np, dtype=torch.float32, device=self.device)
        self.text_cache = restored

    def _intuition_local_gram(self) -> torch.Tensor:
        if self.intuition_scale == 0:
            return self._zero_gram.clone()
        g = self._zero_gram.clone()
        g[0, 0] = float(self.intuition_scale)
        return g

    def _token_embeddings_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.dummy_mode:
            batch = []
            masks = []
            for t in texts:
                seed = len(t)
                n_tokens = (seed % 10) + 5
                torch.manual_seed(seed)
                batch.append(torch.randn(n_tokens, self.hidden_size, dtype=torch.float32))
                masks.append(torch.ones(n_tokens, dtype=torch.long))
            max_len = max(x.shape[0] for x in batch)
            padded = torch.zeros((len(batch), max_len, self.hidden_size), dtype=torch.float32)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long)
            for i, (x, m) in enumerate(zip(batch, masks)):
                padded[i, : x.shape[0]] = x
                attn[i, : m.shape[0]] = m
            return padded.to(self.device), attn.to(self.device)

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        with torch.no_grad():
            with self._amp_context():
                outputs = self.model(**inputs)
        return outputs.last_hidden_state, inputs["attention_mask"]

    def _local_grams(self, texts: List[str], modes: List[str]) -> torch.Tensor:
        grams = torch.zeros((len(texts), self.hidden_size, self.hidden_size), dtype=torch.float32, device=self.device)

        miss_texts = []
        miss_indices = []
        for i, (t, m) in enumerate(zip(texts, modes)):
            if m == "Intuition" and self.use_fixed_intuition:
                grams[i] = self._intuition_local_gram()
                continue
            key = (t, int(self.max_length))
            if self.enable_text_cache and key in self.text_cache:
                grams[i] = self.text_cache[key]
                continue
            miss_texts.append(t)
            miss_indices.append(i)

        if miss_texts:
            hidden, attn = self._token_embeddings_batch(miss_texts)
            mask = attn.unsqueeze(-1).to(dtype=hidden.dtype)
            hidden = hidden * mask
            hidden = hidden.to(dtype=torch.float32)
            miss_grams = torch.einsum("bld,ble->bde", hidden, hidden)
            for local_idx, i in enumerate(miss_indices):
                grams[i] = miss_grams[local_idx]
                if self.enable_text_cache:
                    key = (texts[i], int(self.max_length))
                    self.text_cache[key] = grams[i].detach()

        return grams

    def embed_batch(
        self,
        agent_ids: List[Union[str, int]],
        time_steps: Optional[List[int]],
        intent_texts: List[str],
        modes: List[str],
        agent_grams: Optional[Dict[Union[str, int], torch.Tensor]] = None,
    ) -> Tuple[np.ndarray, Dict[Union[str, int], torch.Tensor]]:
        if agent_grams is None:
            agent_grams = {}

        outputs: List[np.ndarray] = []
        n = len(agent_ids)
        start = 0
        while start < n:
            end = min(start + int(self.batch_size), n)
            chunk_agent_ids = agent_ids[start:end]
            chunk_texts = intent_texts[start:end]
            chunk_modes = modes[start:end]

            local_grams = self._local_grams(chunk_texts, chunk_modes)
            prev = []
            for aid in chunk_agent_ids:
                g = agent_grams.get(aid)
                if g is None:
                    prev.append(self._zero_gram)
                else:
                    prev.append(g)
            prev_batch = torch.stack(prev, dim=0).to(dtype=torch.float32)
            updated = (self.gamma * prev_batch) + local_grams

            eigvals = torch.linalg.eigvalsh(updated)
            topk = torch.flip(eigvals[:, -self.k_eig :], dims=[1])

            for i, aid in enumerate(chunk_agent_ids):
                agent_grams[aid] = updated[i].detach()

            outputs.append(topk.detach().cpu().numpy())
            start = end

        return np.concatenate(outputs, axis=0), agent_grams

    def process_agent_step(
        self,
        intent_text: str,
        mode: str,
        G_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, torch.Tensor, Dict]:
        agent_id = "__single__"
        agent_grams: Dict[Union[str, int], torch.Tensor] = {}
        if G_prev is not None:
            agent_grams[agent_id] = G_prev.to(device=self.device, dtype=torch.float32)
        embeddings, agent_grams = self.embed_batch([agent_id], None, [intent_text], [mode], agent_grams)
        return embeddings[0], agent_grams[agent_id], {}

    def batch_process(
        self,
        agent_states: Dict[Union[str, int], torch.Tensor],
        inputs: List[Tuple[Union[str, int], str, str]],
    ) -> Dict[Union[str, int], Tuple[np.ndarray, torch.Tensor]]:
        agent_ids = [x[0] for x in inputs]
        texts = [x[1] for x in inputs]
        modes = [x[2] for x in inputs]
        embeddings, updated_states = self.embed_batch(agent_ids, None, texts, modes, agent_states)
        results: Dict[Union[str, int], Tuple[np.ndarray, torch.Tensor]] = {}
        for i, aid in enumerate(agent_ids):
            results[aid] = (embeddings[i], updated_states[aid])
        return results
