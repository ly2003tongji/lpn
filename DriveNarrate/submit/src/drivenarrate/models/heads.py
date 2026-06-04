from __future__ import annotations

import torch
from torch import nn

from drivenarrate.models.relation import masked_mean


class TrajectoryHead(nn.Module):
    """Trajectory head following paper specification.
    
    Uses learned-query attention pooling over all retained tokens (including ego),
    followed by a 3-layer MLP. NO ego bypass path - all information flows through
    the bottleneck aggregation.
    """
    def __init__(self, hidden_dim: int, horizon: int, dropout: float):
        super().__init__()
        # Learned query vector for attention pooling
        self.query_vector = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 3-layer MLP as specified in paper
        self.output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * 2),
        )
        self.horizon = horizon

    def forward(self, bottleneck_tokens: torch.Tensor, bottleneck_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            bottleneck_tokens: [B, K, D] selected bottleneck tokens
            bottleneck_mask: [B, K] validity mask
            
        Returns:
            trajectory: [B, horizon, 2] predicted waypoints
            pooled: [B, D] pooled representation (for CCL)
        """
        batch_size = bottleneck_tokens.shape[0]
        
        # Expand query vector to batch
        query = self.query_vector.unsqueeze(0).expand(batch_size, -1).unsqueeze(1)  # [B, 1, D]
        
        # Compute attention
        keys = self.key_proj(bottleneck_tokens)  # [B, K, D]
        values = self.value_proj(bottleneck_tokens)  # [B, K, D]
        
        scores = torch.einsum("bid,bjd->bij", query, keys) / (keys.shape[-1] ** 0.5)  # [B, 1, K]
        scores = scores.masked_fill(~bottleneck_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [B, 1, K]
        
        # Weighted sum
        pooled = torch.einsum("bij,bjd->bid", weights, values).squeeze(1)  # [B, D]
        
        # Predict trajectory through 3-layer MLP
        trajectory = self.output(pooled).view(batch_size, self.horizon, 2)
        return trajectory, pooled


class ExplanationHead(nn.Module):
    """Lightweight GRU-based explanation head (for Lite/testing).
    
    NOTE: This is a simplified version for smoke testing.
    For paper compliance, use VLMExplanationHead with frozen LLM.
    """
    def __init__(self, hidden_dim: int, vocab_size: int, pad_token_id: int, max_generation_length: int):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.max_generation_length = max_generation_length
        self.token_embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_token_id)
        self.init_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRU(input_size=hidden_dim * 2, hidden_size=hidden_dim, batch_first=True)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim * 2, vocab_size)

    def _attend(self, hidden: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        query = self.query_proj(hidden).unsqueeze(1)
        keys = self.key_proj(memory)
        scores = torch.einsum("bid,bjd->bij", query, keys) / (keys.shape[-1] ** 0.5)
        scores = scores.masked_fill(~memory_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.einsum("bij,bjd->bid", weights, memory)
        return context.squeeze(1)

    def forward(self, bottleneck_tokens: torch.Tensor, bottleneck_mask: torch.Tensor, input_ids: torch.Tensor) -> dict:
        if input_ids is None:
            raise ValueError("ExplanationHead.forward requires teacher-forcing input_ids.")

        decoder_inputs = input_ids[:, :-1]
        embedded = self.token_embed(decoder_inputs)
        init_context = masked_mean(bottleneck_tokens, bottleneck_mask, dim=1)
        hidden = torch.tanh(self.init_proj(init_context)).unsqueeze(0)

        logits = []
        hidden_states = []
        for step in range(embedded.shape[1]):
            context = self._attend(hidden.squeeze(0), bottleneck_tokens, bottleneck_mask)
            gru_input = torch.cat([embedded[:, step], context], dim=-1).unsqueeze(1)
            output, hidden = self.gru(gru_input, hidden)
            step_state = output.squeeze(1)
            step_context = self._attend(step_state, bottleneck_tokens, bottleneck_mask)
            step_logits = self.out_proj(torch.cat([step_state, step_context], dim=-1))
            logits.append(step_logits)
            hidden_states.append(step_state)

        logits_tensor = torch.stack(logits, dim=1)
        hidden_tensor = torch.stack(hidden_states, dim=1)
        pooled_state = hidden_tensor.mean(dim=1)
        return {
            "logits": logits_tensor,
            "state": pooled_state,
        }

    @torch.no_grad()
    def generate(
        self,
        bottleneck_tokens: torch.Tensor,
        bottleneck_mask: torch.Tensor,
        bos_token_id: int,
        eos_token_id: int,
    ) -> torch.Tensor:
        batch_size = bottleneck_tokens.shape[0]
        current = torch.full((batch_size,), bos_token_id, dtype=torch.long, device=bottleneck_tokens.device)
        generated = [current]
        init_context = masked_mean(bottleneck_tokens, bottleneck_mask, dim=1)
        hidden = torch.tanh(self.init_proj(init_context)).unsqueeze(0)

        for _ in range(self.max_generation_length - 1):
            embedded = self.token_embed(current)
            context = self._attend(hidden.squeeze(0), bottleneck_tokens, bottleneck_mask)
            gru_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)
            output, hidden = self.gru(gru_input, hidden)
            step_state = output.squeeze(1)
            step_context = self._attend(step_state, bottleneck_tokens, bottleneck_mask)
            logits = self.out_proj(torch.cat([step_state, step_context], dim=-1))
            current = logits.argmax(dim=-1)
            generated.append(current)
            if torch.all(current == eos_token_id):
                break
        return torch.stack(generated, dim=1)


class VLMExplanationHead(nn.Module):
    """VLM-based explanation head following paper specification.
    
    Uses a frozen pretrained LLM (e.g., LLaVA/InternVL 7B) with trainable
    prefix projection that maps bottleneck tokens to decoder embeddings.
    
    Paper Section 3.4: "The language decoder is initialized from a pretrained 
    VLM (7B) whose backbone weights are frozen during training; only the 
    lightweight prefix projection layer that maps bottleneck tokens to decoder 
    prefix embeddings is trained."
    """
    def __init__(
        self, 
        hidden_dim: int, 
        llm_model_name: str = "llava-hf/llava-1.5-7b-hf",
        max_generation_length: int = 32,
        freeze_llm: bool = True,
    ):
        super().__init__()
        from transformers import AutoTokenizer
        
        self.max_generation_length = max_generation_length
        
        # Load pretrained LLM
        print(f"Loading pretrained LLM: {llm_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
        
        # Use appropriate model class based on model type
        if "llava" in llm_model_name.lower():
            from transformers import LlavaForConditionalGeneration
            self.llm = LlavaForConditionalGeneration.from_pretrained(
                llm_model_name,
                torch_dtype=torch.float16,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
            # LLaVA has a language_model attribute for the text decoder
            llm_hidden_dim = self.llm.language_model.config.hidden_size
        else:
            from transformers import AutoModelForCausalLM
            self.llm = AutoModelForCausalLM.from_pretrained(
                llm_model_name,
                torch_dtype=torch.float16,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
            # InternVL and other VLMs may have nested config structure
            if hasattr(self.llm.config, 'llm_config'):
                # For InternVL and similar VLMs
                llm_hidden_dim = self.llm.config.llm_config.hidden_size
            else:
                # Standard causal LM
                llm_hidden_dim = self.llm.config.hidden_size
        
        # Freeze LLM backbone
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            print("LLM backbone frozen - only prefix projection will be trained")
        
        # Prefix projection: maps bottleneck tokens to LLM embedding space
        self.prefix_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_hidden_dim),
        )
        
        # Store config
        self.llm_hidden_dim = llm_hidden_dim
        self.pad_token_id = self.tokenizer.pad_token_id or 0
        self.bos_token_id = self.tokenizer.bos_token_id or 1
        self.eos_token_id = self.tokenizer.eos_token_id or 2
        
        # For InternVL, we need to access the language model directly
        if hasattr(self.llm, 'language_model'):
            self.text_decoder = self.llm.language_model
        elif hasattr(self.llm, 'llm'):
            self.text_decoder = self.llm.llm
        else:
            self.text_decoder = self.llm
    
    def forward(
        self, 
        bottleneck_tokens: torch.Tensor, 
        bottleneck_mask: torch.Tensor, 
        input_ids: torch.Tensor
    ) -> dict:
        """Forward pass with teacher forcing.
        
        Args:
            bottleneck_tokens: [B, K, D] selected bottleneck tokens
            bottleneck_mask: [B, K] validity mask
            input_ids: [B, L] explanation token IDs for teacher forcing
            
        Returns:
            dict with 'logits' and 'state'
        """
        batch_size = bottleneck_tokens.shape[0]
        
        # Project bottleneck tokens to LLM embedding space
        prefix_embeddings = self.prefix_projection(bottleneck_tokens)  # [B, K, D_llm]
        
        # Get text embeddings
        text_embeddings = self.llm.get_input_embeddings()(input_ids)  # [B, L, D_llm]
        
        # Concatenate prefix + text embeddings
        full_embeddings = torch.cat([prefix_embeddings, text_embeddings], dim=1)  # [B, K+L, D_llm]
        
        # Create attention mask
        prefix_mask = torch.ones(batch_size, prefix_embeddings.shape[1], 
                                device=full_embeddings.device, dtype=torch.long)
        text_mask = (input_ids != self.pad_token_id).long()
        attention_mask = torch.cat([prefix_mask, text_mask], dim=1)
        
        # Forward through LLM (only compute gradients for prefix projection)
        # Use text_decoder for InternVL compatibility
        outputs = self.text_decoder(
            inputs_embeds=full_embeddings,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        
        # Extract logits for text portion (after prefix)
        text_start_idx = prefix_embeddings.shape[1]
        # For next-token prediction, we need logits[:-1] to predict input_ids[1:]
        # LLaVA returns logits for all positions, so we extract text portion
        all_logits = outputs.logits  # [B, K+L, vocab]
        text_logits = all_logits[:, text_start_idx:, :]  # [B, L, vocab]
        # Shift for next-token prediction: remove last token
        logits = text_logits[:, :-1, :]  # [B, L-1, vocab]
        
        # Get hidden states for CCL
        hidden_states = outputs.hidden_states[-1][:, :text_start_idx, :]  # Use prefix hidden states
        pooled_state = hidden_states.mean(dim=1)  # [B, D_llm]
        
        return {
            "logits": logits,
            "state": pooled_state,
        }
    
    @torch.no_grad()
    def generate(
        self,
        bottleneck_tokens: torch.Tensor,
        bottleneck_mask: torch.Tensor,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Generate explanation autoregressively.
        
        Args:
            bottleneck_tokens: [B, K, D] selected bottleneck tokens
            bottleneck_mask: [B, K] validity mask
            bos_token_id: Override BOS token ID
            eos_token_id: Override EOS token ID
            
        Returns:
            generated_tokens: [B, L] generated token IDs
        """
        batch_size = bottleneck_tokens.shape[0]
        
        # Project bottleneck tokens to prefix embeddings
        prefix_embeddings = self.prefix_projection(bottleneck_tokens)  # [B, K, D_llm]
        
        # Start generation with BOS token
        bos_id = bos_token_id or self.bos_token_id
        eos_id = eos_token_id or self.eos_token_id
        
        # Use LLM's generate method with prefix embeddings
        # We need to manually handle the prefix + generation
        generated = self.llm.generate(
            inputs_embeds=prefix_embeddings,
            max_new_tokens=self.max_generation_length,
            eos_token_id=eos_id,
            pad_token_id=self.pad_token_id,
            do_sample=False,  # Greedy decoding
        )
        
        return generated
