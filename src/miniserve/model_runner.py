"""ModelRunner: turns one SchedulerOutput into flattened tensors and runs the model.

For each scheduled request, the step's input is ``all_token_ids[computed : computed + n]`` at
positions ``computed .. computed + n - 1``. The KV slots were already reserved by the
scheduler, so the BlockManager knows the block tables and slot mapping. Logits are computed
only for the last row of requests whose chunk reaches the end of their tokens (the rows that
need a next token).
"""

from __future__ import annotations

import torch

from miniserve.attention.base import AttentionMetadata
from miniserve.kv_cache.block_manager import BlockManager
from miniserve.models.llama_like import LlamaLikeModel
from miniserve.scheduler.request import Request
from miniserve.scheduler.scheduler import SchedulerOutput


class ModelRunner:
    def __init__(
        self, model: LlamaLikeModel, block_manager: BlockManager, device: torch.device | str
    ) -> None:
        self.model = model
        self.block_manager = block_manager
        self.device = torch.device(device)

    def build_metadata(self, out: SchedulerOutput) -> tuple[torch.Tensor, AttentionMetadata]:
        ids: list[int] = []
        query_lens, context_lens, tables, slots = [], [], [], []
        for s in out.scheduled:
            req, start = s.request, s.request.num_computed_tokens
            end = start + s.num_tokens
            ids.extend(req.all_token_ids[start:end])
            query_lens.append(s.num_tokens)
            context_lens.append(end)
            tables.append(self.block_manager.block_table(req.request_id))
            slots.extend(self.block_manager.slot_mapping(req.request_id, start, end))
        meta = AttentionMetadata.for_paged(
            query_lens=query_lens,
            context_lens=context_lens,
            block_tables=tables,
            slot_mapping=slots,
            device=self.device,
        )
        return torch.tensor(ids, dtype=torch.long, device=self.device), meta

    @torch.inference_mode()
    def execute(self, out: SchedulerOutput) -> tuple[torch.Tensor | None, list[Request]]:
        """Run one step. Returns logits [N, vocab] and the N requests that need a next token."""
        input_ids, meta = self.build_metadata(out)
        hidden = self.model(input_ids, meta.positions(), meta)
        rows, needs_token = [], []
        end = 0
        for s in out.scheduled:
            end += s.num_tokens
            if s.request.num_computed_tokens + s.num_tokens == s.request.num_tokens:
                rows.append(end - 1)
                needs_token.append(s.request)
        if not rows:
            return None, []
        row_index = torch.tensor(rows, device=self.device)
        return self.model.compute_logits(hidden[row_index]), needs_token
