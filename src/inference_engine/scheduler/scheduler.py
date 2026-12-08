from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

from inference_engine.core.sequence import (
    SchedulerOutputs,
    Sequence,
    SequenceGroup,
    SequenceStatus,
)
from inference_engine.kv_manager.prefix_cache import RadixPrefixCache

if TYPE_CHECKING:
    from inference_engine.kv_manager.block_manager import BlockManager


class Scheduler:
    """Continuous-batching scheduler with chunked prefill and prefix reuse.

    Running decodes are admitted first. Waiting requests are admitted
    highest-priority first as bounded prefill chunks, with FIFO ordering within
    a priority class. Priority follows the admission-control convention: lower
    numbers are more important (``0`` is the default). When a block manager and
    prefix cache are configured, waiting requests reuse cached prompt prefixes,
    full computed blocks are inserted into the cache as they become available,
    and preemption releases live block references while keeping cache entries
    alive.
    """

    def __init__(
        self,
        *,
        block_size: int = 16,
        max_num_batched_tokens: int = 4096,
        max_num_seqs: int = 256,
        max_prefill_chunk: int = 2048,
        enable_chunked_prefill: bool = True,
        enable_preemption: bool = True,
        block_manager: BlockManager | None = None,
        prefix_cache: RadixPrefixCache | None = None,
        enable_prefix_cache: bool = True,
    ) -> None:
        self.block_size = int(block_size)
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.max_num_seqs = int(max_num_seqs)
        self.max_prefill_chunk = int(max_prefill_chunk)
        self.enable_chunked_prefill = bool(enable_chunked_prefill)
        self.enable_preemption = bool(enable_preemption)

        if self.block_size <= 0:
            raise ValueError("block_size must be > 0")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be > 0")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be > 0")
        if self.max_prefill_chunk <= 0:
            raise ValueError("max_prefill_chunk must be > 0")

        if prefix_cache is not None:
            if block_manager is not None and prefix_cache.manager is not block_manager:
                raise ValueError("prefix_cache must use the provided block_manager")
            block_manager = prefix_cache.manager

        if block_manager is not None and int(block_manager.block_size) != self.block_size:
            raise ValueError("block_manager.block_size must match scheduler.block_size")

        self.block_manager = block_manager
        self.enable_prefix_cache = bool(enable_prefix_cache)
        if prefix_cache is None and block_manager is not None and self.enable_prefix_cache:
            prefix_cache = RadixPrefixCache(block_manager)
        self.prefix_cache = prefix_cache

        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self._groups: list[SequenceGroup] = []
        self._prefix_checked: set[int] = set()

    # ------------------------------------------------------------------
    # Registration of sequences from the frontend
    # ------------------------------------------------------------------
    def _add_sequence_group(self, seq_group: SequenceGroup | list[Sequence] | Sequence) -> None:
        """Register a sequence group or sequence for scheduling."""

        if seq_group is None:
            return

        if isinstance(seq_group, Sequence):
            seq_group = SequenceGroup(request_id=seq_group.seq_id, sequences=[seq_group])
        elif isinstance(seq_group, list):
            if not seq_group:
                return
            seq_group = SequenceGroup(
                request_id=f"group-{len(self._groups)}",
                sequences=list(seq_group),
            )

        if seq_group in self._groups:
            return

        self._groups.append(seq_group)
        for seq in seq_group.sequences:
            if seq.is_finished:
                continue
            if seq.status == SequenceStatus.RUNNING:
                if seq not in self.running:
                    self.running.append(seq)
                continue
            if (seq.status == SequenceStatus.WAITING and seq not in self.waiting) or (
                seq.status == SequenceStatus.SWAPPED and seq not in self.waiting
            ):
                self.waiting.append(seq)

    def seq_group(self, seq_group: SequenceGroup | list[Sequence] | Sequence) -> None:
        """Compatibility wrapper for callers that use a ``seq_group`` method name."""

        self._add_sequence_group(seq_group)

    # ------------------------------------------------------------------
    # Token and block accounting to avoid mismatch
    # ------------------------------------------------------------------
    @staticmethod
    def _token_history(seq: Sequence) -> list[int]:
        return [*seq.prompt_token_ids, *seq.output_token_ids]

    def _remaining_tokens(self, seq: Sequence) -> int:
        return max(0, seq.total_len - seq.num_computed_tokens)

    def _should_decode(self, seq: Sequence) -> bool:
        """Decode once all prompt tokens are cached or only the last output token is left."""

        remaining = self._remaining_tokens(seq)
        if remaining <= 0:
            return True
        return remaining == 1 and seq.output_len > 0

    def _prefill_chunk_tokens(self, seq: Sequence, remaining_budget: int) -> int:
        remaining = self._remaining_tokens(seq)
        if remaining <= 0 or remaining_budget <= 0:
            return 0

        cap = self.max_prefill_chunk if self.enable_chunked_prefill else remaining
        return max(1, min(remaining, cap, remaining_budget))

    def _blocks_needed(self, num_tokens: int) -> int:
        return 0 if num_tokens <= 0 else math.ceil(num_tokens / self.block_size)

    def _additional_blocks_needed(self, seq: Sequence, num_tokens: int) -> int:
        return max(0, self._blocks_needed(num_tokens) - len(seq.block_table))

    def _allocate_blocks_for_tokens(self, seq: Sequence, num_tokens: int) -> bool:
        """Ensure ``seq`` has blocks for ``num_tokens``, evicting cache if needed."""

        if self.block_manager is None:
            return True

        additional = self._additional_blocks_needed(seq, num_tokens)
        if additional <= 0:
            return True

        if self.block_manager.num_free() < additional and self.prefix_cache is not None:
            self.prefix_cache.evict(additional - self.block_manager.num_free())

        if self.block_manager.num_free() < additional:
            return False

        allocated = self.block_manager.allocate(additional)
        seq.block_table.extend(int(block_id) for block_id in allocated.tolist())
        return True

    def _release_matched_blocks(self, seq: Sequence) -> None:
        """Drop blocks pinned by a failed admission attempt."""

        if self.block_manager is not None and seq.block_table:
            self.block_manager.free(seq.block_table)
        seq.block_table = []
        seq.num_cached_tokens = 0
        seq.num_computed_tokens = 0
        seq.num_prefilled = 0
        self._prefix_checked.discard(seq.seq_id)

    # ------------------------------------------------------------------
    # Prefix cache
    # ------------------------------------------------------------------
    def _match_prefix(self, seq: Sequence) -> None:
        if self.prefix_cache is None or self.block_manager is None:
            return
        if seq.seq_id in self._prefix_checked:
            return
        self._prefix_checked.add(seq.seq_id)

        if seq.block_table or seq.num_computed_tokens > 0:
            return

        tokens = self._token_history(seq)
        if not tokens:
            return

        match = self.prefix_cache.match_prefix(tokens)
        if match.num_matched_tokens <= 0:
            return

        block_ids = list(match.block_ids)
        if match.partial_block_id is not None:
            block_ids.append(match.partial_block_id)
        if not block_ids:
            return

        seq.block_table = self.block_manager.fork(block_ids)
        seq.num_cached_tokens = match.num_matched_tokens
        seq.num_computed_tokens = match.num_matched_tokens
        seq.num_prefilled = max(seq.num_prefilled, match.num_matched_tokens)

    def _cache_computed_prefix(self, seq: Sequence, *, terminal: bool) -> None:
        if self.prefix_cache is None or self.block_manager is None:
            return

        num_tokens = seq.total_len if terminal else seq.num_computed_tokens
        num_tokens = min(num_tokens, seq.total_len)
        if num_tokens <= 0 or not seq.block_table:
            return

        available_tokens = min(num_tokens, len(seq.block_table) * self.block_size)
        if available_tokens <= 0:
            return

        required_blocks = math.ceil(available_tokens / self.block_size)
        tokens = self._token_history(seq)[:available_tokens]
        block_ids = seq.block_table[:required_blocks]
        is_terminal = terminal and available_tokens == seq.total_len
        self.prefix_cache.insert(tokens, block_ids, terminal=is_terminal)

    def _release_sequence(self, seq: Sequence, *, terminal: bool) -> None:
        if terminal:
            seq.num_computed_tokens = seq.total_len
        self._cache_computed_prefix(seq, terminal=terminal)
        if self.block_manager is not None:
            self.block_manager.free(seq.block_table)
        seq.block_table = []
        self._prefix_checked.discard(seq.seq_id)

    def _remove_from_queues(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)
        self._prefix_checked.discard(seq.seq_id)

    @staticmethod
    def _priority_key(seq: Sequence) -> tuple[int, float, int]:
        """Order by importance, then FIFO. Lower priority numbers come first."""

        return (seq.priority, seq.arrival_time, seq.seq_id)

    @staticmethod
    def _preemption_key(seq: Sequence) -> tuple[int, float, int]:
        """Order victims least-important first, then FIFO within a class."""

        return (-seq.priority, seq.arrival_time, seq.seq_id)

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------
    def _schedule_running(self, outputs: SchedulerOutputs) -> None:
        """Continue chunked prefill or promote running sequences to decode."""

        for seq in list(self.running):
            if seq.is_finished:
                self._release_sequence(seq, terminal=True)
                self.running.remove(seq)
                continue

            if seq.status == SequenceStatus.RUNNING:
                if self._should_decode(seq):
                    if outputs.num_batched_tokens >= self.max_num_batched_tokens:
                        outputs.ignored_seqs.append(seq)
                        continue
                    if not self._allocate_blocks_for_tokens(seq, seq.total_len + 1):
                        outputs.ignored_seqs.append(seq)
                        continue
                    outputs.decode_seqs.append(seq)
                    outputs.num_scheduled_tokens[seq.seq_id] = 1
                    outputs.num_batched_tokens += 1
                    continue

                remaining = self._remaining_tokens(seq)
                if remaining > 0:
                    if outputs.num_batched_tokens >= self.max_num_batched_tokens:
                        outputs.ignored_seqs.append(seq)
                        continue
                    remaining_budget = max(
                        0, self.max_num_batched_tokens - outputs.num_batched_tokens
                    )
                    chunk_tokens = self._prefill_chunk_tokens(seq, remaining_budget)
                    if chunk_tokens <= 0:
                        outputs.ignored_seqs.append(seq)
                        continue
                    target_tokens = seq.num_computed_tokens + chunk_tokens
                    if not self._allocate_blocks_for_tokens(seq, target_tokens):
                        outputs.ignored_seqs.append(seq)
                        continue
                    if self.enable_chunked_prefill and remaining > chunk_tokens:
                        outputs.chunked_prefill_seqs.append(seq)
                    else:
                        outputs.prefill_seqs.append(seq)
                    outputs.num_scheduled_tokens[seq.seq_id] = chunk_tokens
                    outputs.num_batched_tokens += chunk_tokens
                    continue

                outputs.ignored_seqs.append(seq)
                continue

            if seq.status == SequenceStatus.SWAPPED:
                if outputs.num_batched_tokens >= self.max_num_batched_tokens:
                    outputs.ignored_seqs.append(seq)
                    continue
                if not self._allocate_blocks_for_tokens(seq, seq.total_len + 1):
                    outputs.ignored_seqs.append(seq)
                    continue
                seq.status = SequenceStatus.RUNNING
                outputs.swapped_in_seqs.append(seq)
                outputs.num_scheduled_tokens[seq.seq_id] = 1
                outputs.num_batched_tokens += 1

    def _schedule_waiting(self, outputs: SchedulerOutputs) -> None:
        """Admit waiting sequences into prefill or chunked-prefill work."""

        candidates = sorted(
            [seq for seq in self.waiting if not seq.is_finished],
            key=self._priority_key,
        )
        for seq in candidates:
            if seq.is_finished:
                self.waiting.remove(seq)
                continue

            if seq.status not in {SequenceStatus.WAITING, SequenceStatus.SWAPPED}:
                self.waiting.remove(seq)
                continue

            if len(self.running) >= self.max_num_seqs:
                break
            if outputs.num_batched_tokens >= self.max_num_batched_tokens:
                break

            self._match_prefix(seq)

            if self._should_decode(seq):
                if not self._allocate_blocks_for_tokens(seq, seq.total_len + 1):
                    self._release_matched_blocks(seq)
                    break
                seq.status = SequenceStatus.RUNNING
                if seq not in self.running:
                    self.running.append(seq)
                outputs.decode_seqs.append(seq)
                outputs.num_scheduled_tokens[seq.seq_id] = 1
                outputs.num_batched_tokens += 1
                self.waiting.remove(seq)
                continue

            remaining = self._remaining_tokens(seq)
            remaining_budget = max(0, self.max_num_batched_tokens - outputs.num_batched_tokens)
            chunk_tokens = self._prefill_chunk_tokens(seq, remaining_budget)
            if chunk_tokens <= 0:
                break

            target_tokens = seq.num_computed_tokens + chunk_tokens
            if not self._allocate_blocks_for_tokens(seq, target_tokens):
                self._release_matched_blocks(seq)
                break

            seq.status = SequenceStatus.RUNNING
            if seq not in self.running:
                self.running.append(seq)
            if self.enable_chunked_prefill and remaining > chunk_tokens:
                outputs.chunked_prefill_seqs.append(seq)
            else:
                outputs.prefill_seqs.append(seq)
            outputs.num_scheduled_tokens[seq.seq_id] = chunk_tokens
            outputs.num_batched_tokens += chunk_tokens
            self.waiting.remove(seq)

    def _handle_preemption(self, outputs: SchedulerOutputs) -> None:
        """Preempt less-important running work for more important waiting work.

        Lower priority numbers are more important, so the best waiting request
        is ``min(waiting_priorities)`` and the worst running request is
        ``max(running_priorities)``. Equal priority never preempts: FIFO keeps
        the running request ahead of a newly arrived peer.
        """

        if not self.enable_preemption:
            return

        if not self.waiting or not self.running:
            return

        waiting_priorities = [seq.priority for seq in self.waiting if not seq.is_finished]
        running_priorities = [seq.priority for seq in self.running if not seq.is_finished]
        if not waiting_priorities or not running_priorities:
            return

        highest_waiting = min(waiting_priorities)
        lowest_running = max(running_priorities)
        if highest_waiting >= lowest_running:
            return

        for seq in sorted(
            [s for s in self.running if not s.is_finished],
            key=self._preemption_key,
        ):
            if seq.priority <= highest_waiting:
                continue

            self._release_sequence(seq, terminal=False)
            seq.reset_for_preemption()
            seq.block_table = []
            seq.num_computed_tokens = 0
            seq.num_cached_tokens = 0
            seq.num_prefilled = 0
            self._prefix_checked.discard(seq.seq_id)
            self.running.remove(seq)
            if seq not in self.waiting:
                self.waiting.append(seq)
            outputs.preempted_seqs.append(seq)

    def schedule(self) -> SchedulerOutputs:
        """Return the next batch of sequences to run."""

        outputs = SchedulerOutputs()
        self._handle_preemption(outputs)
        self._schedule_running(outputs)
        if outputs.num_batched_tokens < self.max_num_batched_tokens:
            self._schedule_waiting(outputs)
        return outputs

    def post_process(self, outputs: SchedulerOutputs | None = None) -> SchedulerOutputs:
        """Finalize scheduling results, cache computed blocks, and clear finished work."""

        if outputs is None:
            outputs = SchedulerOutputs()

        active = [
            *outputs.prefill_seqs,
            *outputs.chunked_prefill_seqs,
            *outputs.decode_seqs,
            *outputs.swapped_in_seqs,
        ]
        handled: set[int] = set()
        for seq in active:
            handled.add(seq.seq_id)
            if seq.is_finished:
                self._release_sequence(seq, terminal=True)
                self._remove_from_queues(seq)
                continue

            if seq.status == SequenceStatus.RUNNING:
                count = outputs.num_scheduled_tokens.get(seq.seq_id, 0)
                if count > 0:
                    seq.num_computed_tokens = min(seq.total_len, seq.num_computed_tokens + count)
                    seq.num_prefilled = max(
                        seq.num_prefilled, min(seq.num_computed_tokens, seq.prompt_len)
                    )
                self._cache_computed_prefix(seq, terminal=False)

        for seq in [*self.running, *self.waiting]:
            if seq.is_finished and seq.seq_id not in handled:
                self._release_sequence(seq, terminal=True)
                self._remove_from_queues(seq)

        return outputs

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def has_unfinished_sequence(self) -> bool:
        return any(not seq.is_finished for group in self._groups for seq in group.sequences)

    def abort(self, seq: Sequence | int) -> None:
        """Finish a request immediately and release its live block references."""

        if isinstance(seq, int):
            seq = next(
                (
                    candidate
                    for group in self._groups
                    for candidate in group.sequences
                    if candidate.seq_id == seq
                ),
                None,
            )
        if seq is None or seq.is_finished:
            return

        self._release_sequence(seq, terminal=False)
        seq.status = SequenceStatus.FINISHED_ABORTED
        seq.finish_reason = "aborted"
        self._remove_from_queues(seq)

    def get_num_unfinished_sequence(self) -> int:
        return sum(1 for group in self._groups for seq in group.sequences if not seq.is_finished)

    def __len__(self) -> int:
        return len(self._groups)
