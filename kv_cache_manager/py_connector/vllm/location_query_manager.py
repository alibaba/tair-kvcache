"""Manager-side location queries for the external-match hook.

``get_num_new_matched_tokens`` must never block the scheduler loop, so
queries run on the http executor and the answer is cached per request
until consumed. The cache is request-lifecycle scoped -- produced by the
match hook, consumed by ``update_state_after_alloc`` (which turns the
answer into a LoadRequest) and invalidated when the request retires --
plus the expiry below, because a queued request can sit between the two
hooks for arbitrarily long.

**One slot per request, superseded by the newest ask.** The scheduler
asks twice per request's life: ``get_num_new_matched_tokens`` (with the
offset) and ``update_state_after_alloc`` (without it). vLLM's contract
fills the gap: the alloc hook always consumes the answer of the *last*
match hook that returned a hit -- it passes the matched token count back
verbatim. So the cache needs no per-offset addressing; a new ask at a
different offset is a *different* query that supersedes the old one, and
only the newest ask's answer may ever be consumed.

**Answers expire.** The manager may delete the blocks a cached answer
points to at any time after it answered, so a hit is served only while
younger than ``max_answer_age_s``. That exposure starts when the RPC
actually starts, not when the query enters the executor: queueing before
the request reaches the manager cannot age a pointer the manager has not
created yet. RPC start is deliberately earlier than the manager's snapshot,
so request flight, manager processing, response flight and post-answer
scheduler waiting all remain inside the measured exposure. An expired hit
is retried up to three times per key. Further expiry settles as a miss.
An inline RPC already past the horizon settles immediately as a miss. In-flight
queries are never expired -- the client's request timeout bounds them.

**An empty answer never expires.** ``[]`` contains no location pointer, so
there is no staleness risk. Keep it until the query key changes; expiring it
would only repeat the query without improving safety. Non-empty answers remain
subject to the freshness gate. An RPC failure settles the current query as a
miss so the request can proceed locally.

**Object identity is the version.** A superseded (or invalidated /
consumed) query must not write its late answer into the new slot. Each
ask captures the slot object it created; the async callback compares
identity before writing. A monotonic version number is kept for logs
only -- correctness never depends on it.
"""

import threading
import time
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from kv_cache_manager.py_connector.common.manager_client import KvCacheManagerClient
from kv_cache_manager.py_connector.common.logger import logger

if TYPE_CHECKING:
    from vllm.v1.request import Request

QUERY_TYPE = "QT_PREFIX_MATCH"
_MAX_STALE_RETRIES = 3


@dataclass(frozen=True)
class QueryCacheKey:
    """Identity of one location query; different offsets are different queries."""

    req_id: str
    query_type: str
    token_length: int
    computed_blocks: int


@dataclass
class _Query:
    """The request's one active query. ``locations is None`` = in flight."""

    key: QueryCacheKey
    version: int = 0
    # None until the manager answered.
    locations: Optional[List[dict]] = None
    # Monotonic clock at actual RPC start, after any executor queueing.
    exposure_start: Optional[float] = None


def manager_block_keys(token_ids: Sequence[int], block_size: int) -> List[int]:
    """Generate the server's signed 64-bit cache keys for full prefix blocks."""
    mask = (1 << 64) - 1
    sign = 1 << 63
    chained = 0
    keys = []
    for block_start in range(0, len(token_ids) // block_size * block_size, block_size):
        for token in token_ids[block_start : block_start + block_size]:
            chained ^= token + 0x9E3779B97F4A7C15 + (chained << 12) + (chained >> 32)
            chained = ((chained & mask) ^ sign) - sign
        keys.append(chained)
    return keys


class LocationQueryManager:
    """Per-request location query cache: produce on match, consume on alloc.

    One ``_Query`` slot per request. Re-asking the slot's own offset
    deduplicates (in flight -> wait, answered -> serve while fresh);
    asking a different offset *supersedes* the slot. An answered hit
    older than ``max_answer_age_s`` is never served. Repeated expiry
    settles as a cached miss so the scheduler can proceed locally.
    """

    def __init__(
        self,
        manager_client: KvCacheManagerClient,
        http_executor: Executor,
        instance_id: str,
        async_get_cache_location: bool,
        max_answer_age_s: float = 1.0,
        *,
        explicit_key_block_size: int = 0,
    ) -> None:
        self._manager_client = manager_client
        self._http_executor = http_executor
        self._instance_id = instance_id
        self._async_get_cache_location = async_get_cache_location
        self._max_answer_age_s = max_answer_age_s
        self._explicit_key_block_size = explicit_key_block_size
        self._lock = threading.Lock()
        # req_id -> the request's one active query slot.
        self._queries: Dict[str, _Query] = {}
        # Hits refused for age and re-fetched.
        self.stale_supersede_count = 0
        self.stale_miss_count = 0
        # Consecutive expired non-empty answers, isolated by the full query key.
        # Only a fresh answer observed by the hook breaks a streak: an answer
        # that merely lands in the slot may already be too old to serve.
        self._expired_streaks: Dict[QueryCacheKey, int] = {}

    def shutdown(self) -> None:
        pass

    @staticmethod
    def _key(request: "Request", computed_blocks: int) -> QueryCacheKey:
        return QueryCacheKey(
            req_id=request.request_id,
            query_type=QUERY_TYPE,
            # vLLM types prompt_token_ids as Optional; a live Request
            # always carries its prompt.
            token_length=len(request.prompt_token_ids or ()),
            computed_blocks=computed_blocks,
        )

    def _fetch_from_manager(
        self, request: "Request", computed_blocks: int, q: _Query
    ) -> List[dict]:
        """Run GetCacheLocation and mark the pointer exposure's conservative start."""
        with self._lock:
            # Before serialization and request flight: the manager can only
            # snapshot the location later, so this never understates its age.
            q.exposure_start = time.monotonic()
        token_ids = request.prompt_token_ids or ()
        key_size = self._explicit_key_block_size
        get_request = {
            "trace_id": request.request_id,
            "instance_id": self._instance_id,
            "query_type": QUERY_TYPE,
            "block_mask": {"offset": computed_blocks},
        }
        if key_size and len(token_ids) >= key_size:
            get_request["block_keys"] = manager_block_keys(token_ids, key_size)
        else:
            get_request["token_ids"] = list(token_ids)
        logger.debug("get_kvcache_location request: %s", get_request)
        result = self._manager_client.get_cache_location(get_request)
        logger.debug("get_kvcache_location result: %s", result)
        return result["locations"]

    def _fetch_or_miss(self, request: "Request", q: _Query) -> List[dict]:
        try:
            return self._fetch_from_manager(request, q.key.computed_blocks, q)
        except Exception as exc:
            logger.warning(
                "get_cache_location error, request_id: %s, error: %s",
                request.request_id,
                exc,
            )
            return []

    def _query_async(self, request: "Request", q: _Query) -> None:
        def run() -> None:
            locations = self._fetch_or_miss(request, q)
            with self._lock:
                if self._queries.get(request.request_id) is q:
                    q.locations = locations
                else:
                    # Superseded / consumed / invalidated meanwhile: the
                    # answer of a dead ask must never write into the new
                    # slot (late answers only win against older asks, never
                    # against newer ones).
                    logger.debug(
                        "get_cache_location answer dropped: request %s "
                        "query v%d was superseded",
                        request.request_id,
                        q.version,
                    )

        self._http_executor.submit(run)

    def get_locations_for_query(
        self, request: "Request", computed_blocks: int
    ) -> Optional[List[dict]]:
        """Ask (or re-ask) for the request's external match at this offset.

        Returns the locations when a fresh answer is already cached for
        this exact query key, None while a query is in flight for it (the
        scheduler re-asks next step), and [] when the query answered "no
        hit" (that answer never expires: it holds no pointer). An ask at a
        different offset supersedes the slot. An RPC error or an exhausted
        freshness retry budget settles the current slot as a miss, which
        lets the request compute locally.
        """
        req_id = request.request_id
        key = self._key(request, computed_blocks)
        with self._lock:
            q = self._queries.get(req_id)
            if q is not None and q.key == key:
                if q.locations is None:
                    # Same query still in flight: dedupe (the scheduler
                    # re-asks every step; the client timeout bounds it).
                    return None
                if not q.locations:
                    # No location pointer exists, so there is no staleness risk.
                    # Empty answers are retained until the query key changes.
                    self._expired_streaks.pop(key, None)
                    return q.locations
                age = (
                    time.monotonic() - q.exposure_start
                    if q.exposure_start is not None
                    else float("inf")  # no timestamp: fail closed, never serve
                )
                if age <= self._max_answer_age_s:
                    self._expired_streaks.pop(key, None)
                    return q.locations
                expired_count = self._expired_streaks.get(key, 0) + 1
                if expired_count > _MAX_STALE_RETRIES:
                    logger.error(
                        "req_id=%s expired location retry budget exhausted; "
                        "computing locally offset=%d count=%d",
                        req_id,
                        key.computed_blocks,
                        expired_count,
                    )
                    self._expired_streaks.pop(key, None)
                    self.stale_miss_count += 1
                    q.locations = []
                    return q.locations
                self.stale_supersede_count += 1
                self._expired_streaks[key] = expired_count
                logger.info(
                    "req:%s location answer expired after %.3fs from RPC "
                    "start (max %.3fs); re-querying",
                    req_id,
                    age,
                    self._max_answer_age_s,
                )
            elif q is not None:
                # A different query key starts a new streak and retires the
                # old key, so offsets and request generations cannot mix.
                self._expired_streaks.pop(q.key, None)
            # First ask, a different offset, or an expired answer: the
            # newest ask supersedes.
            q = _Query(
                key=key,
                version=q.version + 1 if q is not None else 0,
            )
            self._queries[req_id] = q

        if self._async_get_cache_location:
            self._query_async(request, q)
            return None
        locations = self._fetch_or_miss(request, q)
        with self._lock:
            if self._queries.get(req_id) is not q:
                return []
            # Inline mode has no second poll to enforce freshness. Never
            # block the scheduler on another RPC after a slow response.
            if locations and (
                q.exposure_start is None
                or time.monotonic() - q.exposure_start > self._max_answer_age_s
            ):
                self.stale_miss_count += 1
                locations = []
            self._expired_streaks.pop(key, None)
            q.locations = locations
            return locations

    def exposure_start(self, req_id: str) -> Optional[float]:
        """Return the RPC start of the query just matched by the scheduler."""
        with self._lock:
            q = self._queries.get(req_id)
            return q.exposure_start if q is not None else None

    def store_result(self, req_id: str, locations: List[dict]) -> None:
        """Overwrite the cached answer (the match hook clamps it to a
        vLLM-safe prefix before the allocation consumes it). The slot is
        necessarily the query the hook just got its answer from: the hook
        runs on the scheduler thread and only it supersedes slots."""
        with self._lock:
            q = self._queries.get(req_id)
            if q is not None:
                q.locations = locations

    def consume_locations(
        self, req_id: str
    ) -> Optional[Tuple[List[dict], int, Optional[float]]]:
        """Pop an answered query with its offset and original RPC start."""
        with self._lock:
            q = self._queries.pop(req_id, None)
            if q is not None:
                self._expired_streaks.pop(q.key, None)
            if q is None or q.locations is None:
                return None
            return q.locations, q.key.computed_blocks, q.exposure_start

    def invalidate(self, req_id: str) -> None:
        """Drop the request's query: it is going away, and any answer still
        in flight must not write into a future slot."""
        with self._lock:
            q = self._queries.pop(req_id, None)
            if q is not None:
                self._expired_streaks.pop(q.key, None)
