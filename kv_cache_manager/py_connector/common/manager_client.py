import random
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional

import requests

from kv_cache_manager.py_connector.common.logger import logger
from kv_cache_manager.py_connector.common.service_discovery import (
    ServiceDiscovery,
    ServiceEndpoint,
)
from kv_cache_manager.py_connector.common.service_discovery_factory import (
    create_service_discovery,
)

_LEADER_DISCOVERY_TIMEOUT_SECONDS = 5.0


class KvCacheManagerHTTPError(requests.HTTPError, AssertionError):
    """A non-200 Manager response, compatible with the legacy assertion API."""


class KvCacheManagerProtocolError(requests.RequestException, AssertionError):
    """The Manager returned HTTP 200 with a malformed API envelope."""


class WriteCleanupExpired(RuntimeError):
    """The local shutdown window has closed for new Manager requests."""


def _cleanup_seconds_left(deadline: Optional[Callable[[], Optional[float]]]) -> float:
    end = deadline() if deadline is not None else None
    if end is None:
        return float("inf")
    remaining = end - time.monotonic()
    if remaining <= 0:
        raise WriteCleanupExpired("Manager write cleanup deadline reached")
    return remaining


class KvCacheManagerClient:
    @classmethod
    def from_connector_config(cls, config: Mapping[str, Any]) -> "KvCacheManagerClient":
        """Create a client from the shared connector configuration surface."""
        return cls(
            config["manager_uri"],
            instance_id=config.get("instance_id", ""),
            auto_discover_leader=config.get("auto_discover_leader", False),
            leader_retry_count=config.get("leader_retry_count", 1),
            leader_retry_base_interval_seconds=config.get(
                "leader_retry_base_interval_seconds", 0.005
            ),
            discovery_refresh_interval_seconds=config.get(
                "discovery_refresh_interval_seconds", 30
            ),
            min_discover_interval_seconds=config.get(
                "min_discover_interval_seconds", 1
            ),
            request_timeout_seconds=config.get("request_timeout_seconds", 1.0),
        )

    def __init__(
        self,
        base_url: str,
        *,
        instance_id: str = "",
        auto_discover_leader: bool = False,
        leader_retry_count: int = 1,
        leader_retry_base_interval_seconds: float = 0.005,
        discovery_refresh_interval_seconds: float = 30,
        min_discover_interval_seconds: float = 1,
        request_timeout_seconds: float = 1.0,
    ) -> None:
        """
        Args:
            base_url: Manager HTTP(S) address or a service-discovery URL. When
                auto_discover_leader is enabled, leader discovery always starts from
                this entry point instead of the current leader.
            request_timeout_seconds: Timeout in seconds for regular Manager HTTP
                requests. Defaults to 1 second. Leader discovery keeps its dedicated
                5-second timeout.
        """
        self._request_timeout_seconds = float(request_timeout_seconds)
        if self._request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")

        self.session = requests.Session()
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        self._resource_lock = threading.Lock()
        self._session_close_claimed = False
        self._service_discovery_close_claimed = False
        self._service_discovery_close_deferred = False
        self._refresh_worker_cleanup_reached = False
        # Constructor rollback uses the normal close path, so initialize its
        # synchronization fields before invoking any discovery plugin code.
        self._refresh_event = threading.Event()
        self._closed = threading.Event()
        self._refresh_thread = None

        # Resolve service-discovery URLs before issuing any HTTP requests. Keep the
        # discovery object alive so each leader refresh can start from a fresh endpoint.
        self._service_discovery: Optional[ServiceDiscovery] = None
        resolved_url = base_url
        try:
            if not self._is_http_url(base_url):
                self._service_discovery = create_service_discovery(base_url)
                if self._service_discovery is None:
                    raise ValueError(
                        f"failed to create service discovery from manager address {base_url!r}"
                    )
                endpoint = self._service_discovery.get_one_endpoint()
                if endpoint is None:
                    raise RuntimeError(
                        f"service discovery returned no manager endpoints for {base_url!r}"
                    )

                resolved_url = self._endpoint_url(endpoint)
                logger.info(
                    "Service discovery (%s) resolved manager endpoint: %s",
                    self._service_discovery.get_type(),
                    resolved_url,
                )
        except BaseException:
            self._rollback_construction()
            raise

        self.base_url = resolved_url.rstrip("/")

        # Manager route settings
        self._instance_id = instance_id
        # Immutable fallback address used when service discovery cannot return a fresh
        # endpoint. For a direct HTTP URL, this remains the stable discovery seed.
        self._discovery_url = self.base_url
        self._auto_discover_leader = auto_discover_leader
        self._leader_retry_count = leader_retry_count
        self._leader_retry_base_interval = leader_retry_base_interval_seconds
        self._discovery_refresh_interval = discovery_refresh_interval_seconds
        self._min_discover_interval = min_discover_interval_seconds

        self._route_lock = threading.Lock()
        self._last_route_refresh_time = 0.0  # time.monotonic()

        if self._auto_discover_leader:
            try:
                self._refresh_manager_route()
            except Exception as e:
                logger.warning(
                    "Initial leader discovery failed, keeping original base_url %s: %s",
                    self.base_url,
                    e,
                )

        # One route-refresh thread serves both modes. Leader discovery wakes
        # periodically; service-discovery-only mode waits for transport failures.
        if self._auto_discover_leader or self._service_discovery is not None:
            try:
                self._refresh_thread = threading.Thread(
                    target=self._route_refresh_loop,
                    daemon=True,
                    name="kvcm-route-refresh",
                )
                self._refresh_thread.start()
            except BaseException:
                # The caller cannot close an object whose constructor failed.
                # Roll back both resources even when OS thread admission fails.
                self._rollback_construction()
                raise

    @staticmethod
    def _is_http_url(url: str) -> bool:
        return url.startswith(("http://", "https://"))

    @staticmethod
    def _endpoint_url(endpoint: ServiceEndpoint) -> str:
        """Build a Manager URL from the host:port-only HTTP endpoint contract."""
        return f"http://{endpoint.host}"

    def _close_service_discovery(self) -> None:
        discovery = self._service_discovery
        self._service_discovery = None
        if discovery is not None:
            discovery.close()

    @staticmethod
    def _get_status_code(response_data: Mapping[str, Any]) -> Any:
        """Extract status code from a standard API response."""
        return response_data.get("header", {}).get("status", {}).get("code")

    def _refresh_manager_route(
        self,
        force_service_refresh: bool = False,
        *,
        cleanup_deadline: Optional[Callable[[], Optional[float]]] = None,
    ) -> bool:
        """Refresh the Manager route through service and optional leader discovery."""
        _cleanup_seconds_left(cleanup_deadline)
        snapshot = self.base_url
        with self._route_lock:
            _cleanup_seconds_left(cleanup_deadline)
            # Another thread already updated base_url
            if self.base_url != snapshot:
                return True

            try:
                route_url = self._resolve_discovery_url(force_service_refresh)
                if not self._auto_discover_leader:
                    if route_url != self.base_url:
                        logger.info(
                            "Service discovery refreshed manager route: %s -> %s",
                            self.base_url,
                            route_url,
                        )
                        self.base_url = route_url
                    return True
                return self._do_discover_leader(
                    route_url, cleanup_deadline=cleanup_deadline
                )
            finally:
                self._last_route_refresh_time = time.monotonic()

    def _do_discover_leader(
        self,
        url: str,
        *,
        cleanup_deadline: Optional[Callable[[], Optional[float]]] = None,
    ) -> bool:
        """Resolve and switch to the leader. Must be called under _route_lock."""
        payload = {
            "trace_id": f"leader_discovery_{time.monotonic()}",
            "instance_id": self._instance_id,
        }
        _cleanup_seconds_left(cleanup_deadline)
        try:
            resp = requests.post(
                url + "/api/getClusterInfo",
                json=payload,
                headers=self.headers,
                timeout=_LEADER_DISCOVERY_TIMEOUT_SECONDS,
                allow_redirects=cleanup_deadline is None,
            )
        except Exception as e:
            logger.warning("Leader discovery request to %s failed: %s", url, e)
            return False

        if resp.status_code != 200:
            logger.warning(
                "Leader discovery to %s returned status %d", url, resp.status_code
            )
            return False

        try:
            data = resp.json()
        except Exception as e:
            logger.warning(
                "Leader discovery response from %s is not valid JSON: %s", url, e
            )
            return False

        try:
            self._check_response(
                "/api/getClusterInfo", resp, data, check_business_status=False
            )
        except KvCacheManagerProtocolError as e:
            logger.warning("Invalid leader discovery response from %s: %s", url, e)
            return False

        if self._get_status_code(data) != "OK":
            msg = data.get("header", {}).get("status", {}).get("message", "unknown")
            logger.warning("Leader discovery from %s returned error: %s", url, msg)
            return False

        leader_ep = data.get("leader_endpoint")
        if (
            not isinstance(leader_ep, dict)
            or not leader_ep.get("host")
            or not leader_ep.get("meta_http_port")
        ):
            logger.warning(
                "Leader discovery from %s: leader_endpoint missing or incomplete", url
            )
            return False

        new_url = f"http://{leader_ep['host']}:{leader_ep['meta_http_port']}"
        if new_url != self.base_url:
            logger.info(
                "Leader discovered: switching base_url from %s to %s",
                self.base_url,
                new_url,
            )
            self.base_url = new_url
        return True

    def _resolve_discovery_url(self, force_refresh: bool = False) -> str:
        """Resolve a fresh leader-discovery seed, falling back to the initial one."""
        if self._service_discovery is not None:
            try:
                if force_refresh and not self._service_discovery.refresh():
                    logger.warning(
                        "Failed to force-refresh manager service discovery; using cached endpoints"
                    )
                endpoint = self._service_discovery.get_one_endpoint()
            except Exception as e:
                logger.warning(
                    "Failed to refresh manager endpoint through service discovery: %s",
                    e,
                )
            else:
                if endpoint is not None:
                    return self._endpoint_url(endpoint)
                logger.warning(
                    "Service discovery returned no manager endpoints; using %s",
                    self._discovery_url,
                )
        return self._discovery_url

    def _route_refresh_loop(self) -> None:
        """Background daemon for periodic leader and event-driven route refresh."""
        try:
            while not self._closed.is_set():
                timeout = (
                    self._discovery_refresh_interval
                    if self._auto_discover_leader
                    else None
                )
                refresh_requested = self._refresh_event.wait(timeout=timeout)
                self._refresh_event.clear()
                if self._closed.is_set():
                    break
                # Min interval protection: wait remaining time instead of skipping
                remaining = self._min_discover_interval - (
                    time.monotonic() - self._last_route_refresh_time
                )
                if remaining > 0:
                    if self._closed.wait(timeout=remaining):
                        break
                try:
                    self._refresh_manager_route(
                        force_service_refresh=refresh_requested,
                    )
                except Exception as e:
                    logger.warning("Background manager route refresh failed: %s", e)
        finally:
            self._close_deferred_service_discovery()

    def _make_request(
        self,
        method: str,
        endpoint: str,
        data: Optional[Mapping[str, Any]] = None,
        *,
        cleanup_deadline: Optional[Callable[[], Optional[float]]] = None,
        allow_redirects: bool = True,
    ) -> requests.Response:
        """Helper method to make HTTP requests to the service"""
        url = self.base_url + endpoint

        if method == "POST":
            _cleanup_seconds_left(cleanup_deadline)
            response = self.session.post(
                url,
                json=data,
                headers=self.headers,
                timeout=self._request_timeout_seconds,
                allow_redirects=allow_redirects and cleanup_deadline is None,
            )
        elif method == "GET":
            response = self.session.get(
                url,
                params=data,
                headers=self.headers,
                timeout=self._request_timeout_seconds,
            )
        else:
            raise ValueError(f"Unsupported HTTP method: {method}")

        return response

    @staticmethod
    def _check_http_status(endpoint: str, response: requests.Response) -> None:
        if response.status_code != 200:
            raise KvCacheManagerHTTPError(
                f"Request to {endpoint} failed with status code {response.status_code}",
                response=response,
            )

    def _check_response(
        self,
        endpoint: str,
        response: requests.Response,
        response_data: Any,
        check_business_status: bool = True,
    ) -> None:
        """Validate transport/envelope and optionally the Manager status."""
        self._check_http_status(endpoint, response)

        if not isinstance(response_data, dict):
            raise KvCacheManagerProtocolError(
                f"Response from {endpoint} is not a JSON object"
            )
        header = response_data.get("header")
        if not isinstance(header, dict):
            raise KvCacheManagerProtocolError(
                f"Response from {endpoint} missing a valid 'header' field"
            )
        status = header.get("status")
        if not isinstance(status, dict) or not status.get("code"):
            raise KvCacheManagerProtocolError(
                f"Response from {endpoint} missing a valid 'header.status' field"
            )

        if check_business_status and status["code"] != "OK":
            raise AssertionError(
                f"Request to {endpoint} failed with error: {status.get('message', '')}"
            )

    def _make_api_request(
        self,
        endpoint: str,
        data: Optional[Mapping[str, Any]] = None,
        check_response: bool = True,
        *,
        prepare_data: Optional[Callable[[], Mapping[str, Any]]] = None,
        cleanup_deadline: Optional[Callable[[], Optional[float]]] = None,
    ) -> Dict[str, Any]:
        """POST to a Manager API, preparing per-attempt data if requested."""
        retries_left = self._leader_retry_count if self._auto_discover_leader else 0

        while True:
            payload = prepare_data() if prepare_data is not None else data
            try:
                response = self._make_request(
                    "POST",
                    endpoint,
                    payload,
                    cleanup_deadline=cleanup_deadline,
                    allow_redirects=prepare_data is None,
                )
            except (requests.ConnectionError, requests.Timeout):
                # Never retry the current request after a transport failure: without
                # a response, the client cannot know whether Manager applied it, and
                # the API set includes non-idempotent writes. Refresh only benefits
                # subsequent calls.
                # The shared refresh event cannot carry a cleanup deadline,
                # even if shutdown has not installed that deadline yet.
                if self._refresh_thread is not None and cleanup_deadline is None:
                    logger.warning(
                        "Transport request to %s failed, notifying route refresh",
                        self.base_url,
                    )
                    self._refresh_event.set()
                raise

            self._check_http_status(endpoint, response)
            try:
                response_data = response.json()
            except ValueError as e:
                raise KvCacheManagerProtocolError(
                    f"Response from {endpoint} is not valid JSON",
                    response=response,
                ) from e

            # Validate transport and the common envelope before inspecting the
            # status for leader routing. This remains mandatory even when callers
            # ask to receive a non-OK business status verbatim.
            self._check_response(
                endpoint,
                response,
                response_data,
                check_business_status=False,
            )

            # SERVER_NOT_LEADER handling: rediscover leader and retry with backoff
            if (
                self._auto_discover_leader
                and self._get_status_code(response_data) == "SERVER_NOT_LEADER"
            ):
                if retries_left > 0:
                    retries_left -= 1
                    attempt = self._leader_retry_count - retries_left  # 1-based
                    sleep_time = (
                        self._leader_retry_base_interval * attempt
                        + random.uniform(0, self._leader_retry_base_interval)
                    )
                    sleep_time = min(
                        sleep_time, _cleanup_seconds_left(cleanup_deadline)
                    )
                    logger.warning(
                        "Request to %s returned SERVER_NOT_LEADER, "
                        "retrying after %.3fs (retries left: %d)",
                        endpoint,
                        sleep_time,
                        retries_left,
                    )
                    time.sleep(sleep_time)
                    if self._refresh_manager_route(cleanup_deadline=cleanup_deadline):
                        continue
                if retries_left <= 0:
                    logger.error(
                        "All leader discovery retries exhausted for %s", endpoint
                    )

            if check_response:
                self._check_response(endpoint, response, response_data)

            return response_data

    def register_instance(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Register an instance with the service"""
        return self._make_api_request("/api/registerInstance", data, check_response)

    def get_instance_info(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get information about a registered instance"""
        return self._make_api_request("/api/getInstanceInfo", data, check_response)

    def get_cache_meta(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get cache metadata for specified block keys"""
        return self._make_api_request("/api/getCacheMeta", data, check_response)

    def get_cache_location(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get cache location for specified block keys"""
        return self._make_api_request("/api/getCacheLocation", data, check_response)

    def get_cache_location_len(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get the number of cache locations matching the specified block keys"""
        return self._make_api_request("/api/getCacheLocationLen", data, check_response)

    def get_cache_locations_by_backend(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get cache locations selected independently for each storage backend."""
        return self._make_api_request(
            "/api/getCacheLocationsByBackend", data, check_response
        )

    def start_write_cache(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Start a write session, retrying one failure to connect."""
        try:
            return self._make_api_request("/api/startWriteCache", data, check_response)
        except requests.ConnectTimeout:
            # The connection never formed. A read timeout or ambiguous
            # connection error may already have created a write session.
            return self._make_api_request("/api/startWriteCache", data, check_response)

    def finish_write_cache(
        self,
        data: Mapping[str, Any],
        check_response: bool = True,
        *,
        deadline: Optional[float] = None,
        cleanup_deadline: Optional[Callable[[], Optional[float]]] = None,
    ) -> Dict[str, Any]:
        """Finish a write, checking publication and shutdown budgets independently."""
        if deadline is None:
            return self._make_api_request(
                "/api/finishWriteCache",
                data,
                check_response,
                cleanup_deadline=cleanup_deadline,
            )
        publish_until = deadline - self._request_timeout_seconds

        def prepare_data() -> Mapping[str, Any]:
            if time.monotonic() < publish_until:
                return data
            success_blocks = data["success_blocks"]
            mask = success_blocks["bool_masks"]
            return {
                **data,
                "success_blocks": {
                    **success_blocks,
                    "bool_masks": {**mask, "values": [False] * len(mask["values"])},
                },
            }

        return self._make_api_request(
            "/api/finishWriteCache",
            check_response=check_response,
            prepare_data=prepare_data,
            cleanup_deadline=cleanup_deadline,
        )

    def remove_cache(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Remove cache data for specified block keys"""
        return self._make_api_request("/api/removeCache", data, check_response)

    def report_event(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Report node, cache block, host-down, or heartbeat events."""
        return self._make_api_request("/api/reportEvent", data, check_response)

    def trim_cache(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Trim cache data based on specified strategy"""
        return self._make_api_request("/api/trimCache", data, check_response)

    def get_cluster_info(
        self, data: Mapping[str, Any], check_response: bool = True
    ) -> Dict[str, Any]:
        """Get cluster info including leader endpoint (leader discovery API)"""
        return self._make_api_request("/api/getClusterInfo", data, check_response)

    def _close_session_once(self) -> None:
        with self._resource_lock:
            if self._session_close_claimed:
                return
            self._session_close_claimed = True
        self.session.close()

    def _rollback_construction(self) -> None:
        try:
            self.close()
        except BaseException:
            logger.error(
                "Failed to release a partially constructed manager client",
                exc_info=True,
            )

    def _request_service_discovery_close(
        self, refresh_thread: Optional[threading.Thread]
    ) -> None:
        discovery = None
        with self._resource_lock:
            if (
                self._service_discovery_close_claimed
                or self._service_discovery_close_deferred
            ):
                return
            if (
                refresh_thread is not None
                and refresh_thread.is_alive()
                and not self._refresh_worker_cleanup_reached
            ):
                self._service_discovery_close_deferred = True
                return
            self._service_discovery_close_claimed = True
            discovery = self._service_discovery
            self._service_discovery = None
        if discovery is not None:
            discovery.close()

    def _close_deferred_service_discovery(self) -> None:
        discovery = None
        with self._resource_lock:
            self._refresh_worker_cleanup_reached = True
            if (
                not self._service_discovery_close_deferred
                or self._service_discovery_close_claimed
            ):
                return
            self._service_discovery_close_deferred = False
            self._service_discovery_close_claimed = True
            discovery = self._service_discovery
            self._service_discovery = None
        if discovery is not None:
            try:
                discovery.close()
            except Exception:
                logger.error(
                    "Failed to close service discovery after route-refresh exit",
                    exc_info=True,
                )

    def close(self) -> None:
        """Close the HTTP session, discovery client, and background refresh thread."""
        self._closed.set()
        self._refresh_event.set()
        refresh_thread = self._refresh_thread
        if (
            refresh_thread is not None
            and refresh_thread is not threading.current_thread()
            and refresh_thread.is_alive()
        ):
            refresh_thread.join(timeout=5)
        self._close_session_once()
        self._request_service_discovery_close(refresh_thread)
