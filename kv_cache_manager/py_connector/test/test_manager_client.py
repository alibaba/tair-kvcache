"""Unit tests for KvCacheManagerClient leader discovery."""

import json
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import requests
from requests.adapters import BaseAdapter

from kv_cache_manager.py_connector.common.manager_client import (
    KvCacheManagerClient,
    KvCacheManagerHTTPError,
    KvCacheManagerProtocolError,
    WriteCleanupExpired,
)
from kv_cache_manager.py_connector.common.service_discovery import ServiceEndpoint


def _ok_response_json(data=None):
    """Build a standard OK response dict."""
    resp = {"header": {"status": {"code": "OK", "message": ""}}}
    if data:
        resp.update(data)
    return resp


def _cluster_info_response(host="10.0.0.1", port=8080):
    """Build a GetClusterInfo OK response with leader endpoint."""
    return {
        "header": {"status": {"code": "OK", "message": ""}},
        "self_node_id": "node-1",
        "leader_node_id": "node-0",
        "leader_endpoint": {
            "node_id": "node-0",
            "host": host,
            "meta_http_port": port,
            "meta_rpc_port": 50051,
        },
    }


def _not_leader_response():
    """Build a SERVER_NOT_LEADER response."""
    return {
        "header": {
            "status": {
                "code": "SERVER_NOT_LEADER",
                "message": "Current node is not the leader",
            }
        }
    }


def _make_mock_response(json_data, status_code=200):
    """Create a mock requests.Response."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_data
    return mock_resp


class TestServiceDiscoveryInit(unittest.TestCase):
    """Tests for resolving manager service-discovery URLs."""

    def test_static_url_resolves_before_api_request(self):
        client = KvCacheManagerClient(
            "static://10.0.0.1:8080,10.0.0.2:9090",
            auto_discover_leader=False,
        )
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
            self.assertIsNotNone(client._service_discovery)

            client.session.post = MagicMock(
                return_value=_make_mock_response(_ok_response_json())
            )
            client.register_instance({"trace_id": "test"})
            client.session.post.assert_called_once()
            self.assertEqual(
                client.session.post.call_args[0][0],
                "http://10.0.0.1:8080/api/registerInstance",
            )
        finally:
            client.close()

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    def test_direct_https_url_bypasses_service_discovery(self, mock_create):
        client = KvCacheManagerClient("https://manager.example.test:8443/")
        try:
            self.assertEqual(client.base_url, "https://manager.example.test:8443")
            self.assertIsNone(client._service_discovery)
            mock_create.assert_not_called()
        finally:
            client.close()

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    def test_unavailable_discovery_implementation_fails_fast(self, mock_create):
        mock_create.return_value = None
        with self.assertRaisesRegex(ValueError, "failed to create service discovery"):
            KvCacheManagerClient("custom://manager-service")

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    @patch("kv_cache_manager.py_connector.common.manager_client.requests.Session")
    def test_discovery_factory_exception_closes_session(
        self,
        mock_session_cls,
        mock_create,
    ):
        session = MagicMock()
        mock_session_cls.return_value = session
        mock_create.side_effect = RuntimeError("discovery plugin failed")

        with self.assertRaisesRegex(RuntimeError, "discovery plugin failed"):
            KvCacheManagerClient("custom://manager-service")

        session.close.assert_called_once_with()

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    @patch("kv_cache_manager.py_connector.common.manager_client.requests.Session")
    def test_discovery_post_resolution_exception_rolls_back_all_resources(
        self,
        mock_session_cls,
        mock_create,
    ):
        session = MagicMock()
        mock_session_cls.return_value = session
        discovery = MagicMock()
        discovery.get_one_endpoint.return_value = ServiceEndpoint(
            ip="10.0.0.1",
            port=8080,
            host="10.0.0.1:8080",
        )
        discovery.get_type.side_effect = RuntimeError("discovery metadata failed")
        mock_create.return_value = discovery

        with self.assertRaisesRegex(RuntimeError, "discovery metadata failed"):
            KvCacheManagerClient("custom://manager-service")

        session.close.assert_called_once_with()
        discovery.close.assert_called_once_with()

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    def test_empty_discovery_result_fails_fast_and_closes(self, mock_create):
        discovery = MagicMock()
        discovery.get_one_endpoint.return_value = None
        mock_create.return_value = discovery

        with self.assertRaisesRegex(RuntimeError, "returned no manager endpoints"):
            KvCacheManagerClient("custom://manager-service")

        discovery.close.assert_called_once_with()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_leader_discovery_uses_fresh_service_endpoint(self, mock_post):
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.99", 9090)
        )
        client = KvCacheManagerClient(
            "static://10.0.0.1:8080,10.0.0.2:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
        )
        try:
            self.assertEqual(client.base_url, "http://10.0.0.99:9090")
            self.assertEqual(
                mock_post.call_args[0][0],
                "http://10.0.0.2:8080/api/getClusterInfo",
            )

            mock_post.reset_mock()
            mock_post.return_value = _make_mock_response(
                _cluster_info_response("10.0.0.50", 7070)
            )
            self.assertTrue(client._refresh_manager_route())
            self.assertEqual(
                mock_post.call_args[0][0],
                "http://10.0.0.1:8080/api/getClusterInfo",
            )
            self.assertEqual(client.base_url, "http://10.0.0.50:7070")
        finally:
            client.close()

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    def test_close_releases_service_discovery(self, mock_create):
        discovery = MagicMock()
        discovery.get_one_endpoint.return_value = ServiceEndpoint(
            ip="10.0.0.1",
            port=8080,
            host="10.0.0.1:8080",
        )
        discovery.get_type.return_value = "Test"
        mock_create.return_value = discovery

        client = KvCacheManagerClient("custom://manager-service")
        client.close()
        client.close()

        discovery.close.assert_called_once_with()


class TestRequestTimeout(unittest.TestCase):
    """Tests for the configurable Manager HTTP request timeout."""

    def test_non_positive_timeout_is_rejected(self):
        for timeout in (0, -1):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    KvCacheManagerClient(
                        "http://10.0.0.1:8080",
                        request_timeout_seconds=timeout,
                    )

    def test_connector_config_forwards_request_timeout(self):
        client = KvCacheManagerClient.from_connector_config(
            {
                "manager_uri": "http://10.0.0.1:8080",
                "instance_id": "connector-instance",
                "request_timeout_seconds": 3.5,
            }
        )
        try:
            self.assertEqual(client._instance_id, "connector-instance")
            self.assertEqual(client._request_timeout_seconds, 3.5)
        finally:
            client.close()

    def test_connector_config_uses_request_timeout_default(self):
        client = KvCacheManagerClient.from_connector_config(
            {
                "manager_uri": "http://10.0.0.1:8080",
            }
        )
        try:
            self.assertEqual(client._request_timeout_seconds, 1.0)
        finally:
            client.close()

    def test_api_request_uses_configured_timeout(self):
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            request_timeout_seconds=1.5,
        )
        client.session.post = MagicMock(
            return_value=_make_mock_response(_ok_response_json())
        )

        try:
            client.register_instance({"trace_id": "test"})
        finally:
            client.close()

        self.assertEqual(client.session.post.call_args.kwargs["timeout"], 1.5)

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_leader_discovery_uses_dedicated_timeout(self, mock_post):
        mock_post.return_value = _make_mock_response(_cluster_info_response())
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
            request_timeout_seconds=2.5,
        )

        try:
            self.assertEqual(mock_post.call_args.kwargs["timeout"], 5.0)
        finally:
            client.close()


class TestResponseClassification(unittest.TestCase):
    """Transport/protocol failures must be distinct from Manager business errors."""

    def setUp(self):
        self.client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=False,
        )

    def tearDown(self):
        self.client.close()

    def test_non_200_response_is_transport_failure(self):
        self.client.session.post = MagicMock(
            return_value=_make_mock_response({}, status_code=503)
        )

        with self.assertRaises(requests.HTTPError):
            self.client.register_instance({"trace_id": "test"})

    def test_non_json_http_error_preserves_response(self):
        for check_response in (True, False):
            with self.subTest(check_response=check_response):
                response = requests.Response()
                response.status_code = 502
                response._content = b"<html>Bad Gateway</html>"
                self.client.session.post = MagicMock(return_value=response)

                with self.assertRaises(requests.HTTPError) as caught:
                    self.client.register_instance(
                        {"trace_id": "test"}, check_response=check_response
                    )

                self.assertIs(caught.exception.response, response)
                self.client.session.post.assert_called_once()

    def test_non_json_success_is_protocol_failure(self):
        for check_response in (True, False):
            for body in (b"", b"<html>Bad Gateway</html>", b'{"header":'):
                with self.subTest(check_response=check_response, body=body):
                    response = requests.Response()
                    response.status_code = 200
                    response._content = body
                    self.client.session.post = MagicMock(return_value=response)

                    with self.assertRaises(KvCacheManagerProtocolError) as caught:
                        self.client.register_instance(
                            {"trace_id": "test"}, check_response=check_response
                        )

                    self.assertIs(caught.exception.response, response)
                    self.assertIsInstance(caught.exception.__cause__, ValueError)
                    self.client.session.post.assert_called_once()

    def test_malformed_api_envelope_is_protocol_failure(self):
        for payload in ([], {}, {"header": {}}, {"header": {"status": {}}}):
            with self.subTest(payload=payload):
                self.client.session.post = MagicMock(
                    return_value=_make_mock_response(payload)
                )
                with self.assertRaises(KvCacheManagerProtocolError):
                    self.client.register_instance({"trace_id": "test"})

    def test_manager_business_error_keeps_assertion_contract(self):
        self.client.session.post = MagicMock(
            return_value=_make_mock_response(
                {
                    "header": {
                        "status": {
                            "code": "INVALID_ARGUMENT",
                            "message": "bad request",
                        }
                    }
                }
            )
        )

        with self.assertRaises(AssertionError) as caught:
            self.client.register_instance({"trace_id": "test"})
        self.assertNotIsInstance(caught.exception, requests.RequestException)

    def test_check_response_false_still_validates_transport_and_envelope(self):
        for response, error_type in (
            (_make_mock_response({}, status_code=503), requests.HTTPError),
            (_make_mock_response([]), KvCacheManagerProtocolError),
        ):
            with self.subTest(error_type=error_type.__name__):
                self.client.session.post = MagicMock(return_value=response)
                with self.assertRaises(error_type):
                    self.client.report_event(
                        {"trace_id": "test"},
                        check_response=False,
                    )


class TestLeaderDiscoveryInit(unittest.TestCase):
    """Tests for leader discovery during __init__."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_discovers_leader_and_switches(self, mock_post):
        """Init should discover leader via getClusterInfo and switch base_url."""
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.99", 9090)
        )

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.99:9090")
            self.assertEqual(client._discovery_url, "http://10.0.0.1:8080")
            mock_post.assert_called_once()
            call_url = mock_post.call_args[0][0]
            self.assertIn("/api/getClusterInfo", call_url)
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_discovery_includes_instance_id(self, mock_post):
        """Discovery request should include instance_id in the request body."""
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.99", 9090)
        )

        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            instance_id="my-instance-123",
            auto_discover_leader=True,
        )
        try:
            mock_post.assert_called_once()
            call_kwargs = mock_post.call_args[1]
            self.assertEqual(call_kwargs["json"]["instance_id"], "my-instance-123")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_already_leader_no_switch(self, mock_post):
        """If initial address is already the leader, base_url stays the same."""
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_404_keeps_original_url(self, mock_post):
        """Old server returning 404 should keep original base_url."""
        mock_post.return_value = _make_mock_response({}, status_code=404)

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_connection_error_keeps_original_url(self, mock_post):
        """ConnectionError during init discovery should keep original base_url."""
        mock_post.side_effect = requests.ConnectionError("Connection refused")

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_empty_leader_endpoint_keeps_original(self, mock_post):
        """Response with empty leader_endpoint should keep original base_url."""
        resp_data = {
            "header": {"status": {"code": "OK", "message": ""}},
            "self_node_id": "node-1",
            "leader_node_id": "",
        }
        mock_post.return_value = _make_mock_response(resp_data)

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_leader_endpoint_missing_host(self, mock_post):
        """leader_endpoint with missing host should keep original base_url."""
        resp_data = {
            "header": {"status": {"code": "OK", "message": ""}},
            "leader_endpoint": {
                "node_id": "node-0",
                "host": "",
                "meta_http_port": 8080,
            },
        }
        mock_post.return_value = _make_mock_response(resp_data)

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        finally:
            client.close()

    def test_init_auto_discover_disabled(self):
        """auto_discover_leader=False should not start discovery or background thread."""
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080", auto_discover_leader=False
        )
        try:
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
            self.assertIsNone(client._refresh_thread)
            self.assertFalse(client._auto_discover_leader)
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_init_starts_background_thread(self, mock_post):
        """auto_discover_leader=True should start a daemon background thread."""
        mock_post.return_value = _make_mock_response(_cluster_info_response())

        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        try:
            self.assertIsNotNone(client._refresh_thread)
            self.assertTrue(
                client._refresh_thread.is_alive()  # ty: ignore[unresolved-attribute]
            )
            self.assertTrue(client._refresh_thread.daemon)  # ty: ignore[unresolved-attribute]
        finally:
            client.close()


class TestLeaderDiscoveryResponses(unittest.TestCase):
    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_malformed_response_preserves_route_and_allows_recovery(self, mock_post):
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.99", 9090)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
        )
        self.addCleanup(client.close)

        for payload in (
            None,
            [],
            "unavailable",
            {},
            {"header": None},
            {"header": []},
            {"header": {"status": None}},
            {"header": {"status": "OK"}},
            {"header": {"status": {}}},
            _ok_response_json({"leader_endpoint": "10.0.0.50:7070"}),
            _ok_response_json({"leader_endpoint": ["10.0.0.50", 7070]}),
        ):
            with self.subTest(payload=payload):
                mock_post.return_value = _make_mock_response(payload)
                self.assertFalse(client._refresh_manager_route())
                self.assertEqual(client.base_url, "http://10.0.0.99:9090")

        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.50", 7070)
        )
        self.assertTrue(client._refresh_manager_route())
        self.assertEqual(client.base_url, "http://10.0.0.50:7070")

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_malformed_discovery_does_not_mask_not_leader_status(self, mock_post):
        mock_post.return_value = _make_mock_response(_cluster_info_response())
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
            leader_retry_base_interval_seconds=0,
        )
        self.addCleanup(client.close)
        client.session.post = MagicMock(
            return_value=_make_mock_response(_not_leader_response())
        )
        mock_post.return_value = _make_mock_response({"header": None})

        result = client.register_instance({"trace_id": "test"}, check_response=False)

        self.assertEqual(result["header"]["status"]["code"], "SERVER_NOT_LEADER")
        self.assertEqual(client.base_url, "http://10.0.0.1:8080")
        client.session.post.assert_called_once()


class TestDiscoveryAlwaysUsesSeedUrl(unittest.TestCase):
    """Tests that discovery always queries _discovery_url, never the current base_url."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_discover_uses_discovery_url_not_base_url(self, mock_post):
        """After switching to leader, re-discovery should still query the seed url."""
        # Init: discover leader, switch base_url to 10.0.0.99:9090
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.99", 9090)
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)
        self.assertEqual(client.base_url, "http://10.0.0.99:9090")
        self.assertEqual(client._discovery_url, "http://10.0.0.1:8080")

        # Reset and re-discover — should only call discovery_url (10.0.0.1:8080)
        mock_post.reset_mock()
        called_urls = []

        def capture_url(*args, **kwargs):
            called_urls.append(args[0])
            return _make_mock_response(_cluster_info_response("10.0.0.50", 7070))

        mock_post.side_effect = capture_url

        try:
            result = client._refresh_manager_route()
            self.assertTrue(result)
            self.assertEqual(client.base_url, "http://10.0.0.50:7070")
            # Only the seed discovery_url should have been called
            self.assertEqual(len(called_urls), 1)
            self.assertIn("10.0.0.1:8080", called_urls[0])
            self.assertNotIn("10.0.0.99", called_urls[0])
        finally:
            client.close()


class _OfflineAdapter(BaseAdapter):
    def __init__(self, respond):
        self._respond = respond
        self.urls = []

    def send(self, request, *args, **kwargs):
        self.urls.append(request.url)
        status, headers, body = self._respond(request)
        response = requests.Response()
        response.status_code = status
        response.headers.update(headers)
        response.url = request.url
        response.request = request
        response._content = json.dumps(body).encode()
        response._content_consumed = True
        return response

    def close(self):
        pass


class TestCleanupRedirects(unittest.TestCase):
    def _mount(self, session, respond):
        session.trust_env = False
        adapter = _OfflineAdapter(respond)
        session.mount("http://", adapter)
        return adapter

    def test_budgeted_posts_do_not_follow_307_or_308(self):
        for status in (307, 308):
            for cleanup in (False, True):
                with self.subTest(status=status, cleanup=cleanup):
                    now = 100.0

                    def respond(request):
                        nonlocal now
                        if request.url == "http://manager.invalid/api/finishWriteCache":
                            now = 103.0
                            return (
                                status,
                                {"Location": "http://other.invalid/finish"},
                                {},
                            )
                        return 200, {}, _ok_response_json()

                    client = KvCacheManagerClient("http://manager.invalid")
                    self.addCleanup(client.close)
                    adapter = self._mount(client.session, respond)
                    data = {"success_blocks": {"bool_masks": {"values": [True]}}}
                    with patch.object(time, "monotonic", side_effect=lambda: now):
                        with self.assertRaises(KvCacheManagerHTTPError) as error:
                            client.finish_write_cache(
                                data,
                                deadline=103.0,
                                cleanup_deadline=(lambda: 102.0) if cleanup else None,
                            )
                    response = error.exception.response
                    assert response is not None
                    self.assertEqual(response.status_code, status)
                    self.assertEqual(
                        adapter.urls, ["http://manager.invalid/api/finishWriteCache"]
                    )

    def test_cleanup_leader_probe_does_not_follow_307_or_308(self):
        for status in (307, 308):
            with self.subTest(status=status):
                now = 100.0

                def discover(request):
                    nonlocal now
                    if request.url.endswith("/api/getClusterInfo"):
                        now = 103.0
                        return status, {"Location": "http://other.invalid/leader"}, {}
                    return 200, {}, _cluster_info_response()

                client = KvCacheManagerClient("http://manager.invalid")
                self.addCleanup(client.close)
                client._auto_discover_leader = True
                client._leader_retry_count = 1
                finish = self._mount(
                    client.session, lambda _: (200, {}, _not_leader_response())
                )
                with requests.Session() as discovery_session:
                    probe = self._mount(discovery_session, discover)
                    with (
                        patch.object(
                            requests, "post", side_effect=discovery_session.post
                        ),
                        patch.object(time, "monotonic", side_effect=lambda: now),
                        patch.object(time, "sleep"),
                        self.assertRaisesRegex(AssertionError, "not the leader"),
                    ):
                        client.finish_write_cache({}, cleanup_deadline=lambda: 102.0)
                self.assertEqual(
                    probe.urls, ["http://manager.invalid/api/getClusterInfo"]
                )
                self.assertEqual(
                    finish.urls, ["http://manager.invalid/api/finishWriteCache"]
                )

    def test_ordinary_post_still_follows_redirects(self):
        def respond(request):
            if request.url.endswith("/api/registerInstance"):
                return 307, {"Location": "http://other.invalid/register"}, {}
            return 200, {}, _ok_response_json()

        client = KvCacheManagerClient("http://manager.invalid")
        self.addCleanup(client.close)
        adapter = self._mount(client.session, respond)
        self.assertEqual(client.register_instance({}), _ok_response_json())
        self.assertEqual(
            adapter.urls,
            [
                "http://manager.invalid/api/registerInstance",
                "http://other.invalid/register",
            ],
        )

    def test_cleanup_transport_failure_never_queues_a_deadline_free_refresh(self):
        def disconnect(_):
            raise requests.ConnectionError("request result unknown")

        client = KvCacheManagerClient("http://manager.invalid")
        self.addCleanup(client.close)
        adapter = self._mount(client.session, disconnect)
        deadline = None
        with patch.object(client, "_refresh_thread", MagicMock()):
            with self.assertRaises(requests.ConnectionError):
                client.finish_write_cache({}, cleanup_deadline=lambda: deadline)
            deadline = 102.0
            self.assertFalse(client._refresh_event.is_set())
            self.assertEqual(
                adapter.urls, ["http://manager.invalid/api/finishWriteCache"]
            )
            with self.assertRaises(requests.ConnectionError):
                client.register_instance({})
            self.assertTrue(client._refresh_event.is_set())


class TestServerNotLeaderRetry(unittest.TestCase):
    """Tests for SERVER_NOT_LEADER auto-retry in _make_api_request."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_not_leader_retry_succeeds(self, mock_discovery_post):
        """SERVER_NOT_LEADER should trigger discovery and retry, then succeed."""
        # Init discovery: already on leader
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            leader_retry_count=2,
            leader_retry_base_interval_seconds=0.001,
        )

        call_count = [0]

        def mock_session_post(url, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return _make_mock_response(_not_leader_response())
            return _make_mock_response(_ok_response_json({"result": "success"}))

        # After NOT_LEADER, discovery finds new leader
        mock_discovery_post.reset_mock()
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.2", 8080)
        )

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            result = client.register_instance({"trace_id": "test"})
            self.assertEqual(result["result"], "success")
            # First call returns NOT_LEADER, second succeeds
            self.assertEqual(call_count[0], 2)
        finally:
            client.close()

    def test_finish_write_checks_reserve_again_after_leader_refresh(self):
        for retry_time, expected in (
            (108.99, [True, False]),
            (109.0, [False, False]),
            (111.0, [False, False]),
        ):
            with self.subTest(retry_time=retry_time):
                client = KvCacheManagerClient("http://manager.invalid")
                self.addCleanup(client.close)
                client._auto_discover_leader = True
                clock = [108.9]
                masks = []

                def make_request(
                    _method, _endpoint, data, *, cleanup_deadline, allow_redirects
                ):
                    masks.append(data["success_blocks"]["bool_masks"]["values"])
                    response = (
                        _not_leader_response()
                        if len(masks) == 1
                        else _ok_response_json()
                    )
                    return _make_mock_response(response)

                def refresh(*, cleanup_deadline):
                    clock[0] = retry_time
                    return True

                payload = {"success_blocks": {"bool_masks": {"values": [True, False]}}}
                with (
                    patch.object(time, "monotonic", side_effect=lambda: clock[0]),
                    patch.object(time, "sleep"),
                    patch.object(client, "_make_request", side_effect=make_request),
                    patch.object(client, "_refresh_manager_route", side_effect=refresh),
                ):
                    client.finish_write_cache(payload, deadline=110.0)
                self.assertEqual(masks, [[True, False], expected])
                self.assertEqual(
                    payload["success_blocks"]["bool_masks"]["values"], [True, False]
                )

    def test_cleanup_budget_gates_initial_post_retries_and_inline_discovery(self):
        for cutoff, expected_post, expected_discovery in (
            ("first_post", 0, 0),
            ("not_leader", 1, 0),
            ("backoff", 1, 0),
            ("route_lock", 1, 0),
            ("discovery", 1, 1),
            ("in_flight_ok", 1, 0),
            ("in_flight_timeout", 1, 0),
            ("no_cutoff", 2, 1),
        ):
            with self.subTest(cutoff=cutoff):
                client = KvCacheManagerClient(
                    "http://manager.invalid", leader_retry_base_interval_seconds=0.01
                )
                self.addCleanup(client.close)
                client._auto_discover_leader = True
                now = 100.0
                deadline = None
                posts = []

                def expire():
                    nonlocal now, deadline
                    deadline = 102.0
                    now = deadline

                def post(url, **kwargs):
                    posts.append(url)
                    if cutoff in ("not_leader", "in_flight_ok", "in_flight_timeout"):
                        expire()
                    if cutoff == "in_flight_timeout":
                        raise requests.Timeout("request already sent")
                    if cutoff == "in_flight_ok" or len(posts) > 1:
                        return _make_mock_response(_ok_response_json())
                    return _make_mock_response(_not_leader_response())

                def discover(*args, **kwargs):
                    if cutoff == "discovery":
                        expire()
                    return _make_mock_response(_cluster_info_response())

                def sleep(seconds):
                    if cutoff == "backoff":
                        expire()

                send_request = client._make_request

                def make_request(*args, **kwargs):
                    if cutoff == "first_post":
                        expire()
                    return send_request(*args, **kwargs)

                payload = {"success_blocks": {"bool_masks": {"values": [True]}}}
                lock = MagicMock(wraps=client._route_lock)
                if cutoff == "route_lock":
                    lock.__enter__.side_effect = expire
                with (
                    patch.object(time, "monotonic", side_effect=lambda: now),
                    patch.object(time, "sleep", side_effect=sleep) as backoff,
                    patch.object(client, "_route_lock", lock),
                    patch.object(client, "_make_request", side_effect=make_request),
                    patch.object(client.session, "post", side_effect=post),
                    patch.object(requests, "post", side_effect=discover) as probe,
                ):

                    def finish():
                        return client.finish_write_cache(
                            payload, deadline=110.0, cleanup_deadline=lambda: deadline
                        )

                    if cutoff in ("in_flight_ok", "no_cutoff"):
                        self.assertEqual(finish(), _ok_response_json())
                    elif cutoff == "in_flight_timeout":
                        with self.assertRaises(requests.Timeout):
                            finish()
                    else:
                        with self.assertRaises(WriteCleanupExpired):
                            finish()
                    if cutoff in (
                        "first_post",
                        "not_leader",
                        "in_flight_ok",
                        "in_flight_timeout",
                    ):
                        backoff.assert_not_called()
                    self.assertEqual(len(posts), expected_post)
                    self.assertEqual(probe.call_count, expected_discovery)

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_not_leader_retries_exhausted(self, mock_discovery_post):
        """When all retries exhausted with NOT_LEADER, should raise AssertionError."""
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            leader_retry_count=1,
            leader_retry_base_interval_seconds=0.001,
        )

        # discovery always returns the same node (which keeps being not-leader)
        mock_discovery_post.reset_mock()
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )

        def mock_session_post(url, **kwargs):
            return _make_mock_response(_not_leader_response())

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            with self.assertRaises(AssertionError) as ctx:
                client.register_instance({"trace_id": "test"})
            self.assertIn("Current node is not the leader", str(ctx.exception))
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_not_leader_with_discover_disabled(self, mock_discovery_post):
        """With auto_discover_leader=False, NOT_LEADER should not trigger retry."""
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=False,
        )

        def mock_session_post(url, **kwargs):
            return _make_mock_response(_not_leader_response())

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            with self.assertRaises(AssertionError) as ctx:
                client.register_instance({"trace_id": "test"})
            self.assertIn("Current node is not the leader", str(ctx.exception))
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_not_leader_does_not_rotate_service_endpoint_when_disabled(
        self,
        mock_discovery_post,
    ):
        client = KvCacheManagerClient(
            "static://10.0.0.1:8080,10.0.0.2:8080",
            auto_discover_leader=False,
            min_discover_interval_seconds=0,
        )
        client.session.post = MagicMock(
            return_value=_make_mock_response(_not_leader_response())
        )

        try:
            with self.assertRaises(AssertionError):
                client.register_instance({"trace_id": "test"})
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")
            mock_discovery_post.assert_not_called()
        finally:
            client.close()


class TestConnectionErrorHandling(unittest.TestCase):
    """Tests for transport error handling and route refresh wakeup."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_connection_error_wakes_background_refresh(self, mock_discovery_post):
        """ConnectionError should set _refresh_event to wake background thread."""
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
        )

        def mock_session_post(url, **kwargs):
            raise requests.ConnectionError("Connection refused")

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            client._refresh_event.clear()

            with self.assertRaises(requests.ConnectionError):
                client.register_instance({"trace_id": "test"})

            # _refresh_event should have been set
            self.assertTrue(client._refresh_event.is_set())
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_connection_error_no_wakeup_when_disabled(self, mock_discovery_post):
        """ConnectionError with discover disabled should not touch _refresh_event."""
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=False,
        )

        def mock_session_post(url, **kwargs):
            raise requests.ConnectionError("Connection refused")

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            with self.assertRaises(requests.ConnectionError):
                client.register_instance({"trace_id": "test"})
            # _refresh_event should NOT be set
            self.assertFalse(client._refresh_event.is_set())
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_transport_error_refreshes_service_endpoint_without_leader_discovery(
        self,
        mock_discovery_post,
    ):
        for error in (
            requests.ConnectionError("Connection refused"),
            requests.Timeout("Request timed out"),
        ):
            with self.subTest(error=type(error).__name__):
                client = KvCacheManagerClient(
                    "static://10.0.0.1:8080,10.0.0.2:8080",
                    auto_discover_leader=False,
                    min_discover_interval_seconds=0,
                )
                discovery = client._service_discovery
                discovery.refresh = MagicMock(  # ty: ignore[invalid-assignment]
                    wraps=discovery.refresh  # ty: ignore[unresolved-attribute]
                )
                client.session.post = MagicMock(side_effect=error)
                route_refreshed = threading.Event()
                original_refresh = client._refresh_manager_route

                def refresh_and_signal(*args, **kwargs):
                    try:
                        return original_refresh(*args, **kwargs)
                    finally:
                        route_refreshed.set()

                client._refresh_manager_route = (  # ty: ignore[invalid-assignment]
                    refresh_and_signal
                )
                try:
                    with self.assertRaises(type(error)):
                        client.register_instance({"trace_id": "test"})

                    self.assertTrue(
                        route_refreshed.wait(timeout=5),
                        "route refresh did not finish after the transport failure",
                    )
                    self.assertEqual(client.base_url, "http://10.0.0.2:8080")
                    discovery.refresh.assert_called_once_with()  # ty: ignore[unresolved-attribute]
                    mock_discovery_post.assert_not_called()
                finally:
                    client.close()


class TestBackgroundRefresh(unittest.TestCase):
    """Tests for background leader refresh thread."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_background_refresh_updates_base_url(self, mock_post):
        """Background refresh should update base_url when leader changes."""
        # Init: current node is leader
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,  # long interval, we'll trigger manually
            min_discover_interval_seconds=0,  # disable throttle for test
        )
        self.assertEqual(client.base_url, "http://10.0.0.1:8080")

        try:
            # Change the leader
            mock_post.return_value = _make_mock_response(
                _cluster_info_response("10.0.0.2", 9090)
            )
            # Reset last discover time so min interval doesn't block
            client._last_route_refresh_time = 0

            # Trigger urgent wakeup
            client._refresh_event.set()
            # Give background thread time to process
            time.sleep(0.2)

            self.assertEqual(client.base_url, "http://10.0.0.2:9090")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_min_interval_protection(self, mock_post):
        """Min interval should delay (not skip) re-discovery, then still execute it."""
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
            min_discover_interval_seconds=0.3,  # short but nonzero
        )

        try:
            # Change the leader response
            mock_post.return_value = _make_mock_response(
                _cluster_info_response("10.0.0.99", 9090)
            )

            # Trigger urgent wakeup — min interval not yet elapsed
            client._refresh_event.set()
            time.sleep(0.05)

            # base_url should NOT have changed yet (still waiting for min interval)
            self.assertEqual(client.base_url, "http://10.0.0.1:8080")

            # After min interval elapses, the thread should complete discovery
            time.sleep(0.5)
            self.assertEqual(client.base_url, "http://10.0.0.99:9090")
        finally:
            client.close()


class TestCloseLifecycle(unittest.TestCase):
    """Tests for proper cleanup on close()."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_close_stops_background_thread(self, mock_post):
        """close() should stop the background refresh thread."""
        mock_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)

        self.assertTrue(client._refresh_thread.is_alive())  # ty: ignore[unresolved-attribute]
        client.close()
        self.assertFalse(client._refresh_thread.is_alive())  # ty: ignore[unresolved-attribute]
        self.assertTrue(client._closed.is_set())

    def test_close_without_discovery(self):
        """close() should work fine when auto_discover_leader=False."""
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080", auto_discover_leader=False
        )
        client.close()  # Should not raise
        self.assertTrue(client._closed.is_set())

    @patch(
        "kv_cache_manager.py_connector.common.manager_client.create_service_discovery"
    )
    @patch("kv_cache_manager.py_connector.common.manager_client.requests.Session")
    def test_refresh_thread_start_failure_rolls_back_resources(
        self,
        mock_session_cls,
        mock_create_discovery,
    ):
        session = MagicMock()
        mock_session_cls.return_value = session
        discovery = MagicMock()
        discovery.get_one_endpoint.return_value = ServiceEndpoint(
            ip="10.0.0.1",
            port=8080,
            host="10.0.0.1:8080",
        )
        discovery.get_type.return_value = "Test"
        mock_create_discovery.return_value = discovery

        with patch(
            "kv_cache_manager.py_connector.common.manager_client.threading.Thread.start",
            side_effect=RuntimeError("thread admission failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "thread admission failed"):
                KvCacheManagerClient(
                    "custom://manager-service",
                    auto_discover_leader=False,
                )

        session.close.assert_called_once_with()
        discovery.close.assert_called_once_with()

    def test_close_defers_discovery_cleanup_until_refresh_worker_exits(self):
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=False,
        )
        discovery = MagicMock()
        client._service_discovery = discovery
        worker_entered = threading.Event()
        release_worker = threading.Event()

        def blocked_refresh_worker():
            try:
                worker_entered.set()
                release_worker.wait(timeout=5)
            finally:
                client._close_deferred_service_discovery()

        refresh_thread = threading.Thread(target=blocked_refresh_worker)
        client._refresh_thread = refresh_thread
        refresh_thread.start()
        self.assertTrue(worker_entered.wait(timeout=1))

        with patch.object(refresh_thread, "join", return_value=None):
            client.close()

        discovery.close.assert_not_called()
        release_worker.set()
        refresh_thread.join(timeout=1)
        self.assertFalse(refresh_thread.is_alive())
        discovery.close.assert_called_once_with()

        client.close()
        discovery.close.assert_called_once_with()


class TestThreadSafety(unittest.TestCase):
    """Tests for thread-safe Manager route refresh dedup."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_concurrent_discover_dedup(self, mock_post):
        """Concurrent Manager route refresh calls should dedup via lock."""
        actual_discover_count = [0]

        def slow_post(*args, **kwargs):
            actual_discover_count[0] += 1
            time.sleep(0.05)  # simulate slow network
            return _make_mock_response(_cluster_info_response("10.0.0.99", 9090))

        mock_post.side_effect = slow_post

        client = KvCacheManagerClient(
            "http://10.0.0.1:8080",
            auto_discover_leader=True,
            discovery_refresh_interval_seconds=60,
        )

        try:
            # Reset for the concurrent test
            actual_discover_count[0] = 0
            client.base_url = "http://10.0.0.1:8080"  # reset to trigger discovery

            # Launch many threads that all refresh the Manager route.
            threads = []
            results = []
            lock = threading.Lock()

            def do_discover():
                result = client._refresh_manager_route()
                with lock:
                    results.append(result)

            for _ in range(10):
                t = threading.Thread(target=do_discover)
                threads.append(t)

            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

            # All should have succeeded
            self.assertTrue(all(results))
            # But the actual HTTP call should only have happened once (or very few times)
            # due to the snapshot-check dedup in _refresh_manager_route
            self.assertLessEqual(actual_discover_count[0], 2)
        finally:
            client.close()


class TestGetClusterInfoPublicApi(unittest.TestCase):
    """Tests for the public get_cluster_info() method."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_get_cluster_info_returns_response(self, mock_discovery_post):
        """get_cluster_info() should return cluster info response."""
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)

        expected = _cluster_info_response("10.0.0.1", 8080)

        def mock_session_post(url, **kwargs):
            return _make_mock_response(expected)

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            result = client.get_cluster_info({"trace_id": "test"})
            self.assertEqual(result["leader_node_id"], "node-0")
            self.assertIn("leader_endpoint", result)
        finally:
            client.close()


class TestMetaServiceApiWrappers(unittest.TestCase):
    """Tests for MetaService API wrappers not covered by integration-style tests."""

    def test_start_write_retries_only_connect_timeout_with_same_request(self):
        client = KvCacheManagerClient(
            "http://manager.test:8080", auto_discover_leader=False
        )
        self.addCleanup(client.close)
        post = MagicMock(
            side_effect=[
                requests.ConnectTimeout(),
                _make_mock_response(_ok_response_json()),
            ]
        )
        with patch.object(client.session, "post", post):
            client.start_write_cache({"trace_id": "same-write"})
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[0], post.call_args_list[1])
        post = MagicMock(side_effect=requests.ReadTimeout)
        with (
            patch.object(client.session, "post", post),
            self.assertRaises(requests.ReadTimeout),
        ):
            client.start_write_cache({"trace_id": "unknown-write"})
        post.assert_called_once()

    def test_start_write_sends_existing_key_metadata_through_http(self):
        client = KvCacheManagerClient(
            "http://manager.test:8080", auto_discover_leader=False
        )
        try:
            client.session.post = MagicMock(
                return_value=_make_mock_response(_ok_response_json())
            )
            request = {
                "trace_id": "consume",
                "instance_id": "shared",
                "block_keys": [1, 2],
                "cache_key_metas": ["UAA=", "RA=="],
                "refresh_existing_key_meta": "UAA=",
            }
            self.assertEqual(
                client.start_write_cache(request)["header"]["status"]["code"], "OK"
            )
            self.assertEqual(
                client.session.post.call_args[0][0],
                "http://manager.test:8080/api/startWriteCache",
            )
            self.assertEqual(client.session.post.call_args.kwargs["json"], request)
        finally:
            client.close()

    @patch.object(KvCacheManagerClient, "_make_api_request")
    def test_report_event_forwards_request(self, mock_make_api_request):
        """report_event() should forward the request to reportEvent unchanged."""
        mock_make_api_request.return_value = _ok_response_json()
        client = KvCacheManagerClient("http://10.0.0.1:8080")
        self.addCleanup(client.close)
        request = {
            "trace_id": "report-1",
            "instance_id": "instance-1",
            "host_ip_port": "10.0.0.2:9600",
            "storage_type": "ST_EVENT_REPORT_L2",
            "events": [
                {
                    "event_type": "EVENT_HEARTBEAT",
                    "heartbeat": {"system_status": {"version": "v6d_1.0"}},
                }
            ],
        }

        result = client.report_event(request, check_response=False)
        self.assertEqual(result["header"]["status"]["code"], "OK")
        mock_make_api_request.assert_called_once_with(
            "/api/reportEvent", request, False
        )

    @patch.object(KvCacheManagerClient, "_make_api_request")
    def test_get_cache_locations_by_backend_forwards_request(
        self, mock_make_api_request
    ):
        """Backend-aware lookup should use getCacheLocationsByBackend."""
        mock_make_api_request.return_value = _ok_response_json({"key_locations": []})
        client = KvCacheManagerClient("http://10.0.0.1:8080")
        self.addCleanup(client.close)
        request = {
            "trace_id": "lookup-1",
            "instance_id": "instance-1",
            "query_type": "QT_BATCH_GET",
            "block_keys": [123],
            "backend_selectors": [
                {
                    "backend_type": "ST_EVENT_REPORT_L2",
                    "strategy": "LSS_V6D_PREFIX",
                }
            ],
        }

        result = client.get_cache_locations_by_backend(request)
        self.assertEqual(result["key_locations"], [])
        mock_make_api_request.assert_called_once_with(
            "/api/getCacheLocationsByBackend", request, True
        )

    @patch.object(KvCacheManagerClient, "_make_api_request")
    def test_get_cache_meta_forwards_request(self, mock_make_api_request):
        """get_cache_meta() should forward metadata queries unchanged."""
        mock_make_api_request.return_value = _ok_response_json(
            {"locations": [], "metas": []}
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080")
        self.addCleanup(client.close)
        request = {
            "trace_id": "meta-1",
            "instance_id": "instance-1",
            "block_keys": [123],
            "detail_level": 1,
        }

        result = client.get_cache_meta(request)
        self.assertEqual(result["locations"], [])
        self.assertEqual(result["metas"], [])
        mock_make_api_request.assert_called_once_with(
            "/api/getCacheMeta", request, True
        )

    @patch.object(KvCacheManagerClient, "_make_api_request")
    def test_get_cache_location_len_forwards_request(self, mock_make_api_request):
        """get_cache_location_len() should use getCacheLocationLen."""
        mock_make_api_request.return_value = _ok_response_json(
            {"cache_location_len": 2}
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080")
        self.addCleanup(client.close)
        request = {
            "trace_id": "location-len-1",
            "instance_id": "instance-1",
            "query_type": "QT_BATCH_GET",
            "block_keys": [123, 456],
        }

        result = client.get_cache_location_len(request, check_response=False)
        self.assertEqual(result["cache_location_len"], 2)
        mock_make_api_request.assert_called_once_with(
            "/api/getCacheLocationLen", request, False
        )


class TestNormalApiStillWorks(unittest.TestCase):
    """Regression tests: normal API calls should still work unchanged."""

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_register_instance_ok(self, mock_discovery_post):
        """register_instance should work normally with leader discovery enabled."""
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)

        ok_resp = _ok_response_json({"storage_configs": []})

        def mock_session_post(url, **kwargs):
            return _make_mock_response(ok_resp)

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            result = client.register_instance({"trace_id": "t1"})
            self.assertEqual(result["header"]["status"]["code"], "OK")
        finally:
            client.close()

    def test_api_works_without_discovery(self):
        """API calls should work with auto_discover_leader=False."""
        client = KvCacheManagerClient(
            "http://10.0.0.1:8080", auto_discover_leader=False
        )

        ok_resp = _ok_response_json({"locations": []})

        def mock_session_post(url, **kwargs):
            return _make_mock_response(ok_resp)

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            result = client.get_cache_location({"trace_id": "t1"})
            self.assertEqual(result["header"]["status"]["code"], "OK")
        finally:
            client.close()

    @patch("kv_cache_manager.py_connector.common.manager_client.requests.post")
    def test_check_response_false_returns_raw(self, mock_discovery_post):
        """check_response=False should return raw response even on error."""
        mock_discovery_post.return_value = _make_mock_response(
            _cluster_info_response("10.0.0.1", 8080)
        )
        client = KvCacheManagerClient("http://10.0.0.1:8080", auto_discover_leader=True)

        error_resp = {
            "header": {
                "status": {"code": "INTERNAL_ERROR", "message": "something broke"}
            }
        }

        def mock_session_post(url, **kwargs):
            return _make_mock_response(error_resp)

        try:
            client.session.post = (  # ty: ignore[invalid-assignment]
                mock_session_post
            )
            result = client.register_instance({"trace_id": "t1"}, check_response=False)
            self.assertEqual(result["header"]["status"]["code"], "INTERNAL_ERROR")
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
