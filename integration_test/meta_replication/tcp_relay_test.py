import socket
import socketserver
import threading
import unittest

from integration_test.meta_replication.tcp_relay import TcpRelay


class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            while True:
                data = self.request.recv(65536)
                if not data:
                    return
                self.request.sendall(data)
        except OSError:
            return


class EchoServer(socketserver.ThreadingTCPServer):
    daemon_threads = True


class TcpRelayTest(unittest.TestCase):
    def setUp(self):
        self.server = EchoServer(("127.0.0.1", 0), EchoHandler)
        self.server_thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05})
        self.server_thread.start()
        self.addCleanup(self._stop_server)
        self.relay = TcpRelay(self.server.server_address)
        self.addCleanup(self.relay.stop)

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=2)
        self.assertFalse(self.server_thread.is_alive())

    def _connect(self):
        connection = socket.create_connection(self.relay.address, timeout=2)
        self.addCleanup(connection.close)
        return connection

    def _assert_echo(self, connection, data):
        connection.sendall(data)
        received = bytearray()
        while len(received) < len(data):
            chunk = connection.recv(len(data) - len(received))
            self.assertTrue(chunk)
            received.extend(chunk)
        self.assertEqual(data, received)

    def _assert_closed(self, connection):
        try:
            self.assertEqual(b"", connection.recv(1))
        except ConnectionError:
            pass

    def test_disconnect_closes_existing_and_new_connections_then_reconnects(self):
        connection = self._connect()
        self._assert_echo(connection, b"before")
        self.relay.disconnect()
        self._assert_closed(connection)
        self._assert_closed(self._connect())

        self.relay.reconnect()
        resumed = self._connect()
        self._assert_echo(resumed, b"after")
        self._assert_closed(connection)

    def test_stop_closes_active_connections_and_is_idempotent(self):
        connection = self._connect()
        self._assert_echo(connection, b"ready")
        self.relay.stop()
        self.relay.stop()
        self._assert_closed(connection)
        with self.assertRaises(RuntimeError):
            self.relay.reconnect()
        with self.assertRaises(OSError):
            with socket.create_connection(self.relay.address, timeout=1):
                pass


if __name__ == "__main__":
    unittest.main()
