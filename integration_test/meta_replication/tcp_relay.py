"""Test-only TCP link isolation without changing the host's network configuration."""

import select
import socket
import threading


def _close(connection):
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    connection.close()


class TcpRelay:
    """Forward a local TCP endpoint; disconnect cuts existing and future sessions.

    This models connection loss, not a particular committed request whose reply
    was lost. Reconnect permits new sessions; interrupted sessions stay closed.
    """

    def __init__(self, target):
        self._target = target
        self._lock = threading.Lock()
        self._enabled = True
        self._stopped = False
        self._generation = 0
        self._rejected_connections = 0
        self._connections = set()
        self._workers = set()
        self._listener = socket.socket()
        try:
            self._listener.bind(("127.0.0.1", 0))
            self._listener.listen()
            self._listener.settimeout(0.1)
            self.address = self._listener.getsockname()
            self._accept_thread = threading.Thread(target=self._accept, daemon=True)
            self._accept_thread.start()
        except BaseException:
            self._listener.close()
            raise

    @property
    def endpoint(self):
        return f"{self.address[0]}:{self.address[1]}"

    @property
    def rejected_connections(self):
        with self._lock:
            return self._rejected_connections

    def disconnect(self):
        with self._lock:
            self._enabled = False
            self._generation += 1
            connections = tuple(self._connections)
        for connection in connections:
            _close(connection)

    def reconnect(self):
        with self._lock:
            if self._stopped:
                raise RuntimeError("cannot reconnect a stopped TCP relay")
            self._enabled = True

    def stop(self):
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self.disconnect()
        self._listener.close()
        self._accept_thread.join(timeout=2)
        with self._lock:
            workers = tuple(self._workers)
        for worker in workers:
            worker.join(timeout=2)
        if self._accept_thread.is_alive() or any(worker.is_alive() for worker in workers):
            raise RuntimeError("TCP relay failed to stop its workers")

    def _accept(self):
        while True:
            try:
                client, _ = self._listener.accept()
            except socket.timeout:
                with self._lock:
                    if self._stopped:
                        return
                continue
            except OSError:
                return
            with self._lock:
                if self._stopped or not self._enabled:
                    self._rejected_connections += 1
                    client.close()
                    continue
                generation = self._generation
                self._connections.add(client)
                worker = threading.Thread(target=self._forward, args=(client, generation), daemon=True)
                self._workers.add(worker)
            worker.start()

    def _forward(self, client, generation):
        upstream = None
        try:
            upstream = socket.create_connection(self._target, timeout=1)
            with self._lock:
                if self._stopped or not self._enabled or generation != self._generation:
                    return
                self._connections.add(upstream)
            client.settimeout(1)
            upstream.settimeout(1)
            while True:
                readable, _, _ = select.select((client, upstream), (), (), 0.1)
                for source in readable:
                    data = source.recv(65536)
                    if not data:
                        return
                    (upstream if source is client else client).sendall(data)
        except (OSError, ValueError):
            return
        finally:
            _close(client)
            if upstream is not None:
                _close(upstream)
            with self._lock:
                self._connections.discard(client)
                self._connections.discard(upstream)
                self._workers.discard(threading.current_thread())
