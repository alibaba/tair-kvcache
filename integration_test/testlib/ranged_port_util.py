import random
import time
import socket
import logging
import math


class AllocatedPortsHolder(object):
    def __init__(self, exclusive_socket, port_start, sockets, extra_sockets=None, extra_exclusive_sockets=None):
        self.exclusive_socket = exclusive_socket
        self.port_start = port_start
        self.port_num = len(sockets)
        self.sockets = sockets
        self.extra_sockets = list(extra_sockets or ())
        self.extra_exclusive_sockets = list(extra_exclusive_sockets or ())

    def __del__(self):
        self.release()
        logging.info(f'__del__ for ports {self.get_ports()}')

    def release(self):
        self.release_socket()
        self.do_release(self.exclusive_socket)
        self.exclusive_socket = None
        for s in self.extra_exclusive_sockets:
            self.do_release(s)
        self.extra_exclusive_sockets = []

    def nums(self):
        return self.port_num

    def get_ports(self):
        return list(range(self.port_start, self.port_start + self.nums()))

    def release_socket(self):
        sockets = self.sockets + self.extra_sockets
        self.sockets = []
        self.extra_sockets = []
        sockets and logging.info(f'release socket for ports {self.get_ports()}')
        for s in sockets:
            self.do_release(s)

    @staticmethod
    def do_release(s):
        if s:
            try:
                s.shutdown()
            except BaseException:
                pass
            try:
                s.close()
            except BaseException:
                pass


class RangedPortUtil(object):
    def __init__(self, range_from, range_to):
        self.range_from = range_from or 10000
        self.range_to = range_to or 32767

    def get_unused_ports(self, num, retry=20, extra_exclusive_offsets=(), extra_port_offsets=()):
        num += 1  # One guard socket remains held after the service sockets are released.
        assert num > 0
        assert self.range_from <= self.range_to - (num - 1)
        last_block = (self.range_to - self.range_from - (num - 1)) // num
        for attempt in range(retry):
            # Select a complete aligned block, including the inclusive upper bound.
            port = random.randint(0, last_block) * num + self.range_from
            sockets = []
            extra_exclusives = []
            extra_sockets = []
            for offset in range(num):
                s = self.listen_port(port + offset)
                if not s:
                    break
                sockets.append(s)
            if len(sockets) == num:
                for offset in extra_exclusive_offsets:
                    s = self.listen_port(port + offset)
                    if not s:
                        break
                    extra_exclusives.append(s)
            if len(sockets) == num and len(extra_exclusives) == len(extra_exclusive_offsets):
                for offset in extra_port_offsets:
                    s = self.listen_port(port + offset)
                    if not s:
                        break
                    extra_sockets.append(s)
            holder = AllocatedPortsHolder(sockets[0] if sockets else None, port + 1, sockets[1:],
                                          extra_sockets, extra_exclusives)
            if (len(sockets) == num and len(extra_exclusives) == len(extra_exclusive_offsets) and
                    len(extra_sockets) == len(extra_port_offsets)):
                logging.info(f'hold socket for ports {holder.get_ports()}')
                return holder
            holder.release()
            if attempt + 1 < retry:
                time.sleep(1)
        raise RuntimeError(f'cannot reserve {num - 1} service ports in '
                           f'[{self.range_from}, {self.range_to}] after {retry} attempts')

    def listen_port(self, port):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("0.0.0.0", port))
            return s
        except OSError as e:
            logging.info("port [%d] already in use, retry" % port)
            s.close()
        return None
