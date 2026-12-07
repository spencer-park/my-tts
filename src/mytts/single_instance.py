"""Keeps one running copy of the app; a second launch asks the first one to show its window."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

log = logging.getLogger(__name__)

_CONNECT_TIMEOUT_MS = 500


class SingleInstance(QObject):
    """Emits `activated` when another launch of the app asks this one to come to the front."""

    activated = Signal()

    def __init__(self, key: str) -> None:
        super().__init__()
        self._key = key
        self._server: QLocalServer | None = None

    def acquire(self) -> bool:
        """True if no other instance runs. Otherwise the running one is asked to show itself."""
        socket = QLocalSocket()
        socket.connectToServer(self._key)
        if socket.waitForConnected(_CONNECT_TIMEOUT_MS):
            socket.write(b"show")
            socket.waitForBytesWritten(_CONNECT_TIMEOUT_MS)
            socket.disconnectFromServer()
            return False
        QLocalServer.removeServer(self._key)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(self._key):
            log.warning("Single-instance server could not listen: %s", server.errorString())
        self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            connection = self._server.nextPendingConnection()
            connection.disconnected.connect(connection.deleteLater)
            connection.disconnectFromServer()
        self.activated.emit()
