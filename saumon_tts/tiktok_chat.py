"""Chat TikTok LIVE en lecture seule, via la bibliothèque non officielle TikTokLive.

Pas de compte TikTok nécessaire : il suffit du @pseudo. TikTokLive passe par un
service de signature gratuit (Euler Stream) limité en nombre de connexions ;
TikTok change souvent son fonctionnement, ce qui peut casser la lecture jusqu'à
une mise à jour de la bibliothèque.
"""

from __future__ import annotations

import asyncio
import logging

from .i18n import tr
from .chat_base import CONNECTED, ChatClientBase, OfflineError, make_message

log = logging.getLogger(__name__)


def parse_comment(event, channel: str):
    user = getattr(event, "user", None)
    login = (getattr(user, "display_id", None) or getattr(user, "unique_id", None) or "") if user else ""
    name = (getattr(user, "nickname", None) or login) if user else ""
    if not login:
        return None
    roles = set()
    ident = getattr(event, "user_identity", None)
    if ident is not None:
        if getattr(ident, "is_anchor", False):
            roles.add("broadcaster")
        if getattr(ident, "is_moderator_of_anchor", False):
            roles.add("moderator")
        if getattr(ident, "is_subscriber_of_anchor", False):
            roles.add("subscriber")
    try:
        if user is not None and getattr(user, "is_moderator", False):
            roles.add("moderator")
    except Exception:
        pass
    if login.lower() == channel:
        roles.add("broadcaster")
    return make_message("tiktok", login, name, getattr(event, "content", "") or "", channel, roles)


class TikTokChatClient(ChatClientBase):
    platform = "tiktok"
    label = "TikTok"
    offline_retry_s = 60.0  # le service de signature gratuit limite les essais

    def __init__(self, channel, on_message, on_status=None):
        super().__init__(channel, on_message, on_status)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client = None

    def _connect_and_listen(self) -> None:
        try:
            from TikTokLive import TikTokLiveClient
            from TikTokLive.client.errors import UserNotFoundError, UserOfflineError
            from TikTokLive.events import CommentEvent, ConnectEvent
        except ImportError as exc:
            raise OfflineError(tr("Module TikTokLive manquant, relance l'installation")) from exc

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            client = TikTokLiveClient(unique_id="@" + self.channel)
            self._client = client

            async def on_connect(_event):
                self._status(tr("Connecté à {channel}", channel="@" + self.channel), CONNECTED)

            async def on_comment(event):
                msg = parse_comment(event, self.channel)
                if msg:
                    self.emit(msg)

            client.add_listener(ConnectEvent, on_connect)
            client.add_listener(CommentEvent, on_comment)
            if self._stop.is_set():
                return
            try:
                loop.run_until_complete(client.connect())
            except UserOfflineError as exc:
                raise OfflineError(tr("Pas de live TikTok en cours")) from exc
            except UserNotFoundError as exc:
                raise OfflineError(tr("Compte TikTok @{channel} introuvable", channel=self.channel)) from exc
            if not self._stop.is_set():
                raise ConnectionError("live TikTok déconnecté")
        finally:
            self._client = None
            self._loop = None
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            loop.close()
            asyncio.set_event_loop(None)

    def _interrupt(self) -> None:
        loop, client = self._loop, self._client
        if loop and client and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(client.disconnect(), loop)
