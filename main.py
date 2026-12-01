#!/usr/bin/env python3
"""UPH launcher - runs the Support bot and the Guardian (moderation) bot in ONE process.

Why: free hosts (e.g. FadeHost) allow one running app per account. This file starts
both Telegram bots side by side inside that single app. Each bot keeps its own token.

  SUPPORT_BOT_TOKEN   (or BOT_TOKEN)  -> support bot (tickets)
  GUARDIAN_BOT_TOKEN                  -> Guardian bot (group moderation)

If only one token is set, only that bot runs.   Start:  python main.py
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time
from typing import Awaitable, Callable, Optional

from telegram import Update
from telegram.error import Conflict, NetworkError, TelegramError
from telegram.ext import Application

import guardian_bot
import support_bot

log = logging.getLogger("launcher")

Hook = Optional[Callable[[Application], Awaitable[None]]]


_last_conflict_log: dict[str, float] = {}


def make_error_callback(name: str) -> Callable[[TelegramError], None]:
    """Polling error callback: short, readable messages instead of a huge traceback."""

    def callback(exc: TelegramError) -> None:
        if isinstance(exc, Conflict):
            if time.time() - _last_conflict_log.get(name, 0.0) > 60:
                _last_conflict_log[name] = time.time()
                log.error(
                    "%s bot: CONFLICT - the same bot token is being polled by ANOTHER running copy. "
                    "Stop every other copy (old FadeHost app, Termux, PC, other host) - or revoke the "
                    "token in @BotFather (/revoke) and put the new token in ONE place only.", name)
            return
        if isinstance(exc, NetworkError):
            log.warning("%s bot: network problem while polling (retrying): %s", name, exc)
            return
        log.error("%s bot: polling error: %s", name, exc)

    return callback


class Running:
    """A started bot and the hooks needed to stop it cleanly."""

    def __init__(self, name: str, app: Application, stop_hook: Hook) -> None:
        self.name, self.app, self.stop_hook = name, app, stop_hook


async def start_bot(name: str, app: Application, start_hook: Hook, stop_hook: Hook) -> Optional[Running]:
    """Start one bot. Any failure (bad token, network) is logged and does not stop the other bot."""
    try:
        await app.initialize()
        if start_hook:
            await start_hook(app)
        await app.updater.start_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=True,
            error_callback=make_error_callback(name),
        )
        await app.start()
        log.info("%s bot is running.", name)
        return Running(name, app, stop_hook)
    except Exception as exc:  # noqa: BLE001
        log.error("%s bot failed to start: %s", name, exc, exc_info=log.isEnabledFor(logging.DEBUG))
        try:
            await app.shutdown()
        except Exception:  # noqa: BLE001
            pass
        return None


async def stop_bot(bot: Running) -> None:
    for step in (bot.app.updater.stop, bot.app.stop):
        try:
            await step()
        except Exception as exc:  # noqa: BLE001
            log.debug("%s stop step failed: %s", bot.name, exc)
    try:
        if bot.stop_hook:
            await bot.stop_hook(bot.app)
        await bot.app.shutdown()
    except Exception as exc:  # noqa: BLE001
        log.debug("%s shutdown failed: %s", bot.name, exc)


def select_bots() -> list[tuple[str, Application, Hook, Hook]]:
    """Build the bots that have a token configured."""
    support_token = support_bot.config.BOT_TOKEN
    guardian_token = guardian_bot._secret("GUARDIAN_BOT_TOKEN")
    if support_token and guardian_token and support_token == guardian_token:
        log.error("SUPPORT and GUARDIAN tokens are identical. A token can only be polled by one bot; "
                  "starting the support bot only. Create a second bot in @BotFather for Guardian.")
        guardian_token = ""

    bots: list[tuple[str, Application, Hook, Hook]] = []
    if support_token:
        support_bot.prepare()
        bots.append(("Support", support_bot.build_application(support_token, with_hooks=False),
                     support_bot.post_init, support_bot.post_shutdown))
    else:
        log.warning("No SUPPORT_BOT_TOKEN / BOT_TOKEN set: support bot disabled.")
    if guardian_token:
        guardian_bot.prepare()
        bots.append(("Guardian", guardian_bot.build_application(guardian_token, with_post_init=False),
                     guardian_bot.on_startup, None))
    else:
        log.warning("No GUARDIAN_BOT_TOKEN set: Guardian bot disabled.")
    return bots


async def run() -> int:
    bots = select_bots()
    if not bots:
        log.error("No bot token configured. Fill bot.env (or the host's environment variables).")
        return 1
    running = [b for b in [await start_bot(*entry) for entry in bots] if b]
    if not running:
        log.error("No bot could be started. Check the tokens and the messages above.")
        return 1

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # e.g. Windows: Ctrl+C is handled by KeyboardInterrupt below
    log.info("Running: %s. Press Ctrl+C to stop.", ", ".join(b.name for b in running))
    try:
        await stop.wait()
    finally:
        for bot in running:
            await stop_bot(bot)
    return 0


def main() -> None:
    support_bot.setup_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        code = asyncio.run(run())
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
