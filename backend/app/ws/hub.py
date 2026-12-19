"""Fan-out of live events to every connected dashboard.

One hub, many subscribers. Two operators watching the same mission receive the
same messages from the same source, which is what makes "both see the same live
state" true rather than merely likely.

A slow or stalled browser must never hold up the drone link, so each subscriber
has a bounded queue; when it overflows the subscriber is marked lagging and the
oldest messages are dropped rather than blocking the publisher.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any, Literal

log = logging.getLogger(__name__)

Topic = Literal["telemetry", "alerts", "detections", "drones", "missions", "demo"]

QUEUE_SIZE = 200


class Subscriber:
    __slots__ = ("queue", "topics", "dropped", "label")

    def __init__(self, topics: set[str], label: str) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self.topics = topics
        self.dropped = 0
        self.label = label


class EventHub:
    def __init__(self) -> None:
        self._subscribers: set[Subscriber] = set()
        #: Last message per topic, so a dashboard that connects mid-mission is
        #: immediately correct instead of blank until the next update.
        self._latest: dict[str, dict[str, Any]] = {}

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def latest(self, topic: str) -> dict[str, Any] | None:
        return self._latest.get(topic)

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        message = {"topic": topic, **payload}
        self._latest[topic] = message
        for subscriber in list(self._subscribers):
            if topic not in subscriber.topics:
                continue
            try:
                subscriber.queue.put_nowait(message)
            except asyncio.QueueFull:
                # Drop the oldest so a stalled browser cannot stall the fleet.
                with contextlib.suppress(asyncio.QueueEmpty):
                    subscriber.queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    subscriber.queue.put_nowait(message)
                subscriber.dropped += 1
                if subscriber.dropped in (1, 50, 500):
                    log.warning(
                        "Subscriber %s is lagging; %d message(s) dropped",
                        subscriber.label,
                        subscriber.dropped,
                    )

    def publish_soon(self, topic: str, payload: dict[str, Any]) -> None:
        """Publish from synchronous code without awaiting."""
        try:
            asyncio.get_running_loop().create_task(self.publish(topic, payload))
        except RuntimeError:  # pragma: no cover - no loop (e.g. a sync unit test)
            message = {"topic": topic, **payload}
            self._latest[topic] = message

    async def subscribe(
        self, topics: set[str], *, label: str = "dashboard", send_latest: bool = True
    ) -> AsyncIterator[dict[str, Any]]:
        subscriber = Subscriber(topics, label)
        self._subscribers.add(subscriber)
        try:
            if send_latest:
                for topic in topics:
                    cached = self._latest.get(topic)
                    if cached is not None:
                        yield cached
            while True:
                yield await subscriber.queue.get()
        finally:
            self._subscribers.discard(subscriber)

    def reset(self) -> None:
        """Clear cached state. Used between tests and by the demo's Reset button."""
        self._latest.clear()


#: The single process-wide hub.
hub = EventHub()
