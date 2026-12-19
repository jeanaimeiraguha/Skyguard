"""Mission reports: the PDF a commander files after a flight.

The report is built from the same replay payload the dashboard plays back, so
the document and the screen can never disagree. It contains a map snapshot
drawn as vectors (planned route, flown track, detection markers), the detection
list, every operator action with who took it and when, and the flight log.

Two honesty rules are enforced here:

* A simulated flight is stamped "SIMULATION" on every page footer and in a
  banner at the top. There is no option to turn that off.
* Link-loss gaps are drawn as breaks in the track and listed in words. The
  report never draws a line across a stretch the drone was not reporting from.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from app.services import pdf

#: Raised when a report genuinely cannot be produced. The route turns this into
#: a 503 with the message, rather than returning a broken file.
class ReportUnavailable(RuntimeError):
    pass


_SIM_BANNER = (0.78, 0.47, 0.05)
_REAL_BANNER = (0.60, 0.11, 0.11)
_INK = (0.10, 0.10, 0.10)
_MUTED = (0.42, 0.42, 0.42)


def _fmt_time(value: str | None) -> str:
    if not value:
        return "-"
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return value


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s"


def _banner(doc: pdf.Document, *, simulated: bool) -> None:
    colour = _SIM_BANNER if simulated else _REAL_BANNER
    label = (
        "SIMULATION - this flight was flown by a simulated drone. "
        "No real aircraft was involved."
        if simulated
        else "REAL AIRCRAFT - this report describes a flight by a real aircraft."
    )
    height = 26.0
    doc.set_fill(colour)
    doc.rect(doc.margin, doc.y - height, doc.content_width, height, fill=True)
    doc.set_fill((1.0, 1.0, 1.0))
    doc.draw_text(label, doc.margin + 8, doc.y - 17, font="F2", size=9.5)
    doc.y -= height + 14


def _map_snapshot(doc: pdf.Document, payload: dict[str, Any], *, height: float = 230.0) -> None:
    """Draw the planned route, the flown track and detection markers to scale."""
    track = payload["track"]
    planned = payload["mission"]["planned_route"]
    detections = [d for d in payload["detections"] if d.get("has_position")]

    points: list[tuple[float, float]] = [(p["latitude"], p["longitude"]) for p in track]
    points += [(w["latitude"], w["longitude"]) for w in planned]
    points += [(d["latitude"], d["longitude"]) for d in detections]
    points = [(la, lo) for la, lo in points if la or lo]

    doc.ensure(height + 40)
    box_x, box_w = doc.margin, doc.content_width
    box_y = doc.y - height

    doc.set_stroke((0.70, 0.70, 0.70))
    doc.set_fill((0.97, 0.97, 0.97))
    doc.rect(box_x, box_y, box_w, height, fill=True)
    doc.set_stroke((0.70, 0.70, 0.70))
    doc.rect(box_x, box_y, box_w, height)

    if not points:
        doc.set_fill(_MUTED)
        doc.draw_text(
            "No positions were recorded for this mission, so no map can be drawn.",
            box_x + 10,
            box_y + height / 2,
            size=9.5,
        )
        doc.y = box_y - 14
        return

    lats = [p[0] for p in points]
    lons = [p[1] for p in points]
    pad = 18.0
    span_lat = max(max(lats) - min(lats), 1e-5)
    span_lon = max(max(lons) - min(lons), 1e-5)
    scale = min((box_w - 2 * pad) / span_lon, (height - 2 * pad) / span_lat)
    centre_lat = (max(lats) + min(lats)) / 2
    centre_lon = (max(lons) + min(lons)) / 2

    def to_xy(lat: float, lon: float) -> tuple[float, float]:
        return (
            box_x + box_w / 2 + (lon - centre_lon) * scale,
            box_y + height / 2 + (lat - centre_lat) * scale,
        )

    # Planned route: dashed-looking thin grey line with numbered waypoints.
    if len(planned) >= 2:
        doc.set_stroke((0.55, 0.58, 0.64))
        doc.polyline([to_xy(w["latitude"], w["longitude"]) for w in planned], width=0.8)
    doc.set_fill((0.45, 0.48, 0.55))
    for index, waypoint in enumerate(planned, start=1):
        x, y = to_xy(waypoint["latitude"], waypoint["longitude"])
        doc.dot(x, y, 1.8)
        doc.draw_text(str(index), x + 4, y + 2, size=7.0)

    # Flown track, split at link-loss gaps so nothing is drawn across them.
    legs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for point in track:
        if point.get("starts_new_leg") and current:
            legs.append(current)
            current = []
        current.append(to_xy(point["latitude"], point["longitude"]))
    if current:
        legs.append(current)
    doc.set_stroke((0.11, 0.42, 0.72))
    for leg in legs:
        doc.polyline(leg, width=1.6)

    if track:
        doc.set_fill((0.13, 0.55, 0.26))
        sx, sy = to_xy(track[0]["latitude"], track[0]["longitude"])
        doc.dot(sx, sy, 3.0)
        doc.draw_text("start", sx + 5, sy - 2, font="F2", size=7.0)
        doc.set_fill((0.60, 0.11, 0.11))
        ex, ey = to_xy(track[-1]["latitude"], track[-1]["longitude"])
        doc.dot(ex, ey, 3.0)
        doc.draw_text("end", ex + 5, ey - 2, font="F2", size=7.0)

    doc.set_fill((0.78, 0.47, 0.05))
    for detection in detections:
        x, y = to_xy(detection["latitude"], detection["longitude"])
        doc.dot(x, y, 2.4)

    doc.y = box_y - 12
    doc.set_fill(_MUTED)
    legend = (
        "Grey line and numbers: planned route.  Blue line: track actually flown "
        "(breaks are link-loss gaps).  Green: start.  Red: end.  Amber: detection "
        "with a ground position."
    )
    doc.paragraph(legend, size=8.0, leading=10.5, colour=_MUTED)


def _detection_rows(detections: Sequence[dict[str, Any]]) -> list[list[str]]:
    rows: list[list[str]] = []
    for detection in detections:
        if detection["has_position"]:
            where = f"{detection['latitude']:.5f}, {detection['longitude']:.5f}"
        else:
            where = "not on the ground map"
        rows.append(
            [
                f"+{detection['t']:.0f}s",
                detection["object_class"].replace("_", " "),
                f"{detection['confidence'] * 100:.0f}%",
                where,
                detection["position_source"] or "-",
            ]
        )
    return rows


def _operator_actions(doc: pdf.Document, alerts: Sequence[dict[str, Any]]) -> None:
    """Each decision as its own entry.

    Deliberately not a table: an operator's note is free text ("Rescue team
    notified by radio") and squeezing it into a narrow column breaks it into one
    word per line. The note gets the full page width instead.
    """
    entries: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (action.get("acted_at") or "", action, alert)
        for alert in alerts
        for action in alert["history"]
    ]
    if not entries:
        doc.paragraph(
            "No operator decisions were recorded for this mission.", colour=_MUTED
        )
        return
    entries.sort(key=lambda item: item[0])

    for when, action, alert in entries:
        doc.ensure(44)
        decision = str(action.get("kind", "")).replace("_", " ")
        who = action.get("actor_email") or "unknown"
        role = action.get("actor_role") or "unknown role"
        doc.set_fill(_INK)
        doc.draw_text(decision, doc.margin, doc.y - 10, font="F2", size=10.0)
        doc.set_fill(_MUTED)
        doc.draw_text(
            f"{_fmt_time(when)}   by {who} ({role})",
            doc.margin + pdf.text_width(decision, font="F2", size=10.0) + 10,
            doc.y - 10,
            size=8.5,
        )
        doc.y -= 14
        doc.paragraph(
            f'Alert: {alert["title"]}', size=9.0, leading=11.5, indent=12.0, colour=_INK
        )
        if action.get("note"):
            doc.paragraph(
                f'Note: {action["note"]}',
                size=9.0,
                leading=11.5,
                indent=12.0,
                colour=(0.25, 0.25, 0.25),
            )
        doc.y -= 6


def build_mission_report(payload: dict[str, Any], *, exported_by: str) -> bytes:
    """Render the replay payload as a PDF and return its bytes."""
    if not isinstance(payload, dict) or "mission" not in payload:
        raise ReportUnavailable("The mission data could not be read, so no report was made.")

    mission = payload["mission"]
    drone = payload["drone"] or {}
    summary = payload["summary"]
    simulated = bool(payload["is_simulated"])

    doc = pdf.Document()
    doc.footer_text = (
        f"Skyguard mission report - {mission['name']}"
        f"{'  [SIMULATION]' if simulated else '  [REAL AIRCRAFT]'}"
        f" - exported by {exported_by} on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )

    doc.set_fill(_INK)
    doc.draw_text("Skyguard", doc.margin, doc.y - 20, font="F2", size=19.0)
    doc.set_fill(_MUTED)
    doc.draw_text(
        "Mission report", doc.margin + pdf.text_width("Skyguard", font="F2", size=19.0) + 10,
        doc.y - 20, font="F1", size=12.0,
    )
    doc.y -= 32
    _banner(doc, simulated=simulated)

    doc.heading("Mission", gap=0.0)
    doc.key_values(
        [
            ("Mission", f"{mission['name']}  (#{mission['id']})"),
            ("Type", mission["kind"].replace("_", " ")),
            ("Final state", mission["state"].replace("_", " ")),
            ("Started", _fmt_time(mission["started_at"])),
            ("Ended", _fmt_time(mission["ended_at"])),
            ("Flight time", _fmt_duration(mission["duration_seconds"])),
            ("Drone", f"{drone.get('name', 'unknown')} ({drone.get('link_label', '-')})"),
            ("Autopilot", str(drone.get("autopilot_type", "-"))),
            ("Pilot in command", (payload["pilot"] or {}).get("name", "not recorded")),
            ("Report exported by", exported_by),
        ]
    )

    doc.heading("Map snapshot")
    _map_snapshot(doc, payload)

    doc.heading("Flight summary")
    doc.key_values(
        [
            ("Distance flown", f"{summary['distance_flown_m'] / 1000:.2f} km"),
            ("Maximum altitude", f"{summary['max_altitude_m']:.0f} m above launch"),
            (
                "Battery used",
                f"{summary['battery_used_percent']:.0f} %"
                if summary["battery_used_percent"] is not None
                else "not recorded",
            ),
            ("Telemetry samples", str(summary["samples"])),
            ("Detections", str(summary["detections"])),
            ("Alerts raised", str(summary["alerts"])),
            (
                "Commands sent",
                f"{summary['commands']} ({summary['failed_commands']} failed)",
            ),
            ("Link-loss gaps", str(summary["gaps"])),
        ]
    )

    if payload["gaps"]:
        doc.paragraph(
            "Gaps in the recording - the track is deliberately not drawn across these:",
            font="F2",
            size=9.5,
        )
        for gap in payload["gaps"]:
            doc.paragraph(
                f"- From +{gap['after_seconds']:.0f}s: {gap['note']}",
                size=9.0,
                leading=12.0,
                indent=10.0,
            )

    doc.heading("Detections")
    if summary["detections_by_class"]:
        counts = ", ".join(
            f"{name.replace('_', ' ')}: {count}"
            for name, count in sorted(summary["detections_by_class"].items())
        )
        doc.paragraph(f"By class - {counts}.", size=9.5)
    doc.table(
        ["Time", "Class", "Confidence", "Ground position", "Position from"],
        _detection_rows(payload["detections"]),
        [58, 110, 70, 150, 110],
        empty_note="The model reported no detections above the confidence threshold.",
    )

    doc.heading("Alerts")
    doc.table(
        ["Time", "Severity", "Alert", "Final state"],
        [
            [
                f"+{alert['t']:.0f}s",
                alert["severity"],
                f"{alert['title']} - {alert['message']}",
                alert["state"],
            ]
            for alert in payload["alerts"]
        ],
        [58, 70, 290, 80],
        empty_note="No alert rules matched during this mission.",
    )

    doc.heading("Operator actions")
    doc.paragraph(
        "Every decision taken on an alert, with who took it. This list cannot be "
        "edited from the dashboard.",
        size=9.0,
        colour=_MUTED,
    )
    _operator_actions(doc, payload["alerts"])

    doc.heading("Commands sent to the drone")
    doc.table(
        ["Time", "Command", "Result", "Confirmed by operator", "If it failed, why"],
        [
            [
                f"+{command['t']:.0f}s",
                command["kind"].replace("_", " "),
                "ACKNOWLEDGED" if command["succeeded"] else "FAILED",
                "yes" if command["operator_confirmed"] else "NO",
                command["failure_reason"] or "-",
            ]
            for command in payload["commands"]
        ],
        [58, 95, 95, 110, 140],
        empty_note="No commands were sent during this mission.",
    )

    flight_log = payload["flight_log"]
    doc.heading("Flight log")
    if flight_log:
        doc.key_values(
            [
                ("Drone", flight_log["drone_name"]),
                ("Pilot", flight_log["pilot_name"] or "not recorded"),
                ("Duration", _fmt_duration(flight_log["duration_seconds"])),
                ("Distance", f"{flight_log['distance_meters'] / 1000:.2f} km"),
                ("Maximum altitude", f"{flight_log['max_altitude_m']:.0f} m"),
                (
                    "Battery",
                    f"{flight_log['start_battery_percent']:.0f} % to "
                    f"{flight_log['end_battery_percent']:.0f} %",
                ),
                ("Waypoints reached", str(flight_log["waypoints_reached"])),
                ("Outcome", flight_log["outcome"] or "-"),
                ("Simulated", "yes" if flight_log["is_simulated"] else "no"),
            ]
        )
    else:
        doc.paragraph(
            "No flight log was written. A flight log is only written when a "
            "mission is stopped or completed through the dashboard.",
            colour=_MUTED,
        )

    doc.heading("What this report does and does not prove")
    doc.paragraph(
        "This report is assembled only from data recorded during the mission: "
        "telemetry samples, model detections, alert rule matches, operator "
        "decisions and command acknowledgements. Nothing in it is estimated or "
        "filled in afterwards."
    )
    if simulated:
        doc.paragraph(
            "Because this flight was simulated, it proves that the software path "
            "works end to end - commands, acknowledgements, telemetry, detection "
            "and recording. It does not prove radio range, real GPS behaviour, "
            "wind, motor or battery behaviour. Those can only be established with "
            "a real aircraft.",
            font="F2",
        )
    return doc.render()
