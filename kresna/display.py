"""OpenCV overlays for pose and behavioral monitoring. No image persistence."""
import cv2
import numpy as np

GREEN, AMBER, RED, GREY = (153, 225, 65), (60, 200, 255), (91, 87, 255), (166, 164, 156)
INK, WHITE = (32, 24, 18), (247, 244, 240)
LINKS = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))


def color(item):
    if item is None or item.state == 'UNKNOWN':
        return GREY
    if item.state == 'ALERT_CANDIDATE':
        return RED
    if item.signals or item.state not in ('NORMAL', 'RECOVERED'):
        return AMBER
    return GREEN


def render(packet, outcome, pipeline, config, fps, device, status, native=False):
    args = pipeline.args
    h, w = packet.image.shape[:2]
    scale = 1. if native else min(1440 / w, 820 / h)
    width, height = round(w * scale), round(h * scale)
    canvas = np.full((height + 144, max(960, width), 3), INK, np.uint8)
    left = (canvas.shape[1] - width) // 2
    image = canvas[64:64 + height, left:left + width]
    cv2.resize(outcome.image if native else packet.image, (width, height), dst=image)

    def xy(point):
        return round(point[0] * scale), round(point[1] * scale)

    def label(surface, text, x, y, ink=WHITE, size=.48):
        cv2.putText(surface, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)

    source = 'MP4/FILE' if config.video else ('WEBCAM' if config.webcam is not None else 'RTSP')
    label(canvas, 'KRESNA   /   Enhanced Sight v0.2.1', 18, 26, GREEN, .65)
    label(canvas, f'{config.camera_id[:24]}   |   {source}   {status.upper()}   |   {args.mode.upper()}', 390, 26)
    label(canvas, f'{device}    /    {fps:.1f} FPS    /    {outcome.elapsed_ms:.1f} ms inference'
          f'    /    {outcome.tracked} tracked    /    session {outcome.tracker_session}', 18, 51)
    if pipeline.events and args.roi:
        for zone in pipeline.events.zones:
            pts = np.int32([(x * (width-1), y * (height-1)) for x, y in zone.points])
            tint = GREY if zone.kind == 'ignore' else (255, 190, 62)
            cv2.polylines(image, [pts], True, tint, 2, cv2.LINE_AA)
            x, y = pts.min(axis=0)
            label(image, f'{zone.name}  {pipeline.events.counts.get(zone.name, 0)}', x+4, y+18, tint)
    for pose in outcome.poses:
        item = pipeline.analysis.get(pose.track_id)
        tint = color(item) if pipeline.behavior else (255, 210, 80)
        a, b = xy(pose.box[:2]), xy(pose.box[2:])
        if args.boxes and not outcome.objects_overlay:
            cv2.rectangle(image, a, b, tint, 2)
        if item and args.trajectory and len(item.trail) > 1:
            cv2.polylines(image, [np.int32(list(map(xy, item.trail)))], False, tint, 2, cv2.LINE_AA)
        if args.skeleton:
            joints = {i: xy(p) for i, p in enumerate(pose.points) if p[2] >= pipeline.confidence}
            for i, j in LINKS:
                if i in joints and j in joints:
                    cv2.line(image, joints[i], joints[j], tint, 2, cv2.LINE_AA)
            for p in joints.values():
                cv2.circle(image, p, 3, WHITE, -1, cv2.LINE_AA)
        if outcome.objects_overlay and item is None:
            continue  # detector already rendered class, confidence, track ID and box
        lines = ['' if outcome.objects_overlay else f'#{pose.track_id if pose.track_id is not None else "?"}']
        if item:
            lines[0] += f'  {item.posture}  {item.score:.2f}'
            lines.append(item.state)
            if item.gesture not in ('NONE', 'UNKNOWN', ''):
                lines.append(item.gesture)
        tw = max(cv2.getTextSize(s, 0, .45, 1)[0][0] for s in lines) + 12
        x, y = max(0, min(width-tw, a[0])), max(0, a[1]-19*len(lines))
        cv2.rectangle(image, (x, y), (x+tw, y+19*len(lines)), INK, -1)
        for n, s in enumerate(lines):
            label(image, s, x+5, y+14+19*n, tint, .45)
    label(canvas, 'RECENT EVENTS    /    Human review required' if pipeline.events else 'POSE    /    COCO 17',
          18, height+87, GREY)
    for i, entry in enumerate(reversed(pipeline.recent)):
        line = f"#{entry['tracking_id']}   {entry['event_type']}   {entry['status']}   {entry['indication_score']:.2f}"
        label(canvas, line, 18+(i%2)*460, height+110+22*(i//2), AMBER, .43)
    return image.copy() if native else canvas
