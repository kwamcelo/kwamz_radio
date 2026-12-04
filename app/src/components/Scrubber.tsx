// A song progress bar you can drag to move in the song. Plain responder events, so no
// native slider module (and no new dev build) is needed.
import { useRef, useState } from "react";
import { StyleSheet, Text, View, type GestureResponderEvent } from "react-native";

/** How far one VoiceOver swipe up/down moves. */
export const STEP_MS = 10_000;

type Props = {
  positionMs: number;
  durationMs: number;
  /** Called once, when the finger lifts (or VoiceOver adjusts). */
  onSeek: (positionMs: number) => void;
  testID?: string;
};

export function Scrubber({ positionMs, durationMs, onSeek, testID }: Props) {
  const [width, setWidth] = useState(0);
  /** Where the finger is while dragging; null otherwise. */
  const [dragMs, setDragMs] = useState<number | null>(null);
  /** The track's left edge on screen, found when the touch starts. */
  const left = useRef(0);

  const clamp = (ms: number) => Math.min(durationMs, Math.max(0, ms));
  const at = (e: GestureResponderEvent) =>
    width > 0 ? clamp(((e.nativeEvent.pageX - left.current) / width) * durationMs) : positionMs;
  const shown = dragMs ?? clamp(positionMs);
  const fraction = durationMs > 0 ? shown / durationMs : 0;

  return (
    <View>
      <View
        testID={testID}
        style={styles.touch}
        hitSlop={{ top: 8, bottom: 8 }}
        onLayout={(e) => setWidth(e.nativeEvent.layout.width)}
        onStartShouldSetResponder={() => true}
        onMoveShouldSetResponder={() => true}
        onResponderTerminationRequest={() => false}
        onResponderGrant={(e) => {
          left.current = e.nativeEvent.pageX - e.nativeEvent.locationX;
          setDragMs(at(e));
        }}
        onResponderMove={(e) => setDragMs(at(e))}
        onResponderRelease={(e) => {
          setDragMs(null);
          onSeek(at(e));
        }}
        onResponderTerminate={() => setDragMs(null)}
        accessible
        accessibilityRole="adjustable"
        accessibilityLabel="Song position"
        accessibilityValue={{ text: `${formatTime(shown)} of ${formatTime(durationMs)}` }}
        accessibilityActions={[{ name: "increment" }, { name: "decrement" }]}
        onAccessibilityAction={(e) => {
          const step = e.nativeEvent.actionName === "increment" ? STEP_MS : -STEP_MS;
          onSeek(clamp(positionMs + step));
        }}
      >
        <View style={styles.track} pointerEvents="none">
          <View style={[styles.fill, { width: `${fraction * 100}%` }]} />
        </View>
        <View
          style={[styles.thumb, { left: `${fraction * 100}%` }, dragMs !== null && styles.thumbActive]}
          pointerEvents="none"
        />
      </View>
      {/* Elapsed and remaining; follows the finger while dragging. */}
      <View style={styles.times}>
        <Text testID={testID && `${testID}-elapsed`} style={styles.time}>
          {formatTime(shown)}
        </Text>
        <Text testID={testID && `${testID}-remaining`} style={styles.time}>
          -{formatTime(durationMs - shown)}
        </Text>
      </View>
    </View>
  );
}

/** 83_000 -> "1:23". */
export function formatTime(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

const THUMB = 12;

const styles = StyleSheet.create({
  touch: { height: 24, justifyContent: "center" },
  track: { height: 4, borderRadius: 2, backgroundColor: "#e2ddf0", overflow: "hidden" },
  fill: { height: 4, backgroundColor: "#5b2bd6" },
  thumb: {
    position: "absolute",
    width: THUMB,
    height: THUMB,
    marginLeft: -THUMB / 2,
    borderRadius: THUMB / 2,
    backgroundColor: "#5b2bd6",
  },
  thumbActive: { transform: [{ scale: 1.4 }] },
  times: { flexDirection: "row", justifyContent: "space-between" },
  time: { fontSize: 11, color: "#666", fontVariant: ["tabular-nums"] },
});
