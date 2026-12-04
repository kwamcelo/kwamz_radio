// The bar at the bottom of every screen while a song is loaded: what's playing,
// play/pause, next, and a scrubber.
import Ionicons from "@expo/vector-icons/Ionicons";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { AccessibilityInfo, AppState, Pressable, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import type { Song } from "../api/client";
import { useEvents } from "../events/context";
import { COMPLETE_WITHIN_MS } from "../events/playback";
import { useNowPlaying, usePlayer } from "../player/context";
import type { Player, PlayerStatus } from "../player/types";
import { formatTime, Scrubber } from "./Scrubber";

/** How often the shown position updates while playing. */
export const POSITION_EVERY_MS = 1_000;

const MiniPlayerShown = createContext(false);

/** Whether the bar is on screen (it then keeps clear of the home indicator itself). */
export function useMiniPlayerShown(): boolean {
  return useContext(MiniPlayerShown);
}

/**
 * Lays `children` (the screens) out above the bar, so the bar never covers them. The bar
 * shows while the player has a song from the loaded queue.
 */
export function MiniPlayerHost({ children }: { children: ReactNode }) {
  const { songId, queue } = useNowPlaying();
  const song = (songId && queue.find((s) => s.id === songId)) || null;
  return (
    <MiniPlayerShown.Provider value={song !== null}>
      <View style={styles.host}>
        <View style={styles.host}>{children}</View>
        {/* Keyed by song: a drag that spans a song change ends with it. */}
        {song && <MiniPlayer key={song.id} song={song} />}
      </View>
    </MiniPlayerShown.Provider>
  );
}

function MiniPlayer({ song }: { song: Song }) {
  const player = usePlayer();
  const { tracker } = useEvents();
  const { status, queue } = useNowPlaying();
  const insets = useSafeAreaInsets();
  const [positionMs, setPositionMs] = usePosition(player, status);
  const [error, setError] = useState<string | null>(null);

  function fail(message: string) {
    setError(message);
    AccessibilityInfo.announceForAccessibility(message);
  }

  const index = queue.findIndex((s) => s.id === song.id);
  const hasNext = index >= 0 && index < queue.length - 1;
  const playing = status === "playing";
  const duration = song.duration_ms ?? null;

  async function togglePlay() {
    setError(null);
    try {
      if (playing) await player.pause();
      else await player.play();
    } catch {
      fail("Playback failed. Try again.");
    }
  }

  // Same as Next on the radio screen: the tracker logs the skip when the song changes.
  async function next() {
    setError(null);
    try {
      tracker.markSkip();
      await player.next();
    } catch {
      fail("Couldn't skip. Try again.");
    }
  }

  // Logged as a seek, nothing else. Moving to (nearly) the end would count as finishing
  // the song, so it's a skip to the next song instead.
  async function seek(ms: number) {
    if (duration && ms >= duration - COMPLETE_WITHIN_MS) return next();
    setError(null);
    setPositionMs(ms);
    try {
      tracker.seeked(ms);
      await player.seek(ms);
    } catch {
      fail("Couldn't move in the song. Try again.");
    }
  }

  return (
    <View testID="mini-player" style={[styles.bar, { paddingBottom: insets.bottom + 8 }]}>
      <View style={styles.row}>
        <View style={styles.text}>
          <Text testID="mini-title" style={styles.title} numberOfLines={1}>
            {song.title}
          </Text>
          {error ? (
            <Text style={styles.error} numberOfLines={1} accessibilityRole="alert">
              {error}
            </Text>
          ) : (
            <Text style={styles.artist} numberOfLines={1}>
              {song.artist}
            </Text>
          )}
        </View>
        <IconButton
          testID="mini-play-pause"
          icon={playing ? "pause" : "play"}
          label={playing ? "Pause" : "Play"}
          onPress={togglePlay}
        />
        <IconButton
          testID="mini-next"
          icon="play-skip-forward"
          label="Next song"
          disabled={!hasNext}
          onPress={next}
        />
      </View>
      {duration ? (
        <Scrubber
          testID="mini-scrubber"
          positionMs={positionMs}
          durationMs={duration}
          onSeek={seek}
        />
      ) : (
        <Text testID="mini-elapsed" style={styles.time}>
          {formatTime(positionMs)}
        </Text>
      )}
    </View>
  );
}

/**
 * The song's position: read whenever the player reports a change, and every second while
 * playing with the app in the foreground. No polling while paused or in the background.
 */
function usePosition(player: Player, status: PlayerStatus) {
  const [positionMs, setPositionMs] = useState(() => player.positionMs());
  const [active, setActive] = useState(AppState.currentState === "active");

  useEffect(() => player.subscribe(() => setPositionMs(player.positionMs())), [player]);

  useEffect(() => {
    const sub = AppState.addEventListener("change", (state) => {
      setActive(state === "active");
      if (state === "active") setPositionMs(player.positionMs());
    });
    return () => sub.remove();
  }, [player]);

  useEffect(() => {
    if (!active || status !== "playing") return;
    const interval = setInterval(() => setPositionMs(player.positionMs()), POSITION_EVERY_MS);
    return () => clearInterval(interval);
  }, [player, status, active]);

  return [positionMs, setPositionMs] as const;
}

function IconButton({
  testID,
  icon,
  label,
  disabled,
  onPress,
}: {
  testID: string;
  icon: "play" | "pause" | "play-skip-forward";
  label: string;
  disabled?: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      testID={testID}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ disabled: Boolean(disabled) }}
      disabled={disabled}
      hitSlop={8}
      onPress={onPress}
      style={({ pressed }) => [styles.button, pressed && styles.pressed, disabled && styles.disabled]}
    >
      <Ionicons name={icon} size={26} color="#5b2bd6" />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  host: { flex: 1 },
  bar: {
    paddingTop: 10,
    paddingHorizontal: 16,
    gap: 6,
    backgroundColor: "#faf8ff",
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: "#d8d2ea",
  },
  row: { flexDirection: "row", alignItems: "center", gap: 8 },
  text: { flex: 1, gap: 1 },
  title: { fontSize: 15, fontWeight: "600" },
  artist: { fontSize: 13, color: "#666" },
  error: { fontSize: 13, color: "#c0392b" },
  button: { padding: 6 },
  pressed: { opacity: 0.5 },
  disabled: { opacity: 0.3 },
  time: { fontSize: 11, color: "#666", fontVariant: ["tabular-nums"] },
});
