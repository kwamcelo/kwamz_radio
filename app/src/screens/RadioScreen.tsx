import { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  FlatList,
  Pressable,
  StyleSheet,
  Text,
  View,
} from "react-native";

import type { Radio, Song } from "../api/client";
import { describeError, useApi } from "../api/context";
import { LibraryWarning } from "../components/LibraryWarning";
import { MusicBrainzCredit, usesLabels } from "../components/MusicBrainzCredit";
import { Screen } from "../components/Screen";
import { SongRow } from "../components/SongRow";
import { TrackActions } from "../components/TrackActions";
import { useEvents } from "../events/context";
import { usePlayer, usePlayerState } from "../player/context";
import { PlayerUnavailable } from "../player/types";
import { useFeedback } from "./useFeedback";

type Props = {
  radioId: string;
  onBack?: () => void;
  /** Open another radio (after "Start radio from this"). */
  onOpenRadio?: (radioId: string) => void;
};

/** When only this many songs are left after the one playing (song 17 of 20), the next 20
 * are made and added. Once per 20 songs listened to, never ahead of that. */
const EXTEND_WHEN_LEFT = 3;

/** The queue as the player has it: song ids in play order, and what it couldn't play. */
type Queue = { ids: string[]; unavailable: Set<string> };

export function RadioScreen({ radioId, onBack, onOpenRadio }: Props) {
  const api = useApi();
  const player = usePlayer();
  const { tracker } = useEvents();
  const { status, songId } = usePlayerState(player);
  /** The radio, then any continuations added on this screen (each saved as its own radio). */
  const [radios, setRadios] = useState<Radio[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [playError, setPlayError] = useState<string | null>(null);
  /** null until the queue is loaded. */
  const [queue, setQueue] = useState<Queue | null>(null);
  const [continuing, setContinuing] = useState(false);
  /** One continuation at a time; and no more automatic ones once one couldn't be made. */
  const extending = useRef(false);
  const autoExtendFailed = useRef(false);
  const feedback = useFeedback(radios);
  const radio = radios[0];

  useEffect(() => {
    let cancelled = false;
    api
      .GET("/radios/{radio_id}", { params: { path: { radio_id: radioId } } })
      .then(({ data, response }) => {
        if (cancelled) return;
        if (data) setRadios([data]);
        else setLoadError(describeError(response.status, "Couldn't load this radio."));
      })
      .catch(() => !cancelled && setLoadError(describeError(undefined, "")));
    return () => {
      cancelled = true;
    };
  }, [api, radioId]);

  // Nearly out of songs: quietly add the next 20, so the music doesn't stop.
  useEffect(() => {
    if (!queue || !songId || autoExtendFailed.current) return;
    const index = queue.ids.indexOf(songId);
    const left = queue.ids.length - 1 - index;
    if (index >= 0 && left <= EXTEND_WHEN_LEFT) void extend({ auto: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runs as the song changes
  }, [songId, queue]);

  const back = onBack && { label: "‹ Back", onPress: onBack, testID: "back" };

  const bannedIn = (chain: Radio[]) =>
    chain.flatMap((r) => r.tracks.filter((t) => feedback.flags(t.song).banned).map((t) => t.song.id));
  const playableIn = (chain: Radio[], banned: string[]) =>
    chain.flatMap((r) => r.tracks.map((t) => t.song)).filter((s) => !banned.includes(s.id));

  /**
   * Queue every song on screen from `song` (default: the top) and play. Songs banned on
   * this screen stay in the list and are just left out of the queue, which keeps the
   * radios' order; the API replaces them the next time the radio is opened. Opening a
   * radio never touches the player, so whatever is already playing carries on.
   */
  async function playFrom(song?: Song, chain: Radio[] = radios) {
    if (chain.length === 0) return;
    setPlayError(null);
    try {
      const banned = bannedIn(chain);
      const songs = playableIn(chain, banned);
      const start = song ? Math.max(0, songs.findIndex((s) => s.id === song.id)) : 0;
      tracker.markSkip(); // whatever was playing is being replaced from the app
      tracker.begin(chain[0], banned);
      chain.slice(1).forEach((r) => tracker.extend(r, banned));
      const loaded = await player.load(songs, start);
      const accepted = new Set(loaded.map((s) => s.id));
      setQueue({
        ids: loaded.map((s) => s.id),
        unavailable: new Set(songs.filter((s) => !accepted.has(s.id)).map((s) => s.id)),
      });
      tracker.loaded(songs, loaded);
      if (loaded.length === 0) {
        setPlayError(
          songs.length === 0
            ? "Every song in this radio is banned."
            : "None of these songs can play on Apple Music here.",
        );
        return;
      }
      await player.play();
    } catch (e) {
      setPlayError(e instanceof PlayerUnavailable ? e.message : "Playback failed. Try again.");
    }
  }

  async function togglePlay() {
    setPlayError(null);
    try {
      if (status === "playing") await player.pause();
      else if (!queue) await playFrom();
      else await player.play();
    } catch {
      setPlayError("Playback failed. Try again.");
    }
  }

  async function next() {
    try {
      tracker.markSkip();
      await player.next();
    } catch {
      setPlayError("Couldn't skip. Try again.");
    }
  }

  function showOptions(song: Song) {
    Alert.alert(song.title, song.artist, [
      { text: "Start radio from this", onPress: () => startRadioFrom(song) },
      { text: "Cancel", style: "cancel" },
    ]);
  }

  /**
   * Make the next 20 songs (a continuation of the last radio here, from the same seed,
   * with nothing already in the chain), add them to the list, and to the end of the queue
   * if one is playing. Automatic extensions fail silently; "Keep going" shows why.
   */
  async function extend({ auto }: { auto: boolean }): Promise<Radio[] | null> {
    const last = radios[radios.length - 1];
    if (!last || extending.current) return null;
    extending.current = true;
    if (!auto) {
      setPlayError(null);
      setContinuing(true);
    }
    try {
      const { data, response } = await api.POST("/radios", {
        body: { seed_song_id: last.seed_song.id, parent_radio_id: last.id },
      });
      if (!data) {
        if (auto) autoExtendFailed.current = true;
        else setPlayError(describeError(response.status, "Couldn't find more songs."));
        return null;
      }
      const chain = [...radios, data];
      setRadios(chain);
      if (queue) {
        const banned = bannedIn([data]);
        const songs = playableIn([data], banned);
        tracker.extend(data, banned);
        const added = await player.append(songs);
        const accepted = new Set(added.map((s) => s.id));
        setQueue((q) =>
          q && {
            ids: [...q.ids, ...added.map((s) => s.id)],
            unavailable: new Set([
              ...q.unavailable,
              ...songs.filter((s) => !accepted.has(s.id)).map((s) => s.id),
            ]),
          },
        );
        tracker.loaded(songs, added);
      }
      return chain;
    } catch {
      if (auto) autoExtendFailed.current = true;
      else setPlayError(describeError(undefined, ""));
      return null;
    } finally {
      extending.current = false;
      if (!auto) setContinuing(false);
    }
  }

  /** "Keep going": add the next 20; if nothing is playing yet, start from the first of them. */
  async function keepGoing() {
    const playingAlready = queue !== null;
    const chain = await extend({ auto: false });
    if (chain && !playingAlready) await playFrom(chain[chain.length - 1].tracks[0]?.song, chain);
  }

  async function startRadioFrom(song: Song) {
    setPlayError(null);
    try {
      const { data, response } = await api.POST("/radios", { body: { seed_song_id: song.id } });
      if (!data) {
        setPlayError(describeError(response.status, "Couldn't make a radio from that song."));
        return;
      }
      feedback.logAbout("start_radio_from", song);
      onOpenRadio?.(data.id);
    } catch {
      setPlayError(describeError(undefined, ""));
    }
  }

  if (loadError) {
    return (
      <Screen left={back}>
        <View style={styles.center}>
          <Text style={styles.error} accessibilityRole="alert">
            {loadError}
          </Text>
        </View>
      </Screen>
    );
  }
  if (!radio) {
    return (
      <Screen left={back}>
        <View style={styles.center}>
          <ActivityIndicator testID="loading" />
        </View>
      </Screen>
    );
  }

  const playing = status === "playing";
  const rows = radios.flatMap((r) => r.tracks.map((track) => ({ radio: r, track })));
  const error = playError ?? feedback.error;
  return (
    <Screen left={back}>
      <View style={styles.header}>
        <Text style={styles.heading} numberOfLines={2}>
          Radio from {radio.seed_song.title}
        </Text>
        <Text style={styles.subheading}>
          {radio.seed_song.artist} · {rows.length} songs
          {radio.parent_radio_id ? " · continued" : ""}
        </Text>
        <View style={styles.controls}>
          <Pressable
            testID="play-pause"
            accessibilityRole="button"
            accessibilityLabel={playing ? "Pause" : "Play"}
            onPress={togglePlay}
            style={({ pressed }) => [styles.primary, pressed && styles.pressed]}
          >
            <Text style={styles.primaryText}>{playing ? "Pause" : "Play"}</Text>
          </Pressable>
          <Pressable
            testID="next"
            accessibilityRole="button"
            accessibilityLabel="Next"
            disabled={!queue}
            onPress={next}
            style={({ pressed }) => [
              styles.secondary,
              pressed && styles.pressed,
              !queue && styles.disabled,
            ]}
          >
            <Text style={styles.secondaryText}>Next</Text>
          </Pressable>
        </View>
        {error && (
          <Text style={styles.error} accessibilityRole="alert">
            {error}
          </Text>
        )}
      </View>
      <FlatList
        data={rows}
        keyExtractor={(row) => `${row.radio.id}-${row.track.position}`}
        initialNumToRender={rows.length}
        ListFooterComponent={
          <>
          <Pressable
            testID="keep-going"
            accessibilityRole="button"
            accessibilityLabel="Keep going"
            accessibilityHint="Adds the next 20 songs"
            disabled={continuing}
            onPress={keepGoing}
            style={({ pressed }) => [styles.keepGoing, (pressed || continuing) && styles.pressed]}
          >
            {continuing ? <ActivityIndicator /> : <Text style={styles.keepGoingText}>Keep going</Text>}
          </Pressable>
          {radios.some((r) => usesLabels(r.model_version)) && <MusicBrainzCredit />}
          </>
        }
        renderItem={({ item: { track: item }, index }) => {
          const { liked, banned } = feedback.flags(item.song);
          return (
            <SongRow
              testID={`track-${index}`}
              song={item.song}
              active={item.song.id === songId}
              disabled={queue?.unavailable.has(item.song.id)}
              muted={banned}
              // A banned song doesn't play; unban it first.
              onPress={banned ? undefined : () => playFrom(item.song)}
              onLongPress={() => showOptions(item.song)}
              accessory={
                <TrackActions
                  testID={`track-${index}`}
                  title={item.song.title}
                  liked={liked}
                  banned={banned}
                  added={feedback.added(item.song)}
                  onLike={() => feedback.toggleLike(item.song)}
                  onUnlike={() => feedback.toggleLike(item.song)}
                  onBan={() => feedback.toggleBan(item.song)}
                  onUnban={() => feedback.toggleBan(item.song)}
                  onAdd={() => feedback.requestAdd(item.song)}
                />
              }
            />
          );
        }}
      />
      <LibraryWarning
        visible={feedback.confirming !== null}
        onCancel={feedback.cancelAdd}
        onConfirm={feedback.confirmAdd}
      />
    </Screen>
  );
}

const styles = StyleSheet.create({
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24 },
  header: { paddingHorizontal: 16, paddingBottom: 16, gap: 4 },
  heading: { fontSize: 22, fontWeight: "700" },
  subheading: { fontSize: 14, color: "#666" },
  controls: { flexDirection: "row", gap: 12, marginTop: 12 },
  primary: {
    paddingVertical: 10,
    paddingHorizontal: 24,
    borderRadius: 20,
    backgroundColor: "#5b2bd6",
  },
  primaryText: { color: "#fff", fontSize: 16, fontWeight: "600" },
  secondary: {
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 20,
    backgroundColor: "#f1f1f3",
  },
  secondaryText: { fontSize: 16, fontWeight: "500" },
  pressed: { opacity: 0.6 },
  disabled: { opacity: 0.4 },
  error: { color: "#c0392b", marginTop: 8 },
  keepGoing: {
    margin: 16,
    marginBottom: 32,
    paddingVertical: 14,
    borderRadius: 24,
    alignItems: "center",
    backgroundColor: "#f2ecff",
  },
  keepGoingText: { fontSize: 16, fontWeight: "600", color: "#5b2bd6" },
});
