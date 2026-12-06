// Dev-only radio check: pick a seed, get one blind radio per method ("Radio 1", ...),
// listen, and mark each song similar to the seed or not. A song in several radios is
// voted on once. Nothing here is a like, a ban or a logged play.
import { useState } from "react";
import {
  ActivityIndicator,
  FlatList,
  Pressable,
  SectionList,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";

import type { RadioCheck, Song } from "../api/client";
import { describeError, useApi } from "../api/context";
import { MusicBrainzCredit } from "../components/MusicBrainzCredit";
import { Notice } from "../components/Notice";
import { Screen } from "../components/Screen";
import { SongRow } from "../components/SongRow";
import { useEvents } from "../events/context";
import { usePlayer, usePlayerState } from "../player/context";
import { PlayerUnavailable } from "../player/types";

// 20 new songs per radio to judge; the seed is shown once above the radios, not counted.
export const SONGS_PER_RADIO = 20;

export const TEST_MODE = {
  title: "Test mode",
  body:
    "You're scoring radios to help tune kwamz_radio. Tap a song to hear it, then mark " +
    "whether it sounds similar to the seed. Nothing here counts as a like, a ban or a play.",
};

export const REPEATS = {
  title: "Songs can repeat",
  body:
    "A song may show up in more than one radio. Your yes or no counts for it everywhere " +
    "it appears, so you only need to vote on it once.",
};

type Props = { onBack?: () => void };

export function RadioCheckScreen({ onBack }: Props) {
  const api = useApi();
  const player = usePlayer();
  const { tracker } = useEvents();
  const { songId } = usePlayerState(player);
  const [notice, setNotice] = useState<"test-mode" | "repeats" | null>("test-mode");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Song[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [check, setCheck] = useState<RadioCheck | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function search() {
    const q = query.trim();
    if (!q) return;
    setError(null);
    setBusy(true);
    try {
      const { data, response } = await api.GET("/search", { params: { query: { q } } });
      if (data) setResults(data.songs);
      else setError(describeError(response.status, "Search failed. Try again."));
    } catch {
      setError(describeError(undefined, ""));
    } finally {
      setBusy(false);
    }
  }

  async function start(seed: Song) {
    setError(null);
    setBusy(true);
    try {
      const { data, response } = await api.POST("/dev/radio-checks", {
        body: { seed_song_id: seed.id, songs_per_radio: SONGS_PER_RADIO },
      });
      if (!data) {
        setError(describeError(response.status, "Couldn't make the radios for that song."));
        return;
      }
      setCheck(data);
      if (data.radios.length > 1) setNotice("repeats");
    } catch {
      setError(describeError(undefined, ""));
    } finally {
      setBusy(false);
    }
  }

  async function play(song: Song) {
    setError(null);
    try {
      tracker.untrack(); // a radio check is not listening history
      const loaded = await player.load([song], 0);
      if (loaded.length === 0) {
        setError("This song can't play on Apple Music here.");
        return;
      }
      await player.play();
    } catch (e) {
      setError(e instanceof PlayerUnavailable ? e.message : "Playback failed. Try again.");
    }
  }

  async function vote(song: Song, similar: boolean) {
    if (!check) return;
    const before = check;
    setError(null);
    setCheck({ ...check, votes: { ...check.votes, [song.id]: similar } });
    try {
      const { data, response } = await api.PUT("/dev/radio-checks/{check_id}/votes/{song_id}", {
        params: { path: { check_id: before.id, song_id: song.id } },
        body: { similar },
      });
      if (data) setCheck(data);
      else {
        setCheck(before);
        setError(describeError(response.status, "Couldn't save that vote. Try again."));
      }
    } catch {
      setCheck(before);
      setError(describeError(undefined, ""));
    }
  }

  const back = onBack && { label: "‹ Back", onPress: onBack, testID: "back" };
  const notices = (
    <>
      <Notice
        testID="test-mode"
        visible={notice === "test-mode"}
        {...TEST_MODE}
        onOk={() => setNotice(null)}
      />
      <Notice
        testID="repeats"
        visible={notice === "repeats"}
        {...REPEATS}
        onOk={() => setNotice(null)}
      />
    </>
  );
  const errorText = error && (
    <Text style={styles.error} accessibilityRole="alert">
      {error}
    </Text>
  );

  if (!check) {
    return (
      <Screen title="Radio check" left={back}>
        <TextInput
          testID="seed-input"
          style={styles.input}
          placeholder="Search for the seed song"
          value={query}
          onChangeText={setQuery}
          onSubmitEditing={search}
          returnKeyType="search"
          autoCorrect={false}
        />
        {busy && <ActivityIndicator testID="loading" style={styles.spinner} />}
        {errorText}
        {results?.length === 0 && <Text style={styles.muted}>No songs found.</Text>}
        <FlatList
          data={results ?? []}
          keyExtractor={(s) => s.id}
          keyboardShouldPersistTaps="handled"
          renderItem={({ item }) => (
            <SongRow
              testID={`seed-${item.id}`}
              song={item}
              disabled={busy}
              onPress={() => start(item)}
            />
          )}
        />
        {notices}
      </Screen>
    );
  }

  const unique = new Set(check.radios.flatMap((r) => r.tracks.map((t) => t.id)));
  const judged = [...unique].filter((id) => id in check.votes).length;
  const sections = check.radios.map((r) => ({ radio: r, data: r.tracks }));
  return (
    <Screen
      title="Radio check"
      left={back}
      right={{ label: "New", onPress: () => setCheck(null), testID: "new-check" }}
    >
      <View style={styles.header}>
        <Text style={styles.muted}>Seed</Text>
        <SongRow
          testID="seed"
          song={check.seed_song}
          active={check.seed_song.id === songId}
          onPress={() => play(check.seed_song)}
        />
        <Text testID="progress" style={styles.muted}>
          {judged} of {unique.size} songs judged
        </Text>
        {errorText}
      </View>
      <SectionList
        sections={sections}
        keyExtractor={(song, index) => `${song.id}-${index}`}
        stickySectionHeadersEnabled={false}
        // Some methods filter by MusicBrainz genre tags.
        ListFooterComponent={<MusicBrainzCredit />}
        renderSectionHeader={({ section: { radio } }) => (
          <Text style={styles.section} accessibilityRole="header">
            {radio.label}
            {radio.short_by > 0 &&
              ` · found ${check.songs_per_radio - radio.short_by} of ${check.songs_per_radio}`}
          </Text>
        )}
        renderItem={({ item, index, section }) => {
          const id = `${section.radio.label.replace(" ", "-").toLowerCase()}-${index}`;
          const vote_ = check.votes[item.id];
          return (
            <SongRow
              testID={id}
              song={item}
              active={item.id === songId}
              onPress={() => play(item)}
              accessory={
                <View style={styles.votes}>
                  <VoteButton
                    testID={`${id}-yes`}
                    label="Yes"
                    hint={`${item.title} sounds similar to the seed`}
                    selected={vote_ === true}
                    onPress={() => vote(item, true)}
                  />
                  <VoteButton
                    testID={`${id}-no`}
                    label="No"
                    hint={`${item.title} doesn't sound similar to the seed`}
                    selected={vote_ === false}
                    onPress={() => vote(item, false)}
                  />
                </View>
              }
            />
          );
        }}
      />
      {notices}
    </Screen>
  );
}

function VoteButton({
  label,
  hint,
  selected,
  onPress,
  testID,
}: {
  label: string;
  hint: string;
  selected: boolean;
  onPress: () => void;
  testID: string;
}) {
  return (
    <Pressable
      testID={testID}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityHint={hint}
      accessibilityState={{ selected }}
      hitSlop={6}
      onPress={onPress}
      style={({ pressed }) => [styles.vote, selected && styles.voteSelected, pressed && styles.pressed]}
    >
      <Text style={[styles.voteText, selected && styles.voteTextSelected]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  input: {
    marginHorizontal: 16,
    marginVertical: 8,
    padding: 12,
    fontSize: 16,
    borderRadius: 8,
    backgroundColor: "#f1f1f3",
  },
  spinner: { marginVertical: 8 },
  header: { paddingHorizontal: 16, paddingBottom: 8, gap: 4 },
  muted: { color: "#666", fontSize: 14 },
  error: { color: "#c0392b", marginHorizontal: 16, marginVertical: 8 },
  section: {
    paddingHorizontal: 16,
    paddingTop: 20,
    paddingBottom: 4,
    fontSize: 18,
    fontWeight: "700",
  },
  votes: { flexDirection: "row", gap: 8 },
  vote: {
    paddingVertical: 6,
    paddingHorizontal: 14,
    borderRadius: 16,
    backgroundColor: "#f1f1f3",
  },
  voteSelected: { backgroundColor: "#5b2bd6" },
  voteText: { fontSize: 15, fontWeight: "600", color: "#333" },
  voteTextSelected: { color: "#fff" },
  pressed: { opacity: 0.6 },
});
