// Dev-only radio check: pick a seed, get one blind radio per method ("Radio 1", ...),
// listen, and mark each song similar to the seed or not. A song in several radios is
// voted on once. Nothing here is a like, a ban or a logged play.
//
// A tester check is for someone else scoring on the owner's phone: test-mode notice,
// consent (decline ends it, nothing saved), first and last name (saved only with the
// consent, on the API's machine), then a seed and two blind radios of 10 songs.
import { useRef, useState } from "react";
import {
  ActivityIndicator,
  FlatList,
  Pressable,
  ScrollView,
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
// A tester's radios are shorter (the API enforces it too).
export const TESTER_SONGS_PER_RADIO = 10;

// DRAFT, for the owner to approve. Sent with each consent and saved as a hash, so
// editing it marks later consents as given to the new text.
export const CONSENT_TEXT =
  "You'll pick a song you like, listen to a few songs from two radios made from it, " +
  "and mark each one as similar to your song or not.\n\n" +
  "What's saved: your scores, under a random tester ID, and your first and last name. " +
  "Your name is kept only so your data can be deleted if you ask, and is never shown " +
  "with the results.\n\n" +
  "Your data stays on the app owner's computer. It is never shared or sold. You can " +
  "ask the owner to delete it at any time.\n\n" +
  "Taking part is voluntary: you can say no, or stop at any time.";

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

// Where a tester is in their flow; the name never outlives the "name" step.
type Tester = { step: "consent" } | { step: "name" } | { step: "ready"; id: string };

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
  const [tester, setTester] = useState<Tester | null>(null);
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  // Bumped whenever tester mode starts or ends: a reply to a request made before that
  // belongs to another session and is dropped.
  const session = useRef(0);

  function startTester() {
    session.current += 1;
    setTester({ step: "consent" });
    setNotice("test-mode");
    setQuery("");
    setResults(null);
    setError(null);
  }

  function endTester() {
    session.current += 1;
    setBusy(false);
    // the tester's songs shouldn't keep playing for the owner
    player.pause().catch(() => undefined);
    setTester(null);
    setCheck(null);
    setFirstName("");
    setLastName("");
    setQuery("");
    setResults(null);
    setError(null);
  }

  async function addTester() {
    const first_name = firstName.trim();
    const last_name = lastName.trim();
    if (!first_name || !last_name) return;
    const mine = session.current;
    setError(null);
    setBusy(true);
    try {
      const { data, response } = await api.POST("/dev/radio-checks/testers", {
        body: { first_name, last_name, consent_text: CONSENT_TEXT },
      });
      // Cancelled meanwhile: a consent already saved stays saved, but the session is over.
      if (mine !== session.current) return;
      if (!data) {
        setError(describeError(response.status, "Couldn't start the tester check."));
        return;
      }
      setFirstName("");
      setLastName("");
      setTester({ step: "ready", id: data.id });
    } catch {
      if (mine === session.current) setError(describeError(undefined, ""));
    } finally {
      if (mine === session.current) setBusy(false);
    }
  }

  async function search() {
    const q = query.trim();
    if (!q) return;
    const mine = session.current;
    setError(null);
    setBusy(true);
    try {
      const { data, response } = await api.GET("/search", { params: { query: { q } } });
      if (mine !== session.current) return;
      if (data) setResults(data.songs);
      else setError(describeError(response.status, "Search failed. Try again."));
    } catch {
      if (mine === session.current) setError(describeError(undefined, ""));
    } finally {
      if (mine === session.current) setBusy(false);
    }
  }

  async function start(seed: Song) {
    const mine = session.current;
    setError(null);
    setBusy(true);
    try {
      const body =
        tester?.step === "ready"
          ? { seed_song_id: seed.id, songs_per_radio: TESTER_SONGS_PER_RADIO, tester_id: tester.id }
          : { seed_song_id: seed.id, songs_per_radio: SONGS_PER_RADIO };
      const { data, response } = await api.POST("/dev/radio-checks", { body });
      // Tester mode started or ended meanwhile: this check is for someone else.
      if (mine !== session.current) return;
      if (!data) {
        setError(describeError(response.status, "Couldn't make the radios for that song."));
        return;
      }
      setCheck(data);
      if (data.radios.length > 1) setNotice("repeats");
    } catch {
      if (mine === session.current) setError(describeError(undefined, ""));
    } finally {
      if (mine === session.current) setBusy(false);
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

  const title = tester ? "Tester check" : "Radio check";
  const left = tester
    ? { label: "‹ End", onPress: endTester, testID: "end-tester", disabled: busy }
    : back;

  if (tester?.step === "consent") {
    return (
      <Screen title="Before you start">
        <ScrollView contentContainerStyle={styles.form}>
          <Text testID="consent-text" style={styles.body}>
            {CONSENT_TEXT}
          </Text>
          <View style={styles.actions}>
            <ActionButton testID="consent-decline" label="Decline" onPress={endTester} />
            <ActionButton
              testID="consent-accept"
              label="Accept"
              primary
              onPress={() => setTester({ step: "name" })}
            />
          </View>
        </ScrollView>
        {notices}
      </Screen>
    );
  }

  if (tester?.step === "name") {
    const ready = Boolean(firstName.trim() && lastName.trim()) && !busy;
    return (
      <Screen title="Your name" left={{ label: "Cancel", onPress: endTester, testID: "cancel" }}>
        <View style={styles.form}>
          <Text style={styles.muted}>Kept only so your data can be deleted if you ask.</Text>
          <TextInput
            testID="first-name"
            style={[styles.input, styles.field]}
            placeholder="First name"
            value={firstName}
            onChangeText={setFirstName}
            autoCorrect={false}
            autoComplete="off"
          />
          <TextInput
            testID="last-name"
            style={[styles.input, styles.field]}
            placeholder="Last name"
            value={lastName}
            onChangeText={setLastName}
            autoCorrect={false}
            autoComplete="off"
          />
          {errorText}
          <View style={styles.actions}>
            <ActionButton
              testID="name-continue"
              label="Continue"
              primary
              disabled={!ready}
              onPress={addTester}
            />
          </View>
        </View>
      </Screen>
    );
  }

  if (!check) {
    return (
      <Screen
        title={title}
        left={left}
        right={
          tester
            ? undefined
            : { label: "Tester", onPress: startTester, testID: "start-tester", disabled: busy }
        }
      >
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
      title={title}
      left={left}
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

function ActionButton({
  label,
  onPress,
  testID,
  primary = false,
  disabled = false,
}: {
  label: string;
  onPress: () => void;
  testID: string;
  primary?: boolean;
  disabled?: boolean;
}) {
  return (
    <Pressable
      testID={testID}
      accessibilityRole="button"
      accessibilityState={{ disabled }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [
        styles.action,
        primary && styles.voteSelected,
        disabled && styles.disabled,
        pressed && styles.pressed,
      ]}
    >
      <Text style={[styles.actionText, primary && styles.voteTextSelected]}>{label}</Text>
    </Pressable>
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
  disabled: { opacity: 0.4 },
  form: { padding: 16, gap: 12 },
  body: { fontSize: 16, lineHeight: 23, color: "#222" },
  field: { marginHorizontal: 0, marginVertical: 0 },
  actions: { flexDirection: "row", justifyContent: "flex-end", gap: 12, marginTop: 8 },
  action: {
    paddingVertical: 10,
    paddingHorizontal: 22,
    borderRadius: 20,
    backgroundColor: "#f1f1f3",
  },
  actionText: { fontSize: 16, fontWeight: "600", color: "#333" },
});
