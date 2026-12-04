import { act, fireEvent, screen, waitFor } from "@testing-library/react-native";
import { AppState, Text } from "react-native";

import type { Radio } from "../src/api/client";
import { MiniPlayerHost, POSITION_EVERY_MS } from "../src/components/MiniPlayer";
import { STEP_MS } from "../src/components/Scrubber";
import { RadioCheckScreen } from "../src/screens/RadioCheckScreen";
import { RadioScreen } from "../src/screens/RadioScreen";
import { FakePlayer, fakeApi, json, radio, renderScreen, song } from "../test-utils";

const DURATION_MS = 200_000;

/** A radio whose songs are all 3:20 long. */
function timedRadio(trackCount = 20): Radio {
  const r = radio(trackCount);
  return {
    ...r,
    tracks: r.tracks.map((t) => ({ ...t, song: { ...t.song, duration_ms: DURATION_MS } })),
  };
}

async function openRadio(r: Radio = timedRadio()) {
  const api = fakeApi({ [`GET /radios/${r.id}`]: () => json(r) });
  const player = new FakePlayer();
  const rendered = await renderScreen(
    <MiniPlayerHost>
      <RadioScreen radioId={r.id} />
    </MiniPlayerHost>,
    { api, player },
  );
  await screen.findByText(`Radio from ${r.seed_song.title}`);
  return { r, player, ...rendered };
}

/** Play the radio from the top; the player then reports the first song. */
async function playRadio(r: Radio = timedRadio()) {
  const opened = await openRadio(r);
  await fireEvent.press(screen.getByTestId("play-pause"));
  await waitFor(() => expect(opened.player.play).toHaveBeenCalled());
  await act(async () => opened.player.emit({ type: "track", songId: r.tracks[0].song.id }));
  return opened;
}

const types = (logged: { type: string }[]) => logged.map((e) => e.type);

test("is hidden while nothing is loaded", async () => {
  await openRadio();

  expect(screen.queryByTestId("mini-player")).toBeNull();
});

test("shows the song the player reports, and hides when the queue ends", async () => {
  const { r, player } = await playRadio();

  expect(screen.getByTestId("mini-title")).toHaveTextContent(r.tracks[0].song.title);
  expect(screen.getByTestId("mini-player")).toHaveTextContent(new RegExp(r.tracks[0].song.artist));
  // Clear of the home indicator (the test phone's bottom inset is 34).
  expect(screen.getByTestId("mini-player")).toHaveStyle({ paddingBottom: 42 });

  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));
  expect(screen.getByTestId("mini-title")).toHaveTextContent(r.tracks[1].song.title);

  await act(async () => player.emit({ type: "track", songId: null }));
  expect(screen.queryByTestId("mini-player")).toBeNull();
});

test("a song the player reports that isn't in the loaded queue shows no bar", async () => {
  const { player } = await openRadio();

  await act(async () => player.emit({ type: "track", songId: song("Elsewhere").id }));

  expect(screen.queryByTestId("mini-player")).toBeNull();
});

test("play/pause goes to the player", async () => {
  const { player } = await playRadio();

  await fireEvent.press(screen.getByTestId("mini-play-pause"));
  await waitFor(() => expect(player.pause).toHaveBeenCalledTimes(1));
  expect(screen.getByTestId("mini-play-pause")).toHaveProp("accessibilityLabel", "Play");

  await fireEvent.press(screen.getByTestId("mini-play-pause"));
  await waitFor(() => expect(player.play).toHaveBeenCalledTimes(2));
  expect(screen.getByTestId("mini-play-pause")).toHaveProp("accessibilityLabel", "Pause");
});

test("next is logged as one skip from the app, like Next on the radio screen", async () => {
  const { r, player, logged } = await playRadio();
  expect(types(logged)).toEqual(["play_start"]);

  await fireEvent.press(screen.getByTestId("mini-next"));
  await waitFor(() => expect(player.next).toHaveBeenCalledTimes(1));
  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));

  expect(types(logged)).toEqual(["play_start", "skip", "play_start"]);
  expect(logged[1]).toMatchObject({
    song_id: r.tracks[0].song.id,
    position_ms: 0,
    payload: { source: "app" },
  });
});

test("next is disabled on the last song of the queue", async () => {
  const r = timedRadio(2);
  const { player } = await playRadio(r);
  expect(screen.getByTestId("mini-next")).toBeEnabled();

  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));

  expect(screen.getByTestId("mini-next")).toBeDisabled();
});

test("dragging the scrubber seeks once, on release, without logging a skip or a play", async () => {
  const { player, logged } = await playRadio();
  const scrubber = screen.getByTestId("mini-scrubber");
  await fireEvent(scrubber, "layout", { nativeEvent: { layout: { x: 0, y: 0, width: 200, height: 24 } } });

  // The track starts 16 px from the screen edge; the finger lands at its middle, then
  // moves to three quarters.
  await fireEvent(scrubber, "responderGrant", { nativeEvent: { pageX: 116, locationX: 100 } });
  await fireEvent(scrubber, "responderMove", { nativeEvent: { pageX: 166, locationX: 150 } });
  expect(player.seek).not.toHaveBeenCalled();
  expect(screen.getByTestId("mini-scrubber-elapsed")).toHaveTextContent("2:30");
  await fireEvent(scrubber, "responderRelease", { nativeEvent: { pageX: 166, locationX: 150 } });

  expect(player.seek).toHaveBeenCalledTimes(1);
  expect(player.seek).toHaveBeenCalledWith(150_000);
  expect(screen.getByTestId("mini-scrubber-elapsed")).toHaveTextContent("2:30");
  expect(screen.getByTestId("mini-scrubber-remaining")).toHaveTextContent("-0:50");
  expect(types(logged)).toEqual(["play_start", "seek"]);
  expect(logged[1]).toMatchObject({ position_ms: 150_000, payload: { from_ms: 0 } });
});

test("a song change right after a seek is logged at the new position", async () => {
  const { r, player, logged } = await playRadio();

  await fireEvent(screen.getByTestId("mini-scrubber"), "accessibilityAction", {
    nativeEvent: { actionName: "increment" },
  });
  // The song changes on its own (e.g. the lock screen) before the tracker's next tick.
  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));

  expect(types(logged)).toEqual(["play_start", "seek", "skip", "play_start"]);
  expect(logged[2]).toMatchObject({ position_ms: STEP_MS, payload: { source: "system" } });
});

test("dragging to the end skips to the next song instead of seeking", async () => {
  const { r, player, logged } = await playRadio();
  const scrubber = screen.getByTestId("mini-scrubber");
  await fireEvent(scrubber, "layout", { nativeEvent: { layout: { x: 0, y: 0, width: 200, height: 24 } } });

  await fireEvent(scrubber, "responderGrant", { nativeEvent: { pageX: 116, locationX: 100 } });
  await fireEvent(scrubber, "responderRelease", { nativeEvent: { pageX: 216, locationX: 200 } });
  await waitFor(() => expect(player.next).toHaveBeenCalledTimes(1));
  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));

  expect(player.seek).not.toHaveBeenCalled();
  expect(types(logged)).toEqual(["play_start", "skip", "play_start"]);
  expect(logged[1]).toMatchObject({ position_ms: 0, payload: { source: "app" } });
});

test("next from the bar on another screen is a skip from the app in the tracked radio", async () => {
  const r = timedRadio();
  const player = new FakePlayer();
  const { tracker, logged } = await renderScreen(
    <MiniPlayerHost>
      <Text>Search</Text>
    </MiniPlayerHost>,
    { api: fakeApi({}), player },
  );
  // A radio started earlier, then the user went back to another screen.
  tracker.begin(r);
  await act(async () => {
    await player.load(r.tracks.map((t) => t.song), 0);
    await player.play();
    player.emit({ type: "track", songId: r.tracks[0].song.id });
  });

  await fireEvent.press(screen.getByTestId("mini-next"));
  await waitFor(() => expect(player.next).toHaveBeenCalledTimes(1));
  await act(async () => player.emit({ type: "track", songId: r.tracks[1].song.id }));

  expect(logged.filter((e) => e.type === "skip")).toEqual([
    expect.objectContaining({
      song_id: r.tracks[0].song.id,
      radio_id: r.id,
      radio_position: 0,
      payload: { source: "app" },
    }),
  ]);
});

test("next enables as soon as songs are added after the last one, even while paused", async () => {
  const r = timedRadio(1);
  const { player } = await playRadio(r);
  await fireEvent.press(screen.getByTestId("mini-play-pause"));
  await waitFor(() => expect(player.pause).toHaveBeenCalled());
  expect(screen.getByTestId("mini-next")).toBeDisabled();

  await act(async () => {
    await player.append([song("Added", { duration_ms: DURATION_MS })]);
  });

  expect(screen.getByTestId("mini-next")).toBeEnabled();
});

test("VoiceOver can adjust the scrubber by steps", async () => {
  const { player } = await playRadio();
  const scrubber = () => screen.getByTestId("mini-scrubber");
  expect(scrubber()).toHaveProp("accessibilityRole", "adjustable");

  await fireEvent(scrubber(), "accessibilityAction", { nativeEvent: { actionName: "increment" } });
  await fireEvent(scrubber(), "accessibilityAction", { nativeEvent: { actionName: "increment" } });
  expect(player.seek).toHaveBeenLastCalledWith(2 * STEP_MS);

  await fireEvent(scrubber(), "accessibilityAction", { nativeEvent: { actionName: "decrement" } });
  expect(player.seek).toHaveBeenLastCalledWith(STEP_MS);
  expect(scrubber()).toHaveProp("accessibilityValue", { text: "0:10 of 3:20" });
});

test("a song without a known length shows the elapsed time but no scrubber", async () => {
  await playRadio(radio());

  expect(screen.getByTestId("mini-elapsed")).toHaveTextContent("0:00");
  expect(screen.queryByTestId("mini-scrubber")).toBeNull();
});

describe("position polling", () => {
  const appState = Object.getOwnPropertyDescriptor(AppState, "currentState")!;
  beforeEach(() => {
    jest.useFakeTimers();
    // The app is in the foreground (the Jest mock of AppState has no state).
    Object.defineProperty(AppState, "currentState", { value: "active", configurable: true });
  });
  afterEach(() => Object.defineProperty(AppState, "currentState", appState));
  afterEach(() => jest.useRealTimers());

  test("updates every second while playing, and stops while paused", async () => {
    const { player } = await playRadio();
    const reads = jest.spyOn(player, "positionMs");

    player.position = 5_000;
    await act(async () => jest.advanceTimersByTime(POSITION_EVERY_MS));
    expect(screen.getByTestId("mini-scrubber-elapsed")).toHaveTextContent("0:05");

    await fireEvent.press(screen.getByTestId("mini-play-pause"));
    await waitFor(() => expect(player.pause).toHaveBeenCalled());
    const readsWhenPaused = reads.mock.calls.length;
    await act(async () => jest.advanceTimersByTime(POSITION_EVERY_MS * 5));
    // The tracker reads the position on its own when the pause happens; the bar doesn't poll.
    expect(reads.mock.calls.length).toBe(readsWhenPaused);
  });

  test("a seek from the bar during playback is logged exactly once", async () => {
    const { logged } = await playRadio();

    await fireEvent(screen.getByTestId("mini-scrubber"), "accessibilityAction", {
      nativeEvent: { actionName: "increment" },
    });
    await act(async () => jest.advanceTimersByTime(5_000));

    expect(logged.filter((e) => e.type === "seek")).toHaveLength(1);
  });
});

describe("on the radio check screen", () => {
  const seed = song("Hold On", { duration_ms: DURATION_MS });

  async function playSeed() {
    const api = fakeApi({
      "GET /search": () => json({ songs: [seed] }),
      "POST /dev/radio-checks": () =>
        json(
          {
            id: "22222222-2222-4222-8222-222222222222",
            seed_song: seed,
            songs_per_radio: 19,
            radios: [{ label: "Radio 1", tracks: [song("Other")], short_by: 18 }],
            votes: {},
          },
          201,
        ),
    });
    const player = new FakePlayer();
    const rendered = await renderScreen(
      <MiniPlayerHost>
        <RadioCheckScreen />
      </MiniPlayerHost>,
      { api, player },
    );
    await fireEvent.press(screen.getByTestId("test-mode-ok"));
    await fireEvent.changeText(screen.getByTestId("seed-input"), "hold on");
    await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
    await fireEvent.press(await screen.findByText("Hold On"));
    await fireEvent.press(await screen.findByTestId("seed"));
    await waitFor(() => expect(player.play).toHaveBeenCalled());
    await act(async () => player.emit({ type: "track", songId: seed.id }));
    return { player, ...rendered };
  }

  test("the bar shows and controls playback, and nothing is logged", async () => {
    const { player, logged } = await playSeed();

    expect(screen.getByTestId("mini-title")).toHaveTextContent("Hold On");
    await fireEvent.press(screen.getByTestId("mini-play-pause"));
    await waitFor(() => expect(player.pause).toHaveBeenCalled());
    await fireEvent(screen.getByTestId("mini-scrubber"), "accessibilityAction", {
      nativeEvent: { actionName: "increment" },
    });
    expect(player.seek).toHaveBeenCalled();
    // One song is queued at a time here, so there's nothing to skip to.
    expect(screen.getByTestId("mini-next")).toBeDisabled();

    expect(logged).toEqual([]);
  });
});
