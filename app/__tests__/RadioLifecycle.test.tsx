import { act, fireEvent, screen, waitFor, within } from "@testing-library/react-native";

import type { Radio } from "../src/api/client";
import { MyRadiosScreen } from "../src/screens/MyRadiosScreen";
import { RadioScreen } from "../src/screens/RadioScreen";
import { FakePlayer, fakeApi, json, radio, renderScreen, song } from "../test-utils";

function withBans(r: Radio, positions: number[]): Radio {
  return {
    ...r,
    tracks: r.tracks.map((t) => ({
      ...t,
      banned: positions.includes(t.position),
    })),
  };
}

async function openRadio(r: Radio, props: Partial<Parameters<typeof RadioScreen>[0]> = {}) {
  const api = fakeApi({ [`GET /radios/${r.id}`]: () => json(r) });
  const player = new FakePlayer();
  await renderScreen(<RadioScreen radioId={r.id} {...props} />, {
    api,
    player,
  });
  await screen.findByText(`Radio from ${r.seed_song.title}`);
  return { api, player };
}

describe("banned songs", () => {
  test("are left out of the queue, which keeps the radio's order", async () => {
    const r = withBans(radio(), [2, 5]);
    const { player } = await openRadio(r);

    await fireEvent.press(screen.getByTestId("play-pause"));

    await waitFor(() => expect(player.play).toHaveBeenCalled());
    const queued = r.tracks.filter((t) => !t.banned).map((t) => t.song);
    expect(player.load).toHaveBeenCalledWith(queued, 0);
    // The saved radio still shows all 20, banned ones faded.
    expect(screen.getByTestId("track-2")).toBeTruthy();
    expect(screen.getByText(/20 songs/)).toBeTruthy();
  });

  test("tapping a track starts the queue at that song", async () => {
    const r = withBans(radio(), [2, 5]);
    const { player } = await openRadio(r);

    await fireEvent.press(screen.getByTestId("track-7"));

    await waitFor(() => expect(player.play).toHaveBeenCalled());
    const [songs, start] = player.load.mock.calls[0];
    expect(songs[start].id).toBe(r.tracks[7].song.id);
  });

  test("a banned song can't be tapped to play", async () => {
    const { player } = await openRadio(withBans(radio(), [3]));

    await fireEvent.press(screen.getByTestId("track-3"));

    expect(player.load).not.toHaveBeenCalled();
  });

  test("banning a song on the screen leaves it out of the next queue", async () => {
    const r = radio();
    const api = fakeApi({
      [`GET /radios/${r.id}`]: () => json(r),
      "PUT /bans/*": () => new Response(null, { status: 204 }),
    });
    const player = new FakePlayer();
    const { tracker } = await renderScreen(<RadioScreen radioId={r.id} />, {
      api,
      player,
    });
    await screen.findByTestId("track-4-minus");

    await fireEvent.press(screen.getByTestId("track-4-minus"));
    await waitFor(() => expect(tracker.isBanned(r.tracks[4].song.id)).toBe(true));
    await fireEvent.press(screen.getByTestId("play-pause"));

    await waitFor(() => expect(player.load).toHaveBeenCalled());
    const ids = player.load.mock.calls[0][0].map((s) => s.id);
    expect(ids).toHaveLength(19);
    expect(ids).not.toContain(r.tracks[4].song.id);
  });

  test("if every song is banned, it says so", async () => {
    await openRadio(withBans(radio(3), [0, 1, 2]));

    await fireEvent.press(screen.getByTestId("play-pause"));

    expect(await screen.findByText("Every song in this radio is banned.")).toBeTruthy();
  });
});

/** A radio with fresh songs that continues `parent`. */
function continuation(parent: Radio, id: string): Radio {
  return { ...radio(), id, seed_song: parent.seed_song, parent_radio_id: parent.id };
}

const NEXT_ID = "22222222-2222-4222-8222-222222222222";
const THIRD_ID = "66666666-6666-4666-8666-666666666666";

/** A radio screen whose POST /radios hands out `continuations` in turn. */
async function chainScreen(r: Radio, continuations: Radio[], post?: () => Response) {
  const created: { seed_song_id: string; parent_radio_id?: string }[] = [];
  const api = fakeApi({
    [`GET /radios/${r.id}`]: () => json(r),
    "POST /radios": async (req) => {
      created.push(await req.json());
      return post ? post() : json(continuations[created.length - 1], 201);
    },
  });
  const player = new FakePlayer();
  const { logged } = await renderScreen(<RadioScreen radioId={r.id} />, { api, player });
  await screen.findByText(`Radio from ${r.seed_song.title}`);
  return { api, player, created, logged };
}

async function startPlaying(player: FakePlayer) {
  await fireEvent.press(screen.getByTestId("play-pause"));
  await waitFor(() => expect(player.play).toHaveBeenCalled());
}

async function playSong(player: FakePlayer, s: { id: string }) {
  await act(async () => player.emit({ type: "track", songId: s.id }));
}

describe("automatic continuing", () => {
  test("when song 17 starts, the next 20 are made from the same seed and added to the queue", async () => {
    const r = radio();
    const next = continuation(r, NEXT_ID);
    const { player, created } = await chainScreen(r, [next]);
    await startPlaying(player);

    await playSong(player, r.tracks[15].song); // song 16: 4 left, nothing yet
    expect(created).toEqual([]);
    await playSong(player, r.tracks[16].song); // song 17: 3 left

    await waitFor(() => expect(player.append).toHaveBeenCalledWith(next.tracks.map((t) => t.song)));
    expect(created).toEqual([{ seed_song_id: r.seed_song.id, parent_radio_id: r.id }]);
    expect(player.load).toHaveBeenCalledTimes(1); // the music never restarts
    expect(await screen.findByTestId("track-39")).toBeTruthy(); // 40 songs on screen
    expect(screen.getByText(/40 songs/)).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull(); // nothing is announced
  });

  test("only once per 20 songs, then again near the end of the new ones", async () => {
    const r = radio();
    const next = continuation(r, NEXT_ID);
    const third = continuation(next, THIRD_ID);
    const { player, created } = await chainScreen(r, [next, third]);
    await startPlaying(player);

    for (const t of r.tracks.slice(16)) await playSong(player, t.song);
    await waitFor(() => expect(player.append).toHaveBeenCalledTimes(1));
    await playSong(player, next.tracks[5].song);
    expect(created).toHaveLength(1);

    await playSong(player, next.tracks[16].song);
    await waitFor(() => expect(player.append).toHaveBeenCalledTimes(2));
    expect(created[1]).toEqual({ seed_song_id: r.seed_song.id, parent_radio_id: next.id });
  });

  test("added songs are logged against their own radio", async () => {
    const r = radio();
    const next = continuation(r, NEXT_ID);
    const { player, logged } = await chainScreen(r, [next]);
    await startPlaying(player);
    await playSong(player, r.tracks[16].song);
    await waitFor(() => expect(player.append).toHaveBeenCalled());

    await playSong(player, next.tracks[0].song);

    expect(logged.filter((e) => e.type === "play_start").at(-1)).toMatchObject({
      song_id: next.tracks[0].song.id,
      radio_id: next.id,
      radio_position: 0,
    });
  });

  test("if no more songs can be made, it stays quiet and doesn't keep asking", async () => {
    const r = radio();
    const { player, created } = await chainScreen(r, [], () => json({ detail: "no songs" }, 503));
    await startPlaying(player);

    await playSong(player, r.tracks[16].song);
    await waitFor(() => expect(created).toHaveLength(1));
    await playSong(player, r.tracks[17].song);
    await playSong(player, r.tracks[18].song);

    expect(created).toHaveLength(1);
    expect(player.append).not.toHaveBeenCalled();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  test("nothing is made while the radio isn't playing", async () => {
    const r = radio();
    const { player, created } = await chainScreen(r, [continuation(r, NEXT_ID)]);

    await playSong(player, r.tracks[18].song); // e.g. another app's queue

    expect(created).toEqual([]);
  });
});

describe("keep going", () => {
  test("adds the next 20 to the list and, if nothing is playing, starts them", async () => {
    const r = radio();
    const next = continuation(r, NEXT_ID);
    const { player, created } = await chainScreen(r, [next]);

    await fireEvent.press(screen.getByTestId("keep-going"));

    await waitFor(() => expect(player.play).toHaveBeenCalled());
    expect(created).toEqual([{ seed_song_id: r.seed_song.id, parent_radio_id: r.id }]);
    const [songs, start] = player.load.mock.calls[0];
    expect(songs).toHaveLength(40);
    expect(songs[start].id).toBe(next.tracks[0].song.id);
    expect(screen.getByTestId("track-39")).toBeTruthy();
  });

  test("while playing, adds them to the end of the queue", async () => {
    const r = radio();
    const next = continuation(r, NEXT_ID);
    const { player } = await chainScreen(r, [next]);
    await startPlaying(player);

    await fireEvent.press(screen.getByTestId("keep-going"));

    await waitFor(() => expect(player.append).toHaveBeenCalledWith(next.tracks.map((t) => t.song)));
    expect(player.load).toHaveBeenCalledTimes(1);
  });

  test("shows why when there are no more songs", async () => {
    const r = radio();
    await chainScreen(r, [], () => json({ detail: "Could not find 20 songs" }, 503));

    await fireEvent.press(screen.getByTestId("keep-going"));

    expect(await screen.findByRole("alert")).toBeTruthy();
  });
});

describe("my radios", () => {
  const older = {
    ...radio(),
    id: "44444444-4444-4444-8444-444444444444",
    seed_song: song("Older"),
  };
  const newer = {
    ...radio(),
    id: "55555555-5555-4555-8555-555555555555",
    seed_song: song("Newer"),
    parent_radio_id: older.id,
  };

  test("lists the user's radios in the order the API gives (newest first)", async () => {
    const api = fakeApi({ "GET /radios": () => json([newer, older]) });
    await renderScreen(<MyRadiosScreen onOpenRadio={jest.fn()} />, { api });

    const rows = await screen.findAllByTestId(/^radio-/);
    expect(rows.map((r) => r.props.testID)).toEqual([`radio-${newer.id}`, `radio-${older.id}`]);
    expect(within(rows[0]).getByText(/continued/)).toBeTruthy();
    expect(within(rows[1]).queryByText(/continued/)).toBeNull();
  });

  test("opening a saved radio replays it unchanged, in its original order", async () => {
    // Saved with its own order; the dummy generator would give different songs today.
    const saved = {
      ...older,
      tracks: [...older.tracks].reverse().map((t, i) => ({ ...t, position: i })),
    };
    const api = fakeApi({
      "GET /radios": () => json([saved]),
      [`GET /radios/${saved.id}`]: () => json(saved),
    });
    const onOpenRadio = jest.fn();
    await renderScreen(<MyRadiosScreen onOpenRadio={onOpenRadio} />, { api });
    await fireEvent.press(await screen.findByTestId(`radio-${saved.id}`));
    expect(onOpenRadio).toHaveBeenCalledWith(saved.id);

    const player = new FakePlayer();
    await renderScreen(<RadioScreen radioId={saved.id} />, { api, player });
    await fireEvent.press(await screen.findByTestId("play-pause"));

    await waitFor(() => expect(player.load).toHaveBeenCalled());
    expect(player.load.mock.calls[0][0]).toEqual(saved.tracks.map((t) => t.song));
    const titles = screen.getAllByText(/^Track \d+$/).map((t) => t.props.children);
    expect(titles).toEqual(saved.tracks.map((t) => t.song.title));
    expect(api.requests.filter((q) => q.method === "POST")).toEqual([]); // nothing regenerated
  });

  test("says so when there are none yet", async () => {
    const api = fakeApi({ "GET /radios": () => json([]) });
    await renderScreen(<MyRadiosScreen onOpenRadio={jest.fn()} />, { api });

    expect(await screen.findByText(/No radios yet/)).toBeTruthy();
  });

  test("shows an error if the list can't load", async () => {
    const api = fakeApi({ "GET /radios": () => json({ detail: "boom" }, 500) });
    await renderScreen(<MyRadiosScreen onOpenRadio={jest.fn()} />, { api });

    expect(await screen.findByRole("alert")).toBeTruthy();
  });
});
