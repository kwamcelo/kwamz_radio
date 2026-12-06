import { fireEvent, screen, waitFor } from "@testing-library/react-native";

import type { RadioCheck } from "../src/api/client";
import { Linking } from "react-native";

import { MUSICBRAINZ_CREDIT, MUSICBRAINZ_URL } from "../src/components/MusicBrainzCredit";
import { RadioCheckScreen, REPEATS, TEST_MODE } from "../src/screens/RadioCheckScreen";
import { FakePlayer, fakeApi, json, renderScreen, song } from "../test-utils";

const seed = song("Hold On");
const shared = song("Shared Song");
const onlyOne = song("Only In One");
const onlyTwo = song("Only In Two");
const CHECK_ID = "22222222-2222-4222-8222-222222222222";

function check(overrides: Partial<RadioCheck> = {}): RadioCheck {
  return {
    id: CHECK_ID,
    seed_song: seed,
    songs_per_radio: 20,
    radios: [
      { label: "Radio 1", tracks: [shared, onlyOne], short_by: 18 },
      { label: "Radio 2", tracks: [onlyTwo, shared], short_by: 18 },
    ],
    votes: {},
    ...overrides,
  };
}

const VOTES = `PUT /dev/radio-checks/${CHECK_ID}/votes/*`;

async function startCheck(routes: Parameters<typeof fakeApi>[0] = {}, player = new FakePlayer()) {
  const api = fakeApi({
    "GET /search": () => json({ songs: [seed] }),
    "POST /dev/radio-checks": () => json(check(), 201),
    ...routes,
  });
  const rendered = await renderScreen(<RadioCheckScreen />, { api, player });
  await fireEvent.press(screen.getByTestId("test-mode-ok"));
  await fireEvent.changeText(screen.getByTestId("seed-input"), "hold on");
  await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
  await fireEvent.press(await screen.findByText("Hold On"));
  await screen.findByText(/^Radio 1/);
  return { api, ...rendered };
}

test("it opens with the test-mode notice, which OK dismisses", async () => {
  await renderScreen(<RadioCheckScreen />, { api: fakeApi({}) });

  expect(screen.getByText(TEST_MODE.title)).toBeTruthy();
  await fireEvent.press(screen.getByTestId("test-mode-ok"));

  expect(screen.queryByText(TEST_MODE.title)).toBeNull();
});

test("picking a seed asks for 20 new songs a radio, not counting the seed and shows the blind radios", async () => {
  const { api } = await startCheck();

  const create = api.requests.find((r) => r.method === "POST")!;
  expect(await create.json()).toEqual({ seed_song_id: seed.id, songs_per_radio: 20 });
  expect(screen.getByText("Radio 2 · found 2 of 20")).toBeTruthy();
  // more than one radio: explain that songs can repeat
  expect(screen.getByText(REPEATS.title)).toBeTruthy();
  await fireEvent.press(screen.getByTestId("repeats-ok"));
  expect(screen.queryByText(REPEATS.title)).toBeNull();
  expect(screen.getByTestId("progress")).toHaveTextContent("0 of 3 songs judged");
});

test("the radios credit MusicBrainz for the genre data", async () => {
  await startCheck();

  expect(screen.getByTestId("credit")).toHaveTextContent(MUSICBRAINZ_CREDIT);
  const open = jest.spyOn(Linking, "openURL").mockResolvedValue(undefined);
  await fireEvent.press(screen.getByTestId("credit-musicbrainz"));
  expect(open).toHaveBeenCalledWith(MUSICBRAINZ_URL);
  open.mockRestore();
});

test("one vote on a song in both radios shows in both and is sent once", async () => {
  const { api } = await startCheck({
    [VOTES]: () => json(check({ votes: { [shared.id]: true } })),
  });
  await fireEvent.press(screen.getByTestId("repeats-ok"));

  await fireEvent.press(screen.getByTestId("radio-1-0-yes"));

  await waitFor(() =>
    expect(screen.getByTestId("progress")).toHaveTextContent("1 of 3 songs judged"),
  );
  expect(screen.getByTestId("radio-1-0-yes")).toBeSelected();
  expect(screen.getByTestId("radio-2-1-yes")).toBeSelected();
  const puts = api.requests.filter((r) => r.method === "PUT");
  expect(puts).toHaveLength(1);
  expect(new URL(puts[0].url).pathname).toBe(
    `/dev/radio-checks/${CHECK_ID}/votes/${shared.id}`,
  );
  expect(await puts[0].json()).toEqual({ similar: true });
});

test("a vote that can't be saved is undone and says so", async () => {
  await startCheck({ [VOTES]: () => json({ detail: "boom" }, 500) });
  await fireEvent.press(screen.getByTestId("repeats-ok"));

  await fireEvent.press(screen.getByTestId("radio-1-1-no"));

  expect(await screen.findByText("Couldn't save that vote. Try again.")).toBeTruthy();
  expect(screen.getByTestId("radio-1-1-no")).not.toBeSelected();
});

test("tapping a song plays just that song, and nothing is logged as listening", async () => {
  const player = new FakePlayer();
  const { logged } = await startCheck({}, player);
  await fireEvent.press(screen.getByTestId("repeats-ok"));

  await fireEvent.press(screen.getByTestId("radio-2-0"));
  await waitFor(() => expect(player.play).toHaveBeenCalled());
  player.emit({ type: "track", songId: onlyTwo.id });

  expect(player.load).toHaveBeenCalledWith([onlyTwo], 0);
  expect(logged).toEqual([]);
});

test("with a single radio there is nothing to repeat, so no repeats notice", async () => {
  await startCheck({
    "POST /dev/radio-checks": () =>
      json(check({ radios: [{ label: "Radio 1", tracks: [shared], short_by: 19 }] }), 201),
  });

  expect(screen.queryByText(REPEATS.title)).toBeNull();
});
