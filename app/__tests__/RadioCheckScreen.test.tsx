import { act, fireEvent, screen, waitFor } from "@testing-library/react-native";

import type { RadioCheck } from "../src/api/client";
import { Linking } from "react-native";

import { MUSICBRAINZ_CREDIT, MUSICBRAINZ_URL } from "../src/components/MusicBrainzCredit";
import { CONSENT_TEXT, RadioCheckScreen, REPEATS, TEST_MODE } from "../src/screens/RadioCheckScreen";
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

const TESTER_ID = "33333333-3333-4333-8333-333333333333";

function tenSongs(prefix: string) {
  return Array.from({ length: 10 }, (_, i) => song(`${prefix} ${i}`));
}

function testerCheck(): RadioCheck {
  return check({
    songs_per_radio: 10,
    radios: [
      { label: "Radio 1", tracks: tenSongs("A"), short_by: 0 },
      { label: "Radio 2", tracks: tenSongs("B"), short_by: 0 },
    ],
  });
}

async function openConsent(routes: Parameters<typeof fakeApi>[0] = {}, player = new FakePlayer()) {
  const api = fakeApi({
    "GET /search": () => json({ songs: [seed] }),
    "POST /dev/radio-checks/testers": () => json({ id: TESTER_ID }, 201),
    "POST /dev/radio-checks": () => json(testerCheck(), 201),
    ...routes,
  });
  await renderScreen(<RadioCheckScreen />, { api, player });
  await fireEvent.press(screen.getByTestId("test-mode-ok"));
  await fireEvent.press(screen.getByTestId("start-tester"));
  // the test-mode notice again, then the consent
  expect(screen.getByText(TEST_MODE.title)).toBeTruthy();
  await fireEvent.press(screen.getByTestId("test-mode-ok"));
  expect(screen.getByTestId("consent-text")).toHaveTextContent(CONSENT_TEXT);
  return api;
}

test("declining the consent ends the tester check and saves nothing", async () => {
  const api = await openConsent();

  await fireEvent.press(screen.getByTestId("consent-decline"));

  expect(screen.queryByTestId("consent-text")).toBeNull();
  expect(screen.getByTestId("start-tester")).toBeTruthy();
  expect(api.requests).toEqual([]);
});

test("a tester accepts, gives both names, and gets two blind radios of 10 songs", async () => {
  const api = await openConsent();
  await fireEvent.press(screen.getByTestId("consent-accept"));

  // both names are needed
  await fireEvent.changeText(screen.getByTestId("first-name"), " Ada ");
  expect(screen.getByTestId("name-continue")).toBeDisabled();
  await fireEvent.changeText(screen.getByTestId("last-name"), "Lovelace");
  await fireEvent.press(screen.getByTestId("name-continue"));
  await fireEvent.changeText(await screen.findByTestId("seed-input"), "hold on");
  await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
  await fireEvent.press(await screen.findByText("Hold On"));
  await screen.findByText("Radio 1");

  const [consent, create] = api.requests.filter((r) => r.method === "POST");
  expect(new URL(consent.url).pathname).toBe("/dev/radio-checks/testers");
  expect(await consent.json()).toEqual({
    first_name: "Ada",
    last_name: "Lovelace",
    consent_text: CONSENT_TEXT,
  });
  const body = await create.json();
  expect(body).toEqual({ seed_song_id: seed.id, songs_per_radio: 10, tester_id: TESTER_ID });
  expect(JSON.stringify(body)).not.toMatch(/Ada|Lovelace/);
  expect(screen.getByText("Tester check")).toBeTruthy();
  expect(screen.getByTestId("progress")).toHaveTextContent("0 of 20 songs judged");
  expect(screen.getByText(REPEATS.title)).toBeTruthy();
  expect(screen.queryByText(/Ada|Lovelace/)).toBeNull();
});

test("a tester check that can't start says why", async () => {
  await openConsent({
    "POST /dev/radio-checks/testers": () =>
      json({ detail: "Tester checks need baseline and baseline_labels" }, 409),
  });
  await fireEvent.press(screen.getByTestId("consent-accept"));
  await fireEvent.changeText(screen.getByTestId("first-name"), "Ada");
  await fireEvent.changeText(screen.getByTestId("last-name"), "Lovelace");

  await fireEvent.press(screen.getByTestId("name-continue"));

  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(screen.queryByTestId("seed-input")).toBeNull();
});

/** A reply the test sends when it wants to. */
function later() {
  let reply: (response: Response) => void = () => undefined;
  const promise = new Promise<Response>((resolve) => (reply = resolve));
  return { handler: () => promise, reply };
}

/** Presses without waiting for the request it starts (whose reply the test holds back);
 * only the press itself is waited for, so act() calls never overlap. */
async function pressAndLeave(element: Parameters<typeof fireEvent.press>[0]) {
  void fireEvent.press(element);
  await new Promise((resolve) => setTimeout(resolve, 0));
}

/** Lets pending replies arrive and their updates render. */
function settle() {
  return act(() => new Promise<void>((resolve) => setTimeout(resolve, 20)));
}

async function enterName() {
  await fireEvent.press(screen.getByTestId("consent-accept"));
  await fireEvent.changeText(screen.getByTestId("first-name"), "Ada");
  await fireEvent.changeText(screen.getByTestId("last-name"), "Lovelace");
}

test("the Tester and End buttons wait for the request in flight", async () => {
  const owners = later();
  const testers = later();
  const api = fakeApi({
    "GET /search": () => json({ songs: [seed] }),
    "POST /dev/radio-checks/testers": () => json({ id: TESTER_ID }, 201),
    "POST /dev/radio-checks": async (request) =>
      (await request.clone().json()).tester_id ? testers.handler() : owners.handler(),
  });
  await renderScreen(<RadioCheckScreen />, { api });
  await fireEvent.press(screen.getByTestId("test-mode-ok"));
  await fireEvent.changeText(screen.getByTestId("seed-input"), "hold on");
  await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
  await pressAndLeave(await screen.findByText("Hold On")); // no reply yet

  // the owner's check is being made: no switching to a tester now
  await waitFor(() => expect(screen.getByTestId("start-tester")).toBeDisabled());
  await fireEvent.press(screen.getByTestId("start-tester"));
  expect(screen.queryByTestId("consent-text")).toBeNull();
  owners.reply(json(check(), 201));
  await screen.findByText(/^Radio 1/);
  await fireEvent.press(screen.getByTestId("repeats-ok"));
  await fireEvent.press(screen.getByTestId("new-check"));

  await fireEvent.press(screen.getByTestId("start-tester"));
  await fireEvent.press(screen.getByTestId("test-mode-ok"));
  await enterName();
  await fireEvent.press(screen.getByTestId("name-continue"));
  await fireEvent.changeText(await screen.findByTestId("seed-input"), "hold on");
  await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
  await pressAndLeave(await screen.findByText("Hold On")); // no reply yet

  // the tester's check is being made: it can't land on the owner's screen
  await waitFor(() => expect(screen.getByTestId("end-tester")).toBeDisabled());
  await fireEvent.press(screen.getByTestId("end-tester"));
  testers.reply(json(testerCheck(), 201));
  await screen.findByText(/^Radio 1/);
  expect(screen.getByText("Tester check")).toBeTruthy();
});

test("cancelling while the name is sent ends the session, even if the reply comes later", async () => {
  const consent = later();
  const player = new FakePlayer();
  const api = await openConsent({ "POST /dev/radio-checks/testers": consent.handler }, player);
  await enterName();
  await pressAndLeave(screen.getByTestId("name-continue")); // no reply yet

  await fireEvent.press(screen.getByTestId("cancel"));
  consent.reply(json({ id: TESTER_ID }, 201));
  await settle(); // the late reply is handled, and dropped

  // back on the owner's screen, and it stays there
  expect(screen.getByTestId("start-tester")).toBeEnabled();
  expect(screen.queryByTestId("first-name")).toBeNull();
  expect(player.pause).toHaveBeenCalled();
  await fireEvent.changeText(screen.getByTestId("seed-input"), "hold on");
  await fireEvent(screen.getByTestId("seed-input"), "submitEditing");
  await fireEvent.press(await screen.findByText("Hold On"));
  const create = api.requests.filter((r) => r.method === "POST").at(-1)!;
  expect(await create.json()).toEqual({ seed_song_id: seed.id, songs_per_radio: 20 });
});

test("ending tester mode stops the music", async () => {
  const player = new FakePlayer();
  await openConsent({}, player);
  await enterName();
  await fireEvent.press(screen.getByTestId("name-continue"));
  await screen.findByTestId("end-tester");

  await fireEvent.press(screen.getByTestId("end-tester"));

  expect(player.pause).toHaveBeenCalled();
  expect(screen.getByTestId("start-tester")).toBeTruthy();
});
