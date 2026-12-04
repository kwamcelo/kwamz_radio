import type { MusicKit } from "../modules/kwamz-musickit";
import { MusicKitPlayer } from "../src/player/musickit";
import { PlayerUnavailable, type PlayerEvent } from "../src/player/types";
import { song } from "../test-utils";

type Listeners = Record<string, (event: never) => void>;

function fakeNative(overrides: Partial<Record<keyof MusicKit, unknown>> = {}) {
  const listeners: Listeners = {};
  const native = {
    authorizationStatus: jest.fn(() => "authorized"),
    requestAuthorization: jest.fn(async () => "authorized"),
    canPlayCatalogContent: jest.fn(async () => true),
    setQueue: jest.fn(async (ids: string[]) => ids),
    appendToQueue: jest.fn(async (ids: string[]) => ids),
    play: jest.fn(async () => {}),
    pause: jest.fn(async () => {}),
    skipToNext: jest.fn(async () => {}),
    skipToPrevious: jest.fn(async () => {}),
    seek: jest.fn(async () => {}),
    getPositionMs: jest.fn(() => 1234),
    addListener: jest.fn((name: string, fn: (event: never) => void) => {
      listeners[name] = fn;
      return { remove: () => delete listeners[name] };
    }),
    ...overrides,
  };
  return { native: native as unknown as MusicKit, mock: native, listeners };
}

test("asks for Apple Music permission on first load only", async () => {
  const { native, mock } = fakeNative({ authorizationStatus: jest.fn(() => "notDetermined") });
  await new MusicKitPlayer(native).load([song("A")], 0);
  expect(mock.requestAuthorization).toHaveBeenCalledTimes(1);

  const { native: granted, mock: grantedMock } = fakeNative();
  await new MusicKitPlayer(granted).load([song("A")], 0);
  expect(grantedMock.requestAuthorization).not.toHaveBeenCalled();
});

test("denied permission or no subscription makes the player unavailable", async () => {
  const denied = fakeNative({ authorizationStatus: jest.fn(() => "denied") }).native;
  await expect(new MusicKitPlayer(denied).load([song("A")], 0)).rejects.toThrow(
    PlayerUnavailable,
  );

  const noSub = fakeNative({ canPlayCatalogContent: jest.fn(async () => false) }).native;
  await expect(new MusicKitPlayer(noSub).load([song("A")], 0)).rejects.toThrow(/subscription/);
});

test("without the native module, playback is unavailable", async () => {
  await expect(new MusicKitPlayer(null).load([song("A")], 0)).rejects.toThrow(PlayerUnavailable);
});

test("queues only songs with an Apple id, keeping the chosen start song", async () => {
  const a = song("A");
  const noApple = song("No Apple", { apple_id: null });
  const c = song("C");
  const d = song("D");
  const { native, mock } = fakeNative({
    // The storefront doesn't have C.
    setQueue: jest.fn(async (ids: string[]) => ids.filter((id) => id !== c.apple_id)),
  });

  const loaded = await new MusicKitPlayer(native).load([a, noApple, c, d], 3);

  expect(mock.setQueue).toHaveBeenCalledWith([a.apple_id, c.apple_id, d.apple_id], 2);
  expect(loaded).toEqual([a, d]);
});

test("native events become Player events with song ids", async () => {
  const a = song("A");
  const { native, listeners } = fakeNative();
  const player = new MusicKitPlayer(native);
  await player.load([a], 0);
  const events: PlayerEvent[] = [];
  const unsubscribe = player.subscribe((e) => events.push(e));

  listeners.onPlaybackStateChange({ status: "playing" } as never);
  listeners.onNowPlayingChange({ appleId: a.apple_id } as never);
  listeners.onNowPlayingChange({ appleId: null } as never);
  unsubscribe();

  expect(events).toEqual([
    { type: "status", status: "playing" },
    { type: "track", songId: a.id },
    { type: "track", songId: null },
  ]);
  expect(Object.keys(listeners)).toHaveLength(0);
});

test("controls pass through to the native player", async () => {
  const { native, mock } = fakeNative();
  const player = new MusicKitPlayer(native);

  await player.play();
  await player.pause();
  await player.next();
  await player.seek(5000);

  expect(mock.play).toHaveBeenCalled();
  expect(mock.pause).toHaveBeenCalled();
  expect(mock.skipToNext).toHaveBeenCalled();
  expect(mock.seek).toHaveBeenCalledWith(5000);
  expect(player.positionMs()).toBe(1234);
});

test("append adds playable songs to the end of the queue and reports them by song id", async () => {
  const a = song("A");
  const b = song("B");
  const noApple = song("No Apple", { apple_id: null });
  const gone = song("Not in storefront");
  const { native, mock, listeners } = fakeNative({
    appendToQueue: jest.fn(async (ids: string[]) => ids.filter((id) => id !== gone.apple_id)),
  });
  const player = new MusicKitPlayer(native);
  await player.load([a], 0);
  const events: PlayerEvent[] = [];
  player.subscribe((e) => events.push(e));

  const added = await player.append([b, noApple, gone]);

  expect(mock.appendToQueue).toHaveBeenCalledWith([b.apple_id, gone.apple_id]);
  expect(mock.setQueue).toHaveBeenCalledTimes(1); // the playing queue isn't replaced
  expect(added).toEqual([b]);
  listeners.onNowPlayingChange({ appleId: b.apple_id } as never);
  expect(events).toEqual([{ type: "queue" }, { type: "track", songId: b.id }]);
});

test("queued() lists what load and append accepted, in play order", async () => {
  const a = song("A");
  const gone = song("Not in storefront");
  const b = song("B");
  const { native } = fakeNative({
    setQueue: jest.fn(async (ids: string[]) => ids.filter((id) => id !== gone.apple_id)),
  });
  const player = new MusicKitPlayer(native);
  expect(player.queued()).toEqual([]);

  await player.load([a, gone], 0);
  await player.append([b]);

  expect(player.queued()).toEqual([a, b]);
});

test("the new song is known by id while the queue is still being set", async () => {
  const a = song("A");
  const events: PlayerEvent[] = [];
  const { native, listeners } = fakeNative({
    // The native player announces the new song before setQueue resolves.
    setQueue: jest.fn(async (ids: string[]) => {
      listeners.onNowPlayingChange({ appleId: a.apple_id } as never);
      return ids;
    }),
  });
  const player = new MusicKitPlayer(native);
  player.subscribe((e) => events.push(e));

  await player.load([a], 0);

  expect(events).toEqual([{ type: "queue" }, { type: "track", songId: a.id }, { type: "queue" }]);
});

test("if setQueue fails, the queue that was loaded is kept", async () => {
  const a = song("A");
  const b = song("B");
  const { native, mock, listeners } = fakeNative();
  const player = new MusicKitPlayer(native);
  await player.load([a], 0);
  const events: PlayerEvent[] = [];
  player.subscribe((e) => events.push(e));
  (mock.setQueue as jest.Mock).mockRejectedValueOnce(new Error("network"));

  await expect(player.load([b], 0)).rejects.toThrow("network");

  expect(player.queued()).toEqual([a]);
  listeners.onNowPlayingChange({ appleId: a.apple_id } as never);
  expect(events.at(-1)).toEqual({ type: "track", songId: a.id });
  listeners.onNowPlayingChange({ appleId: b.apple_id } as never);
  expect(events.at(-1)).toEqual({ type: "track", songId: null });
});
